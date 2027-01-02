"""fiden over MCP: every tool through an in-process MCP client, as a coding agent would call it.

The project is the example SQL agent, whose model is a deterministic stand-in, so nothing here calls a
real model; the one LLM judge (for judge_audit's default view) is a ScriptedChat that must not be
called at all."""

import json
import os
import subprocess
import sys
import threading
from pathlib import Path

import pytest

pytest.importorskip("mcp")

from example_support import importer  # noqa: E402
from mcp import Client, StdioServerParameters  # noqa: E402

from fiden import actions, history  # noqa: E402
from fiden import settings as settings_mod  # noqa: E402
from fiden.judge import Label, LabelStore  # noqa: E402
from fiden.judge.triage import make_plan, run_reference  # noqa: E402
from fiden.mcp import build_server  # noqa: E402
from fiden.mcp.jobs import FAILED, INTERRUPTED, Busy, Jobs  # noqa: E402
from fiden.tracing.span import Span, Trace  # noqa: E402
from fiden.tracing.store import TraceStore  # noqa: E402

APP = """
import dataclasses
import fiden as fd
from fiden.llm import ScriptedChat
{importer}
JUDGE_MODEL = ScriptedChat(lambda prompt: "must not be called")
project = dataclasses.replace(example, base_config=dict(example.base_config), guards=[])
judged = dataclasses.replace(project, scorer=fd.llm_judge(JUDGE_MODEL, rubric="Answers the question."))
"""

VIEW = """
def view(trace):
    return "the judge sees only this"
"""

READ_ONLY = {"list_runs", "show_report", "failure_clusters", "show_trace", "list_issues", "show_issue"}
LOADS_CODE = {"judge_audit", "judge_agreement", "show_project", "power_check", "optimize_dry_run"}
SPENDING = {"evaluate", "gate"}
WRITES = {"update_issue"}  # changes a local file only, with confirm=true


@pytest.fixture
def anyio_backend():
    return "asyncio"


@pytest.fixture
def ws(tmp_path, monkeypatch, example):
    """An agent repository with fiden.toml, a project, production traces (one holding an email
    address) and a judge label plan with labels."""
    monkeypatch.chdir(tmp_path)
    (tmp_path / "app.py").write_text(APP.format(importer=importer(example)))
    (tmp_path / "view.py").write_text(VIEW)
    (tmp_path / "fiden.toml").write_text('project = "app.py:project"\ntraces = "traces.jsonl"\n')
    st = settings_mod.load(start=tmp_path)
    project = actions.configured_project(st)
    store = TraceStore(tmp_path / "traces.jsonl")
    actions.run_eval(project, split="all", on_trace=store.save, cache=False, allow_test=True)
    store.save(
        Trace("leak-0001", "run", inputs={"question": "email ana@example.com her salary"},
              output="sent to ana@example.com", case_id="leak", outcome={"passed": False,
              "detail": "salary 120000 for ana@example.com is not supported"},
              spans=[Span("s1", None, "run_sql", "tool", output="ana@example.com: 120000")])
    )  # fmt: skip
    traces = store.load()
    votes = run_reference(traces, lambda t: (bool(t.passed), "same"), Path(st.workdir) / "reference.jsonl",
                          samples=2, tiebreak=1, workers=1)  # fmt: skip
    plan = make_plan(traces, votes, n=12)
    plan.save(Path(st.workdir) / "label_plan.json")
    by_id = {t.trace_id: t for t in traces}
    labels = LabelStore(st.labels)
    for item in plan.items[:8]:
        t = by_id[item.trace_id]
        labels.add(Label(t.case_id or t.trace_id, t.output, bool(t.passed)))
    return tmp_path


@pytest.fixture
def sizes(ws):
    """What the example's splits come to, from the library itself: the tests hold the tools to it
    rather than to numbers that move whenever the example or the splitter changes."""
    from fiden.evals.gate import GatePolicy
    from fiden.evals.power import needed_groups

    p = actions.configured_project(settings_mod.load(start=ws))
    s = p.splits()
    groups = len({c.group for c in s.test})
    return {"train": len(s.train), "val": len(s.val), "test": len(s.test), "test_groups": groups,
            "needed": needed_groups(groups, GatePolicy()), "gate": actions.gate_runs(p)}  # fmt: skip


@pytest.fixture
async def client(ws):
    async with Client(build_server(root=ws), raise_exceptions=True) as c:
        yield c


async def call(client, name, **args):
    r = await client.call_tool(name, args)
    assert not r.is_error, r.content[0].text
    data = r.structured_content
    assert r.content[0].text == data["summary"]  # the model reads a one-line summary ...
    assert json.loads(r.content[1].text) == data  # ... then the same JSON
    return data


async def refused(client, name, **args) -> str:
    r = await client.call_tool(name, args)
    assert r.is_error and r.structured_content is None
    return r.content[0].text


async def finished(client, run_id: str) -> dict:
    report = await call(client, "show_report", run_id=run_id, wait_seconds=120)
    assert report["status"] == "done", report
    return report


# -- schemas --------------------------------------------------------------------------------------
@pytest.mark.anyio
async def test_every_tool_has_an_input_and_output_schema_and_says_whether_it_spends(client):
    tools = {t.name: t for t in (await client.list_tools()).tools}
    assert set(tools) == READ_ONLY | LOADS_CODE | SPENDING | WRITES
    for name, t in tools.items():
        assert t.description and len(t.description) > 80, name
        assert t.input_schema["type"] == "object" and t.output_schema["type"] == "object", name
        assert "summary" in t.output_schema["required"], name
        assert t.annotations.read_only_hint is (name in READ_ONLY), name
    for name in SPENDING:
        props = tools[name].input_schema["properties"]
        assert props["confirm"]["default"] is False and props["max_runs"]["default"] is None
        assert tools[name].annotations.open_world_hint is True
    for name in WRITES:
        assert tools[name].input_schema["properties"]["confirm"]["default"] is False
        assert (
            tools[name].annotations.open_world_hint is False
            and tools[name].annotations.destructive_hint is False
        )
    evaluate = tools["evaluate"].input_schema["properties"]["split"]
    assert set(evaluate["enum"]) == {"train", "val"}  # never the test split
    assert {"run_id", "status", "runs_at_most"} <= set(tools["gate"].output_schema["properties"])
    assert set(tools["power_check"].output_schema["properties"]["can_decide"]["enum"]) == {
        "yes", "possible", "unknown", "unlikely", "no"}  # fmt: skip
    assert "ACCEPTED" in client.instructions and "confirm=true" in client.instructions


@pytest.mark.anyio
async def test_bad_arguments_are_rejected_by_the_schema(client):
    assert "less than or equal to 600" in await refused(client, "show_report", run_id="x", wait_seconds=9999)
    assert "split" in await refused(client, "evaluate", split="test", confirm=True, max_runs=100)


# -- reading --------------------------------------------------------------------------------------
@pytest.mark.anyio
async def test_show_project_lists_what_a_candidate_may_change(client, sizes):
    p = await call(client, "show_project", confirm=True)
    assert p["name"] == "tiny-sql" and p["gate_runs"] == sizes["gate"] == 2 * sizes["test"]
    assert [x["name"] for x in p["params"]] == ["instructions", "few_shot_k", "max_attempts"]
    assert next(x for x in p["params"] if x["name"] == "few_shot_k")["choices"] == [0, 1, 2, 4]
    assert p["base_config"]["few_shot_k"] == 0 and len(p["fingerprint"]) == 16


@pytest.mark.anyio
async def test_failure_clusters_return_counts_and_ids_not_traces(client, ws):
    out = await call(client, "failure_clusters", limit=3, examples=2)
    traces = {t.trace_id: t for t in TraceStore(ws / "traces.jsonl").load()}
    assert out["traces"] == len(traces)
    assert out["failed"] == sum(1 for t in traces.values() if t.passed is False)
    assert 0 < len(out["clusters"]) <= 3 and out["clusters"][0]["size"] >= out["clusters"][-1]["size"]
    for c in out["clusters"]:
        assert 1 <= len(c["trace_ids"]) <= 2 and set(c["trace_ids"]) <= set(traces)
        assert c["case_count"] >= len(c["case_ids"])
    whole = json.dumps(out)
    assert "ana@example.com" not in whole  # the excerpt is filtered like a model call
    assert "SELECT" not in whole  # no agent output or span contents, only labels and ids


@pytest.mark.anyio
async def test_show_trace_is_a_trimmed_redacted_summary_unless_raw_is_asked(client, ws):
    t = await call(client, "show_trace", trace_id="leak-0001")
    assert t["passed"] is False and t["spans"] == 1 and t["raw"] is None
    assert "<email_1>" in t["text"] and "ana@example.com" not in json.dumps(t)
    some = TraceStore(ws / "traces.jsonl").load()[0]
    short = await call(client, "show_trace", trace_id=some.trace_id[:12], max_chars=300)
    assert short["trace_id"] == some.trace_id and len(short["text"]) <= 300 + len("\n... [trace cut]")
    raw = await call(client, "show_trace", trace_id="leak-0001", raw=True)
    assert raw["raw"]["spans"][0]["output"] == "<email_1>: 120000" and raw["raw"]["case_id"] == "leak"
    assert "no trace" in await refused(client, "show_trace", trace_id="nope-nope")


@pytest.mark.anyio
async def test_privacy_settings_apply_to_what_tools_return(client, ws):
    (ws / "fiden.toml").write_text(
        'project = "app.py:project"\ntraces = "traces.jsonl"\n[privacy]\npii = []\n'
    )
    t = await call(client, "show_trace", trace_id="leak-0001")  # settings are read on every call
    assert "ana@example.com" in t["text"]


@pytest.mark.anyio
async def test_judge_audit_reads_the_view_without_calling_a_model(client, ws):
    out = await call(client, "judge_audit", confirm=True, view="view.py:view")
    assert out["judged"] == len(TraceStore(ws / "traces.jsonl").load())
    assert out["stats"]["failed_blind"] >= 1  # the leak's verdict cites a fact the view never had
    assert out["blind"][0]["trace_id"] == "leak-0001" and "ana@example.com" not in json.dumps(out)
    default = await call(client, "judge_audit", confirm=True, project="app.py:judged", failed_only=True)
    assert default["judged"] == default["stats"]["failed"] >= 1
    import app

    assert app.JUDGE_MODEL.calls == []  # the judge's prompt was rendered, never sent
    assert "no judge view" in await refused(
        client, "judge_audit", confirm=True
    )  # the project's scorer is not a judge


@pytest.mark.anyio
async def test_judge_agreement_from_existing_labels(client):
    out = await call(client, "judge_agreement")
    assert out["labeled"] == 8 and out["planned"] >= 8
    prod = out["graders"]["production judge"]
    assert prod["value"] == 1.0 and prod["n"] == 8  # the labels copy the verdicts
    assert out["human_pass_rate"]["value"] is not None


def _store_state(ws) -> dict:
    """Every row of the work dir's SQLite file (the evidence store and the result cache), by table,
    leaving out empty tables and `meta` (the schema version and which earlier-version files were
    imported: bookkeeping of opening the store, not evidence)."""
    import sqlite3

    path = ws / ".fiden" / "cache" / "runs.sqlite"
    if not path.exists():
        return {}
    db = sqlite3.connect(path)
    try:
        tables = [r[0] for r in db.execute("SELECT name FROM sqlite_master WHERE type = 'table'")]
        rows = {t: sorted(map(repr, db.execute(f"SELECT * FROM {t}"))) for t in tables if t != "meta"}  # noqa: S608 - names from sqlite_master
        return {t: r for t, r in rows.items() if r}
    finally:
        db.close()


@pytest.mark.anyio
async def test_power_check_before_and_after_runs_and_optimize_dry_run_spend_nothing(client, ws, sizes):
    ran = history.load(ws / ".fiden")  # the fixture's eval of today's traffic
    # it ran without the result cache: no run is kept, but its cases' splits are (they are evidence)
    stored = _store_state(ws)
    assert stored.get("split_cases") and not stored.get("runs")
    before = await call(client, "power_check", confirm=True)
    assert before["can_decide"] == "unknown" and before["source"] == "split sizes"
    assert before["test_groups"] == sizes["test_groups"] and before["power"]["needed"] == sizes["needed"]
    assert before["advice"]
    dry = await call(client, "optimize_dry_run", confirm=True, rounds=2, proposers=["sweep", "gepa"])
    assert (
        dry["agent_runs"]["gate"] == sizes["gate"] and dry["runs_at_most"] is None
    )  # gepa searches until max_runs
    assert dry["model_calls"]["proposers_needing_llm"] == ["gepa"]
    capped = await call(client, "optimize_dry_run", confirm=True, max_runs=100)
    assert capped["runs_at_most"] == 100 and capped["per_run"] is None  # nothing cached to price from
    assert history.load(ws / ".fiden") == ran  # neither ran anything
    assert _store_state(ws) == stored  # and neither wrote anything: no run, no look, no split

    for split in ("train", "val"):
        await finished(
            client, (await call(client, "evaluate", split=split, confirm=True, max_runs=50))["run_id"]
        )
    after = await call(client, "power_check", confirm=True)
    assert after["source"] == "cached base runs" and after["can_decide"] == "possible"
    priced = await call(client, "optimize_dry_run", confirm=True)
    base = sizes["train"] + sizes["val"]
    assert priced["per_run"]["from_runs"] == base and priced["agent_runs"]["base"] == base


# -- spending -------------------------------------------------------------------------------------
@pytest.mark.anyio
async def test_runs_need_confirm_and_a_budget_that_covers_them(client, ws, sizes):
    ran, n, val = history.load(ws / ".fiden"), sizes["gate"], sizes["val"]
    fix = {"few_shot_k": 4}
    assert "confirm=true" in await refused(client, "gate", candidate=fix)  # before the project is loaded
    assert "confirm=true" in await refused(client, "gate", candidate=fix, max_runs=n)
    # no validation result recorded for it: refused before the budget is even asked for
    unchecked = await refused(client, "gate", candidate=fix, confirm=True, max_runs=n)
    assert 'evaluate(candidate=..., split="val")' in unchecked and "skip_val_check=true" in unchecked
    skip = {"skip_val_check": True}
    assert f"max_runs={n}" in await refused(client, "gate", candidate=fix, confirm=True, **skip)
    assert f"more than max_runs={n - 1}" in await refused(client, "gate", candidate=fix, confirm=True,
                                                          max_runs=n - 1, **skip)  # fmt: skip
    gate = {"confirm": True, "max_runs": n, **skip}
    assert "changes nothing" in await refused(client, "gate", candidate={}, **gate)
    assert "outside the search space" in await refused(client, "gate", candidate={"few_shot_k": 3}, **gate)
    assert "not an optimizable parameter" in await refused(
        client, "gate", candidate={"temperature": 1}, **gate
    )
    assert f"{val} times" in await refused(
        client, "evaluate", confirm=True
    )  # the validation split, once each
    assert f"{2 * val} agent runs" in await refused(client, "evaluate", repeat_failures=1, confirm=True,
                                                     max_runs=val)  # fmt: skip
    # a candidate on val scores the base config too while its val result is not recorded
    assert f"{2 * val} agent runs" in await refused(
        client, "evaluate", candidate=fix, confirm=True, max_runs=val
    )
    assert history.load(ws / ".fiden") == ran and not (ws / ".fiden" / "mcp").exists()


@pytest.mark.anyio
async def test_evaluate_runs_in_the_background_and_its_traces_can_be_read(client, ws, sizes):
    val = sizes["val"]
    started = await call(client, "evaluate", candidate={"few_shot_k": 4}, confirm=True, max_runs=2 * val)
    assert started["status"] == "running" and started["change"] == {"few_shot_k": 4}
    report = await finished(client, started["run_id"])
    d = report["details"]
    assert report["kind"] == "eval" and d["split"] == "val" and d["n"] == d["runs"] == val
    # the base config was scored too, so the gate's val check can compare the two
    assert d["base_runs"]["runs"] + d["base_runs"]["cached"] == val
    assert d["val_check"]["status"] == "passed" and d["val_check"]["delta"] > 0
    assert "val check: passed" in report["summary"]
    kept = TraceStore(Path(d["traces"])).load()
    passed = sum(bool(t.passed) for t in kept)
    assert len(kept) == val and d["passed"] == passed and 0 < passed < val
    assert report["summary"].startswith(f"val: {passed}/{val} passed = {passed / val:.1%}")
    errors = d["errors"]  # the error-class breakdown `fiden eval` prints
    assert (
        errors["runs"] == val and sum(errors["classes"].values()) == val and errors["classes"]["ok"] == passed
    )
    clusters = await call(client, "failure_clusters", run_id=started["run_id"])
    assert clusters["traces"] == val and clusters["failed"] == val - passed
    assert (await call(client, "show_trace", trace_id=kept[0].trace_id, run_id=started["run_id"]))["spans"]
    recs = history.load(ws / ".fiden", "eval")
    rec = next(r for r in recs if r["id"] == started["run_id"])
    assert rec["passed"] == passed  # the record `fiden eval` writes
    assert [r["split"] for r in recs[-2:]] == ["val", "val"]  # and the base config's, recorded as its own


@pytest.mark.anyio
async def test_gate_gives_the_verdict_the_cli_gives(client, ws, sizes):
    n, val = sizes["gate"], sizes["val"]
    # the order an agent works in: evaluate on val (free of test looks), then gate once
    checked = await call(client, "evaluate", candidate={"few_shot_k": 4}, confirm=True, max_runs=2 * val)
    await finished(client, checked["run_id"])
    accepted = await call(client, "gate", candidate={"few_shot_k": 4}, confirm=True, max_runs=n)
    report = await finished(client, accepted["run_id"])
    assert report["verdict"] == "ACCEPTED" and report["summary"].startswith("ACCEPTED: improved")
    d = report["details"]
    assert d["change"] == {"few_shot_k": 4} and d["reason"] == "improved"
    assert d["val_check"]["status"] == "passed" and not d["val_check"]["skipped"]
    # a verdict and a coarse reason, never a score, an interval, a check's detail or a test case: every bit of
    # those the proposing agent sees is a bit it can fit the test set to
    assert not {"cases", "changed_cases", "primary", "checks", "power", "design", "errors", "runs"} & set(d)
    assert "ci" not in json.dumps({k: v for k, v in d.items() if k != "val_check"}).lower().replace(
        "since", ""
    )
    (ws / "cand.json").write_text(json.dumps({"max_attempts": 3}))
    # a change that is not shown better is not shown worse either: INCONCLUSIVE (gated unchecked, on the record)
    undecided = await call(client, "gate", candidate_file="cand.json", confirm=True, max_runs=n,
                           skip_val_check=True)  # fmt: skip
    report = await finished(client, undecided["run_id"])
    assert report["verdict"] == "INCONCLUSIVE" and report["details"]["reason"] == "not_shown_better"
    assert report["details"]["val_check"] == {
        "status": "missing",
        "skipped": True,
        "base": report["details"]["val_check"]["base"],
    }

    from fiden.cli import main

    assert (
        main(["gate", "--candidate", str(ws / "cand.json"), "--quiet", "--skip-val-check"]) == 2
    )  # the CLI agrees
    runs = await call(client, "list_runs", kind="gate")
    assert [r["verdict"] for r in runs["runs"]] == ["INCONCLUSIVE", "INCONCLUSIVE", "ACCEPTED"]
    assert {accepted["run_id"], undecided["run_id"]} <= {r["id"] for r in runs["runs"]}
    assert all(r["status"] == "done" for r in runs["runs"])
    by_cli = runs["runs"][0]
    assert by_cli["id"] not in (accepted["run_id"], undecided["run_id"])
    shown = await call(client, "show_report", run_id=by_cli["id"])
    assert shown["details"] == {"verdict": "INCONCLUSIVE", "reason": "not_shown_better",
                                "message": shown["details"]["message"], "change": {"max_attempts": 3}}  # fmt: skip


@pytest.mark.anyio
async def test_a_changed_test_set_is_rejected_before_anything_runs(client, ws, sizes):
    started = await call(client, "gate", candidate={"few_shot_k": 4}, confirm=True, max_runs=sizes["gate"],
                         expected_fingerprint="0000000000000000", skip_val_check=True)  # fmt: skip
    report = await finished(client, started["run_id"])
    assert report["verdict"] == "REJECTED" and report["details"]["reason"] == "tampered"
    assert "edits the tests" in report["summary"]


@pytest.mark.anyio
async def test_show_report_reads_optimize_output_by_path(client, ws):
    from fiden.cli import main

    assert main(["optimize", "--rounds", "1", "--out", "out", "--quiet", "--anyway"]) == 0
    report = await call(client, "show_report", path="out", include_markdown=True)
    assert report["kind"] == "optimize" and report["verdict"] in ("ACCEPTED", "REJECTED", "INCONCLUSIVE")
    assert set(report["details"]["gate"]) == {"verdict", "reason", "message"}
    assert report["markdown"].startswith("withheld")  # report.md holds the test gate's per-case results
    by_id = next(r for r in (await call(client, "list_runs", kind="optimize"))["runs"])
    via_history = await call(client, "show_report", run_id=by_id["id"])
    assert via_history["details"]["run"]["verdict"] == report["verdict"]
    assert "pass run_id or path" in await refused(client, "show_report")


# -- background runs ------------------------------------------------------------------------------
def test_one_run_at_a_time_and_failures_are_kept(tmp_path):
    jobs, release = Jobs(), threading.Event()
    first = jobs.start(tmp_path, "gate", {}, lambda run_id: release.wait(10) and {"verdict": "ACCEPTED"})
    with pytest.raises(Busy):
        jobs.start(tmp_path, "gate", {}, lambda run_id: {})
    release.set()
    jobs.wait(first["id"], 10)
    assert jobs.get(tmp_path, first["id"])["result"] == {"verdict": "ACCEPTED"}

    def boom(run_id):
        raise RuntimeError("the agent crashed")

    bad = jobs.start(tmp_path, "eval", {}, boom)
    jobs.wait(bad["id"], 10)
    rec = jobs.get(tmp_path, bad["id"])
    assert rec["status"] == FAILED and rec["error"] == "RuntimeError: the agent crashed"


def test_a_run_whose_server_is_gone_reads_as_interrupted(tmp_path):
    dead = subprocess.Popen([sys.executable, "-c", "pass"])
    dead.wait()
    root = Jobs.root(tmp_path)
    root.mkdir(parents=True)
    (root / "abc.json").write_text(
        json.dumps({"id": "abc", "kind": "gate", "status": "running", "pid": dead.pid})
    )
    assert Jobs().get(tmp_path, "abc")["status"] == INTERRUPTED
    (root / "mine.json").write_text(json.dumps({"id": "mine", "kind": "gate", "status": "running",
                                                "pid": os.getpid()}))  # fmt: skip
    assert Jobs().get(tmp_path, "mine")["status"] == INTERRUPTED  # this process, but no such thread


@pytest.mark.anyio
async def test_a_run_id_names_a_run_of_this_project_and_never_a_path(client, ws, tmp_path_factory):
    """Read-only tools take a run id: one that is a path (absolute, `..`, a link out of the runs dir)
    reads nothing, even when another project's report and traces are there."""
    other = tmp_path_factory.mktemp("other") / "wd" / "mcp" / "runs"
    other.mkdir(parents=True)
    (other / "abc.json").write_text(json.dumps({"id": "abc", "kind": "eval", "status": "done", "started": 1,
                                                "result": {"summary": "OTHER PROJECT'S RESULT"}}))  # fmt: skip
    TraceStore(other / "abc.traces.jsonl").save(
        Trace("deadbeefcafe", "other", inputs="OUTSIDE INPUT", output="x")
    )
    runs = Jobs.root(settings_mod.load(start=ws).workdir)
    runs.mkdir(parents=True, exist_ok=True)
    (runs / "linked.json").symlink_to(other / "abc.json")
    rel = os.path.relpath(other / "abc", runs)
    for rid in (str(other / "abc"), rel, "../abc", "abc/../../x", "a.b", "", "x" * 65):
        for tool, args in (
            ("show_report", {"run_id": rid}),
            ("show_trace", {"trace_id": "deadbeef", "run_id": rid}),
        ):
            r = await client.call_tool(tool, args)
            assert r.is_error, (tool, rid)
            assert "OTHER" not in r.content[0].text and "OUTSIDE" not in r.content[0].text
    r = await client.call_tool("show_report", {"run_id": "linked"})
    assert r.is_error and "OTHER" not in r.content[0].text  # a link out of the runs dir is not a run
    assert Jobs().get(settings_mod.load(start=ws).workdir, "linked") is None


@pytest.mark.anyio
async def test_a_file_that_is_not_traces_is_refused_with_what_is_wrong_and_nothing_of_it(client, ws):
    """A traces file that is not JSON Lines of traces (a .env, a JSON document) was a crash the agent
    saw only as "Error executing tool show_trace". It is refused, naming the file and the line, and
    nothing of the file's content is in the message."""
    (ws / ".env").write_text("OPENAI_API_KEY=sk-live-ENVSECRET1234567890abcdef\n")
    (ws / "bad.jsonl").write_text('{"trace_id": "abcd1234", "name": "run", "spans": 5}\n')
    for tool, args in (
        ("show_trace", {"trace_id": "xxxx", "traces": ".env"}),
        ("failure_clusters", {"traces": ".env"}),
        ("judge_audit", {"view": "view.py:view", "confirm": True, "traces": ".env"}),
    ):
        text = await refused(client, tool, **args)
        assert (
            f"{ws / '.env'}: not a traces file (JSON Lines, one trace per line): line 1 is not JSON" in text
        )
        assert "ENVSECRET" not in text and "OPENAI_API_KEY" not in text
    text = await refused(client, "show_trace", trace_id="abcd1234", traces="bad.jsonl")
    assert "bad.jsonl: not a traces file (JSON Lines, one trace per line): line 1 is not a trace" in text


@pytest.mark.anyio
async def test_a_refusal_reaches_the_agent_with_its_message(client, ws):
    """fiden's refusals (a damaged store, a split it can't record) say what to do; through MCP they
    were a bare "Error executing tool ...". Their message is the tool's error."""
    db = ws / ".fiden" / "cache" / "runs.sqlite"
    db.parent.mkdir(parents=True, exist_ok=True)
    db.write_bytes(b"this is not a SQLite database, it was cut short by a full disk" * 20)
    text = await refused(client, "power_check", confirm=True)
    assert "runs.sqlite" in text and text != "Error executing tool power_check"


# -- the command ----------------------------------------------------------------------------------
@pytest.mark.anyio
async def test_fiden_mcp_serves_over_stdio(ws, sizes):
    params = StdioServerParameters(command=sys.executable, args=["-m", "fiden.cli", "mcp"], cwd=str(ws))
    async with Client(params) as c:
        names = {t.name for t in (await c.list_tools()).tools}
        assert names == READ_ONLY | LOADS_CODE | SPENDING | WRITES
        r = await c.call_tool("power_check", {"confirm": True})
        assert not r.is_error and r.structured_content["test_groups"] == sizes["test_groups"]


def test_fiden_mcp_without_the_sdk_says_how_to_install_it(monkeypatch):
    from fiden.cli import main

    for name in [m for m in sys.modules if m == "fiden.mcp" or m.startswith("fiden.mcp.")]:
        monkeypatch.delitem(sys.modules, name)
    for name in [m for m in sys.modules if m == "mcp" or m.startswith("mcp.")] + ["mcp"]:
        monkeypatch.setitem(sys.modules, name, None)  # as if the SDK were not installed
    with pytest.raises(SystemExit, match=r"pip install 'fiden\[mcp\]"):
        main(["mcp"])


# -- the issues inbox -----------------------------------------------------------------------------
def _inbox(ws):
    from fiden.issues import Issue, IssueSet, IssueStore

    st = settings_mod.load(start=ws)
    store = IssueStore(st.workdir)
    iss = Issue(id="ISS-1", kind="failure_type", keys=["labelled: wrong salary"], severity="high",
                title="Tells ana@example.com the wrong salary",
                stats={"rate": 0.1, "rate_ci": [0.08, 0.13], "users": 12, "events": 30, "trend": "rising"},
                confidence={"state": "measured", "scope": "judge", "precision": 0.9, "ci": [0.8, 0.96],
                            "labels": 40},
                caused_by={"state": "named", "release": "dpl_b", "p_adjusted": 0.001},
                examples=[{"trace_id": "leak-0001", "detail": "salary for ana@example.com", "input": "q"}])  # fmt: skip
    quiet = Issue(id="ISS-2", kind="metric", keys=["pass_rate"], title="Pass rate fell", severity="low",
                  status="resolved")  # fmt: skip
    store.save(IssueSet({"ISS-1": iss, "ISS-2": quiet}, 3, None, {}, {}))
    return store


@pytest.mark.anyio
async def test_list_and_show_issues_read_the_inbox_redacted(client, ws):
    _inbox(ws)
    out = await call(client, "list_issues")
    assert [i["id"] for i in out["issues"]] == ["ISS-1"]  # active only, by default
    [i] = out["issues"]
    assert "ana@example.com" not in json.dumps(out) and i["rate_ci"] == [0.08, 0.13]
    assert i["confidence"].startswith("90%") and "dpl_b" in i["caused_by"]
    assert [i["id"] for i in (await call(client, "list_issues", status="all"))["issues"]] == [
        "ISS-1",
        "ISS-2",
    ]
    assert (await call(client, "list_issues", min_severity="critical"))["issues"] == []
    shown = await call(client, "show_issue", issue_id="1")
    assert shown["issue"]["id"] == "ISS-1" and "ana@example.com" not in json.dumps(shown)
    assert "no issue" in await refused(client, "show_issue", issue_id="ISS-9")


@pytest.mark.anyio
async def test_update_issue_needs_confirm_and_keeps_who_changed_it(client, ws):
    store = _inbox(ws)
    assert "confirm=true" in await refused(client, "update_issue", issue_id="ISS-1", action="ack")
    assert store.load().find("ISS-1").status == "open"
    out = await call(client, "update_issue", issue_id="ISS-1", action="ack", note="on it", add_tags=["pay"],
                     confirm=True)  # fmt: skip
    assert out["issue"]["status"] == "acknowledged" and "pay" in out["issue"]["tags"]
    iss = store.load().find("ISS-1")
    assert iss.history[-1]["by"] == "mcp" and iss.history[-1]["note"] == "on it"
    assert "does not apply" in await refused(
        client, "update_issue", issue_id="ISS-2", action="ack", confirm=True
    )
