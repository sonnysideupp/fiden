"""Write-back to Braintrust: `fiden push braintrust` and `fiden gate --push braintrust`, against the
local fake in braintrust_fake.py. Every request body is checked against the request schema of
Braintrust's OpenAPI spec (fixtures/braintrust/openapi.json), strictly: a field the spec does not name
is answered 422 and fails the test. No real Braintrust account is used."""

import json

import pytest
from braintrust_fake import FIDEN_EXPERIMENT, KEY, PROJECT, PROJECT_NAME, T0, FakeBraintrust
from writeback_support import GATE, GOOD, leaked, run_gate

from fiden import cli
from fiden.judge import Label, LabelStore
from fiden.sinks import push_gate
from fiden.sinks.base import Score
from fiden.sinks.braintrust import BraintrustSink, merge_rows
from fiden.tracing.braintrust_api import BraintrustAPI, BraintrustError, fetch
from fiden.tracing.importers import from_braintrust
from fiden.tracing.store import TraceStore

LOGS = f"project_logs:{PROJECT}"
PROMPT_FLAG = "support-system=system_prompt"


@pytest.fixture
def bt():
    f = FakeBraintrust(fetch_page=0)
    yield f
    f.close()


@pytest.fixture
def env(bt, monkeypatch):
    monkeypatch.setenv("BRAINTRUST_API_KEY", KEY)
    monkeypatch.setenv("BRAINTRUST_API_URL", bt.url)
    monkeypatch.setenv("BRAINTRUST_PROJECT", PROJECT_NAME)


def sink(fake, **kw):
    return BraintrustSink(
        BraintrustAPI(fake.url, KEY, per_minute=0, sleep=lambda s: None), project=PROJECT_NAME, **kw
    )


def fiden_experiments(fake):
    """The experiments a push made (the fake starts with one from an earlier run)."""
    return [
        e for e in fake.experiments if e["name"].startswith("fiden-gate-") and e["id"] != FIDEN_EXPERIMENT
    ]


def rows_of(fake, exp):
    return fake.current(f"experiment:{exp['id']}")


# -- a gate run as two experiments ---------------------------------------------------------------------
def test_gate_push_writes_two_experiments_and_a_certified_prompt(proj, bt, env, capsys):
    args = [*GATE, "--push", "braintrust", "--push-prompt", PROMPT_FLAG, "--push-rate", "0",
            "--report-url", "https://github.com/acme/agent/pull/7"]  # fmt: skip
    assert cli.main(args) == 0
    out = capsys.readouterr()
    assert "PUSH  written: 3" in out.out and "rejected: 0" in out.out and not out.err
    assert KEY not in out.out + out.err
    assert not bt.invalid  # every body is the spec's shape

    rec = json.loads((proj / "g" / "gate_run.json").read_text())
    run = rec["run_id"]
    base, cand = sorted(fiden_experiments(bt), key=lambda e: e["name"])
    assert (base["name"], cand["name"]) == (f"fiden-gate-{run}-baseline", f"fiden-gate-{run}-candidate")
    assert cand["base_exp_id"] == base["id"] and "base_exp_id" not in base  # the comparison view's pair
    assert cand["metadata"]["fiden_verdict"] == "ACCEPTED" and float(cand["metadata"]["fiden_ci_low"]) > 0
    assert cand["tags"] == ["fiden"] and "permutation p" in cand["description"]  # paired-v2 decided on it
    b_rows, c_rows = rows_of(bt, base), rows_of(bt, cand)
    assert len(b_rows) == len(c_rows) == 20
    # rows line up item by item on their input; ids and numbers only
    assert {json.dumps(r["input"]) for r in b_rows.values()} == {
        json.dumps(r["input"]) for r in c_rows.values()
    }
    r0 = next(r for r in b_rows.values() if r["input"] == {"case": "c1", "trial": 0})
    assert (
        r0["scores"] == {"fiden_score": 1.0, "fiden_verdict": 1} and r0["span_attributes"]["type"] == "eval"
    )
    assert r0["metadata"]["fiden_run"] == run and r0["span_id"] == r0["root_span_id"]
    assert sum(r["scores"]["fiden_verdict"] == 0 for r in b_rows.values()) == 10
    assert sum(r["scores"]["fiden_verdict"] == 0 for r in c_rows.values()) == 0
    assert not leaked(json.dumps([r["body"] for r in bt.requests]))

    # the certified prompt: a new version of the slug, settings carried over, never an environment
    versions = bt.prompts["support-system"]
    assert len(versions) == 2
    (post,) = bt.calls("POST", "/v1/prompt")
    body = post["body"]
    assert body["prompt_data"]["prompt"] == {"type": "completion", "content": GOOD}
    assert body["prompt_data"]["options"] == {"model": "claude-x", "params": {"temperature": 0.2}}
    assert "origin" not in body["prompt_data"] and "environment_slugs" not in body
    assert (
        body["description"].startswith("[fiden-certified] fiden gate " + run)
        and "pull/7" in body["description"]
    )
    assert (
        body["tags"] == ["support"] and body["slug"] == "support-system" and body["name"] == "Support system"
    )
    assert "assign it to an environment in Braintrust when you choose" in out.out


def test_pushing_a_gate_run_again_duplicates_nothing(proj, bt, env, capsys):
    rec = run_gate(proj, capsys)
    args = ["push", "braintrust", "--run", "g", "--prompt", PROMPT_FLAG, "--rate", "0"]
    assert cli.main(args) == 0
    capsys.readouterr()
    exps = {e["id"]: rows_of(bt, e) for e in fiden_experiments(bt)}
    n_prompts = len(bt.prompts["support-system"])
    assert cli.main(args) == 0
    out = capsys.readouterr().out
    assert {e["id"]: set(rows_of(bt, e)) for e in fiden_experiments(bt)} == {
        k: set(v) for k, v in exps.items()
    }
    assert len(fiden_experiments(bt)) == 2 and len(bt.prompts["support-system"]) == n_prompts
    assert f"experiment fiden-gate-{rec['run_id']}-candidate is already in Braintrust" in out
    assert "already certified by run" in out
    # the rows were sent again under the same ids: Braintrust replaces them, the values unchanged
    for e in fiden_experiments(bt):
        for rid, r in rows_of(bt, e).items():
            assert r["scores"] == exps[e["id"]][rid]["scores"]


def test_dry_run_prints_the_requests_and_ids_and_reads_no_key(proj, bt, monkeypatch, capsys):
    run_gate(proj, capsys)
    monkeypatch.delenv("BRAINTRUST_API_KEY", raising=False)
    monkeypatch.delenv("BRAINTRUST_PROJECT", raising=False)
    assert cli.main(["push", "braintrust", "--run", "g", "--prompt", PROMPT_FLAG, "--dry-run"]) == 0
    out = capsys.readouterr().out
    assert bt.requests == []
    assert "dry run: nothing was sent and no key was read" in out
    assert "POST /v1/experiment  experiment fiden-gate-" in out and "20 rows" in out and "no content" in out
    assert "POST /v1/prompt  prompt support-system: a new text version" in out
    assert GOOD not in out and not leaked(out)


def test_the_gate_fails_fast_without_a_key_or_a_project(proj, bt, monkeypatch):
    monkeypatch.setenv("BRAINTRUST_API_KEY", KEY)
    monkeypatch.delenv("BRAINTRUST_PROJECT", raising=False)
    with pytest.raises(SystemExit, match="BRAINTRUST_PROJECT"):
        cli.main([*GATE, "--push", "braintrust"])
    monkeypatch.delenv("BRAINTRUST_API_KEY")
    with pytest.raises(SystemExit) as e:
        cli.main([*GATE, "--push", "braintrust"])
    assert "BRAINTRUST_API_KEY" in str(e.value)
    assert not (proj / ".fiden" / "cache").exists()  # nothing ran


def test_include_content_sends_scrubbed_inputs_and_outputs(proj, bt, env, capsys):
    rec = run_gate(proj, capsys)
    from fiden.sinks.base import Scrub

    res = push_gate(sink(bt, scrub=Scrub(["email"])), rec, include_content=True)
    assert not res.errors and not bt.invalid
    rows = [r for e in fiden_experiments(bt) for r in rows_of(bt, e).values()]
    blob = json.dumps(rows)
    assert "question" in blob and "<email_" in blob and "bob@example.com" not in blob


def test_a_prompt_fiden_does_not_manage_is_not_created(proj, bt, env, capsys):
    rec = run_gate(proj, capsys)
    res = push_gate(sink(bt), rec, prompts={"no-such-prompt": "system_prompt"})
    assert "is not in Braintrust project support-bot: create it there first" in res.errors[-1]
    assert "no-such-prompt" not in bt.prompts
    bt.prompts["support-system"][-1]["prompt_data"]["prompt"] = {"type": "chat", "messages": []}
    res = push_gate(sink(bt), rec, prompts={"support-system": "system_prompt"})
    assert "is a chat prompt" in res.errors[-1]


def test_a_prompt_write_is_never_sent_twice_on_a_server_error(proj, bt, capsys):
    rec = run_gate(proj, capsys)
    bt.fail[("POST", "/v1/prompt")] = 500
    s = BraintrustSink(
        BraintrustAPI(bt.url, KEY, per_minute=0, retries=3, sleep=lambda x: None), project=PROJECT
    )
    res = push_gate(s, rec, prompts={"support-system": "system_prompt"})
    assert len(bt.calls("POST", "/v1/prompt")) == 1 and "HTTP 500" in res.errors[-1]


# -- scores on imported traces -------------------------------------------------------------------------
def imported(bt, tmp_path):
    api = BraintrustAPI(bt.url, KEY, per_minute=0)
    traces = from_braintrust([fetch(api, PROJECT_NAME, T0 - 7 * 86400, T0 + 3600)], feedback="thumbs")
    path = tmp_path / "traces.jsonl"
    TraceStore(path).save_all(traces)
    return {t.trace_id: t for t in traces}, path


def test_push_scores_merges_fidens_results_into_the_rows(tmp_path, bt, env, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    traces, path = imported(bt, tmp_path)
    a0 = traces["a0"]  # thumbs 0: the evaluator says fail; a person says it passed
    LabelStore(tmp_path / "labels.jsonl").add(
        Label(a0.trace_id, a0.output, True, by="ana", note="fine, ana@x.io")
    )
    before = bt.current(LOGS)
    args = ["push", "braintrust", "--scores", str(path), "--labels", "labels.jsonl", "--rate", "0"]
    assert cli.main(args) == 0
    out = capsys.readouterr().out
    assert "fiden scores on" in out and KEY not in out and not bt.invalid
    after = bt.current(LOGS)
    a = after["a0"]
    assert a["scores"]["fiden_verdict"] == 1 and a["scores"]["fiden_judge_disagrees"] == 1
    assert a["scores"]["thumbs"] == 0  # the trace's own scores, input and metadata stay: a merge
    assert a["input"] == before["a0"]["input"] and a["metadata"]["plan"] == "pro"
    reason = a["metadata"]["fiden"]["verdict"]["reason"]
    assert reason.startswith("a person's label (ana)") and "<email_1>" in reason
    assert a["metadata"]["fiden"]["judge_disagrees"]["value"] is True
    assert isinstance(a["metadata"]["fiden"]["failure_type"]["value"], str)  # its failure type, a categorical
    assert "fiden_failure_type" not in a["scores"]  # a Braintrust score is a number
    assert set(after) == set(before)  # no row added
    first = {k: (r.get("scores"), r.get("metadata")) for k, r in after.items()}
    assert cli.main(args) == 0  # again: the same values set again
    assert {k: (r.get("scores"), r.get("metadata")) for k, r in bt.current(LOGS).items()} == first
    # read back, fiden's results are never feedback: a0 still fails on its thumbs
    again, _ = imported(bt, tmp_path)
    assert (
        again["a0"].passed is False and again["a0"].to_dict()["outcome"] == traces["a0"].to_dict()["outcome"]
    )


def test_merge_rows_group_by_object_and_keep_categoricals_in_metadata():
    exp = "experiment:0e000000-0000-4000-8000-000000000001"
    scores = [
        Score("fiden.verdict", False, "boolean", trace_id="a0", comment="no", container=LOGS),
        Score(
            "fiden.audit_flag",
            "judge_calls_dropped",
            "categorical",
            trace_id="a0",
            key="judge_calls_dropped",
            comment="1 of 1 tool calls",
            container=LOGS,
        ),  # fmt: skip
        Score("fiden.verdict", True, "boolean", trace_id="e0", observation_id="e1", container=exp),
        Score("fiden.blame", "refund", "categorical", trace_id="e0", container=exp),
    ]
    rows = merge_rows(scores)
    assert set(rows) == {
        f"/v1/project_logs/{PROJECT}/insert",
        "/v1/experiment/0e000000-0000-4000-8000-000000000001/insert",
    }
    (a0,) = rows[f"/v1/project_logs/{PROJECT}/insert"]
    assert a0 == {"id": "a0", "_is_merge": True, "scores": {"fiden_verdict": 0},
                  "metadata": {"fiden": {"verdict": {"value": False, "reason": "no"},
                               "audit_flag": {"judge_calls_dropped": {"value": "judge_calls_dropped",
                                                                      "reason": "1 of 1 tool calls"}}}}}  # fmt: skip
    e = {r["id"]: r for r in rows["/v1/experiment/0e000000-0000-4000-8000-000000000001/insert"]}
    assert e["e1"]["scores"] == {"fiden_verdict": 1} and "scores" not in e["e0"]
    assert e["e0"]["metadata"]["fiden"]["blame"] == {"value": "refund"}


def test_scores_on_traces_not_read_from_braintrust_are_left_out(bt):
    res = sink(bt).post_scores([Score("fiden.verdict", True, "boolean", trace_id="x")])
    assert res.written == 0 and "not written" in res.notes[0] and bt.requests == []


def test_errors_and_reprs_never_show_the_key(bt):
    s = sink(bt)
    assert KEY not in repr(s)
    with pytest.raises(BraintrustError):
        BraintrustSink.from_env(environ={})
    assert BraintrustSink.from_env(dry_run=True, environ={}).api is None
