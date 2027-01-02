"""The sandbox (fiden.sandbox): per-case environments built from production traces, their fidelity,
and keeping them in sync. The first tests reproduce why: plain replay breaks once an agent reorders
or changes its calls."""

import json
import sqlite3
from collections import deque

import pytest

import fiden as fd
from fiden.actions import run_gate
from fiden.evals.gate import GatePolicy, gate
from fiden.evals.runner import evaluate
from fiden.llm import ScriptedChat
from fiden.sandbox import (
    NeonBranch,
    PostgresTemplate,
    Real,
    Sandbox,
    Simulated,
    SQLiteCopy,
    ToolPolicy,
    Transaction,
    savepoint,
)
from fiden.sandbox import fidelity as fid
from fiden.sandbox import sync as sandbox_sync
from fiden.sandbox.normalize import sql_text
from fiden.tracing import Cassette, ReplayMiss
from fiden.tracing.capture import ToolRecording, set_policy


@pytest.fixture(autouse=True)
def _no_recording_policy():
    set_policy(None)
    yield
    set_policy(None)


# -- an insurance agent: two commutative reads, then a write and a read of what it changed ----------
WORLD = {"policy": {"id": 1, "limit": 100}, "submission": {"id": 7, "amount": 250}, "balance": 10}


@fd.tool(name="get")
def get(what: str) -> dict:
    return (
        {"what": what, **WORLD[what]}
        if isinstance(WORLD[what], dict)
        else {"what": what, "value": WORLD[what]}
    )


@fd.tool(name="deposit")
def deposit(amount: int) -> dict:
    WORLD["balance"] += amount
    return {"ok": True}


def insurance_agent(order: list[str]) -> list:
    out = []
    for step in order:
        if step.startswith("deposit:"):
            out.append(deposit(int(step.split(":")[1])))
        else:
            out.append(get(step))
    return out


def _record(order, case_id="c1", release=None):
    WORLD.update(balance=10)
    with fd.trace("run", {"order": order}, case_id=case_id) as t:
        if release:
            fd.set_context(environment="production", deploy=release)
        t.output = fd.tracing.encode(insurance_agent(order))
    return t


class Sequential(Cassette):
    """A cassette replayer: the k-th call to a tool gets the k-th recorded response."""

    def __init__(self, trace):
        super().__init__()
        self.q: dict[str, deque] = {}
        for s in trace.spans:
            if s.attrs.get("replayable"):
                self.q.setdefault(s.name, deque()).append((s.output, s.error, []))

    def take(self, name, encoded_inputs):
        q = self.q.get(name)
        return q.popleft() if q else None


def _replay(cassette, order):
    WORLD.update(balance=10_000)  # the live world moved on: a replay must not read it
    with fd.trace("replay", {"order": order}, cassette=cassette) as t:
        out = insurance_agent(order)
    return out, t


def test_sequential_replay_hands_a_reordered_read_the_wrong_payload():
    t = _record(["policy", "submission"])
    out, _ = _replay(Sequential(t), ["submission", "policy"])
    assert out[0]["what"] == "policy"  # asked for the submission, given the policy: silently wrong


def test_exact_replay_survives_reordering_but_not_a_read_after_a_reordered_write():
    t = _record(["balance", "deposit:5", "balance"])  # 10, then 15
    out, _ = _replay(Cassette.from_trace(t), ["deposit:5", "balance"])  # the candidate deposits first
    assert out[1]["value"] == 10  # the pre-deposit balance: a read of a state the run is no longer in


def test_the_sandbox_matches_by_arguments_and_session_state_whatever_the_order(tmp_path):
    t = _record(["policy", "submission", "balance", "deposit:5", "balance"])
    sb = Sandbox(tmp_path / "sb", tools={"deposit": ToolPolicy(["fake"], effects="write")})
    sb.add([t])
    out, rt = _replay(sb.environment([t.trace_id]), ["submission", "policy", "deposit:5", "balance"])
    assert [o.get("what") for o in out if "what" in o] == ["submission", "policy", "balance"]
    assert out[3]["value"] == 15  # what production read after the deposit
    rec = rt.meta["fidelity"]
    assert rec["backends"] == {"fake": 4} and "unmatched" not in rec


def test_a_state_never_recorded_is_unmatched_not_invented(tmp_path):
    t = _record(["deposit:5", "balance"])
    sb = Sandbox(tmp_path / "sb", tools={"deposit": ToolPolicy(["fake"], effects="write")})
    sb.add([t])
    with pytest.raises(ReplayMiss, match="another session state"):
        _replay(sb.environment([t.trace_id]), ["balance"])  # before any deposit: production never read it
    env = sb.environment([t.trace_id])
    with fd.trace("r", cassette=env), pytest.raises(ReplayMiss):
        insurance_agent(["balance"])
    # the trace block ended: its record says what had no answer
    rec = env.record()
    assert rec["n_unmatched"] == 1 and rec["unmatched"][0]["tool"] == "get"
    assert "another session state" in rec["unmatched"][0]["why"]


def test_an_unmatched_read_may_run_live_and_is_marked(tmp_path):
    t = _record(["policy"])
    sb = Sandbox(tmp_path / "sb", tools={"get": ToolPolicy(["fake"], miss="live")})
    sb.add([t])
    out, rt = _replay(sb.environment([t.trace_id]), ["policy", "submission"])
    assert out[1]["what"] == "submission"
    assert [s.replay for s in rt.spans] == ["hit", "live"]
    assert rt.meta["fidelity"]["backends"] == {"fake": 1, "unmatched": 1}


def test_a_writing_tool_never_runs_live():
    with pytest.raises(ValueError, match="never runs live"):
        ToolPolicy(["fake"], effects="write", miss="live")
    with pytest.raises(ValueError, match="never runs live"):
        ToolPolicy(["live"], effects="write")


def test_normalized_sql_matches_a_reformatted_query():
    a = "SELECT  a , B\nFROM nfl.x -- the teams\nWHERE name = 'Kyle  Orton';"
    assert sql_text(a) == sql_text("select a,b from NFL.X where NAME='Kyle  Orton'")
    assert sql_text("select 'A'") != sql_text("select 'a'")  # literals are kept as written


def test_repeated_calls_follow_the_recording_then_repeat_the_last_answer(tmp_path):
    WORLD.update(balance=10)
    with fd.trace("run", {}, case_id="c") as t:
        get("balance")
        WORLD["balance"] = 11  # changed behind the agent's back (another user)
        get("balance")
    sb = Sandbox(tmp_path / "sb")
    sb.add([t])
    out, _ = _replay(sb.environment([t.trace_id]), ["balance", "balance", "balance"])
    assert [o["value"] for o in out] == [10, 11, 11]


def test_pooled_fixtures_answer_only_shared_tools(tmp_path):
    a, b = _record(["policy"], "a"), _record(["submission"], "b")
    shared = Sandbox(tmp_path / "s", tools={"get": ToolPolicy(["fake"], shared=True)})
    shared.add([a, b])
    out, rt = _replay(shared.environment([a.trace_id]), ["submission"])
    assert out[0]["what"] == "submission" and rt.spans[0].attrs["match"] == "pooled"
    own = Sandbox(tmp_path / "o")
    own.add([a, b])
    with pytest.raises(ReplayMiss):
        _replay(own.environment([a.trace_id]), ["submission"])


def test_the_sandbox_persists_and_a_project_case_finds_its_own_run(tmp_path):
    t = _record(["policy"], "case-1")
    sb = Sandbox(tmp_path / "sb")
    sb.add([t])
    sb.save()
    again = Sandbox(tmp_path / "sb")
    assert len(again.fixtures) == 1 and again.manifest["traces"][t.trace_id]["case"] == "case-1"
    env = again(fd.Case("case-1", {"order": ["policy"]}))
    assert env.own == (t.trace_id,)
    (case,) = again.cases()
    assert case.inputs == {"order": ["policy"]} and case.meta["source_trace"] == t.trace_id
    assert again(case).own == (t.trace_id,)  # a case from a production run carries that run's environment
    assert again.runs()[t.trace_id].trace_id == t.trace_id


# -- full tool recording ----------------------------------------------------------------------------
@fd.tool(name="big")
def big(n: int) -> str:
    return "x" * n


@fd.tool(name="lookup")
def lookup(email: str) -> dict:
    return {"email": email, "plan": "pro"}


def test_full_recording_keeps_what_the_default_cuts():
    with fd.trace() as t:
        big(30_000)
    assert t.spans[0].output.endswith("chars cut]")  # the default: cut at 20,000 characters
    fd.record_tools(max_bytes=100_000)
    with fd.trace() as t:
        assert big(30_000) == "x" * 30_000
    assert len(t.spans[0].output) == 30_000
    assert t.spans[0].attrs["io"]["complete"] is True


def test_a_call_over_the_size_cap_is_kept_cut_and_marked_incomplete(tmp_path):
    fd.record_tools(max_bytes=1_000)
    with fd.trace() as t:
        big(5_000)
    io = t.spans[0].attrs["io"]
    assert io["complete"] is False and io["cap"] == 1_000 and io["bytes"] > 5_000
    sb = Sandbox(tmp_path / "sb")
    assert sb.add([t])["skipped"] == {"over max_bytes": 1}  # never served back


def test_redaction_is_stable_so_a_new_call_still_matches(tmp_path):
    rec = fd.record_tools(pii=("email",))
    with fd.trace() as t:
        assert lookup("ana@example.com")["email"] == "ana@example.com"  # the agent gets the real value
    stored = json.dumps(t.spans[0].to_dict())
    assert "ana@example.com" not in stored and "<email:" in stored
    assert t.spans[0].attrs["io"]["redacted"] == ["email"]
    sb = Sandbox(tmp_path / "sb", recording=rec)
    sb.add([t])
    fd.record_tools(None)
    with fd.trace("replay", cassette=sb.environment([t.trace_id])) as rt:
        out = lookup("ana@example.com")
    assert rt.spans[0].replay == "hit" and out["plan"] == "pro"
    assert out["email"].startswith("<email:")  # what was stored is what replays


def test_a_redaction_hook_sees_raw_values_and_fails_closed():
    seen = []

    def hook(name, args, output):
        seen.append((name, args, output))
        return {"email": "<customer>"}, (output and {**output, "email": "<customer>"})

    fd.record_tools(redact=hook)
    with fd.trace() as t:
        lookup("bo@example.com")
    assert seen[0] == ("lookup", {"email": "bo@example.com"}, {"email": "bo@example.com", "plan": "pro"})
    assert "bo@example.com" not in json.dumps(t.spans[0].to_dict())

    def broken(name, args, output):
        raise RuntimeError("no")

    fd.record_tools(redact=broken)
    with fd.trace() as t:
        lookup("cy@example.com")
    assert "cy@example.com" not in json.dumps(t.spans[0].to_dict())
    assert t.spans[0].attrs["io"] == {"complete": False, "reason": "redaction hook failed"}


def test_tool_recording_validates_its_settings():
    with pytest.raises(ValueError, match="unknown redaction kinds"):
        ToolRecording(pii=("passport",))
    with pytest.raises(ValueError, match="positive"):
        ToolRecording(max_bytes=0)


# -- real state per run ------------------------------------------------------------------------------
def _db(path):
    conn = sqlite3.connect(path)
    conn.execute("CREATE TABLE IF NOT EXISTS orders (id INTEGER PRIMARY KEY, status TEXT)")
    conn.execute("DELETE FROM orders")
    conn.execute("INSERT INTO orders VALUES (1, 'open'), (2, 'open')")
    conn.commit()
    conn.close()


def _sql_handler(conn, args):
    if isinstance(conn, str):  # SQLiteCopy hands over a path
        conn = sqlite3.connect(conn, isolation_level=None)
    with savepoint(conn):
        cur = conn.execute(args["sql"])
        return cur.fetchall() if cur.description else cur.rowcount


@fd.tool(name="sql")
def sql_tool(sql: str):
    raise AssertionError("the sandbox runs queries against its own copy")


@pytest.mark.parametrize("adapter", ["transaction", "copy"])
def test_real_state_answers_new_queries_and_discards_the_writes(tmp_path, adapter):
    path = tmp_path / "prod.sqlite"
    _db(path)
    state = (Transaction(lambda: sqlite3.connect(path, check_same_thread=False)) if adapter == "transaction"
             else SQLiteCopy(path))  # fmt: skip
    sb = Sandbox(tmp_path / "sb", tools={"sql": ToolPolicy([Real(state, _sql_handler)], effects="write")})
    env = sb.environment()
    with fd.trace("run", cassette=env) as t:
        sql_tool("UPDATE orders SET status = 'closed' WHERE id = 1")
        rows = sql_tool("SELECT id, status FROM orders ORDER BY id")
        with pytest.raises(sqlite3.OperationalError):
            sql_tool("SELECT nope FROM orders")  # the tool's own error, as production raises it
        assert sql_tool("SELECT count(*) FROM orders") == [(2,)]  # the run goes on after an error
    assert rows == [(1, "closed"), (2, "open")]  # the run sees its own write
    assert [s.replay for s in t.spans] == ["real"] * 4
    assert t.meta["fidelity"]["backends"] == {"real": 4}
    conn = sqlite3.connect(path)
    assert conn.execute("SELECT status FROM orders WHERE id = 1").fetchone() == (
        "open",
    )  # production untouched
    conn.close()


def test_a_copy_that_cannot_be_made_falls_through_to_the_next_rung(tmp_path):
    t = _record(["policy"])

    def no_db():
        raise ConnectionError("down")

    sb = Sandbox(tmp_path / "sb", tools={"get": ToolPolicy([Real(Transaction(no_db), _sql_handler), "fake"])})
    sb.add([t])
    out, rt = _replay(sb.environment([t.trace_id]), ["policy"])
    assert out[0]["what"] == "policy" and rt.meta["fidelity"]["backends"] == {"fake": 1}


def test_postgres_template_copies_and_drops_a_database():
    sent = []

    class Conn:
        autocommit = False

        def cursor(self):
            return self

        def execute(self, sql):
            sent.append(sql)

        def close(self):
            pass

    pg = PostgresTemplate(Conn, "nfl_snapshot", lambda db: f"postgresql://localhost/{db}")
    dsn = pg.begin()
    db = dsn.rsplit("/", 1)[1]
    assert sent == [f'CREATE DATABASE "{db}" TEMPLATE "nfl_snapshot"'] and db.startswith("fiden_sb_")
    pg.end(dsn)
    assert sent[-1] == f'DROP DATABASE IF EXISTS "{db}" WITH (FORCE)'
    with pytest.raises(ValueError, match="plain database name"):
        PostgresTemplate(Conn, 'x"; DROP', lambda db: db)


def test_neon_branch_creates_and_deletes_a_branch():
    calls = []

    def request(method, url, body):
        calls.append((method, url, body))
        if method == "POST":
            return {"branch": {"id": "br-1"}, "connection_uris": [{"connection_uri": "postgresql://branch"}]}
        return {}

    nb = NeonBranch("proj-1", parent="br-main", request=request)
    handle = nb.begin()
    assert handle == {"branch": "br-1", "dsn": "postgresql://branch"}
    assert calls[0][0] == "POST" and calls[0][2]["branch"]["parent_id"] == "br-main"
    nb.end(handle)
    assert calls[1][:2] == ("DELETE", "https://console.neon.tech/api/v2/projects/proj-1/branches/br-1")


# -- simulation: the last rung, marked ---------------------------------------------------------------
def test_a_simulated_response_is_marked_and_imitates_the_recorded_encoding(tmp_path):
    t = _record(["policy"])
    model = ScriptedChat(['{"__dict__": {"what": "submission", "id": 9, "amount": 1}}'])
    sb = Sandbox(tmp_path / "sb", tools={"get": ToolPolicy(["fake", Simulated(model)])})
    sb.add([t])
    out, rt = _replay(sb.environment([t.trace_id]), ["submission"])
    assert out[0] == {"what": "submission", "id": 9, "amount": 1}
    assert rt.spans[0].replay == "simulated" and rt.meta["fidelity"]["backends"] == {"simulated": 1}
    assert "recorded calls" in model.calls[0][1]["content"]
    again = Sandbox(tmp_path / "sb2")
    assert again.add([rt])["fixtures"] == 0  # a simulated response never becomes a fixture


# -- fidelity ----------------------------------------------------------------------------------------
PROMPT_DATE = {"today": "2026-12-26"}


@fd.tool(name="price")
def price(item: str) -> int:
    return {"apple": 3, "pear": 5}[item]


@fd.llm(name="model")
def model_call(prompt: str) -> str:
    return "apple" if "2026" in prompt else "pear"  # a model that reads the date in its prompt


def _build(config):
    def agent(item: str) -> int:
        prompt = f"today is {PROMPT_DATE['today']}; item {item}"
        choice = model_call(prompt) if config.get("ask_model") else item
        return price(choice)

    return agent


def _score(case, output, trace=None):
    return output == case.expected


def _production(n=12, expected_fail=(), ask_model=False):
    runs = []
    for i in range(n):
        item = "apple" if i % 2 else "pear"
        case = fd.Case(
            f"c{i}", {"item": item}, {"apple": 3, "pear": 5}[item] if i not in expected_fail else -1
        )
        with fd.trace(
            "prod", case.inputs, case_id=case.id, meta={"config": fd.tracing.encode({"ask_model": ask_model})}
        ) as t:
            fd.set_context(environment="production", deploy="v1")
            out = _build({"ask_model": ask_model})(**case.inputs)
            fd.tracing.set_output(t, out)
        t.outcome = {"score": float(_score(case, out)), "passed": _score(case, out)}
        runs.append((case, t))
    return runs


def test_fidelity_of_a_faithful_sandbox_is_high_with_an_interval(tmp_path):
    runs = _production(12, expected_fail={3})
    sb = Sandbox(tmp_path / "sb")
    sb.add([t for _, t in runs])
    rep = fid.measure(sb, _build, _score, cases=[c for c, _ in runs])
    assert (rep.runs, rep.reproduced, rep.share, rep.cases) == (24, 24, 1.0, 12)  # each run replayed twice
    assert 0.7 < rep.low < 1.0 and rep.high == 1.0  # 12 of 12 is not certainty
    assert rep.backends == {"fake": 24} and rep.release == "v1" and rep.inputs == {}
    # a deterministic agent: its replays agree with each other, and the score is the share reproduced
    assert rep.agreement["sandbox_vs_sandbox"] == 1.0 and rep.variation["assumed"] == 12
    assert sb.manifest["fidelity"]["share"] == 1.0 and (tmp_path / "sb" / "fidelity.json").exists()


def test_fidelity_names_an_input_the_sandbox_does_not_hold(tmp_path):
    runs = _production(8, ask_model=True)
    sb = Sandbox(tmp_path / "sb")
    sb.add([t for _, t in runs])
    PROMPT_DATE["today"] = "2027-01-01"  # the clock moved: the prompt differs from production's
    try:
        rep = fid.measure(sb, _build, _score, cases=[c for c, _ in runs])
    finally:
        PROMPT_DATE["today"] = "2026-12-26"
    assert rep.reproduced < rep.runs
    bad = [r for r in rep.rows if not r["reproduced"]]
    assert bad[0]["divergence"]["kind"] == "model input" and "2027" in bad[0]["divergence"]["detail"]
    assert rep.divergence["model input"] == len(bad)


# -- the gate: fidelity shown with the verdict, INCONCLUSIVE when too low ---------------------------
def _gate_runs(sb, n=30):
    cases = [fd.Case(f"g{i}", {"item": "apple" if i % 2 else "pear"}, 3 if i % 2 else 5) for i in range(n)]

    def build(config):
        inner = _build({})

        def agent(item):
            out = inner(item)
            return out if config.get("fixed") or item == "apple" else -1

        return agent

    base = evaluate(build, {}, cases, _score, cassettes=sb)
    cand = evaluate(build, {"fixed": True}, cases, _score, cassettes=sb)
    return base, cand, cases


def _sandbox_with_score(tmp_path, low=0.9, stale=(), shift=None):
    sb = Sandbox(tmp_path / "sb", tools={"price": ToolPolicy(["fake"], shared=True)})
    sb.add([t for _, t in _production(4)])
    sb.manifest["fidelity"] = {"share": 0.95, "low": low, "high": 0.99, "runs": 40, "measured_at": "2027-01-01",
                               "release": "v1", "environment": sb.digest()}  # fmt: skip
    if shift is not None:
        mean, lo, hi, groups = shift
        sb.manifest["fidelity"].update(cases=groups, groups=groups,
                                       shift={"mean": mean, "low": lo, "high": hi, "groups": groups})  # fmt: skip
    sb.manifest["stale"] = list(stale)
    return sb


def test_the_gate_shows_fidelity_with_its_verdict(tmp_path):
    sb = _sandbox_with_score(tmp_path)
    base, cand, cases = _gate_runs(sb)
    r = gate(base, cand, cases, fidelity=sb.fidelity_state())
    check = {c.name: c for c in r.checks}["sandbox fidelity"]
    assert r.verdict == "ACCEPTED" and check.passed
    assert "fidelity 95% (95% CI 90%-99%) on 40 runs" in check.detail
    assert "60 tool calls in 60 runs: 60 fake" in check.detail
    assert r.to_dict()["fidelity"]["score"]["share"] == 0.95
    assert "fidelity 95% (95% CI 90%-99%, 40 runs)" in fid.line(r.fidelity)


@pytest.mark.parametrize(
    ("low", "stale", "why"),
    [(0.6, (), "under the 80% floor"), (0.9, ("new release v2 in production",), "stale: new release v2")],
)
def test_low_or_stale_fidelity_leaves_no_verdict(tmp_path, low, stale, why):
    sb = _sandbox_with_score(tmp_path, low, stale)
    base, cand, cases = _gate_runs(sb)
    r = gate(base, cand, cases, fidelity=sb.fidelity_state())
    check = {c.name: c for c in r.checks}["sandbox fidelity"]
    assert r.verdict == "INCONCLUSIVE" and not check.passed and why in check.detail
    assert "sandbox fidelity" in r.reason


def test_a_fidelity_never_measured_leaves_no_verdict(tmp_path):
    sb = Sandbox(tmp_path / "sb", tools={"price": ToolPolicy(["fake"], shared=True)})
    sb.add([t for _, t in _production(4)])
    base, cand, cases = _gate_runs(sb)
    r = gate(base, cand, cases)  # no state passed: the runs' own records say it was never measured
    assert r.verdict == "INCONCLUSIVE" and "never measured" in r.reason


def test_a_gate_leaning_on_simulated_tools_is_inconclusive(tmp_path):
    sb = _sandbox_with_score(tmp_path)
    sb.tools["price"] = ToolPolicy([Simulated(ScriptedChat(lambda _: "3"))])
    base, cand, cases = _gate_runs(sb, n=30)
    r = gate(base, cand, cases, fidelity=sb.fidelity_state())
    assert r.verdict == "INCONCLUSIVE" and "simulated by a model (limit 5%" in r.reason


def test_runs_outside_a_sandbox_get_no_fidelity_check():
    cases = [fd.Case(f"c{i}", {"item": "apple"}, 3) for i in range(20)]
    base = evaluate(_build, {}, cases, _score)
    r = gate(base, base, cases)
    assert "sandbox fidelity" not in {c.name for c in r.checks} and "fidelity" not in r.to_dict()


def test_run_gate_reads_the_projects_sandbox(tmp_path):
    sb = _sandbox_with_score(tmp_path, low=0.5)
    cases = [fd.Case(f"g{i}", {"item": "apple" if i % 2 else "pear"}, 3 if i % 2 else 5) for i in range(30)]

    def build(config):
        inner = _build({})
        return lambda item: inner(item) if config["fixed"] or item == "apple" else -1

    p = fd.Project("p", build, {"fixed": False}, cases, _score, fd.SearchSpace([fd.Param("fixed", [False, True])]),
                   fractions=(0.0, 0.0, 1.0), workdir=str(tmp_path / ".fiden"), code_version="v1", case_text=None,
                   cassettes=sb)  # fmt: skip
    run = run_gate(p, {"fixed": True}, early_stop="off")
    assert run.verdict == "INCONCLUSIVE"
    assert "under the 80% floor" in {c.name: c for c in run.checks}["sandbox fidelity"].detail


# -- sync ----------------------------------------------------------------------------------------------
def test_sync_marks_a_new_release_a_new_tool_and_a_changed_shape(tmp_path):
    sb = Sandbox(tmp_path / "sb")
    sb.add([_record(["policy"], f"a{i}", release="v1") for i in range(3)])
    sb.manifest["fidelity"] = {"share": 1.0, "low": 0.9, "high": 1.0, "runs": 10, "environment": sb.digest()}
    sb.save()
    assert sb.fidelity_state()["stale"] == []
    WORLD["policy"] = {"id": 1, "limit": 100, "currency": "USD"}  # v2 adds a field to the response
    try:
        new = [_record(["policy", "deposit:1"], f"a{i}", release="v2") for i in range(3)]
    finally:
        WORLD["policy"] = {"id": 1, "limit": 100}
    measured = []
    rep = sandbox_sync.sync(sb, new, measure=lambda: measured.append(1) or {"share": 1.0})
    assert rep.releases == ["v2"] and rep.new_tools == ["deposit"] and rep.changed_shapes == {"get": 1}
    assert rep.shape_changes == {"get": ["field $.currency added"]}
    assert rep.superseded == 3 and measured == [1]
    stale = sb.fidelity_state()["stale"]
    assert any("new release v2" in s for s in stale) and any(
        "get responses changed shape" in s for s in stale
    )
    assert sb.manifest["tools"]["deposit"]["review"].startswith("new in production")
    # the old shape is no longer served: the v1 recordings are kept but superseded
    old = [f for f in Sandbox(tmp_path / "sb").fixtures if f.release == "v1"]
    assert all(f.superseded.startswith("get responses changed shape") for f in old)
    assert "$.currency added" in old[0].superseded
    assert sandbox_sync.sync(sb, new).runs == 0  # nothing new the second time


def test_a_new_tool_the_sandbox_already_has_a_policy_for_needs_no_review(tmp_path):
    sb = Sandbox(tmp_path / "sb", tools={"deposit": ToolPolicy(["fake"], effects="write")})
    sb.add([_record(["policy"], "a", release="v1")])
    rep = sandbox_sync.sync(sb, [_record(["policy", "deposit:1"], "a", release="v1")])
    assert rep.new_tools == ["deposit"] and rep.unconfigured == [] and "default policy" not in rep.summary()
    assert "review" not in sb.manifest["tools"]["deposit"]


def test_measuring_again_clears_staleness(tmp_path):
    runs = _production(6)
    sb = Sandbox(tmp_path / "sb")
    sb.add([t for _, t in runs])
    sb.manifest["stale"] = ["new release v2 in production"]
    fid.measure(sb, _build, _score, cases=[c for c, _ in runs])
    assert sb.fidelity_state()["stale"] == []


def test_the_monitor_hook_syncs_the_sandbox_in_the_work_dir(tmp_path):
    assert sandbox_sync.monitor_hook(tmp_path, [_record(["policy"])]) is None  # no sandbox: nothing to do
    sb = Sandbox(tmp_path / "sandbox")
    sb.add([_record(["policy"], release="v1")])
    sb.save()
    out = sandbox_sync.monitor_hook(tmp_path, [_record(["submission"], "b", release="v2")])
    assert out["releases"] == ["v2"] and out["fixtures"] == 1


# -- the command line -----------------------------------------------------------------------------------
def test_fiden_sandbox_build_and_status(tmp_path, capsys, monkeypatch):
    from fiden.cli import main

    monkeypatch.chdir(tmp_path)
    prod = tmp_path / "prod.jsonl"
    fd.TraceStore(str(prod)).save_all([_record(["policy", "submission"], release="v1")])
    assert main(["sandbox", "build", "--traces", str(prod), "--dir", str(tmp_path / "sb")]) == 0
    out = capsys.readouterr().out
    assert "1 production runs, 2 recordings added" in out and "get: 2 recordings of 2 calls" in out
    assert "next: fiden sandbox fidelity" in out
    assert main(["sandbox", "status", "--dir", str(tmp_path / "sb")]) == 0
    out = capsys.readouterr().out
    assert "releases v1" in out and "fidelity never measured" in out


def test_recording_stays_redacted_when_a_cassette_answers(tmp_path):
    fd.record_tools(pii=("email",))
    with fd.trace() as t:
        lookup("dee@example.com")
    with fd.trace("replay", cassette=Cassette.from_trace(t)) as rt:
        lookup("dee@example.com")  # the live arguments miss the redacted recording: it runs live
    assert "dee@example.com" not in json.dumps([s.to_dict() for s in rt.spans])


async def _alookup(email):
    return {"email": email}


def test_full_recording_covers_async_tools():
    import asyncio

    tool = fd.tool(name="alookup")(_alookup)
    fd.record_tools(pii=("email",))

    async def main():
        with fd.trace() as t:
            await tool("eve@example.com")
        return t

    t = asyncio.run(main())
    assert t.spans[0].attrs["io"]["complete"] and "eve@example.com" not in json.dumps(t.spans[0].to_dict())


def test_a_fidelity_under_the_floor_for_want_of_groups_says_how_many_would_clear_it(tmp_path):
    """12 of 12 runs of a new release reproduced (11 groups): 95% CI 74%-100%, under the 80% floor only
    because the interval is wide (docs/guides/sandbox.md). The check says so, and how many groups clear it."""
    sb = _sandbox_with_score(tmp_path, low=0.741)
    sb.manifest["fidelity"].update({"share": 1.0, "runs": 12, "groups": 11, "high": 1.0})
    base, cand, cases = _gate_runs(sb)
    r = gate(base, cand, cases, fidelity=sb.fidelity_state())
    check = {c.name: c for c in r.checks}["sandbox fidelity"]
    assert r.verdict == "INCONCLUSIVE" and not check.passed
    assert "only because 11 case groups are too few to show it" in check.detail
    assert "about 16 groups reproduced at that rate would" in check.detail
    assert fid.groups_to_clear(1.0, 0.8) == 16 and fid.groups_to_clear(0.75, 0.8) is None


def test_a_pass_rate_shift_within_the_limit_passes_the_check(tmp_path):
    sb = _sandbox_with_score(tmp_path, shift=(0.01, -0.06, 0.08, 80))
    base, cand, cases = _gate_runs(sb)
    r = gate(base, cand, cases, fidelity=sb.fidelity_state())
    check = {c.name: c for c in r.checks}["sandbox fidelity"]
    assert r.verdict == "ACCEPTED" and check.passed
    assert "pass-rate shift +1% (95% CI -6% to +8%, limit ±25%)" in check.detail
    assert r.fidelity["max_shift"] == 0.25 and "pass-rate shift +1%" in fid.line(r.fidelity)


def test_a_sandbox_shown_biased_is_inconclusive_never_rejected(tmp_path):
    """A fidelity over the floor with every broken case failing: the pass rate moved 30 points down.
    The sandbox is at fault, not the candidate: no verdict (docs/concepts/sandbox.md)."""
    sb = _sandbox_with_score(tmp_path, low=0.82, shift=(-0.3, -0.37, -0.26, 150))
    base, cand, cases = _gate_runs(sb)
    r = gate(base, cand, cases, fidelity=sb.fidelity_state())
    check = {c.name: c for c in r.checks}["sandbox fidelity"]
    assert r.verdict == "INCONCLUSIVE" and not check.passed and "sandbox fidelity" in r.reason
    assert (
        "moves the pass rate by -30% (95% CI -37% to -26%), beyond ±25% (GatePolicy.max_shift)"
        in check.detail
    )
    assert (
        "passing fewer cases than production" in check.detail
        and "the candidate is not at fault" in check.detail
    )
    assert "biased" in fid.line(r.fidelity)


def test_a_shift_too_wide_to_decide_says_how_many_groups_would(tmp_path):
    sb = _sandbox_with_score(tmp_path, shift=(0.02, -0.11, 0.3, 50))
    base, cand, cases = _gate_runs(sb)
    r = gate(base, cand, cases, fidelity=sb.fidelity_state())
    check = {c.name: c for c in r.checks}["sandbox fidelity"]
    assert r.verdict == "INCONCLUSIVE" and not check.passed
    assert (
        "within ±25% (GatePolicy.max_shift) as measured, but 50 case groups are too few to show it"
        in check.detail
    )
    need = fid.groups_to_bound({"mean": 0.02, "low": -0.11, "high": 0.3}, 0.25, 50)
    assert need == 75 and f"about {need} groups at this spread would" in check.detail
    assert "--retest N --repeats N" in check.detail


def test_a_measured_shift_beyond_the_limit_with_a_wide_interval_is_most_likely_bias(tmp_path):
    sb = _sandbox_with_score(tmp_path, shift=(-0.28, -0.44, -0.12, 30))
    base, cand, cases = _gate_runs(sb)
    r = gate(base, cand, cases, fidelity=sb.fidelity_state())
    check = {c.name: c for c in r.checks}["sandbox fidelity"]
    assert r.verdict == "INCONCLUSIVE"
    assert (
        "the measured shift is beyond ±25% (GatePolicy.max_shift), though 30 case groups cannot yet show it"
        in (check.detail)
    )
    assert fid.groups_to_bound({"mean": -0.28, "low": -0.44, "high": -0.12}, 0.25, 30) is None


def test_the_shift_limit_is_the_policys(tmp_path):
    sb = _sandbox_with_score(tmp_path, shift=(0.01, -0.06, 0.08, 80))
    base, cand, cases = _gate_runs(sb)
    r = gate(base, cand, cases, GatePolicy(max_shift=0.05), fidelity=sb.fidelity_state())
    assert r.verdict == "INCONCLUSIVE" and "as measured, but 80 case groups are too few" in r.reason
    assert fid.groups_to_bound({"mean": 0.01, "low": -0.06, "high": 0.08}, 0.05, 80) == 245


def test_a_score_without_a_shift_is_decided_on_fidelity_and_says_so(tmp_path):
    sb = _sandbox_with_score(tmp_path)
    base, cand, cases = _gate_runs(sb)
    check = {c.name: c for c in gate(base, cand, cases, fidelity=sb.fidelity_state()).checks}[
        "sandbox fidelity"
    ]
    assert (
        check.passed and "no pass-rate shift measured (a score saved before fiden measured it" in check.detail
    )


# -- responses cut by an exporter's size cap never become fixtures ------------------------------------
def _exported(i, text, release="v1"):
    """A production run as a platform exported it: one search call whose result is `text`."""
    from fiden.tracing.codec import encode
    from fiden.tracing.span import Span, Trace

    t = Trace(f"t{i}", "run", encode({"q": i}), case_id=f"c{i}", start=float(i), end=float(i))
    t.spans.append(
        Span(f"s{i}", None, "search", "tool", encode({"q": i}), encode(text), start=float(i), end=float(i))
    )
    t.meta["production"] = {"deploy": release}
    return t


def test_results_an_exporter_cut_at_one_length_never_become_fixtures(tmp_path):
    from fiden.sandbox.fixtures import compile_traces
    from fiden.tracing.coverage import coverage

    cut = [_exported(i, (f"row {i} " * 1000)[:2000]) for i in range(3)]  # three results stop at 2,000
    assert coverage(cut).caps == [2000]
    compiled = compile_traces(cut)
    assert compiled.fixtures == [] and compiled.skipped == {
        "result cut at the size cap (2,000 characters)": 3
    }
    sb = Sandbox(tmp_path / "sb")
    assert sb.add(cut)["fixtures"] == 0 and sb.manifest["caps"] == [2000]


def test_a_cap_seen_only_once_more_traffic_arrives_withdraws_the_earlier_fixtures(tmp_path):
    sb = Sandbox(tmp_path / "sb")
    first = [_exported(i, (f"row {i} " * 1000)[:2000]) for i in range(2)]  # two: not yet evidence of a cap
    assert sb.add(first)["fixtures"] == 2
    sb.save()
    sb = Sandbox(tmp_path / "sb")
    added = sb.add([_exported(2, ("row 2 " * 1000)[:2000]), _exported(3, "a short whole answer")])
    assert added["fixtures"] == 1 and added["withdrawn"] == 2  # the third shows the cap: all three go
    assert [f.trace_id for f in sb.fixtures] == ["t3"]
    assert sb.manifest["tools"]["search"]["fixtures"] == 1
    assert sb.manifest["skipped"] == {"result cut at the size cap (2,000 characters)": 3}


def test_results_of_one_length_recorded_whole_by_fiden_are_served(tmp_path):
    runs = [_exported(i, (f"row {i} " * 1000)[:2000]) for i in range(3)]
    for t in runs:
        t.spans[0].attrs["io"] = {"complete": True}  # fd.record_tools kept them whole: no cap cut them
    assert Sandbox(tmp_path / "sb").add(runs)["fixtures"] == 3


# -- where a replay diverged: the final output is compared before the scorer is blamed ---------------
def _run_with(output, score_passed):
    from fiden.tracing.codec import encode
    from fiden.tracing.span import Span, Trace

    t = Trace("t", "run", encode({"q": 1}), output=encode(output))
    t.spans.append(
        Span("s", None, "search", "tool", encode({"q": 1}), encode({"hits": 2}), start=1.0, end=1.0)
    )
    t.outcome = {"passed": score_passed}
    return t


def test_a_replay_with_the_same_steps_but_another_answer_diverged_at_the_output():
    kind, detail = fid.divergence(_run_with("right", True), _run_with("wrong", False))
    assert kind == "output" and "right" in detail and "wrong" in detail
    kind, _ = fid.divergence(_run_with("right", True), _run_with("right", False))
    assert kind == "score"  # the same steps and the same answer, scored differently: the scorer


# -- sync: a changed shape needs evidence of a changed schema, not of different data ------------------
def _resolve(i, response, release):
    from fiden.tracing.codec import encode
    from fiden.tracing.span import Span, Trace

    t = Trace(f"{release}-{i}", "run", encode({"i": i}), case_id=f"c{i}", start=float(i), end=float(i))
    t.spans.append(Span(f"s{i}", None, "resolve", "tool", encode({"i": i}), encode(response), start=float(i),
                        end=float(i)))  # fmt: skip
    t.meta["production"] = {"deploy": release}
    return t


def _synced(tmp_path, old, new, **kw):
    sb = Sandbox(tmp_path / "sb")
    sb.add([_resolve(i, r, "v1") for i, r in enumerate(old)])
    rep = sandbox_sync.sync(sb, [_resolve(100 + i, r, "v2") for i, r in enumerate(new)], **kw)
    return sb, rep


def test_sync_reads_data_keyed_maps_as_maps_and_supersedes_nothing(tmp_path):
    names = ["Jokic", "Embiid", "Tatum", "Curry", "Doncic", "Brunson"]
    sb, rep = _synced(tmp_path, [{"resolved": {n: {"id": i}}} for i, n in enumerate(names[:3])],
                      [{"resolved": {n: {"id": i}}} for i, n in enumerate(names[3:])])  # fmt: skip
    assert rep.changed_shapes == {} and rep.possible_shapes == {} and rep.superseded == 0
    assert all(not f.superseded for f in sb.fixtures)


@pytest.mark.parametrize(
    ("old", "new"),
    [
        # ids, dates and names with spaces as keys are data, whatever their number
        (
            [{"by_id": {"1001": {"x": 1}}}, {"by_id": {"1002": {"x": 2}}}, {"by_id": {"1003": {"x": 3}}}],
            [{"by_id": {"2001": {"x": 1}, "2002": {"x": 0}}}] * 3,
        ),
        ([{"games": {f"2024-01-0{d}": [1]}} for d in (1, 2, 3)], [{"games": {"2025-02-01": [2]}}] * 3),
        # optional fields: null or missing in some responses, missing from all the new ones
        ([{"id": 1, "note": "a"}, {"id": 2, "note": None}, {"id": 3}], [{"id": 4}, {"id": 5}, {"id": 6}]),
        # an empty list says nothing about its elements
        ([{"rows": [{"a": 1}]}] * 3, [{"rows": []}] * 3),
        # ints and floats are both numbers; a list's elements are one shape however many there are
        ([{"v": 1, "xs": [1, "a"]}] * 3, [{"v": 1.5, "xs": ["b"]}] * 3),
    ],
)
def test_sync_tolerates_data_optional_fields_and_empty_lists(tmp_path, old, new):
    _, rep = _synced(tmp_path, old, new)
    assert rep.changed_shapes == {} and rep.superseded == 0, rep.shape_changes


def test_the_same_code_relabelled_as_a_new_release_changes_no_shape(tmp_path):
    import random

    def response(rng):  # one schema, varied data: what a real tool returns from one build
        players = {f"{rng.choice('ABCDEFGH')}{rng.randrange(10**6)}": {"id": rng.randrange(99), "team": rng.choice(["x", None])}
                   for _ in range(rng.randrange(0, 4))}  # fmt: skip
        out = {"resolved": players, "rows": [{"season": rng.randrange(2000, 2025), "pts": rng.random()}
                                             for _ in range(rng.randrange(0, 5))], "total": rng.randrange(50)}  # fmt: skip
        if rng.random() < 0.5:
            out["warning"] = rng.choice(["stale", None])
        return out

    for seed in range(5):
        rng = random.Random(seed)
        _, rep = _synced(
            tmp_path / str(seed), [response(rng) for _ in range(30)], [response(rng) for _ in range(30)]
        )
        assert rep.changed_shapes == {} and rep.superseded == 0, (seed, rep.shape_changes)


@pytest.mark.parametrize(
    ("old", "new", "change", "superseded"),
    [
        ([{"id": 1, "name": "a"}] * 3, [{"id": 2}] * 3, "field $.name removed", 3),
        # the recording whose id is null shows no old type: it is still served
        ([{"id": 1}] * 3 + [{"id": None}], [{"id": "p-1"}] * 3, "$.id changed type (number -> str)", 3),
        ([{"p": {"a": 1}}] * 3, [{"p": {"a": 1, "b": "x"}}] * 3, "field $.p.b added", 3),
    ],
)
def test_sync_supersedes_only_the_recordings_that_show_a_real_schema_change(
    tmp_path, old, new, change, superseded
):
    sb, rep = _synced(tmp_path, old, new)
    assert rep.shape_changes == {"resolve": [change]} and rep.superseded == superseded
    assert sum(bool(f.superseded) for f in sb.fixtures) == superseded
    assert sb.manifest["tools"]["resolve"]["schema_changes"] == [change]


def test_a_change_seen_in_too_few_responses_is_reported_but_supersedes_nothing(tmp_path):
    sb, rep = _synced(tmp_path, [{"id": 1}], [{"id": 1, "currency": "USD"}])
    assert rep.changed_shapes == {} and rep.superseded == 0
    assert rep.possible_shapes == {"resolve": ["field $.currency added"]}
    assert "too few responses to act on" in rep.summary()
    _, rep = _synced(tmp_path / "b", [{"id": 1}], [{"id": 1, "currency": "USD"}], min_samples=1)
    assert rep.superseded == 1


def test_keys_that_are_data():
    from fiden.sandbox.shapes import data_key

    for key in (
        "1001",
        "2024-01-05",
        "3f2a9c1b77",
        "8c8e1a0e-5d1b-4a63-9a4e-1d6f0f3c2b11",
        "Nikola Jokic",
        "a/b",
        "",
    ):
        assert data_key(key), key
    for key in ("id", "player_id", "Jokic", "totalPoints", "x-request-id", "@type"):
        assert not data_key(key), key


# -- fidelity of a stochastic agent: sandbox error against the agent's own run-to-run variation --------
@fd.tool(name="answer_lookup")
def answer_lookup(q: str) -> dict:
    return {"q": q, "answer": 42}


def _sampling_build(seed=0, p_right=0.7, p_wrong=0.1):
    """A sampled model: passes with probability p_right when the tool says 42, p_wrong otherwise. Its
    k-th run of a question draws from a generator seeded by (seed, question, k), never from one shared
    across threads: which case got which draw used to depend on the order the runs finished in, so a
    test could see a rare sample under load."""
    import random
    import threading

    calls: dict[str, int] = {}
    lock = threading.Lock()

    def build(config):
        def agent(q):
            hit = answer_lookup(q)["answer"] == 42
            with lock:
                k = calls[q] = calls.get(q, 0) + 1
            rng = random.Random(f"{seed}:{q}:{k}")
            return "right" if rng.random() < (p_right if hit else p_wrong) else "wrong"

        return agent

    return build


def _right(case, out, trace=None):
    return fd.Score(float(out == case.expected), out == case.expected, "")


def _sampling_sandbox(tmp_path, n=150):
    cases = [fd.Case(f"c{i}", {"q": f"q{i}"}, "right", meta={"group": f"g{i}"}) for i in range(n)]
    prod = evaluate(_sampling_build(1), {}, cases, _right).traces
    for t in prod:
        t.meta["production"] = {"deploy": "v1"}
    sb = Sandbox(tmp_path / "sb", tools={"answer_lookup": ToolPolicy(["fake"])})
    sb.add(prod)
    sb.save()
    return sb, cases


def test_a_perfect_sandbox_of_a_sampling_agent_is_faithful_once_production_variation_is_measured(tmp_path):
    sb, cases = _sampling_sandbox(tmp_path)
    rep = fid.measure(sb, _sampling_build(2), _right, cases=cases, retest=1)
    # agreement alone would be p^2 + (1-p)^2 = 58%: the sandbox is not why
    assert 0.45 < rep.agreement["sandbox_vs_production"] < 0.7
    assert rep.variation == {"measured": 150, "assumed": 0, "replayed_more_than_once": 150}
    assert rep.share >= 0.9 and rep.low >= 0.8, rep.summary()
    assert rep.inputs == {} and abs(rep.shift["mean"]) < 0.1
    ok, detail, _ = fid.check(evaluate(_sampling_build(3), {}, cases[:5], _right, cassettes=sb).traces,
                              sb.fidelity_state(), 0.8, 0.05, 0.25)  # fmt: skip
    assert ok, detail


def test_production_run_once_counts_the_agents_sampling_as_sandbox_error_and_says_so(tmp_path):
    sb, cases = _sampling_sandbox(tmp_path, n=60)
    rep = fid.measure(sb, _sampling_build(2), _right, cases=cases)
    assert rep.variation["assumed"] == 60 and rep.share < 0.8  # conservative: no verdict, never a wrong one
    assert "the agent samples" in rep.summary() and "--retest N" in rep.summary()


def test_a_sandbox_that_serves_the_wrong_answer_is_unfaithful_for_a_sampling_agent(tmp_path):
    from fiden.tracing.codec import encode

    sb, cases = _sampling_sandbox(tmp_path)
    for f in sb.fixtures:
        f.output = encode({"q": "?", "answer": 0})  # the sandbox hands the agent a wrong tool result
    sb._changed()
    rep = fid.measure(sb, _sampling_build(2), _right, cases=cases, retest=1)
    assert rep.low < 0.8 and rep.share < 0.75  # (0.7 - 0.1)^2 = 0.36 of squared error per case
    assert rep.inputs == {"tool result": 300} and rep.shift["high"] < 0
    assert "300 of 300 replays read something production did not (300 tool result)" in rep.summary()


def test_the_estimate_is_one_minus_the_mean_squared_outcome_difference():
    import random

    rng = random.Random(7)
    rows = []
    for i in range(3000):  # production passes with p = 0.7, the sandbox with q = 0.4: error (p - q)^2 = 0.09
        prod = [rng.random() < 0.7 for _ in range(2)]
        rows.append(fid.CaseOutcomes(f"c{i}", f"c{i}", prod, [(prod[0], [rng.random() < 0.4 for _ in range(2)])],
                                     pass_fail=True))  # fmt: skip
    est = fid.estimate(rows)
    assert abs(est.share - 0.91) < 0.02 and est.low < 0.91 < est.high
    assert abs(est.shift["mean"] + 0.3) < 0.03
    # a deterministic agent: exactly the share of cases reproduced
    det = [fid.CaseOutcomes(f"d{i}", f"d{i}", [True], [(True, [i >= 3])], pass_fail=True) for i in range(20)]
    assert fid.estimate(det).share == 0.85


_CLI_PROJECT = """
import fiden as fd
from fiden.sandbox import Sandbox, ToolPolicy

@fd.tool(name="stock")
def stock(item: str) -> dict:
    return {"item": item, "n": len(item)}

def build(config):
    return lambda item: stock(item)["n"]

cases = [fd.Case(f"c{i}", {"item": "x" * i}, i) for i in range(1, 7)]
score = lambda case, out, trace=None: out == case.expected
project = fd.Project("p", build, {}, cases, score, fd.SearchSpace([]), workdir=".fiden", code_version="v1",
                     case_text=None, cassettes=Sandbox("sb", tools={"stock": ToolPolicy(["fake"])}))
"""


def test_fiden_sandbox_fidelity_measures_with_repeats_and_retest(tmp_path, capsys, monkeypatch):
    import sys

    from fiden.cli import main

    (tmp_path / "sbx_cli_project.py").write_text(_CLI_PROJECT)
    monkeypatch.chdir(tmp_path)
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.delitem(sys.modules, "sbx_cli_project", raising=False)
    import sbx_cli_project as m

    prod = evaluate(m.build, {}, m.cases, m.score).traces
    for t in prod:
        t.meta["production"] = {"deploy": "v1"}
    m.project.cassettes.add(prod)
    m.project.cassettes.save()
    assert main(["sandbox", "fidelity", "sbx_cli_project:project", "--repeats", "3", "--retest", "1"]) == 2
    out = capsys.readouterr().out  # 6 cases: 100%, but an interval too wide for the 80% floor
    assert "fidelity 100% (95% CI 61%-100%, 6 cases in 6 groups): 18 of 18 replays reproduced" in out
    assert "pass-rate shift (sandbox - production): +0.0%" in out
    saved = json.loads((tmp_path / "sb" / "manifest.json").read_text())["fidelity"]
    assert saved["repeats"] == 3 and saved["retest"] == 1 and saved["variation"]["measured"] == 6
    assert main(["sandbox", "status", "sbx_cli_project:project"]) == 0
    assert "fidelity 100% (95% CI 61%-100%) on 6 cases" in capsys.readouterr().out
