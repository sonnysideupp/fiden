import json

import proofloop as pl
from proofloop.errors import Unavailable
from proofloop.evals.gate import gate
from proofloop.tracing.span import Span, Trace


def _run(config, cases, fail_after=None):
    calls = {"n": 0}

    def build(cfg):
        def target(q):
            calls["n"] += 1
            if fail_after is not None and calls["n"] > fail_after:
                try:
                    raise Unavailable("budget exhausted")
                except Unavailable as exc:
                    raise RuntimeError("agent step failed") from exc  # agents wrap errors
            return q % 2 == 0 or cfg["good"]

        return target

    return pl.evaluate(build, config, cases, lambda c, out, t: bool(out))


def test_out_of_budget_runs_are_unscored_and_the_gate_is_inconclusive():
    cases = [pl.Case(f"c{i}", {"q": i}) for i in range(20)]
    base = _run({"good": False}, cases)
    cand = _run({"good": True}, cases, fail_after=8)
    assert cand.unavailable == 12 and len(cand.scores()) == 8 and cand.mean == 1.0
    r = gate(base, cand, cases)
    assert not r.accepted and r.inconclusive and r.verdict == "INCONCLUSIVE"
    assert "budget exhausted" in r.checks[0].detail and r.checks[0].name == "all test cases scored"
    full = gate(base, _run({"good": True}, cases), cases)
    assert full.verdict == "ACCEPTED" and not full.inconclusive


def _agent_trace(n_turns: int) -> Trace:
    system = "POLICY-START " + "policy " * 2000  # an agent resends this with every model call
    turns, spans = [], []
    for i in range(n_turns):
        turns.append({"role": "user", "content": f"turn {i} " + "x" * 600})
        spans.append(Span(f"s{i}", None, "agent.complete", "llm", inputs={"messages": [system, *turns]}))
    return Trace("t", "run", spans=spans)


def test_long_strings_are_stored_once_per_trace():
    t = _agent_trace(60)
    text = json.dumps(t.to_dict())
    assert text.count("POLICY-START") == 1 and text.count("turn 59 ") == 1  # each long string once
    naive = sum(len(json.dumps(s.to_dict())) for s in t.spans)
    assert len(text) < naive / 10
    short, long = (len(json.dumps(_agent_trace(n).to_dict())) for n in (30, 60))
    assert long < 2.6 * short  # close to linear: storing every copy grows ~4x


def test_a_large_record_changed_between_calls_shares_its_unchanged_parts():
    db = {f"order{i}": {"id": i, "items": ["thing " * 20] * 3, "status": "pending"} for i in range(200)}
    spans = []
    for i in range(10):  # each tool call sees the database with one more order changed
        db = {**db, f"order{i}": {**db[f"order{i}"], "status": "cancelled"}}
        spans.append(Span(f"s{i}", None, "tool.cancel", "tool", inputs={"data": db, "order": i}))
    t = Trace("t", "run", spans=spans)
    text = json.dumps(t.to_dict())
    one_copy = len(json.dumps(db))
    assert len(text) < 1.5 * one_copy  # ten versions of the database cost about one
    assert Trace.from_dict(json.loads(text)).spans[-1].inputs == spans[-1].inputs
    back = Trace.from_dict(json.loads(json.dumps(t.to_dict())))
    assert back.spans[-1].inputs == t.spans[-1].inputs and back.to_dict() == t.to_dict()


def test_cached_runs_that_never_happened_are_retried(tmp_path):
    from proofloop.optimize.engine import Optimizer

    budget = {"left": 5}
    ran = []

    def build(cfg):
        def target(q):
            if budget["left"] <= 0:
                raise Unavailable("out of calls")
            budget["left"] -= 1
            ran.append(q)
            return True

        return target

    cases = [pl.Case(f"c{i}", {"q": i}) for i in range(8)]
    project = pl.Project(
        "p", build, {}, cases, lambda c, o, t: bool(o), workdir=str(tmp_path), code_version="v"
    )
    opt = Optimizer(project, [], verbose=False)
    first = opt.run_suite(project.primary, {}, cases)
    assert first.unavailable == 3 and len(ran) == 5
    budget["left"] = 100
    second = Optimizer(project, [], verbose=False).run_suite(project.primary, {}, cases)
    assert second.unavailable == 0 and len(second.scores()) == 8 and len(ran) == 8  # only the 3 re-ran
