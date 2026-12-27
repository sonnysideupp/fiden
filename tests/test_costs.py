"""Paired intervals on latency, model calls and tokens; per-case rows in the gate."""

import fiden as fd
from fiden.evals.costs import cost_compare, describe, span_tokens
from fiden.evals.gate import per_case
from fiden.evals.runner import RunResult
from fiden.tracing.span import Span, Trace


def _run(calls: int, seconds: float, tokens: int, n: int = 12) -> RunResult:
    traces = []
    for i in range(n):
        spans = [Span(f"s{k}", None, "llm", "llm", attrs={"usage": {"input_tokens": tokens, "output_tokens": 0}})
                 for k in range(calls)]  # fmt: skip
        traces.append(Trace(f"t{i}", "run", case_id=f"c{i}", spans=spans, start=0.0, end=seconds + i * 0.01,
                            outcome={"passed": True, "score": 1.0}))  # fmt: skip
    return RunResult({}, traces)


def test_token_shapes():
    assert span_tokens(
        Span("a", None, "m", "llm", attrs={"usage": {"prompt_tokens": 5, "completion_tokens": 2}})
    ) == (5, 2)
    assert span_tokens(Span("a", None, "m", "llm", attrs={"input_tokens": 3, "output_tokens": 1})) == (3, 1)
    assert span_tokens(Span("a", None, "m", "llm")) == (0, 0)


def test_cost_deltas_have_intervals_and_say_when_certain():
    groups = {f"c{i}": f"c{i}" for i in range(12)}
    r = cost_compare(_run(4, 10.0, 100), _run(2, 7.0, 100), groups)
    assert set(r) == {"latency_s", "llm_calls", "tokens"}
    assert r["llm_calls"].delta == -2 and r["llm_calls"].ci_high < 0
    assert "(lower, CI excludes 0)" in describe("latency_s", r["latency_s"])
    fast = cost_compare(_run(1, 0.004, 0), _run(1, 0.002, 0), groups)["latency_s"]
    line = describe("latency_s", fast)
    assert line.startswith("latency per run 59.0ms -> 57.0ms (Δ -2.0ms") and "-0.00" not in line
    no_tokens = cost_compare(_run(1, 1.0, 0), _run(1, 1.0, 0), groups)
    assert "tokens" not in no_tokens  # nothing recorded usage: left out, not shown as 0 -> 0


def test_per_case_rows_put_changes_first():
    cases = [fd.Case(f"c{i}", {}) for i in range(3)]
    base = RunResult({}, [Trace(f"b{i}", "run", case_id=f"c{i}", outcome={"passed": i != 1, "score": float(i != 1)})
                          for i in range(3)])  # fmt: skip
    cand = RunResult({}, [Trace(f"k{i}", "run", case_id=f"c{i}", outcome={"passed": True, "score": 1.0})
                          for i in range(3)])  # fmt: skip
    rows = per_case(base, cand, cases)
    assert rows[0]["case"] == "c1" and rows[0]["change"] == 1.0
    assert rows[0]["base_traces"] == ["b1"] and rows[0]["candidate_traces"] == ["k1"]
