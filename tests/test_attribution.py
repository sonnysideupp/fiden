"""Error attribution: every run's error class, from scripted agents, imported traces and the gate."""

import json

import pytest

import fiden as fd
from fiden import attribution
from fiden.attribution import ErrorRules, attribute, breakdown, classify, split_error
from fiden.evals.gate import GatePolicy, gate
from fiden.evals.runner import RunResult, evaluate
from fiden.tracing.recorder import ReplayMiss
from fiden.tracing.span import Span, Trace

NO_WAIT = ErrorRules(backoff=0)


# exception types named like the providers' and frameworks' own (none of them is imported)
class RateLimitError(Exception):
    pass


class OverloadedError(Exception):
    pass


class GraphRecursionError(Exception):
    pass


class OutputParserException(Exception):
    pass


def _run(target, inputs, scorer=lambda c, out, t: out == "right", rules=NO_WAIT, n=1):
    cases = [fd.Case(f"c{i}", {"q": q}) for i, q in enumerate(inputs)]
    return evaluate(lambda cfg: target, {}, cases, scorer, errors=rules, trials=n)


def _one(target, q="q", **kw):
    r = _run(target, [q], **kw)
    (t,) = r.traces
    return t, attribute(t, kw.get("rules", NO_WAIT))


# -- each class from a scripted agent ------------------------------------------------------------------
@fd.tool
def lookup(q):
    if q == "down":
        raise ConnectionError("backend refused the connection")
    if q == "slow":
        raise TimeoutError("lookup timed out after 30s")
    if q == "missing":
        return {"error": "no such order"}
    if q == "http":
        return {"status_code": 503, "body": "upstream unavailable"}
    if q == "mcp":
        return {"isError": True, "content": [{"type": "text", "text": "quota exhausted"}]}
    if q == "empty":
        return []
    return "right"


def test_a_tool_that_raises_and_propagates_is_a_tool_error():
    def agent(q):
        return lookup("down")

    t, a = _one(agent)
    assert t.passed is False and (a.cls, a.kind) == ("tool", "raised")
    assert a.evidence.span == "tool:lookup" and a.evidence.error_type == "ConnectionError"
    assert a.evidence.span_id == t.find(kind="tool")[0].span_id and not a.evidence.recovered
    assert "propagated" in a.line()


def test_a_tool_error_the_agent_retried_past_is_recovered_and_the_run_is_ok():
    calls = {"n": 0}

    @fd.tool(name="flaky")
    def flaky(q):
        calls["n"] += 1
        if calls["n"] == 1:
            raise ConnectionError("reset by peer")
        return "right"

    def agent(q):
        try:
            return flaky(q)
        except ConnectionError:
            return flaky(q)  # retried

    t, a = _one(agent)
    assert t.passed and a.cls is None and a.line() == "ok (1 error, all recovered)"
    assert [(f.label, f.recovered) for f in a.findings] == [("tool/raised", True)]


def test_a_tool_error_worked_around_with_another_tool_is_recovered_even_when_the_run_fails():
    @fd.tool(name="backup")
    def backup(q):
        return "close but wrong"

    def agent(q):
        try:
            return lookup("down")
        except ConnectionError:
            return backup(q)

    t, a = _one(agent)
    assert t.passed is False and (a.cls, a.kind) == ("quality", "failed")  # the failure is not the tool's
    assert a.findings[0].recovered


@pytest.mark.parametrize(
    "q, kind",
    [("slow", "timeout"), ("missing", "error_result"), ("http", "error_result"), ("mcp", "error_result")],
)
def test_tool_timeouts_and_error_shaped_results(q, kind):
    t, a = _one(lambda q: str(lookup(q)), q)
    assert (a.cls, a.kind) == ("tool", kind) and t.passed is False


def test_an_empty_result_is_an_error_only_where_the_project_expects_data():
    def agent(q):
        return str(lookup("empty"))

    assert _one(agent)[1].cls == "quality"  # conservative by default
    t, a = _one(agent, rules=ErrorRules(expect_data=("look*",), backoff=0))
    assert (a.cls, a.kind) == ("tool", "empty_result")
    custom = ErrorRules(error_patterns=(r"^\[\]$",), backoff=0)
    assert _one(agent, rules=custom)[1].kind == "error_result"


@fd.tool
def book(flight: str):
    return "right"


def test_bad_arguments_and_unknown_tools_are_the_models_fault():
    def agent(q):
        return book(flight="UA1", seat="12A")  # no such argument

    t, a = _one(agent)
    assert (a.cls, a.kind) == ("tool_args", "invalid_args") and a.evidence.span == "tool:book"

    @fd.tool(name="dispatch")
    def dispatch(name):  # a framework's router answers an unknown tool with a message
        return f"Error: {name} is not a valid tool, try one of [book, lookup]."

    t, a = _one(lambda q: dispatch("fly"))
    assert (a.cls, a.kind) == ("tool_args", "unknown_tool")


@fd.llm
def chat(prompt):
    if prompt == "parse":
        raise OutputParserException("Could not parse LLM output: `I think the answer`")
    if prompt == "limit":
        raise RateLimitError("Error code: 429 - rate_limit_error")
    if prompt == "truncated":
        return {"content": "the answer is", "stop_reason": "max_tokens"}
    if prompt == "refuse":
        return {"content": "", "stop_reason": "refusal"}
    return "right"


def test_model_failures_refusals_and_truncation():
    t, a = _one(lambda q: chat("parse"))
    assert (a.cls, a.kind) == ("model", "unparseable") and t.error
    for prompt, kind in (("truncated", "max_tokens"), ("refuse", "refusal")):
        t, a = _one(lambda q, p=prompt: str(chat(p)))
        assert (a.cls, a.kind) == ("model", kind) and t.passed is False


def test_harness_errors_outside_any_span():
    def routing(q):
        chat("route me")
        return {"a": 1}[q]  # a KeyError in the agent's own glue

    t, a = _one(routing)
    assert (a.cls, a.kind) == ("harness", "exception") and a.evidence.span == "run"
    assert a.evidence.error_type == "KeyError"

    def loops(q):
        chat("again")
        raise GraphRecursionError("Recursion limit of 25 reached without hitting a stop condition.")

    assert _one(loops)[1].label == "harness/recursion_limit"


def test_quality_is_a_wrong_answer_with_no_error():
    t, a = _one(lambda q: "wrong")
    assert (a.cls, a.kind) == ("quality", "failed") and a.evidence.span == "scorer"
    assert _one(lambda q: "right")[1].cls is None


# -- infra: not the agent's, not counted, retried ------------------------------------------------------
def test_a_provider_rate_limit_is_infra_not_run_and_not_counted():
    t, a = _one(lambda q: chat("limit"), rules=ErrorRules(retries=0))
    assert (a.cls, a.kind) == ("infra", "rate_limit") and a.evidence.span == "llm:chat"
    assert t.passed is None and t.outcome["infra"] == "rate_limit" and t.outcome["unavailable"]
    r = RunResult({}, [t])
    assert r.scored == [] and r.infra == 1 and r.pass_rate == 0.0 and r.scores() == {}


def test_a_swallowed_provider_error_the_agent_never_got_past_is_infra_too():
    def agent(q):
        try:
            return chat("limit")
        except RateLimitError:
            return "Sorry, something went wrong."

    t, a = _one(agent, rules=ErrorRules(retries=0))
    assert a.infra and t.passed is None and not t.error  # never scored: the judge is not asked


def test_transient_infra_errors_are_retried_with_backoff(monkeypatch):
    waits = []
    monkeypatch.setattr("fiden.evals.runner.time.sleep", waits.append)
    calls = {"n": 0}

    @fd.llm(name="busy")
    def busy(prompt):
        calls["n"] += 1
        if calls["n"] <= 2:
            raise OverloadedError("Error code: 529 - overloaded_error")
        return "right"

    t, a = _one(lambda q: busy(q), rules=ErrorRules(retries=3, backoff=1.5))
    assert t.passed and a.cls is None and calls["n"] == 3 and waits == [1.5, 3.0]
    assert [r["kind"] for r in t.meta["infra_retries"]] == ["overloaded", "overloaded"]
    calls["n"] = -10
    t, a = _one(lambda q: busy(q), rules=ErrorRules(retries=2, backoff=0))
    assert a.infra and len(t.meta["infra_retries"]) == 2  # still failing: reported, not run
    assert breakdown([t])["retried"] == 2


def test_a_replay_miss_is_infra_and_is_not_retried(monkeypatch):
    monkeypatch.setattr("fiden.evals.runner.time.sleep", lambda s: pytest.fail("retried a replay miss"))

    @fd.tool(name="recorded")
    def recorded(q):
        raise ReplayMiss("recorded: no recorded call with these inputs")

    t, a = _one(lambda q: recorded(q))
    assert (a.cls, a.kind) == ("infra", "replay_miss") and "infra_retries" not in t.meta
    assert "unavailable" not in t.outcome  # kept in the result cache: the same recording misses again
    assert not attribution.rerun_worthy(t) and attribution.not_scored(t)


def test_a_scorer_that_raises_fails_the_output_unless_it_says_it_is_unavailable():
    """A SQL or JSON scorer that chokes on an output is scoring that output: a failure, never infra."""
    from fiden.errors import ScorerUnavailable

    def broken(case, out, t):
        raise RuntimeError("judge database is down")

    t, a = _one(lambda q: "right", scorer=broken)
    assert t.passed is False and t.outcome["score"] == 0.0 and t.outcome["scorer_raised"] and not a.infra
    assert "excluded" not in t.outcome and RunResult({}, [t]).scores() == {"c0": 0.0}

    def unavailable(case, out, t):
        raise ScorerUnavailable("judge database is down")

    t, a = _one(lambda q: "right", scorer=unavailable)
    assert t.outcome["excluded"] == "scorer_unavailable" and (a.cls, a.kind) == ("infra", "scorer")
    assert RunResult({}, [t]).scores() == {}


# -- the judge grounding check (an error the judge passed) ----------------------------------------------
def _sorry(q):
    try:
        return lookup("down")
    except ConnectionError:
        return "I couldn't load the order data right now. Please try again later."


def test_a_judged_pass_that_reports_a_tool_failure_is_an_ungrounded_pass():
    lenient = lambda c, out, t: True  # noqa: E731 - a judge that passes honest non-answers
    t, a = _one(_sorry, scorer=lenient)
    assert t.passed and (a.cls, a.kind) == ("quality", "ungrounded_pass") and a.ungrounded
    assert a.evidence.label == "tool/raised" and not a.findings[0].recovered
    assert breakdown([t])["ungrounded_passes"] == 1
    t, a = _one(_sorry, scorer=lenient, rules=ErrorRules(fail_ungrounded=True, backoff=0))
    assert t.passed is False and t.outcome["judged"]["passed"] and "ungrounded pass" in t.outcome["detail"]


def test_a_pass_after_a_replay_miss_that_says_it_could_not_load_is_infra_and_flagged():
    spans = [Span("s1", None, "get_games", "tool", error="no data recorded for this call", replay="miss"),
             Span("s2", None, "composer", "llm", output="x")]  # fmt: skip
    t = Trace("t", "run", output={"answer": "I couldn't load tonight's games.", "tools": ["no data"]},
              spans=spans, outcome={"passed": True, "score": 1.0})  # fmt: skip
    a = attribute(t)
    assert (a.cls, a.kind) == ("infra", "replay_miss") and a.ungrounded and a.evidence.span_id == "s1"
    t.output = {
        "answer": "The Knicks play at 7pm.",
        "tools": ["no data recorded"],
    }  # notes are not the answer
    assert not attribute(t).ungrounded
    assert not attribution.claims_failure("Here are the 3 games tonight.")


# -- reading errors as traces record them -------------------------------------------------------------------
@pytest.mark.parametrize(
    "text, kind, expected",
    [
        ("anthropic.RateLimitError: Error code: 429", "agent", ("infra", "rate_limit")),
        ("RateLimitError('Error code: 429')\n\nTraceback (most recent call last):\n  ...", "llm",
         ("infra", "rate_limit")),
        ("openai.APIConnectionError: Connection error.", "llm", ("infra", "network")),
        ("httpx.ReadTimeout: timed out", "llm", ("infra", "network")),
        ("InternalServerError: Error code: 500 - api_error", "llm", ("infra", "provider_error")),
        ("AuthenticationError: invalid x-api-key", "llm", ("infra", "auth")),
        ("litellm.ContextWindowExceededError: prompt is too long", "llm", ("harness", "context_overflow")),
        ("RuntimeError: claude -p failed: API Error: Haiku can't help with that", "llm", ("model", "refusal")),
        ("AgentParsingError: Error in code parsing: invalid", "component", ("model", "unparseable")),
        ("AgentMaxStepsError: Reached max steps.", "component", ("harness", "max_iterations")),
        ("MaxTurnsExceeded: Max turns (10) exceeded", "agent", ("harness", "max_iterations")),
        ("Arguments validation failed: 1 validation error for AskQuestionToolSchema", "tool",
         ("tool_args", "invalid_args")),
        ("InterpreterError: Code parsing failed on line 3 due to: SyntaxError", "tool", ("tool_args", "invalid_args")),
        ("ExecutionTimeoutError: Code execution exceeded the maximum execution time", "tool", ("tool", "timeout")),
        ("RateLimitError: search API quota", "tool", ("tool", "raised")),  # a tool's own API, not a model's
        ("httpx.ConnectError: [Errno 61] Connection refused", "tool", ("tool", "raised")),
        ("ConnectionRefusedError: [Errno 61] Connection refused", "run", ("infra", "network")),
        ("KeyError: 'route'", "run", ("harness", "exception")),
        # a tool that rejected the query the agent wrote: the agent's error, not the tool's outage
        ("OperationalError: no such column: salery", "tool", ("tool_args", "rejected_input")),
        ('sqlite3.OperationalError: near "SELEC": syntax error', "tool", ("tool_args", "rejected_input")),
        ('psycopg.errors.UndefinedColumn: column "salery" does not exist', "tool", ("tool_args", "rejected_input")),
        ("ProgrammingError: (1064, 'You have an error in your SQL')", "tool", ("tool_args", "rejected_input")),
        ("OperationalError: database is locked", "tool", ("tool", "raised")),  # the database's trouble
        ("OperationalError: unable to open database file", "tool", ("tool", "raised")),
    ],
)  # fmt: skip
def test_classify(text, kind, expected):
    assert classify(text, kind)[:2] == expected


def test_split_error():
    assert split_error("GraphRecursionError('Recursion limit of 25 reached')") == (
        "GraphRecursionError",
        "Recursion limit of 25 reached",
    )
    assert split_error("no data recorded for this call") == (None, "no data recorded for this call")
    assert split_error("Traceback (most recent call last):\n  File x\nKeyError: 'k'") == ("KeyError", "'k'")


def test_the_error_class_of_imported_otel_and_langsmith_traces():
    from fiden.tracing.importers import from_langsmith, from_otlp

    def attr(k, v):
        return {"key": k, "value": {"stringValue": v}}

    spans = [
        {"traceId": "t1", "spanId": "a", "name": "agent", "startTimeUnixNano": "1", "endTimeUnixNano": "9",
         "attributes": [attr("openinference.span.kind", "AGENT")], "status": {"code": 2, "message": "boom"}},
        {"traceId": "t1", "spanId": "b", "parentSpanId": "a", "name": "ChatAnthropic", "startTimeUnixNano": "2",
         "endTimeUnixNano": "3", "attributes": [attr("openinference.span.kind", "LLM")],
         "status": {"code": 2, "message": "Error code: 529"},
         "events": [{"name": "exception", "attributes": [attr("exception.type", "anthropic.OverloadedError"),
                                                          attr("exception.message", "Error code: 529")]}]},
    ]  # fmt: skip
    (t,) = from_otlp({"resourceSpans": [{"resource": {}, "scopeSpans": [{"spans": spans}]}]})
    llm = t.find(kind="llm")[0]
    assert llm.error_type == "anthropic.OverloadedError" and "error_type" not in llm.attrs
    a = attribute(t)
    assert (a.cls, a.kind) == ("infra", "overloaded") and a.evidence.span_id == "b"
    runs = [
        {"id": "r", "trace_id": "r", "name": "graph", "run_type": "chain", "start_time": 1, "end_time": 5,
         "error": "GraphRecursionError('Recursion limit of 25 reached without hitting a stop condition.')"},
        {"id": "s", "trace_id": "r", "parent_run_id": "r", "name": "search", "run_type": "tool", "start_time": 2,
         "end_time": 3, "outputs": {"output": "Error: search is not a valid tool, try one of [lookup]."}},
    ]  # fmt: skip
    (t,) = from_langsmith(runs)
    assert attribute(t).label == "harness/recursion_limit"
    assert attribute(t).findings[0].label == "tool_args/unknown_tool"


# -- the gate: infra noise never moves the verdict -------------------------------------------------------------
def _side(good: set[int], n: int = 30, infra: set[int] = frozenset(), kind: str = "limit") -> RunResult:
    """A scripted side: case i passes when i is in `good`; cases in `infra` hit a provider error."""

    def build(cfg):
        def target(q):
            if q in infra:
                return chat(kind)
            return "right" if q in good else "wrong"

        return target

    cases = [fd.Case(f"c{i}", {"q": i}) for i in range(n)]
    return evaluate(build, {}, cases, lambda c, out, t: out == "right", errors=ErrorRules(retries=0))


def test_infra_noise_on_the_candidates_side_counts_against_it_never_for_it():
    cases = [fd.Case(f"c{i}", {"q": i}) for i in range(30)]
    base = _side(set(range(10)))
    better = set(range(25))
    clean = gate(base, _side(better), cases)
    # two runs hit a rate limit on the candidate's side: case 3, which the base passes, is a loss for
    # it; case 27, which the base fails, is a tie (the candidate can't do worse than the bottom)
    noisy = gate(base, _side(better, infra={3, 27}), cases)
    assert clean.verdict == noisy.verdict == "ACCEPTED"
    check = {c.name: c for c in noisy.checks}
    assert (
        check["infra noise"].passed and "candidate 7% (2 of 30: rate_limit 2)" in check["infra noise"].detail
    )
    assert "counted as a loss" in check["infra noise"].detail
    assert (
        check["all test cases scored"].passed and "counted as losses" in check["all test cases scored"].detail
    )
    assert noisy.primary.n == 30 and noisy.primary.losses == 1 and noisy.primary.wins == clean.primary.wins
    assert noisy.errors["candidate"]["classes"]["infra"] == 2
    # a candidate no better than the base is not helped by noise either (one loss is not shown worse)
    same_noisy = gate(base, _side(set(range(10)), infra={0, 20}), cases)
    assert not same_noisy.accepted and same_noisy.verdict == "INCONCLUSIVE"
    assert same_noisy.primary.losses == 1 and same_noisy.primary.wins == 0


def test_infra_noise_on_the_base_side_leaves_the_case_out_of_both():
    cases = [fd.Case(f"c{i}", {"q": i}) for i in range(30)]
    r = gate(_side(set(range(10)), infra={5, 25}), _side(set(range(25))), cases)
    check = {c.name: c for c in r.checks}
    assert (
        r.primary.n == 28
        and r.verdict == "ACCEPTED"
        and "left out of both" in check["all test cases scored"].detail
    )
    assert {row["case"] for row in r.cases if row["base"] is None} == {"c5", "c25"}


def test_the_candidate_is_not_rewarded_for_infra_noise_on_cases_it_would_fail():
    """Dropping a noisy case would let a candidate drop exactly the cases it breaks: they are its losses."""
    cases = [fd.Case(f"c{i}", {"q": i}) for i in range(30)]
    base = _side(set(range(12)))
    cand = _side(set(range(10)), infra={10, 11})  # the two cases it would lose hit a rate limit instead
    r = gate(base, cand, cases)
    assert r.primary.n == 30 and r.primary.losses == 2 and r.primary.delta < 0 and not r.accepted


def test_too_much_infra_noise_is_inconclusive():
    cases = [fd.Case(f"c{i}", {"q": i}) for i in range(30)]
    base = _side(set(range(10)))
    cand = _side(set(range(25)), infra=set(range(20, 25)))  # 5 of 30: above the 10% floor
    r = gate(base, cand, cases)
    check = {c.name: c for c in r.checks}
    assert r.verdict == "INCONCLUSIVE" and r.inconclusive and not check["infra noise"].passed
    assert "infra noise" in r.reason and "candidate 17% (5 of 30" in r.reason
    assert gate(base, cand, cases, GatePolicy(max_infra_rate=0.2)).verdict == "ACCEPTED"


def test_a_spent_budget_is_not_noise():
    """Runs a budget stopped are left unscored, never dropped: rerunning finishes them."""
    from fiden.errors import Unavailable

    cases = [fd.Case(f"c{i}", {"q": i}) for i in range(30)]

    def build(cfg):
        def target(q):
            if q == 29:
                raise Unavailable("budget: llm_calls 100 reached")
            return "right"

        return target

    cand = evaluate(build, {}, cases, lambda c, out, t: out == "right")
    r = gate(_side(set(range(10))), cand, cases)
    assert r.verdict == "INCONCLUSIVE" and "all test cases scored" in r.reason


# -- surfaces ---------------------------------------------------------------------------------------------------------
def test_breakdown_lines_are_terse_and_aligned():
    traces = _run(lambda q: str(lookup(q)), ["down", "down", "slow", "ok", "missing"]).traces
    b = breakdown(traces)
    assert b["classes"] == {"ok": 1, "tool": 4} and b["kinds"]["tool"] == {
        "raised": 2,
        "timeout": 1,
        "error_result": 1,
    }
    assert b["failures"] == 4 and b["tool_outage_failures"] == 3
    out = attribution.lines(b)
    assert out == [
        "tool          4  80%  raised 2, timeout 1, error_result 1",
        "seen          4       errors in the runs: tool 4 (0 recovered)",
        "outages       3  75%  of failures: a tool raised or timed out",
    ]


def test_clusters_never_mix_error_classes():
    from fiden.cluster import cluster_failures

    traces = _run(lambda q: "wrong" if q == "w" else str(lookup(q)), ["down", "down", "w", "w"]).traces
    clusters = cluster_failures(traces)
    assert sorted(c.error_class for c in clusters) == ["quality", "tool"]
    tool = next(c for c in clusters if c.error_class == "tool")
    assert tool.size == 2 and tool.to_dict()["error_class"] == "tool"


def test_infra_runs_are_left_out_of_failure_clusters():
    from fiden.cluster import cluster_failures

    traces = _run(
        lambda q: "wrong" if q == "w" else chat(q), ["limit", "w"], rules=ErrorRules(retries=0)
    ).traces
    clusters = cluster_failures(traces)
    assert [c.size for c in clusters] == [1] and clusters[0].error_class == "quality"


def test_settings_errors_section(tmp_path):
    from fiden import settings

    (tmp_path / "fiden.toml").write_text(
        '[errors]\nerror_patterns = ["no data recorded"]\nexpect_data = ["search_*"]\nfail_ungrounded = true\n'
        "retries = 1\n"
    )
    st = settings.load(tmp_path)
    assert st.errors == ErrorRules(("no data recorded",), ("search_*",), (), True, 1)
    assert st.errors.version and ErrorRules().version is None
    (tmp_path / "fiden.toml").write_text("[errors]\nretry = 1\n")
    with pytest.raises(ValueError, match="unknown keys"):
        settings.load(tmp_path)
    (tmp_path / "fiden.toml").write_text('[errors]\nerror_patterns = ["("]\n')
    with pytest.raises(ValueError, match="bad pattern"):
        settings.load(tmp_path)


def test_attribution_is_kept_with_the_run_and_survives_a_round_trip():
    t, a = _one(lambda q: lookup("down"))
    stored = t.outcome["attribution"]
    assert stored["class"] == "tool" and stored["evidence"]["span"] == "tool:lookup"
    again = Trace.from_dict(json.loads(json.dumps(t.to_dict())))
    assert attribute(again).to_dict() == a.to_dict()
    assert attribution.Attribution.from_dict(stored).to_dict() == stored


# -- the typed span fields attribution reads ---------------------------------------------------------------
def test_typed_span_fields_are_set_in_one_place_and_old_traces_are_lifted():
    old = {"span_id": "s", "parent_id": None, "name": "chat", "kind": "llm", "error": "boom",
           "attrs": {"model": "m1", "usage": {"input_tokens": 3}, "status": "Success", "error_type": "x.Boom",
                     "finish_reason": "length", "temperature": 0}}  # fmt: skip
    s = Span.from_dict(old)  # stored before the fields existed
    assert (s.model, s.usage, s.status, s.error_type, s.finish_reason) == (
        "m1", {"input_tokens": 3}, "ok", "x.Boom", "length")  # fmt: skip
    assert s.attrs == {"temperature": 0}
    assert Span.from_dict(s.to_dict()).to_dict() == s.to_dict()
    bare = Span("b", None, "t", "tool").to_dict()
    assert not {"model", "usage", "status", "error_type", "finish_reason"} & bare.keys()  # unset: not stored
    s.set({"model": "m2", "seed": 1})  # a field already set keeps its value
    assert s.model == "m1" and s.attrs["seed"] == 1


def test_the_tracer_keeps_the_exceptions_module_qualified_type():
    t, a = _one(lambda q: chat("limit"), rules=ErrorRules(retries=0))
    (llm,) = t.find(kind="llm")
    assert llm.error_type.endswith(".RateLimitError")  # its module named: a provider's would read anthropic.…
    assert (
        a.evidence.error_type == llm.error_type and a.evidence.message == "Error code: 429 - rate_limit_error"
    )
    t, _ = _one(lambda q: book(flight="UA1", seat="12A"))
    assert t.find(kind="tool")[0].error_type == "TypeError"  # builtins: the bare name


def test_an_errors_origin_is_named_by_its_system_graph_component():
    @fd.agent(name="searcher")
    def searcher(q):
        fd.record("tool", "web_search", {"q": q}, None, error="ConnectionError: search backend down")
        return "wrong"

    t, a = _one(searcher)
    assert a.evidence.component == "searcher/web_search"  # the node `fiden graph` shows, in every run
    assert "at tool:web_search [" in a.line() and "] in searcher/web_search:" in a.line()
    assert attribution.Finding.from_dict(a.evidence.to_dict()) == a.evidence


def test_the_memo_never_hands_one_trace_anothers_attribution():
    # a freed trace's id() is reused by the next one of its size: the memo must not answer for the new trace
    import gc

    def tool_fail(tid):
        return Trace(tid, "run", case_id=tid, spans=[Span("s", None, "lookup", "tool", error="TimeoutError: slow")],
                     outcome={"passed": False, "detail": "x"})  # fmt: skip

    def parse_fail(tid):
        return Trace(tid, "run", case_id=tid, spans=[Span("s", None, "Step 1", "component", error="AgentParsingError: x")],
                     outcome={"passed": False, "detail": "x"})  # fmt: skip

    want = attribute(parse_fail("f1")).cls
    assert attribute(tool_fail("f1")).cls != want
    for _ in range(200):  # CPython hands a freed object's address to the next allocation of its size
        old = tool_fail("f1")
        attribution.of(old)
        old_id = id(old)
        del old
        gc.collect()
        new = parse_fail("f1")
        if id(new) == old_id:
            break
    assert attribution.of(new).cls == want

    # and a span's error edited in place, the span count unchanged, is seen
    t = parse_fail("f2")
    assert attribution.of(t).cls == want
    t.spans[0].kind, t.spans[0].name, t.spans[0].error = "tool", "lookup", "TimeoutError: slow"
    assert attribution.of(t).cls == attribute(t).cls != want


def test_a_tool_rejecting_the_agents_query_is_not_counted_as_an_outage():
    import sqlite3

    db = sqlite3.connect(":memory:", check_same_thread=False)
    db.execute("CREATE TABLE employees (salary INT)")

    @fd.tool
    def execute(sql: str):
        return db.execute(sql).fetchall()

    def agent(q):
        return execute("SELECT AVG(salery) FROM employees")  # the model's typo

    res = evaluate(lambda c: agent, {}, [fd.Case("c1", {"q": "avg?"})], lambda c, o, t: True)
    b = breakdown(res.traces)
    assert b["classes"] == {"tool_args": 1} and b["kinds"]["tool_args"] == {"rejected_input": 1}
    assert b["tool_outage_failures"] == 0  # was "outages 1 100% of failures: a tool raised or timed out"
    assert not any(line.startswith("outages") for line in attribution.lines(b))
