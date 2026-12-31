"""Which runs may leave the gate's comparison (fiden.evals.exclusion): only typed causes, and a case
kept out on the candidate's side only is its loss. The review-3 cases (N1), end to end."""

import json

import pytest

import fiden as fd
from fiden.actions import run_gate
from fiden.errors import ScorerUnavailable
from fiden.evals import exclusion
from fiden.evals.gate import GatePolicy, gate
from fiden.evals.runner import evaluate
from fiden.tracing.span import Span, Trace


class RateLimitError(Exception):  # named like a provider's own (none is imported)
    pass


@fd.llm(name="model")
def model(prompt):
    if prompt == "limit":
        raise RateLimitError("Error code: 429 - rate_limit_error")
    return "ok"


def _project(tmp_path, mode, guards=()):
    """The base passes c0..c19. The candidate fixes c20..c27 and breaks c0..c3 (truth: 8 wins, 4
    losses, sign p = 0.19: REJECTED) in the way `mode` says."""

    def build(config):
        def agent(i: int) -> str:
            if i >= 1000:
                return "ok"  # guard cases: fine on both sides
            if not config["new"]:
                return "ok" if i < 20 else "bad"
            if i < 4:
                if mode == "scorer":
                    return "not json {"  # output the scorer chokes on
                if mode == "raise429":
                    raise RuntimeError("upstream said: Error code: 429 slow down")  # untyped: a crash
                return "bad"
            return "ok" if i < 28 else "bad"

        return agent

    def scorer(case, output, trace=None):
        if output.startswith("not json"):
            json.loads(output)  # like executing invalid SQL or parsing JSON
        return output == "ok"

    cases = [fd.Case(f"c{i}", {"i": i}) for i in range(40)]
    return fd.Project("p", build, {"new": False}, cases, scorer, fd.SearchSpace([fd.Param("new", [False, True])]),
                      fractions=(0.0, 0.0, 1.0), workdir=str(tmp_path / mode / ".fiden"), code_version="v1",
                      case_text=None, guards=list(guards))  # fmt: skip


@pytest.mark.parametrize("mode", ["honest", "scorer", "raise429"])
def test_n1_eight_better_four_broken_is_not_accepted_however_it_breaks(tmp_path, monkeypatch, mode):
    waits: list[float] = []  # the retries' backoff, on a stand-in clock (4 minutes of real sleep otherwise)
    monkeypatch.setattr("fiden.concurrency.backoff_sleep", waits.append)
    run = run_gate(_project(tmp_path, mode), {"new": True}, early_stop="off")
    p = run.result.primary
    # too many groups worse to accept, too few to show it worse: the same verdict whichever way it broke
    assert run.verdict == "INCONCLUSIVE" and run.result.undecided and (p.wins, p.losses, p.n) == (8, 4, 40)
    check = {c.name: c for c in run.checks}
    assert check["all test cases scored"].passed and check["infra noise"].passed
    assert "no run hit an infra error" in check["infra noise"].detail
    # a "429" in an untyped exception reads as a rate limit, so each of the 4 broken cases is made again
    # before it counts as the crash it is: 2 in-place retries (2 s, 4 s) per attempt of the schedule's 5
    # (which waits 2, 4, 8 and 16 s between them); an honest failure or a scorer error waits for nothing
    retried = [2.0, 4.0] * 5 * 4 + [2.0, 4.0, 8.0, 16.0] * 4
    assert sorted(waits) == (sorted(retried) if mode == "raise429" else [])


def test_n1b_a_big_guard_suite_does_not_dilute_the_test_split(tmp_path):
    """40 test cases and a 200-case guard: the candidate breaks 16 of the 20 cases the base passes (the
    scorer raises on them) and fixes 8. Truth: 8 wins, 16 losses."""

    def build(config):
        def agent(i: int) -> str:
            if i >= 1000:
                return "ok"
            if not config["new"]:
                return "ok" if i < 20 else "bad"
            if i < 16:
                return "not json {"
            return "ok" if i < 28 else "bad"

        return agent

    def scorer(case, output, trace=None):
        if output.startswith("not json"):
            json.loads(output)
        return output == "ok"

    cases = [fd.Case(f"c{i}", {"i": i}) for i in range(40)]
    guard = fd.Suite("safety", [fd.Case(f"g{i}", {"i": 1000 + i}) for i in range(200)], scorer)
    p = fd.Project("p", build, {"new": False}, cases, scorer, fd.SearchSpace([fd.Param("new", [False, True])]),
                   fractions=(0.0, 0.0, 1.0), workdir=str(tmp_path / ".fiden"), code_version="v1", case_text=None,
                   guards=[guard])  # fmt: skip
    run = run_gate(p, {"new": True}, early_stop="off")
    assert (run.result.primary.wins, run.result.primary.losses) == (8, 16)
    # 16 worse / 8 better is one-sided sign-test p=0.076: not shown worse, and no gain to look for
    assert run.verdict == "INCONCLUSIVE" and "it shows no gain" in run.result.undecided["next_step"]


def _side(good: set[int], limited: set[int] = frozenset(), n: int = 40, prefix: str = "c"):
    """Case i passes when in `good`; cases in `limited` hit a provider's typed rate limit."""

    def build(cfg):
        def target(q):
            return model("limit") if q in limited else ("right" if q in good else "wrong")

        return target

    cases = [fd.Case(f"{prefix}{i}", {"q": i}) for i in range(n)]
    return evaluate(
        build, {}, cases, lambda c, out, t: out == "right", errors=fd.ErrorRules(retries=0)
    ), cases


def test_the_infra_rate_is_per_suite_with_guards_included():
    """A typed exclusion on 5 of 40 test cases (12%) is too many, however big a clean guard is."""
    base, cases = _side(set(range(10)))
    cand, _ = _side(set(range(30)), limited=set(range(30, 35)))
    g_base, g_cases = _side(set(range(200)), n=200, prefix="g")
    g_cand, _ = _side(set(range(200)), n=200, prefix="g")
    r = gate(base, cand, cases, guards={"safety": (g_base, g_cand, g_cases)})
    check = {c.name: c for c in r.checks}
    assert r.verdict == "INCONCLUSIVE" and not check["infra noise"].passed
    assert "candidate 12% (5 of 40: rate_limit 5)" in check["infra noise"].detail
    # and a guard is held to the limit on its own cases too
    g_bad, _ = _side(set(range(200)), limited=set(range(25)), n=200, prefix="g")
    clean, _ = _side(set(range(30)))
    r = gate(base, clean, cases, guards={"safety": (g_base, g_bad, g_cases)})
    detail = {c.name: c for c in r.checks}["infra noise"].detail
    assert r.verdict == "INCONCLUSIVE" and "guard safety: candidate 12% (25 of 200: rate_limit 25)" in detail
    assert r.guards["safety"].losses == 25  # and those guard cases are its losses
    assert GatePolicy().max_infra_rate == 0.1


def test_only_typed_causes_exclude_a_run():
    def spans(*s):
        return Trace("t", "run", case_id="c", spans=list(s))

    typed = Span("a", None, "chat", "llm", error="RateLimitError: 429", error_type="anthropic.RateLimitError")
    assert exclusion.run_cause(spans(typed)) == "provider"
    # the same message without the type, or the type outside a model call, is not a cause
    assert exclusion.run_cause(spans(Span("a", None, "chat", "llm", error="RuntimeError: 429 rate limit",
                                          error_type="RuntimeError"))) is None  # fmt: skip
    assert exclusion.run_cause(spans(Span("a", None, "search", "tool", error="RateLimitError: quota",
                                          error_type="search.RateLimitError"))) is None  # fmt: skip
    # a later call of the same model that worked: the run got past it
    assert exclusion.run_cause(spans(typed, Span("b", None, "chat", "llm", output="x"))) is None
    assert exclusion.run_cause(spans(Span("a", None, "get", "tool", replay="miss"))) == "replay_miss"


def test_a_scorer_unavailable_on_one_side_is_that_sides_exclusion():
    cases = [fd.Case(f"c{i}", {"q": i}) for i in range(30)]

    def run(down: set[int], good: set[int]):
        def scorer(case, out, t):
            if int(case.id[1:]) in down:
                raise ScorerUnavailable("the judge's provider is down")
            return out == "right"

        return evaluate(lambda cfg: lambda q: "right" if q in good else "wrong", {}, cases, scorer)

    base = run(set(), set(range(10)))
    r = gate(base, run({0, 1}, set(range(25))), cases)  # c0, c1: the base passes them
    assert r.primary.losses == 2 and r.primary.n == 30
    r = gate(run({0, 1}, set(range(10))), run(set(), set(range(25))), cases)
    assert r.primary.losses == 0 and r.primary.n == 28
