"""Spending less must not change the answer: these check the cost savers are safe as well as cheap."""

import random

import pytest

import proofloop as pl
from proofloop.evals import exact_match
from proofloop.evals.stats import sequential_decision
from proofloop.evals.verdicts import cache_verdicts
from proofloop.optimize import Candidate, Optimizer, Param, SearchSpace, SweepProposer


def _first_decision(diffs):
    for t in range(1, len(diffs) + 1):
        if d := sequential_decision(diffs[:t]):
            return d, t
    return None, len(diffs)


def test_sequential_decision_is_valid_under_repeated_looks():
    rng = random.Random(0)
    wrong = 0
    for _ in range(200):  # no real difference; look after every group
        diffs = [rng.choice([-1.0, 0.0, 0.0, 1.0]) for _ in range(80)]
        wrong += _first_decision(diffs)[0] is not None
    assert wrong / 200 <= 0.05


def test_sequential_decision_stops_fast_on_clear_differences():
    assert _first_decision([-1.0] * 30) == ("loss", 8)
    assert _first_decision([1.0, 0.0] * 30)[0] == "win"
    assert sequential_decision([0.0] * 500) is None  # ties carry no evidence


def test_cached_verdicts_skip_the_judge_and_invalidate_on_version(tmp_path):
    calls = []

    def judge(case, output, trace):
        calls.append(output)
        if output == "boom":
            raise RuntimeError("judge down")
        return output == case.expected

    case = pl.Case("c", {"q": "x"}, expected="yes")
    scorer = cache_verdicts(judge, path=tmp_path / "v.sqlite", version="v1")
    assert scorer(case, "yes").passed and scorer(case, "yes").passed and not scorer(case, "no").passed
    assert calls == ["yes", "no"]
    assert scorer(case, "  yes\n").passed and calls == ["yes", "no"]  # whitespace-only difference
    assert scorer.verdict_stats()["hits"] == 2
    assert scorer.verdict_stats() == {"hits": 2, "misses": 2}
    for _ in range(2):  # a failed judgement is never stored
        with pytest.raises(RuntimeError):
            scorer(case, "boom")
    assert calls.count("boom") == 2
    other = cache_verdicts(judge, path=tmp_path / "v.sqlite", version="v2")  # rubric changed
    other(case, "yes")
    assert calls.count("yes") == 2
    assert cache_verdicts(judge, path=tmp_path / "v.sqlite", version="v1")(case, "yes").passed
    assert calls.count("yes") == 2  # persisted across instances


def _project(tmp_path, scorer=exact_match, n=80):
    """`fix` solves the hard half of the cases; `noise` changes nothing; `break` fails everything."""
    cases = [pl.Case(f"c{i}", {"i": i, "q": f"case {i} " + "w" * i}, expected=i) for i in range(n)]

    def build(cfg):
        def run(i, q):
            if cfg["mode"] == "break":
                return -1
            return i if (i % 2 == 0 or cfg["mode"] == "fix") else -1

        return run

    return pl.Project(
        "savings",
        build,
        {"mode": "base"},
        cases,
        scorer,
        SearchSpace([Param("mode", ["base", "noise", "break", "fix"])]),
        code_version="t",
        workdir=str(tmp_path),
    )


def test_clear_losers_stop_early_and_the_right_change_still_wins(tmp_path):
    p = _project(tmp_path)
    opt = Optimizer(p, [SweepProposer()], rounds=2, verbose=False)
    report = opt.run()
    assert report.best_config == {"mode": "fix"} and report.gate.accepted
    broke = next(e for e in report.history if e.config == {"mode": "break"})
    assert broke.pruned and len(broke.result.traces) < len(report.train_ids)
    best = next(e for e in report.history if e.config == {"mode": "fix"})
    assert not best.val.partial and len(best.val.traces) == len(report.val_ids)  # finished once it won
    assert report.cost["runs"] < report.cost["exhaustive_runs"]


def test_settled_passes_are_skipped_but_failures_never_are(tmp_path):
    p = _project(tmp_path)
    opt = Optimizer(p, [SweepProposer()], rounds=1, verbose=False, settle_after=2, audit_share=0.0)
    train = p.splits().train
    for mode in ("base", "noise"):
        opt._observe(opt.run_suite(p.primary, {"mode": mode}, train))
    passing = {c.id for c in train if c.inputs["i"] % 2 == 0}
    assert {c.id for c in train if opt.settled(c.id) is not None} == passing
    cand = Candidate({"mode": "fix"}, "test")
    res, pruned = opt.race(cand, train, opt.run_suite(p.primary, {"mode": "base"}, train))
    assert {t.case_id for t in res.traces} == {c.id for c in train} - passing
    assert res.mean == 1.0 and set(res.imputed) == passing


def test_verdicts_are_reused_across_searches(tmp_path):
    calls = []

    def judge(case, output, trace):
        calls.append(case.id)
        return output == case.expected

    scorer = cache_verdicts(judge, version="t")
    first = Optimizer(_project(tmp_path, scorer), [SweepProposer()], rounds=2, verbose=False, cache=False)
    first.run()
    n = len(calls)
    second = Optimizer(_project(tmp_path, scorer), [SweepProposer()], rounds=2, verbose=False, cache=False)
    report = second.run()
    assert len(calls) == n and second.judged == 0 and second.verdict_hits > 0
    assert report.best_config == {"mode": "fix"}
