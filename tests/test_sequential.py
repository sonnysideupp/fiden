"""Stopping the gate early (fiden.evals.sequential): the exact mode never changes a verdict, the
sequential mode keeps the false-accept rate at alpha, and both are what `fiden gate` runs."""

import math
import random
import sys
from pathlib import Path

import pytest

import fiden as fd
from fiden.evals.gate import GatePolicy, gate
from fiden.evals.runner import RunResult
from fiden.evals.sequential import GroupSequential, fixed_rule, obrien_fleming, sign_boundaries
from fiden.evals.stats import bootstrap_interval, paired_compare, sequential_decision, sign_test_greater
from fiden.tracing.span import Trace

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import sequential_sim as sim  # noqa: E402

POLICY = GatePolicy()


def _null_crossing(increments, times, alpha, sims=20_000, seed=1) -> float:
    """Monte Carlo: how often wins under the null (each disagreeing group a fair coin) reach a boundary."""
    bounds, _ = sign_boundaries(increments, times, alpha)
    rng, hit = random.Random(seed), 0
    for _ in range(sims):
        w = 0
        for inc, c in zip(increments, bounds, strict=True):
            w += sum(rng.random() < 0.5 for _ in range(inc))
            if w >= c:
                hit += 1
                break
    return hit / sims


def test_spending_is_obrien_fleming_and_ends_at_alpha():
    assert obrien_fleming(0, 0.05) == 0 and obrien_fleming(1, 0.05) == 0.05
    spent = [obrien_fleming(t / 10, 0.05) for t in range(1, 11)]
    assert spent == sorted(spent) and spent[0] < 1e-6 and abs(spent[-1] - 0.05) < 1e-12


def test_one_look_is_the_fixed_sign_test():
    """At a single, final look the boundary is the fixed one-sided sign test's critical count."""
    for n in (5, 6, 10, 20, 37):
        (c,), crossed = sign_boundaries([n], [1.0], 0.05)
        assert sign_test_greater(c, n - c) <= 0.05 < sign_test_greater(c - 1, n - c + 1)
        assert abs(crossed - sign_test_greater(c, n - c)) < 1e-12


@pytest.mark.parametrize("increments", [[3, 3, 3, 3, 3], [1, 4, 0, 6, 2, 9], [8, 8, 8, 8]])
def test_the_boundaries_keep_the_null_crossing_chance_at_alpha(increments):
    times = [(i + 1) / len(increments) for i in range(len(increments))]
    bounds, crossed = sign_boundaries(increments, times, 0.05)
    assert crossed <= 0.05 + 1e-12  # exact, by construction
    assert _null_crossing(increments, times, 0.05) <= 0.05 + 3 * math.sqrt(0.05 * 0.95 / 20_000)
    # the last boundary is never below the fixed test's on all the disagreeing groups
    n = sum(increments)
    (fixed,), _ = sign_boundaries([n], [1.0], 0.05)
    assert bounds[-1] >= fixed


def test_bootstrap_bounds_never_drop_when_a_difference_rises():
    """What the exact early stop rests on: the resampled positions do not depend on the values."""
    rng = random.Random(3)
    for _ in range(80):
        n = rng.choice([2, 7, 19, 30])
        d = [rng.choice([-1, -0.5, 0, 0.5, 1]) for _ in range(n)]
        lo, hi = bootstrap_interval(d)
        i = rng.randrange(n)
        up = list(d)
        up[i] = min(1.0, up[i] + rng.choice([0.5, 1.0]))
        lo2, hi2 = bootstrap_interval(up)
        assert lo2 >= lo and hi2 >= hi


def test_bootstrap_is_the_one_paired_compare_uses():
    rng = random.Random(5)
    b = {f"c{i}": rng.random() for i in range(23)}
    c = {f"c{i}": rng.random() for i in range(23)}
    r = paired_compare(b, c)
    d = [c[k] - b[k] for k in sorted(b)]
    assert (r.ci_low, r.ci_high) == bootstrap_interval(d)


def _gate_test_checks(base, cand, groups):
    cases = [fd.Case(cid, {}, meta={"group": groups[cid]}) for cid in base]
    traces = {
        side: RunResult({}, [Trace(f"{side}{k}", "run", case_id=k, outcome={"score": v, "passed": v >= 1})
                             for k, v in scores.items()])
        for side, scores in (("b", base), ("c", cand))
    }  # fmt: skip
    r = gate(traces["b"], traces["c"], cases, POLICY)
    return all(c.passed for c in r.checks if c.name in ("test improvement", "few regressions"))


def test_fixed_rule_is_the_gates_own_test_checks():
    for seed in range(80):
        s = sim.Scenario(
            "x", random.Random(seed).choice([6, 12, 25]), effect=random.Random(seed).random() * 0.7
        )
        base, cand, groups = sim._data(s, seed)
        assert fixed_rule(base, cand, groups, POLICY) == _gate_test_checks(base, cand, groups)


@pytest.mark.parametrize("effect,harm", [(0.0, 0.0), (0.3, 0.0), (0.7, 0.0), (0.3, 0.3), (0.0, 0.5)])
def test_exact_early_stopping_gives_the_fixed_gates_verdict_every_time(effect, harm):
    for seed in range(60):
        s = sim.Scenario("x", 25, effect=effect, harm=harm)
        base, cand, groups = sim._data(s, seed)
        accepted, _ = sim._early("exact", base, cand, groups, POLICY, seed, 4)
        assert accepted == fixed_rule(base, cand, groups, POLICY), seed


def test_sequential_a_a_false_accepts_stay_at_alpha():
    """A/A: the candidate is the base config. The pinned run of scripts/sequential_sim.py (10,000 gates
    per size, in docs/guides/fast-gates.md) is the real check; this is a quick one that keeps it honest."""
    s = sim.Scenario("aa", 20)
    accepts = sum(sim._early("sequential", *sim._data(s, i), POLICY, i, 4)[0] for i in range(600))
    assert accepts / 600 <= 0.05


def test_a_clear_improvement_stops_early_and_a_clearly_worse_one_too():
    s = sim.Scenario("big", 37, effect=0.8)
    stops = [sim._early("sequential", *sim._data(s, i), POLICY, i, 4) for i in range(40)]
    assert sum(a for a, _ in stops) >= 38 and sum(n for _, n in stops) / 40 < 37 * 0.6
    worse = sim.Scenario("worse", 37, harm=0.8)
    stops = [sim._early("sequential", *sim._data(worse, i), POLICY, i, 4) for i in range(40)]
    assert not any(a for a, _ in stops) and sum(n for _, n in stops) / 40 < 37 * 0.6


def test_the_order_is_random_but_fixed_by_the_seed():
    base = {f"c{i}": 0.0 for i in range(20)}
    groups = {k: k for k in base}
    a = GroupSequential(base, groups, POLICY, seed=1).state.order
    assert a == GroupSequential(base, groups, POLICY, seed=1).state.order
    assert a != GroupSequential(base, groups, POLICY, seed=2).state.order and a != sorted(a)


def test_a_score_outside_the_declared_scale_is_an_error_not_a_guess():
    """Best and worst completions need the score range: the scorer's declared scale ([0, 1] by
    default). A score outside it would make them wrong, so it raises instead of deciding."""
    from fiden.evals.scoring import ScaleError

    base = {f"c{i}": 0.0 for i in range(12)}
    g = GroupSequential(base, {k: k for k in base}, POLICY, mode="sequential", batch=4)
    first = g.batches()[0]
    with pytest.raises(ScaleError, match="outside the scorer's scale"):
        g.look(dict.fromkeys(first, 5.0))
    wide = GroupSequential(base, {k: k for k in base}, POLICY, mode="exact", batch=4, scale=(0.0, 5.0))
    assert wide.look(dict.fromkeys(wide.batches()[0], 5.0)) is None  # in scale: a look like any other


def test_the_e_process_needs_the_score_scale():
    with pytest.raises(ValueError, match="score scale"):
        sequential_decision([5.0, 6.0], 0.05)
    assert sequential_decision([5.0, 6.0] * 10, 0.05, scale=10.0) == "win"
