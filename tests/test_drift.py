"""The drift test's statistics (fiden.drift, fiden.evals.sequential.rate_cs, stats.clopper_pearson): exact
intervals, a confidence sequence that holds at every look, family-wise alpha, and the simulation script."""

import math
import random

import pytest
from scripts_support import SCRIPTS, script

from fiden.drift import (
    DriftPolicy,
    Observation,
    Tracker,
    compare,
    counts,
    evaluate,
    group_alpha,
    new_epoch,
    slot_share,
)
from fiden.evals.sequential import log_mixture, prior_around, rate_cs
from fiden.evals.stats import betainc, clopper_pearson

sim = script("drift_sim")


def test_incomplete_beta_and_clopper_pearson_match_known_values():
    assert betainc(2, 3, 0.4) == pytest.approx(0.5248, abs=1e-9)
    assert betainc(0.5, 0.5, 0.5) == pytest.approx(0.5, abs=1e-12)
    lo, hi = clopper_pearson(5, 20, 0.05)
    assert lo == pytest.approx(0.0866, abs=1e-4) and hi == pytest.approx(0.4910, abs=1e-4)
    assert clopper_pearson(0, 100, 0.05) == (0.0, pytest.approx(0.0362, abs=1e-4))
    assert clopper_pearson(100, 100, 0.05)[1] == 1.0


def test_clopper_pearson_covers_at_least_its_level():
    rng = random.Random(1)
    for p in (0.02, 0.3, 0.9):
        miss = 0
        for _ in range(2000):
            x = sum(rng.random() < p for _ in range(60))
            lo, hi = clopper_pearson(x, 60, 0.1)
            miss += not lo <= p <= hi
        assert miss / 2000 <= 0.1 + 3 * math.sqrt(0.09 / 2000)


def test_the_confidence_sequence_holds_at_every_look_at_once():
    """Looking after every observation, the true rate leaves the sequence at most alpha of the time; a
    fixed-n 95% interval re-checked the same way leaves far more often."""
    rng = random.Random(7)
    alpha, sims, n, p = 0.05, 400, 600, 0.7
    cs_miss = fixed_miss = 0
    for _ in range(sims):
        s = 0
        bad_cs = bad_fixed = False
        for i in range(1, n + 1):
            s += rng.random() < p
            if i % 10:
                continue
            c = rate_cs(s, i, alpha)
            bad_cs |= not c.low <= p <= c.high
            ph = s / i
            half = 1.96 * math.sqrt(ph * (1 - ph) / i)
            bad_fixed |= not ph - half <= p <= ph + half
        cs_miss += bad_cs
        fixed_miss += bad_fixed
    assert cs_miss / sims <= alpha
    assert fixed_miss / sims > 2 * alpha


def test_the_sequence_is_the_set_where_the_mixture_stays_under_one_over_alpha():
    c = rate_cs(40, 50, 0.05, (2.0, 2.0))
    level = math.log(1 / 0.05)
    assert log_mixture(40, 50, c.low, (2.0, 2.0)) == pytest.approx(level, abs=1e-6)
    assert log_mixture(40, 50, c.high, (2.0, 2.0)) == pytest.approx(level, abs=1e-6)
    assert log_mixture(40, 50, 0.8, (2.0, 2.0)) < level
    assert rate_cs(0, 100, 0.05).low == 0.0 and rate_cs(100, 100, 0.05).high == 1.0
    a, b = prior_around(0.9)
    assert a / (a + b) == pytest.approx(0.9, abs=0.01) and min(a, b) >= 0.5


def test_compare_needs_both_samples_and_a_real_change():
    pol = DriftPolicy(min_samples=50, min_effect=0.02)
    assert compare("p", "pass_rate", "P", (90, 100), (10, 40), 0.05, "down", pol).status == "insufficient"
    c = compare("p", "pass_rate", "P", (900, 1000), (300, 500), 0.05, "down", pol)
    assert c.status == "alarm" and c.delta == pytest.approx(-0.3) and c.delta_ci[0] < -0.3 < c.delta_ci[1] < 0
    assert compare("p", "pass_rate", "P", (300, 500), (900, 1000), 0.05, "down", pol).status == "improved"
    assert compare("f", "failure_type", "F", (10, 1000), (100, 1000), 0.05, "up", pol).status == "alarm"
    # significant but tiny: not reported as drift
    big = DriftPolicy(min_samples=50, min_effect=0.05)
    assert compare("p", "pass_rate", "P", (90000, 100000), (87000, 100000), 0.05, "down", big).status == "ok"


def test_alpha_is_shared_so_the_whole_family_stays_at_alpha():
    ep = {"alpha": 0.05, "groups": ["pass_rate", "session_pass_rate", "components", "failure_types"]}
    assert sum(group_alpha(ep, g) for g in ep["groups"]) == pytest.approx(0.05)
    assert sum(slot_share(k) for k in range(1, 200_000)) == pytest.approx(1.0, abs=1e-5)
    two = {"alpha": 0.05, "groups": ["pass_rate", "failure_types"]}
    assert group_alpha(two, "pass_rate") == pytest.approx(0.05 * 2 / 3)


def _obs(n, p, rng, ftypes=("a", "b")):
    out = []
    for i in range(n):
        ok = rng.random() < p
        out.append(
            Observation(
                float(i), "trace", ok, None if ok else rng.choice(ftypes), {"c": ok or rng.random() < 0.5}
            )
        )
    return out


def test_a_new_failure_type_is_tested_once_established_and_counted_after_that():
    rng = random.Random(0)
    ref = _obs(200, 0.9, rng)
    ep = new_epoch(ref, 1000.0, DriftPolicy(min_samples=50), ["c"], False)
    assert ep["reference"]["counts"]["pass_rate"] == counts(ref, ["c"])["pass_rate"]
    t = Tracker(ep, DriftPolicy(min_samples=50, slot_after=3))
    t.add(Observation(1001.0, "trace", False, "one-off"))  # seen once: never takes a slot's alpha
    for i in range(4):
        t.add(Observation(1002.0 + i, "trace", False, "brand-new"))
    t.add(Observation(1009.0, "trace", True))
    keys = [c.key for c in t.comparisons()]
    assert "failure:one-off" not in keys
    c = next(c for c in t.comparisons() if c.key == "failure:brand-new")
    assert (c.x, c.n) == (1, 2) and c.ref_x == 0  # the 4th failure, out of the 2 runs after the 3rd
    slots = list(t.slots)
    assert slots.index("failure:brand-new") == len(slots) - 1  # after the reference's types


def test_evaluate_only_sees_the_recent_window():
    rng = random.Random(2)
    obs = _obs(300, 0.8, rng)
    ep = new_epoch(obs, 199.5, DriftPolicy(min_samples=50), [], False)
    out = {c.key: c for c in evaluate(ep, obs, DriftPolicy(min_samples=50))}
    assert out["pass_rate"].n == 100 and out["pass_rate"].ref_n == 200


def test_the_simulation_keeps_false_alarms_under_alpha_and_beats_the_naive_test(monkeypatch):
    monkeypatch.syspath_prepend(str(SCRIPTS))  # the pool's workers import drift_sim by name
    """A small run of scripts/drift_sim.py (the README's table comes from the full run)."""
    r = sim.run(sim.Scenario("A/A", recent=600, every=50), sims=60, alpha=0.05, processes=2)
    assert r["any_alarm"] <= 0.05 + 3 * math.sqrt(0.05 * 0.95 / 60)
    d = sim.run(
        sim.Scenario("drop", drop=0.25, recent=600, every=50, ref=600), sims=30, alpha=0.05, processes=2
    )
    assert d["detected"] >= 0.8
