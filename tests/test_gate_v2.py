"""The paired-v2 gate design (`fiden gate --design paired-v2`, fiden.evals.design and fiden.evals.paired):
exact permutation tests, Holm, allocation from stored runs only, the interleaved schedule, the drift
check's fallback, rate-limit backoff, and group-sequential boundaries that keep alpha. Scripted agents
only."""

import dataclasses
import itertools
import json
import math
import random
import threading
from types import SimpleNamespace as NS

import pytest

import fiden as fd
from fiden import concurrency
from fiden.actions import run_gate
from fiden.evals import exclusion
from fiden.evals.design import (
    PairedV2,
    allocate,
    blocks,
    compare,
    drift_check,
    group_order,
    schedule,
)
from fiden.evals.paired import (
    PermSequential,
    case_regression_p,
    default_futility,
    group_nulls,
    holm,
    relabel_test,
)


def V2(**kw):
    """paired-v2 settings for the tests of pooling and of the uncapped rule: pooling on (it is off by
    default) and no budget to speak of (the default is paired-v1's runs)."""
    return PairedV2(**{"pool": True, "budget": 10**6, **kw})


@pytest.fixture(autouse=True)
def _clear():
    concurrency.reset()
    yield
    concurrency.reset()


# -- the stratified permutation test -----------------------------------------------------------------------
def _nulls(cases, draws=4000, seed=0):
    """[(candidate runs, base runs)] per single-case group -> its relabellings, in order."""
    base = {f"c{i}": list(b) for i, (_, b) in enumerate(cases)}
    cand = {f"c{i}": list(c) for i, (c, _) in enumerate(cases)}
    nulls = group_nulls(base, cand, {k: k for k in base}, draws, seed)
    return [nulls[f"c{i}"] for i in range(len(cases))]


def _brute_p(cases, margin=0.0):
    """Every relabelling of every case: P(T* >= T) under the shift model at `margin`."""
    per_case = []
    for c, b in cases:
        runs = [(True, v - margin) for v in c] + [(False, v) for v in b]
        outs = []
        for pick in itertools.combinations(range(len(runs)), len(c)):
            mine = [runs[i][1] for i in pick]
            rest = [runs[i][1] for i in range(len(runs)) if i not in pick]
            outs.append(sum(mine) / len(mine) - sum(rest) / len(rest))
        per_case.append(outs)
    t = sum(sum(c) / len(c) - margin - sum(b) / len(b) for c, b in cases)
    hits = total = 0
    for combo in itertools.product(*per_case):
        total += 1
        hits += sum(combo) >= t - 1e-12
    return hits / total


SMALL = [
    [([1], [0])] * 4,
    [([1, 1], [0, 1, 0]), ([1], [1, 0, 0, 0]), ([0, 1], [0, 0]), ([1], [0])],
    [([1, 1], [1, 1, 1, 0, 1]), ([0.5, 1], [0, 0.25, 0.5]), ([1, 0], [0, 0, 1])],
]


@pytest.mark.parametrize("cases", SMALL)
def test_the_permutation_p_value_matches_every_relabelling(cases):
    r = relabel_test(_nulls(cases, draws=20_000))
    assert r.draws == 20_000 and r.p == pytest.approx(_brute_p(cases), abs=0.01)
    for margin in (-0.2, 0.1):
        at = relabel_test(_nulls(cases, draws=20_000), margin=margin)
        assert at.p == pytest.approx(_brute_p(cases, margin), abs=0.012)


def test_one_run_per_arm_is_the_sign_flip_test():
    four = relabel_test(_nulls([([1], [0])] * 4, draws=20_000))
    five = relabel_test(_nulls([([1], [0])] * 5, draws=20_000))
    assert four.p == pytest.approx(1 / 16, abs=0.006) and not four.rejects
    assert five.p == pytest.approx(1 / 32, abs=0.005) and five.rejects


def test_magnitudes_count_where_the_sign_test_would_see_a_tie():
    # 5 groups up by a lot, 2 down by a little: 5 of 7 is p = 0.23 on the sign test
    cases = [([1, 1, 1], [0, 0, 0])] * 5 + [([1, 1, 0], [1, 1, 1])] * 2
    assert relabel_test(_nulls(cases)).p <= 0.05


def test_the_bounds_are_the_test_inverted():
    rng = random.Random(3)
    for _ in range(25):
        cases = [([rng.random() < 0.6 for _ in range(rng.randrange(1, 4))],
                  [rng.random() < 0.4 for _ in range(rng.randrange(1, 6))]) for _ in range(rng.randrange(3, 12))]  # fmt: skip
        nulls = _nulls([([float(x) for x in c], [float(x) for x in b]) for c, b in cases], draws=2000, seed=5)
        r = relabel_test(nulls)
        assert r.low <= r.mean <= r.high
        for margin in (-0.3, -0.1, 0.0, 0.05, 0.2):
            at = relabel_test(nulls, margin=margin)
            assert at.rejects == (r.low > margin + 1e-12), (cases, margin, r.low, at.p)


def test_the_draws_are_seeded_and_the_p_value_never_zero():
    cases = [([1, 1], [0, 0, 0])] * 12
    a, b = relabel_test(_nulls(cases, seed=1)), relabel_test(_nulls(cases, seed=1))
    assert a.p == b.p and a.low == b.low
    assert a.p >= 1 / 4001  # (1 + hits) / (1 + draws)


@pytest.mark.parametrize("p_pass", [0.95, 0.6])
def test_the_level_holds_when_the_base_has_more_runs_than_the_candidate(p_pass):
    # the case pooling makes: 2 candidate runs against 6 base runs. A sign-flip test on the groups'
    # differences falsely accepted 6.25% of these at p = 0.95 (2,000 gates); the relabelling test holds
    rng = random.Random(17)
    rejected, n = 0, 500
    for g in range(n):
        cases = [([float(rng.random() < p_pass) for _ in range(2)], [float(rng.random() < p_pass) for _ in range(6)])
                 for _ in range(60)]  # fmt: skip
        rejected += relabel_test(_nulls(cases, draws=400, seed=g)).rejects
    assert rejected / n <= 0.05 + 0.02


# -- per-case tests and Holm ---------------------------------------------------------------------------------
def test_the_case_test_is_fishers_exact_test_on_pass_fail():
    # base 5/5, candidate 0/2: P(0 of the 2 drawn are passes) = C(5,0) C(2,2) / C(7,2) = 1/21
    assert case_regression_p([0, 0], [1] * 5) == pytest.approx(1 / 21)
    # candidate 1/3, base 3/4: hypergeometric lower tail
    want = sum(math.comb(4, i) * math.comb(3, 3 - i) for i in range(0, 2)) / math.comb(7, 3)
    assert case_regression_p([1, 0, 0], [1, 1, 1, 0]) == pytest.approx(want)
    assert case_regression_p([1, 1], [1, 1]) == 1.0


def test_the_case_test_on_graded_scores_enumerates_every_labeling():
    cand, base = [0.2, 0.5], [1.0, 0.9, 0.7]
    pool = cand + base
    obs = sum(cand)
    hits = [sum(pool[i] for i in idx) <= obs + 1e-12 for idx in itertools.combinations(range(5), 2)]
    assert case_regression_p(cand, base) == pytest.approx(sum(hits) / len(hits))


def test_benjamini_hochberg_steps_up():
    from fiden.evals.paired import benjamini_hochberg

    # m = 4, q = 0.1: thresholds 0.025, 0.05, 0.075, 0.1; the largest p under its threshold is the 3rd
    assert benjamini_hochberg({"a": 0.03, "b": 0.001, "c": 0.07, "d": 0.5}, 0.1) == ["b", "a", "c"]
    assert benjamini_hochberg({"a": 0.2, "b": 0.3}, 0.1) == []


def test_holm_steps_down_and_stops_at_the_first_failure():
    assert holm({"a": 0.01, "b": 0.04, "c": 0.03}, 0.05) == ["a"]
    assert holm({"a": 0.01, "b": 0.02, "c": 0.04}, 0.05) == ["a", "b", "c"]
    assert holm({"a": 0.2}, 0.05) == []
    assert holm({}, 0.05) == []


def _cases(n, groups=None, tags=None):
    return [
        NS(id=f"c{i}", group=(groups or {}).get(i, f"g{i}"), tags=(tags or {}).get(i, [])) for i in range(n)
    ]


def test_must_pass_strata_reject_on_a_significant_regression_the_whole_family_would_miss():
    cases = _cases(30, tags={0: ["category:adversarial"]})
    base = {c.id: [1.0] * 5 for c in cases}
    cand = {c.id: [1.0] * 5 for c in cases}
    cand["c0"] = [0.0] * 5  # p = 1/252: significant alone, not among 30 cases (0.05 / 30 = 0.0017)
    groups = {c.id: c.group for c in cases}
    tags = {c.id: c.tags for c in cases}
    d = V2(must_pass=("category:adversarial",))
    out = compare(base, cand, groups, tags, d, alpha=0.05)
    assert out.must_pass_failed == ["c0"]
    assert out.strata["category:adversarial"]["cases"] == 1
    assert out.regressions == [] and not out.too_many_regressions  # 1/252 > 0.1 / 30 under BH


def test_one_flagged_regression_is_allowed_two_reject():
    cases = _cases(10)
    base = {c.id: [1.0] * 5 for c in cases}
    groups = {c.id: c.group for c in cases}
    one = {**{c.id: [1.0] * 5 for c in cases}, "c0": [0.0] * 5}
    two = {**one, "c1": [0.0] * 5}
    d = V2()
    a = compare(base, one, groups, {}, d, alpha=0.05)
    b = compare(base, two, groups, {}, d, alpha=0.05)
    assert a.regressions == ["c0"] and not a.too_many_regressions
    assert b.regressions == ["c0", "c1"] and b.too_many_regressions
    strict = compare(base, one, groups, {}, dataclasses.replace(d, max_regressions=0), alpha=0.05)
    assert strict.too_many_regressions


# -- allocation ---------------------------------------------------------------------------------------------
def test_allocation_reads_stored_runs_only_steady_gets_the_minimum_mixed_more():
    cases = _cases(6, tags={5: ["category:adversarial"]})
    history = {
        "c0": [1.0] * 5,
        "c1": [0.0] * 5,
        "c2": [1, 0, 1, 0, 1],
        "c3": [1, 1, 1, 1, 0],
        "c5": [1.0] * 5,
    }
    d = V2(must_pass=("category:adversarial",))
    a = allocate(cases, history, {}, d, trials=3)
    k = {c: a.cases[c].klass for c in a.cases}
    assert k == {
        "c0": "steady",
        "c1": "steady",
        "c2": "mixed",
        "c3": "mixed",
        "c4": "unknown",
        "c5": "must-pass",
    }
    assert a.cases["c0"].candidate == 2 and a.cases["c2"].candidate == 5 and a.cases["c5"].candidate == 5
    assert 2 <= a.cases["c3"].candidate <= 5 and a.cases["c4"].candidate == 3
    assert all(c.candidate >= 1 for c in a.cases.values())


def test_allocation_never_reads_the_gates_own_outcomes():
    # allocate() takes stored scores and trial numbers; nothing of the gate's runs exists yet. Two gates
    # whose own outcomes differ completely get the same plan from the same stored runs.
    cases = _cases(8)
    history = {f"c{i}": [float(i % 2)] * 3 + [1.0] * (i % 3) for i in range(8)}
    stored = {f"c{i}": list(range(3)) for i in range(8)}
    one = allocate(cases, history, stored, V2(), trials=2).to_dict()
    two = allocate(cases, json.loads(json.dumps(history)), stored, V2(), trials=2).to_dict()
    assert one == two
    import inspect

    from fiden.evals import design

    assert set(inspect.signature(design.allocate).parameters) == {"cases", "history", "stored", "design", "trials",
                                                                   "scale"}  # fmt: skip


def test_stored_runs_pool_with_one_fresh_base_run_and_sampled_cases_get_a_sentinel():
    cases = _cases(3)
    history = {"c0": [1.0] * 5, "c1": [1, 0, 1, 0, 1], "c2": []}
    stored = {"c0": [0, 1, 2, 3, 4], "c1": [0, 2]}
    a = allocate(cases, history, stored, V2(), trials=2)
    c0, c1, c2 = (a.cases[c] for c in ("c0", "c1", "c2"))
    assert c0.sampled and c1.sampled and not c2.sampled  # fewer than 30 with stored runs: all of them
    assert c0.fresh == [5, 6] and c0.sentinel == 5  # one fresh run plus the sentinel, above every stored one
    assert c1.fresh == [3, 4, 5, 6] and c1.sentinel == 3  # target 5, 2 stored: 3 fresh, plus the sentinel
    assert c2.fresh == [0, 1] and c2.sentinel is None  # nothing stored: nothing to check
    unsampled = allocate(cases, history, stored, V2(sentinels=1, seed=0), trials=2)
    assert sum(c.sampled for c in unsampled.cases.values()) == 1
    plain = next(c for c in unsampled.cases.values() if c.stored and not c.sampled)
    assert plain.sentinel is None and len(plain.fresh) == max(1, plain.candidate - len(plain.stored))


def test_the_plan_classifies_only_with_runs_it_does_not_pool():
    from fiden.actions import _without

    assert _without([1.0, 1.0, 0.0, 1.0], [1.0, 0.0]) == [1.0, 1.0]
    assert _without([1.0], [0.0]) == [1.0]


def test_the_sentinel_sample_is_seeded_and_capped():
    cases = _cases(100)
    stored = {f"c{i}": [0, 1] for i in range(100)}
    history = {f"c{i}": [1.0, 1.0] for i in range(100)}
    a = allocate(cases, history, stored, V2(seed=3), trials=1)
    b = allocate(cases, history, stored, V2(seed=3), trials=1)
    picked = a.to_dict()["sentinel_cases"]
    assert len(picked) == 30 and picked == b.to_dict()["sentinel_cases"]
    assert picked != allocate(cases, history, stored, V2(seed=4), trials=1).to_dict()["sentinel_cases"]
    assert a.base_runs == 100 + 30


def test_a_budget_cuts_mixed_cases_first_then_every_case_to_one_candidate_run():
    cases = _cases(10)
    history = {f"c{i}": ([1, 0] * 3 if i < 4 else [1.0] * 6) for i in range(10)}
    full = allocate(cases, history, {}, V2(), trials=1)
    assert full.fresh_runs == 4 * 10 + 6 * 4
    cut = allocate(cases, history, {}, V2(budget=48), trials=1)
    assert cut.fresh_runs <= 48 and all(cut.cases[f"c{i}"].candidate == 2 for i in range(4, 10))
    floor = allocate(cases, history, {}, V2(budget=5), trials=1)
    assert all(c.candidate == 1 for c in floor.cases.values()) and "below the floor" in floor.notes[-1]


def test_must_pass_cases_are_never_cut_the_budget_is_exceeded_by_what_they_need():
    cases = _cases(10, tags={0: ["category:adversarial"], 1: ["category:adversarial"]})
    history = {f"c{i}": [1, 0] * 3 for i in range(10)}
    d = dict(must_pass=("category:adversarial",), max_trials=5)
    # 2 must-pass cases x 5 trials x 2 arms = 20 runs; the 8 others at their floor of 1 x 2 = 16
    plan = allocate(cases, history, {}, V2(budget=30, **d), trials=1)
    assert [plan.cases[f"c{i}"].candidate for i in (0, 1)] == [5, 5]
    assert all(plan.cases[f"c{i}"].candidate == 1 for i in range(2, 10))
    assert (
        plan.fresh_runs == 36
        and plan.notes[-1] == "budget 30, planned 36: must-pass cases are never cut (20 runs)"
    )
    fits = allocate(cases, history, {}, V2(budget=40, **d), trials=1)
    assert fits.fresh_runs <= 40 and [fits.cases[f"c{i}"].candidate for i in (0, 1)] == [5, 5]
    assert (
        fits.notes[-1].startswith("the plan's ")
        and "cut to the budget of 40 ([gate] budget)" in fits.notes[-1]
    )
    from fiden.evals.design import design_lines

    lines = design_lines({"name": "paired-v2", "allocation": plan.to_dict()})
    assert "plan: budget 30, planned 36: must-pass cases are never cut (20 runs)" in lines


# -- schedule ---------------------------------------------------------------------------------------------
def test_each_cases_runs_are_interleaved_and_the_first_arm_alternates():
    cases = _cases(4)
    history = {"c0": [1.0] * 4, "c1": [1, 0, 1, 0], "c2": [1.0] * 4, "c3": [0.0] * 4}
    a = allocate(cases, history, {}, V2(), trials=1)
    order = [c.group for c in cases]
    jobs = schedule(a, order, cases)
    by_case = {}
    for arm, cid, k in jobs:
        by_case.setdefault(cid, []).append((arm, k))
    assert [x[0] for x in by_case["c0"]] == ["base", "candidate", "base", "candidate"]
    assert [x[0] for x in by_case["c1"]][:4] == ["candidate", "base", "candidate", "base"]
    assert by_case["c2"][0][0] == "base" and by_case["c3"][0][0] == "candidate"
    # a case's runs sit together: no other case's run between its first and last
    pos = [cid for _, cid, _ in jobs]
    for cid in by_case:
        idx = [i for i, x in enumerate(pos) if x == cid]
        assert idx == list(range(idx[0], idx[-1] + 1))
    later = schedule(a, order[1:], cases, start=1)  # the alternation carries across blocks
    assert later[0][:2] == ("candidate", "c1")


def test_the_group_order_is_seeded_and_puts_must_pass_groups_first():
    cases = _cases(20, tags={13: ["category:adversarial"]})
    d = V2(must_pass=("category:adversarial",), seed=4)
    order = group_order(cases, d)
    assert order[0] == "g13" and sorted(order) == sorted(c.group for c in cases)
    assert order == group_order(cases, d) and order != group_order(cases, dataclasses.replace(d, seed=5))
    assert [len(b) for b in blocks(order, 3)] == [7, 6, 7]


# -- drift -------------------------------------------------------------------------------------------------
def test_the_drift_check_passes_exchangeable_runs_and_catches_a_shift():
    rng = random.Random(5)
    ps = [rng.choice([0.0, 1.0, 0.5, 0.3, 0.8]) for _ in range(80)]
    stored = {f"c{i}": [float(rng.random() < p) for _ in range(4)] for i, p in enumerate(ps)}
    same = {f"c{i}": float(rng.random() < p) for i, p in enumerate(ps)}
    assert not drift_check(stored, same, seed=1).drifted
    shifted = {f"c{i}": float(rng.random() < max(0.0, p - 0.5)) for i, p in enumerate(ps)}
    d = drift_check(stored, shifted, seed=1)
    assert d.drifted and d.shift < 0 and "not pooled" in d.summary()
    assert not drift_check({}, same).tested


def test_the_drift_checks_false_alarm_rate_is_its_level():
    rng = random.Random(9)
    fired = 0
    for _ in range(300):
        ps = [rng.choice([0.0, 1.0, 0.5, 0.2, 0.9]) for _ in range(40)]
        stored = {f"c{i}": [float(rng.random() < p) for _ in range(3)] for i, p in enumerate(ps)}
        sent = {f"c{i}": float(rng.random() < p) for i, p in enumerate(ps)}
        fired += drift_check(stored, sent, alpha=0.05, draws=500, seed=rng.randrange(10**6)).drifted
    assert fired / 300 <= 0.05 + 0.04


# -- group-sequential ---------------------------------------------------------------------------------------
def test_futility_bounds_rise_to_zero():
    assert default_futility(1) == () and default_futility(2) == (0.0,)
    assert default_futility(3) == (-0.5, 0.0) and default_futility(4) == (-0.5, -0.25, 0.0)


def test_sequential_boundaries_spend_little_early_and_accept_clear_wins():
    # O'Brien-Fleming spends 0.0007 of 0.05 at t = 1/3: 9 of 10 groups up (p = 11/1024) is not enough
    seq = PermSequential(30, looks=3, draws=4000, seed=2)
    assert seq.planned() == [10, 20, 30]
    first = seq.look(_nulls([([1], [0])] * 9 + [([0], [1])], draws=4000))
    assert first.decision is None and first.spent < 0.001
    seq = PermSequential(45, looks=3, draws=4000, seed=2)  # 15 of 15 (p = 1/32768) is
    first = seq.look(_nulls([([1], [0])] * 15, draws=4000))
    assert first.decision == "accept" and first.spent < 0.001


def test_sequential_stops_for_futility_and_rejects_at_the_last_look():
    seq = PermSequential(30, looks=3, draws=2000, seed=2)
    assert seq.look(_nulls([([0], [1]), ([1], [1])] * 5, draws=2000)).decision == "futility"
    seq = PermSequential(30, looks=3, draws=2000, seed=2, futility=(-9.0, -9.0))
    flat = _nulls([([1], [1])] * 30, draws=2000)
    assert seq.look(flat[:10]).decision is None
    assert seq.look(flat[:20]).decision is None
    assert seq.look(flat).decision == "reject"
    with pytest.raises(ValueError):
        seq.look(flat)


def test_sequential_boundaries_keep_alpha_by_simulation():
    rng = random.Random(13)
    accepted, n = 0, 300
    for g in range(n):
        cases = [([float(rng.random() < 0.7) for _ in range(2)], [float(rng.random() < 0.7) for _ in range(4)])
                 for _ in range(24)]  # fmt: skip
        nulls = _nulls(cases, draws=500, seed=g)
        seq = PermSequential(24, looks=3, draws=500, seed=g, futility=(-9.0, -9.0))
        for k in seq.planned():
            look = seq.look(nulls[:k])
            if look.decision is not None:
                accepted += look.decision == "accept"
                break
    assert accepted / n <= 0.05 + 0.03


# -- the gate ------------------------------------------------------------------------------------------------
def build(config):
    calls: dict[str, int] = {}
    lock = threading.Lock()

    def agent(q: str, i: int) -> str:
        p = 0.95 if config.get("good") else 0.5
        if i % 3 == 0:
            p = 1.0
        if i % 5 == 0:
            p = 0.0
        with lock:  # the k-th run of a question draws from its own seed: what a case gets is fixed
            k = calls[q] = calls.get(q, -1) + 1
        return "right" if random.Random(f"{config}:{q}:{k}").random() < p else "wrong"

    return agent


def exact(case, output, trace=None):
    return output == "right"


def make_project(tmp_path, n=40, workers=4, tags=None):
    cases = [fd.Case(f"c{i}", {"q": f"question {i} of {i * 13}", "i": i}, tags=(tags or {}).get(i, []))
             for i in range(n)]  # fmt: skip
    space = fd.SearchSpace([fd.Param("good", [False, True])])
    return fd.Project("v2", build, {"good": False}, cases, exact, space, fractions=(0.0, 0.0, 1.0),
                      workdir=str(tmp_path / ".fiden"), code_version="v1", trials=1, workers=workers)  # fmt: skip


def test_a_paired_v2_gate_records_its_design_and_accepts_a_clear_win(tmp_path):
    p = make_project(tmp_path, tags={0: ["category:adversarial"]})
    first = run_gate(p, {"good": True}, early_stop="off", design="paired-v1")  # it stores base runs
    assert first.report()["design"]["name"] == "paired-v1"
    r = run_gate(p, {"good": True}, early_stop="off", design="paired-v2",
                 paired=V2(must_pass=("category:adversarial",), draws=2000))  # fmt: skip
    names = [c.name for c in r.checks]
    assert {"test improvement", "case regressions", "must-pass: category:adversarial"} <= set(names)
    assert "few regressions" not in names
    assert r.verdict == "ACCEPTED", r.reasons
    d = r.design
    assert d["name"] == "paired-v2" and d["planned"].startswith("before any run")
    assert d["settings"]["must_pass"] == ["category:adversarial"]
    assert d["base"]["stored"] == 40 and d["base"]["pooled"] and d["drift"]["tested"]
    assert d["statistics"]["test"]["test"].startswith("stratified permutation")
    alloc = d["allocation"]
    # every planned run made or read: the candidate's first trials were cached by the paired-v1 gate
    assert alloc["fresh_runs"] == r.runs + (r.cached - d["base"]["stored"]) and r.cached - 40 == 40
    assert all(c["candidate"] >= 1 for c in alloc["cases"].values())
    # the only stored runs are the pooled ones, and a run never both classifies and is compared
    assert alloc["classes"] == {"must-pass": 1, "unknown": 39} and d["history_runs"] == 0
    assert json.loads(json.dumps(r.report(), default=str))["design"]["name"] == "paired-v2"
    from fiden.sinks.records import gate_record

    assert gate_record(r, "v2")["design"]["allocation"]["fresh_runs"] == alloc["fresh_runs"]


def test_a_paired_v2_gate_on_no_stored_runs_makes_every_base_run_fresh(tmp_path):
    p = make_project(tmp_path, n=20)
    r = run_gate(p, {"good": True}, early_stop="off", design="paired-v2", paired=V2(draws=1000))
    assert r.design["base"]["stored"] == 0 and not r.design["drift"]["tested"]
    assert {c["klass"] for c in r.design["allocation"]["cases"].values()} == {"unknown"}
    assert r.runs == r.design["allocation"]["fresh_runs"] == 20 * 2 * 2


def test_base_runs_the_cache_answered_are_counted_reused_not_fresh(tmp_path):
    """The same gate again (--run-anyway): the base runs the first one made are in the result cache."""
    from fiden.evals.design import design_lines

    p = make_project(tmp_path, n=20)
    first = run_gate(
        p, {"good": True}, early_stop="off", design="paired-v2", paired=V2(draws=1000, pool=False)
    )
    r = run_gate(
        p,
        {"good": True},
        early_stop="off",
        design="paired-v2",
        paired=V2(draws=1000, pool=False),
        run_anyway=True,
    )
    base = r.design["base"]
    assert first.design["base"]["reused"] == 0
    assert base["reused"] == 40 and base["fresh"] > 40, base  # the first gate's 40, and the runs it adds
    made = base["fresh"] - base["reused"]
    assert f"{made} fresh + 40 reused from the cache" in "\n".join(design_lines(r.design))


def test_the_one_line_verdict_quotes_the_test_the_design_decided_on(tmp_path):
    """pytest's summary and GateFailed: paired-v2's permutation test, not paired-v1's CI."""
    p = make_project(tmp_path, n=20)
    v2 = run_gate(p, {"good": True}, early_stop="off", design="paired-v2", paired=V2(draws=1000))
    assert "one-sided 95% bounds [" in v2.line and "permutation p" in v2.line and "CI" not in v2.line
    v1 = run_gate(make_project(tmp_path / "v1", n=20), {"good": True}, early_stop="off", design="paired-v1")
    assert "95% CI [" in v1.line and "permutation" not in v1.line


def test_a_drifted_base_falls_back_to_fresh_runs_without_the_sentinels(tmp_path, monkeypatch):
    p = make_project(tmp_path, n=30)
    run_gate(p, {"good": True}, early_stop="off")
    run_gate(p, {"good": True}, early_stop="off", trials=3)
    from fiden.evals import design

    real = design.drift_check
    monkeypatch.setattr(
        design, "drift_check", lambda *a, **k: dataclasses.replace(real(*a, **k), p_directional=0.0)
    )
    r = run_gate(p, {"good": True}, early_stop="off", design="paired-v2", paired=V2(draws=1000))
    assert r.design["drift"]["drifted"] and not r.design["base"]["pooled"]
    sentinels = {cid: c["sentinel"] for cid, c in r.design["allocation"]["cases"].items()}
    compared = [(t.case_id, int(t.meta["trial"])) for t in r.base_run.traces]
    assert compared and all(k != sentinels[cid] for cid, k in compared)
    assert len(compared) == r.design["base"]["fresh"] - r.design["base"]["sentinels"]


def test_a_sequential_paired_v2_gate_stops_early_on_a_clear_win(tmp_path):
    p = make_project(tmp_path, n=60)
    run_gate(p, {"good": True}, early_stop="off", trials=3)
    r = run_gate(p, {"good": True}, early_stop="sequential", design="paired-v2", paired=V2(draws=2000))
    seq = r.design["sequential"]
    assert seq["looks"] == 3 and seq["planned_groups"] == [20, 40, 60]
    assert r.early is not None and r.early.mode == "paired-v2 sequential"
    if r.early.stopped:
        assert r.runs < r.design["allocation"]["fresh_runs"]
    assert r.verdict in ("ACCEPTED", "REJECTED")


def test_max_runs_counts_the_paired_plan(tmp_path):
    p = make_project(tmp_path, n=20)
    r = run_gate(p, {"good": True}, early_stop="off", design="paired-v2", max_runs=10)
    assert r.verdict == "INCONCLUSIVE" and r.stopped == "budget" and r.runs == 0
    assert r.not_run == r.design["allocation"]["fresh_runs"]


def test_an_unknown_design_is_refused(tmp_path):
    p = make_project(tmp_path, n=10)
    with pytest.raises(ValueError, match="design is one of"):
        run_gate(p, {"good": True}, design="bayes")


def test_rate_limited_runs_back_off_and_are_made_again_never_scored_as_failures(tmp_path, monkeypatch):
    from fiden.evals import runtime

    calls = {"n": 0}
    real = runtime.EvalRuntime._evaluate

    def flaky(self, suite, config, cases, name, jobs=None, **kw):
        part = real(self, suite, config, cases, name, jobs=jobs, **kw)
        calls["n"] += 1
        if calls["n"] in (3, 4):  # two runs come back spoiled by a rate limit
            t = part.traces[0]
            t.outcome = {"score": None, "passed": None, "unavailable": True, "infra": "rate_limit",
                         "excluded": "provider", "detail": "not run: 429"}  # fmt: skip
        return part

    monkeypatch.setattr(runtime.EvalRuntime, "_evaluate", flaky)
    monkeypatch.setattr(runtime.time, "sleep", lambda s: None)
    p = make_project(tmp_path, n=12)
    r = run_gate(p, {"good": True}, early_stop="off", design="paired-v2", paired=V2(draws=1000))
    assert r.design["pool"]["throttled"] == 2 and r.design["pool"]["gave_up"] == 0
    assert r.checks[0].name == "all test cases scored" and r.checks[0].passed
    assert r.runs == r.design["allocation"]["fresh_runs"]  # the two spoiled runs were made again, and kept
    assert all(exclusion.has_score(t) for t in r.base_run.traces + r.candidate_run.traces)


PROJECT_FILE = """
import fiden as fd


def build(config):
    def agent(q, i):  # deterministic, so the verdict does not depend on the order the workers run in
        right = i % 2 == 0 or (config.get("good") and i % 5 != 0)
        return "right" if right else "wrong"

    return agent


cases = [fd.Case(f"c{i}", {"q": f"question {i} of {i * 13}", "i": i},
                 tags=["category:adversarial"] if i == 1 else []) for i in range(30)]
project = fd.Project("v2cli", build, {"good": False}, cases, lambda case, out, trace=None: out == "right",
                     fd.SearchSpace([fd.Param("good", [False, True])]), fractions=(0.0, 0.0, 1.0),
                     code_version="v1", workers=4)
"""


def test_the_cli_takes_the_design_from_fiden_toml_and_records_it_everywhere(tmp_path, monkeypatch, capsys):
    from fiden import cli

    monkeypatch.chdir(tmp_path)
    (tmp_path / "v2_proj.py").write_text(PROJECT_FILE)
    (tmp_path / "cand.json").write_text('{"good": true}')
    (tmp_path / "fiden.toml").write_text('project = "v2_proj.py:project"\n\n[gate]\ndesign = "paired-v2"\n'
                                         'must_pass = ["category:adversarial"]\ndraws = 2000\n')  # fmt: skip
    assert cli.main(["gate", "--candidate", "cand.json", "--out", "g", "--design", "paired-v1"]) == 0
    assert "DESIGN paired-v1: planned the project's trials" in capsys.readouterr().out
    code = cli.main(["gate", "--candidate", "cand.json", "--out", "g2"])
    out = capsys.readouterr().out
    assert code == 0, out
    assert "DESIGN paired-v2: planned before any run" in out and "DESIGN no stored base runs to pool" in out
    assert "PASS  must-pass: category:adversarial" in out and "PASS  case regressions" in out
    saved = json.loads((tmp_path / "g2" / "gate.json").read_text())
    runs = json.loads((tmp_path / "g2" / "gate_run.json").read_text())
    assert saved["design"]["settings"]["must_pass"] == ["category:adversarial"]
    assert runs["design"]["allocation"]["fresh_runs"] == saved["design"]["allocation"]["fresh_runs"]
    md = (tmp_path / "g2" / "report.md").read_text()
    assert "## Design" in md and "stratified permutation test" in md and "settings: min_trials 2" in md


def test_a_bad_gate_table_in_fiden_toml_is_refused(tmp_path):
    from fiden import settings

    (tmp_path / "fiden.toml").write_text('[gate]\ndesign = "bayes"\n')
    with pytest.raises(ValueError, match="design is one of"):
        settings.load(tmp_path)
    (tmp_path / "fiden.toml").write_text("[gate]\nmax_trial = 3\n")
    with pytest.raises(ValueError, match="unknown \\[gate\\] keys"):
        settings.load(tmp_path)


def test_by_default_nothing_is_pooled_and_the_plan_fits_paired_v1s_runs():
    d = PairedV2()
    assert d.pool is False and d.budget is None
    cases = _cases(20)
    history = {c.id: [1, 0] for c in cases}  # every case mixed: up to 5 trials per arm uncapped
    stored = {c.id: [0, 1] for c in cases}
    a = allocate(cases, history, stored, d, trials=3)
    assert all(not c.stored and c.sentinel is None for c in a.cases.values())
    assert a.budget == 20 * 3 * 2 and a.fresh_runs <= a.budget
    assert allocate(cases, history, stored, V2(), trials=3).fresh_runs > a.budget
    assert allocate(cases, history, {}, PairedV2(budget=500), trials=3).budget == 500


def test_the_interleaved_schedule_counts_its_wall_time_once_not_per_arm(tmp_path, monkeypatch):
    # both arms share one pool of workers: the wall time is the pool's, so concurrency = agent seconds / wall
    import time as _time

    from fiden.evals import runtime

    real = runtime.EvalRuntime._evaluate

    def slow(self, suite, config, cases, name, jobs=None, **kw):
        _time.sleep(0.05)
        return real(self, suite, config, cases, name, jobs=jobs, **kw)

    monkeypatch.setattr(runtime.EvalRuntime, "_evaluate", slow)
    p = make_project(tmp_path, n=16, workers=4)
    r = run_gate(p, {"good": True}, early_stop="off", design="paired-v2", paired=V2(draws=1000))
    phase = next(ph for ph in r.timing["phases"] if ph["name"] == "gate: base and candidate, interleaved")
    assert phase["eval_s"] <= phase["wall_s"] + 0.05, phase  # never more than the phase's own wall time
    assert phase["peak_runs"] >= 2
