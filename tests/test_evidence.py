"""Getting out of INSUFFICIENT_EVIDENCE: the power plan, targeted held-out cases in a new test-set
version, continuing a gate on them under one alpha, and the stratified bootstrap. Scripted agents and
scripted LLMs only."""

import json
import math
import random
import re
from fractions import Fraction

import pytest

import fiden as fd
from fiden import cli
from fiden.actions import continue_gate, generate_for_power, run_gate
from fiden.evals import testsets
from fiden.evals.cases import Case
from fiden.evals.continuation import (
    GateLooks,
    Look,
    ancestors,
    decide,
    fixed_size,
    gate_looks,
    link_testsets,
    mixture_evalue,
    record_continuation,
    wins_needed,
)
from fiden.evals.gate import GatePolicy, project_fingerprint
from fiden.evals.plan import Rule, group_outcome, make_plan, power, profile
from fiden.evals.sequential import fixed_rule
from fiden.evals.stats import bootstrap_interval, paired_compare
from fiden.llm import ScriptedChat
from fiden.optimize import ResultCache


# -- the e-process ----------------------------------------------------------------------------------
def _exact_e(w: int, k: int) -> Fraction:
    n = w + k
    return Fraction(
        math.factorial(w) * math.factorial(k) * sum(math.comb(n + 1, i) for i in range(w + 1)),
        math.factorial(n + 1),
    )


def test_the_mixture_e_value_is_the_exact_integral_and_monotone():
    for w, k in [(0, 0), (5, 0), (7, 0), (8, 1), (10, 2), (0, 3), (20, 8), (40, 25)]:
        assert mixture_evalue(w, k) == pytest.approx(float(_exact_e(w, k)), rel=1e-9)
    assert mixture_evalue(7, 0) == pytest.approx(255 / 8)  # (2^(k+1) - 1) / (k + 1)
    for n in range(1, 60):
        es = [mixture_evalue(w, n - w) for w in range(n + 1)]
        assert es == sorted(es), n  # more wins, of the same disagreeing groups, never lower it
    assert wins_needed(5, 0.05) is None and wins_needed(7, 0.05) == 7 and wins_needed(20, 0.05) == 16


def test_the_mixture_is_a_martingale_under_the_null():
    """E[e after one more disagreeing group | so far] = e so far when wins and losses are equally likely:
    the property Ville's inequality needs, checked exactly."""
    for w in range(6):
        for k in range(6):
            now = _exact_e(w, k)
            nxt = (_exact_e(w + 1, k) + _exact_e(w, k + 1)) / 2
            assert nxt == now


def test_fixed_size_is_the_exact_size_of_the_sign_test():
    assert fixed_size(4, 0.05) == 0.0  # 4 of 4 has p = 1/16: nothing can be accepted
    assert fixed_size(5, 0.05) == 1 / 32
    assert fixed_size(6, 0.05) == 1 / 64
    assert all(fixed_size(n, 0.05) <= 0.05 for n in range(80))


def test_a_continuation_decides_on_the_alpha_the_first_look_left():
    fresh = GateLooks("g", 0.05, [Look(0, "f", None, 4, 0, 0, "not run", 0.0, "INSUFFICIENT_EVIDENCE")])
    assert fresh.remaining == pytest.approx(0.05) and fresh.threshold == pytest.approx(20)
    assert decide(7, 0, fresh, (0.2, 0.5), True, 0.0, None).decision == "accept"
    assert decide(6, 0, fresh, (0.2, 0.5), True, 0.0, None).decision == "continue"  # 18.1 < 20
    assert decide(7, 0, fresh, (0.2, 0.5), False, 0.0, None).decision == "continue"  # too many worse
    assert decide(7, 0, fresh, (-0.01, 0.5), True, 0.0, None).decision == "continue"  # CI does not clear
    assert decide(0, 7, fresh, (-0.5, -0.2), True, 0.0, None).decision == "reject"  # shown worse
    futile = decide(1, 1, fresh, (-0.1, 0.08), True, 0.0, 0.15)
    assert futile.decision == "reject" and futile.futile
    spent = GateLooks("g", 0.05, [Look(0, "f", None, 30, 9, 3, "fixed", 0.04, "INCONCLUSIVE")])
    assert spent.threshold == pytest.approx(100)  # 1 / (0.05 - 0.04)
    assert decide(7, 0, spent, (0.2, 0.5), True, 0.0, None).decision == "continue"
    gone = GateLooks("g", 0.05, [Look(0, "f", None, 30, 9, 3, "fixed", 0.05, "INCONCLUSIVE")])
    # nothing against the candidate: no look can accept it any more (it used to read as REJECTED)
    assert gone.threshold is None and decide(30, 0, gone, (0.5, 0.9), True, 0.0, None).decision == "exhausted"


def test_looks_are_counted_once_per_set_of_fresh_evidence_and_test_sets_keep_their_lineage(tmp_path):
    look = Look(0, "fp1", None, 4, 0, 0, "fixed", 0.01, "INCONCLUSIVE", evidence="runs-a")
    record_continuation(tmp_path, "g", look, 0.05)
    again = record_continuation(tmp_path, "g", look, 0.05)  # the same runs read again: not a new look
    assert len(again.looks) == 1
    fresh = Look(0, "fp1", None, 4, 0, 0, "fixed", 0.01, "INCONCLUSIVE", evidence="runs-b")
    assert len(record_continuation(tmp_path, "g", fresh, 0.05).looks) == 2
    assert gate_looks(tmp_path, "g").fixed_alpha == pytest.approx(0.02)
    link_testsets(tmp_path, "fp2", "fp1")
    link_testsets(tmp_path, "fp3", "fp2")
    assert ancestors(tmp_path, "fp3") == ["fp2", "fp1"] and ancestors(tmp_path, "fp1") == []


# -- the plan ---------------------------------------------------------------------------------------
def test_the_plans_power_is_the_binomial_tail_when_the_gate_reduces_to_counting():
    """Every group fails on the base and a change fixes each with probability f: no group can get
    worse, the gate accepts at 5+ wins (when the CI clears too), so power is P(Bin(n, f) >= 5)."""
    o = group_outcome((0.0,), 0.4, 1)
    assert o.loss == 0 and o.win == pytest.approx(0.4)
    for n in (5, 10, 20):
        tail = sum(math.comb(n, k) * 0.4**k * 0.6 ** (n - k) for k in range(5, n + 1))
        assert power(Rule.of(GatePolicy()), o, n) == pytest.approx(tail, abs=0.02)


def _simulated(rates, fix, trials, n, sims=300, seed=0):
    policy, acc = GatePolicy(), 0
    for s in range(sims):
        rng = random.Random(seed + s)
        base, cand = {}, {}
        for g in range(n):
            p = rates[rng.randrange(len(rates))]
            q = p + fix * (1 - p)
            base[f"g{g}"] = sum(rng.random() < p for _ in range(trials)) / trials
            cand[f"g{g}"] = sum(rng.random() < q for _ in range(trials)) / trials
        acc += fixed_rule(base, cand, {}, policy)
    return acc / sims


def test_the_plans_power_matches_simulated_gates_with_the_real_rule():
    rates = [0.05, 0.05, 0.05, 0.8]
    prof = profile({f"c{i}": 0.0 if p < 0.5 else 1.0 for i, p in enumerate(rates)}, {}, 2)
    from fiden.evals.plan import mix

    o = mix([group_outcome((p,), 0.5, 2) for p in rates])
    for n in (10, 20):
        assert power(Rule.of(GatePolicy()), o, n) == pytest.approx(_simulated(rates, 0.5, 2, n), abs=0.08)
    assert prof.failing  # observed, not estimated


def test_a_plan_names_groups_runs_and_the_minimum_detectable_effect():
    # 13 groups, 2 failing (the pydantic-ai field gate): nothing can be certified as it is
    scores = {f"c{i}": (0.0 if i < 2 else 1.0) for i in range(13)}
    plan = make_plan(profile(scores, {}, 1), GatePolicy(), fix=0.8)
    assert plan.power_now < 0.05 and plan.mde is None
    targeted = next(o for o in plan.options if o.kind == "targeted groups")
    like = next(o for o in plan.options if o.kind == "groups like these")
    assert targeted.amount and like.amount and targeted.amount < like.amount
    assert targeted.runs == targeted.amount * 2  # one case per group, base and candidate, one trial
    assert plan.cheapest is targeted and plan.next_step()["amount"] == targeted.amount
    assert targeted.power >= 0.8
    # many failing groups: a modest effect is detectable now
    rich = make_plan(profile({f"c{i}": (0.0 if i < 30 else 1.0) for i in range(40)}, {}, 1), GatePolicy())
    assert rich.power_now >= 0.8 and rich.mde is not None and rich.mde < rich.effect
    assert json.loads(json.dumps(rich.to_dict()))["options"]


def test_the_continuation_plan_needs_more_groups_than_a_fresh_gate():
    scores = {f"c{i}": (0.0 if i < 3 else 1.0) for i in range(10)}
    fixed = make_plan(profile(scores, {}, 1), GatePolicy(), fix=0.6)
    cont = make_plan(profile(scores, {}, 1), GatePolicy(), fix=0.6, rule="continue")
    k = lambda p: next(o for o in p.options if o.kind == "targeted groups").amount  # noqa: E731
    assert k(cont) > k(fixed)


def _flips(n=60, flipped=14):
    """One base config's runs on n cases in two single-trial gates: a 70% pass rate, and `flipped`
    cases passing in one gate and failing in the other (23 of 101 flipped on a real agent)."""
    first = {f"c{i}": (1.0 if i < round(0.7 * n) else 0.0) for i in range(n)}
    second = dict(first)
    for i in range(flipped):
        cid = f"c{i * 2 if i % 2 == 0 else n - 1 - i}"
        second[cid] = 1.0 - second[cid]
    return first, second


def test_a_plan_from_one_run_per_case_says_its_power_is_an_upper_bound_and_how_to_measure():
    first, _ = _flips()
    plan = make_plan(profile(first, {}, 1), GatePolicy())
    assert not plan.profile.measured and plan.profile.flaky_share is None
    assert plan.power_if_flaky is not None and plan.power_if_flaky < plan.power_now - 0.1
    text = "\n".join(plan.summary())
    assert f"power now: at most {plan.power_now:.0%}" in text
    assert f"{plan.power_if_flaky:.0%} if the cases are as flaky as a real agent's" in text
    assert "its power is an upper bound" in text and "(~60 runs): fiden eval --split test" in text
    assert json.loads(json.dumps(plan.to_dict()))["profile"]["flakiness_measured"] is False


def test_two_single_trial_runs_of_each_case_measure_how_flaky_the_cases_are():
    first, second = _flips()
    runs = {c: [first[c], second[c]] for c in first}
    steady = make_plan(profile(first, {}, 1), GatePolicy())
    measured = make_plan(profile(first, {}, 1, runs), GatePolicy())
    p = measured.profile
    assert p.measured and p.repeated == 60 and p.most_runs == 2 and p.flaky_share == pytest.approx(14 / 60)
    assert p.prior_strength > 0.25  # flakier than the steady assumption
    assert measured.power_if_flaky is None and measured.power_now < steady.power_now - 0.1
    text = "\n".join(measured.summary())
    assert "power now: at most" not in text and "not measured" not in text
    assert "23% of the 60 cases run more than once flipped between runs" in text
    assert "measured from 60 cases run more than once" in text
    never = make_plan(profile(first, {}, 1, {c: [first[c]] * 2 for c in first}), GatePolicy())
    assert never.profile.measured and never.profile.prior_strength < 0.25  # steady, and shown to be


def test_a_plan_that_needs_nothing_more_says_so():
    plan = make_plan(profile({f"c{i}": (0.0 if i < 30 else 1.0) for i in range(40)}, {}, 1), GatePolicy())
    assert plan.power_now >= 0.8
    text = "\n".join(plan.summary())
    assert "add 0" not in text and "none needed" in text
    assert "cheapest: nothing to add; the test set has" in text


def _flaky_project(tmp_path, code_version, n=24):
    """A base config whose cases 0-5 pass on alternate runs; a different code version each gate, so
    each gate's base runs are made again (and stored next to the earlier gate's)."""
    calls: dict[int, int] = {}

    def build(config):
        def agent(q: str, i: int) -> str:
            if config.get("good"):
                return "right"
            calls[i] = calls.get(i, 0) + 1
            if i < 6:
                return "right" if calls[i] % 2 else "wrong"
            return "right" if i % 3 else "wrong"

        return agent

    cases = [fd.Case(f"c{i}", {"q": f"flaky question {i} about {i * 17}", "i": i}) for i in range(n)]
    return fd.Project("flaky", build, {"good": False}, cases, lambda c, o, t=None: o == "right",
                      fd.SearchSpace([fd.Param("good", [False, True])]), fractions=(0.0, 0.0, 1.0),
                      workdir=str(tmp_path / ".fiden"), code_version=code_version)  # fmt: skip


def test_the_power_plan_measures_flakiness_from_earlier_gates_of_the_base_config(tmp_path):
    from fiden.actions import plan_power

    p1 = _flaky_project(tmp_path, "v1")
    # paired-v1, whose sign test leaves some alpha for the re-gate on new code (paired-v2's spends it all)
    run_gate(p1, {"good": True}, early_stop="off", design="paired-v1")
    alone = plan_power(p1)
    assert not alone.profile.measured and alone.power_if_flaky is not None
    p2 = _flaky_project(tmp_path, "v2")
    p2.build = p1.build  # the same agent, its call counts carried on: cases 0-5 flip
    run_gate(p2, {"good": True}, early_stop="off", design="paired-v1")
    plan = plan_power(p2)
    prof = plan.profile
    assert prof.measured and prof.repeated == 24 and prof.most_runs == 2
    assert prof.flaky_share == pytest.approx(6 / 24)
    assert plan.power_if_flaky is None
    # from runs an earlier fiden stored, without their environment: matched by case and config
    import sqlite3
    from pathlib import Path

    ResultCache(p2.workdir).close()
    with sqlite3.connect(Path(p2.workdir) / "cache" / "runs.sqlite") as db:
        db.execute("DELETE FROM run_env")
    assert plan_power(p2).profile.repeated == 24
    # a different scorer's runs are not repeats of these
    rescored = _flaky_project(tmp_path, "v3")
    rescored.scorer = lambda c, o, t=None: o != "wrong"
    with sqlite3.connect(Path(p2.workdir) / "cache" / "runs.sqlite") as db:
        db.execute("DELETE FROM runs")
    run_gate(p2, {"good": True}, early_stop="off")
    cache = ResultCache(p2.workdir)
    assert cache.repeats(rescored, rescored.primary, rescored.base_config, rescored.cases) == {}
    assert len(cache.repeats(p2, p2.primary, p2.base_config, p2.cases)) == 24
    cache.close()


# -- the stratified bootstrap ----------------------------------------------------------------------
def test_the_stratified_bootstrap_is_narrower_across_strata_and_still_monotone():
    diffs = [1.0] * 10 + [0.0] * 10 + [1.0, 0.0] * 5
    strata = ["aim"] * 10 + ["original"] * 10 + ["aim:b"] * 10
    plain = bootstrap_interval(diffs)
    strat = bootstrap_interval(diffs, strata=strata)
    assert strat[1] - strat[0] < plain[1] - plain[0]
    assert bootstrap_interval(diffs, strata=["x"] * 30) == plain  # one stratum: the plain bootstrap
    higher = list(diffs)
    higher[12] = 1.0
    lo, hi = bootstrap_interval(higher, strata=strata)
    assert lo >= strat[0] and hi >= strat[1]  # positions never depend on values
    r = paired_compare({f"g{i}": 0.0 for i in range(30)}, {f"g{i}": d for i, d in enumerate(diffs)},
                       strata={f"g{i}": s for i, s in enumerate(strata)})  # fmt: skip
    assert (r.ci_low, r.ci_high) == strat


# -- a project to gate ------------------------------------------------------------------------------
def build(config):
    def agent(q: str, hard: bool) -> str:
        if hard and not config["good"]:
            return "wrong"
        return "right"

    return agent


def score(case, output, trace=None):
    return output == "right"


def make_project(tmp_path, n=12, hard=3, **kw):
    cases = [
        fd.Case(f"c{i}", {"q": f"question number {i} about topic {i * 7}", "hard": i < hard})
        for i in range(n)
    ]
    space = fd.SearchSpace([fd.Param("good", [False, True])])
    return fd.Project("ev", build, {"good": False}, cases, score, space, fractions=(0.0, 0.0, 1.0),
                      workdir=str(tmp_path / ".fiden"), code_version="v1", **kw)  # fmt: skip


def scripted_writer():
    """A scripted model that writes as many new, distinct hard cases as each prompt asks for."""
    made = [0]

    def reply(prompt: str) -> str:
        specs = prompt.split("## Specifications")[1].split("## Output")[0]
        out = []
        for _ in re.findall(r"^\d+\. ", specs, re.M):
            made[0] += 1
            k = made[0]
            out.append({"inputs": {"q": f"novel hard request {k} zeta {k * 31} quux {k * 7}", "hard": True},
                        "expected": None, "tags": []})  # fmt: skip
        return json.dumps(out)

    return ScriptedChat(reply)


def _save(run, path):
    path.mkdir(parents=True, exist_ok=True)
    (path / "gate.json").write_text(json.dumps(run.report(), default=str))


def test_insufficient_evidence_ends_with_the_cheapest_next_step(tmp_path):
    p = make_project(tmp_path)
    run = run_gate(p, {"good": True})
    assert run.verdict == "INSUFFICIENT_EVIDENCE"
    step = run.next_step
    assert step["kind"] == "targeted groups" and step["amount"] > 0 and step["runs"] == step["amount"] * 2
    assert "fiden tests generate --to-power --gate {gate} && fiden gate --continue {gate}" in step["line"]
    # paired-v2 runs both arms interleaved, so with no stored base runs it finds out only after; a look
    # that could not have accepted spends nothing
    looks = run.evidence["looks"]["looks"]
    assert [x["rule"] for x in looks] == ["fixed"] and looks[0]["alpha_spent"] == 0
    report = run.report()
    assert report["next_step"]["amount"] == step["amount"] and report["evidence"]["base_scores"]
    # paired-v1 runs the base first and does not run the candidate at all
    v1 = run_gate(make_project(tmp_path / "v1"), {"good": True}, design="paired-v1")
    assert v1.verdict == "INSUFFICIENT_EVIDENCE" and v1.candidate_run is None
    assert [x["rule"] for x in v1.evidence["looks"]["looks"]] == ["not run"]


def test_generated_cases_go_into_a_new_version_and_count_only_once_reviewed(tmp_path):
    p = make_project(tmp_path)
    run = run_gate(p, {"good": True})
    _save(run, tmp_path / "g")
    fp = project_fingerprint(p)
    plan, gen = generate_for_power(p, scripted_writer(), gate_dir=tmp_path / "g", groups=8)
    assert plan is None and len(gen.kept) == 8
    v = gen.version
    assert v.manifest["parent_fingerprint"] == fp and v.status() == {
        "draft": 8,
        "confirmed": 0,
        "rejected": 0,
    }
    assert testsets.test_cases(p, v.id) == p.splits().test  # drafts do not count
    assert project_fingerprint(p) == fp  # the project's own test set is untouched
    with pytest.raises(ValueError, match="review them first"):
        continue_gate(p, tmp_path / "g")
    store = v.store()
    for e in list(store.load().values())[:6]:
        store.review(e.id, "confirm", by="tester")
    ext = testsets.test_cases(p, v.id)
    assert len(ext) == 12 + 6 and project_fingerprint(p, ext) != fp
    prov = ext[-1].meta[testsets.PROVENANCE]
    assert prov["version"] == v.id and prov["stratum"].startswith("aim:")
    # fiden's provenance is not part of a run's cache key: the case runs as it would anywhere
    bare = Case(ext[-1].id, ext[-1].inputs, ext[-1].expected, ext[-1].tags, {})
    assert ResultCache.run_key("x", ext[-1], 0) == ResultCache.run_key("x", bare, 0)


def test_dedupe_drops_copies_and_near_copies_of_every_split():
    known = {
        "a": "Where is my refund for order 1234? It was due last week.",
        "b": "Cancel my subscription now",
    }
    d = testsets.Dedupe(dict(known), 0.6)
    same = Case("x", {"q": "where is my REFUND for order 1234 -- it was due last week"})
    near = Case("y", {"q": "Where is my refund for order 1234? It was due last week, please."})
    new = Case("z", {"q": "My parcel arrived damaged and the box was open"})
    assert d.check(same).startswith("duplicate: same text")
    assert d.check(near).startswith("duplicate: 0.")
    assert d.check(new) is None
    assert d.check(Case("w", {"q": "My parcel arrived damaged and the box was open!"})).startswith(
        "duplicate"
    )


def test_a_generated_copy_of_an_existing_case_is_dropped_and_replaced(tmp_path):
    p = make_project(tmp_path)
    run_gate(p, {"good": True})
    copies = iter(
        [json.dumps([{"inputs": {"q": "question number 1 about topic 7", "hard": True}, "expected": None}])]
    )
    writer = scripted_writer()

    def reply(prompt):
        try:
            return next(copies)
        except StopIteration:
            return writer.complete([{"role": "user", "content": prompt}])

    _, gen = generate_for_power(p, ScriptedChat(reply), groups=1, accept=True)
    assert len(gen.kept) == 1 and any("same text as c1" in why for _, why in gen.dropped)


def test_continuing_reaches_a_verdict_and_records_one_gate(tmp_path):
    p = make_project(tmp_path)
    first = run_gate(p, {"good": True})
    _save(first, tmp_path / "g")
    _, gen = generate_for_power(p, scripted_writer(), gate_dir=tmp_path / "g", accept=True)
    assert len(gen.kept) == first.next_step["amount"]
    run = continue_gate(p, tmp_path / "g")
    assert run.verdict == "ACCEPTED"
    looks = run.evidence["looks"]
    assert looks["gate"] == first.evidence["gate"]  # the same gate
    assert [x["rule"] for x in looks["looks"]] == ["fixed", "e-process"]  # the first spent nothing
    assert looks["threshold"] == pytest.approx(20)  # nothing was spent by the first look
    payload = run.report()
    assert payload["continuation"]["decision"] == "accept" and payload["continuation"]["e_value"] >= 20
    vr = payload["variance_reduction"]
    assert vr["used"] and vr["width_ratio"] < 1 and set(vr["strata"]) >= {"original"}
    assert ancestors(p.workdir, run.fingerprint) == [first.fingerprint]


def test_the_same_candidate_cannot_be_judged_afresh_on_a_grown_test_set(tmp_path):
    p = make_project(tmp_path)
    first = run_gate(p, {"good": True})
    _save(first, tmp_path / "g")
    _, gen = generate_for_power(p, scripted_writer(), gate_dir=tmp_path / "g", groups=10, accept=True)
    continue_gate(p, tmp_path / "g")
    ext = testsets.test_cases(p, gen.version.id)
    again = run_gate(p, {"good": True}, test=ext, test_version=gen.version.id)
    assert again.verdict == "INCONCLUSIVE" and again.stopped == "lineage"
    assert again.evidence["earlier_gate"] == first.evidence["gate"]


def test_only_undecided_gates_continue_and_trials_only_before_the_candidate_ran(tmp_path):
    p = make_project(tmp_path, n=20, hard=12)  # enough failing groups: the gate decides
    decided = run_gate(p, {"good": True})
    assert decided.verdict == "ACCEPTED"
    _save(decided, tmp_path / "g")
    with pytest.raises(ValueError, match="only an INSUFFICIENT_EVIDENCE or INCONCLUSIVE"):
        continue_gate(p, tmp_path / "g")
    q = make_project(tmp_path / "q")
    _save(run_gate(q, {"good": True}), tmp_path / "h")
    with pytest.raises(ValueError, match="nothing new to continue on"):
        continue_gate(q, tmp_path / "h")


def test_a_continuation_that_does_not_yet_show_enough_says_so_and_plans_again(tmp_path):
    p = make_project(tmp_path)
    first = run_gate(p, {"good": True})
    _save(first, tmp_path / "g")
    generate_for_power(p, scripted_writer(), gate_dir=tmp_path / "g", groups=3, accept=True)
    run = continue_gate(p, tmp_path / "g")  # 6 better of 15: e-value 18.1 < 20
    assert run.verdict == "INSUFFICIENT_EVIDENCE"
    assert run.result.evidence["decision"] == "continue"
    assert run.next_step["kind"] == "targeted groups" and run.next_step["plan"]["observed"] == [6, 0]
    _save(run, tmp_path / "g")
    generate_for_power(p, scripted_writer(), gate_dir=tmp_path / "g", accept=True)
    final = continue_gate(p, tmp_path / "g")
    assert final.verdict == "ACCEPTED"
    assert [x["rule"] for x in final.evidence["looks"]["looks"]] == ["fixed", "e-process", "e-process"]


def test_cli_plan_generate_and_continue(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    monkeypatch.syspath_prepend(str(tmp_path))
    (tmp_path / "ev_proj.py").write_text(
        "import fiden as fd\n"
        "def build(config):\n"
        "    return lambda q, hard: 'wrong' if hard and not config['good'] else 'right'\n"
        "def project():\n"
        "    cases = [fd.Case(f'c{i}', {'q': f'question number {i} about topic {i * 7}', 'hard': i < 3})\n"
        "             for i in range(12)]\n"
        "    return fd.Project('p', build, {'good': False}, cases, lambda c, o, t=None: o == 'right',\n"
        "                      fd.SearchSpace([fd.Param('good', [False, True])]), fractions=(0.0, 0.0, 1.0),\n"
        "                      code_version='v1')\n"
    )
    (tmp_path / "cand.json").write_text('{"good": true}')
    gate = ["gate", "ev_proj.py:project", "--candidate", "cand.json", "--quiet", "--out", "g"]
    assert cli.main(gate) == 3
    out = capsys.readouterr().out.strip().splitlines()
    assert out[-1].startswith("NEXT  add ") and "fiden gate --continue g" in out[-1] and "runs)" in out[-1]
    assert cli.main(["power", "ev_proj.py:project", "--plan", "--gate", "g"]) == 0
    printed = capsys.readouterr().out
    assert "minimum detectable effect" in printed and "cheapest: add" in printed
    monkeypatch.setattr(cli.tests, "make_llm", lambda spec: scripted_writer())
    assert cli.main(["tests", "generate", "--to-power", "--gate", "g", "--project", "ev_proj.py:project",
                     "--llm", "scripted"]) == 0  # fmt: skip
    printed = capsys.readouterr().out
    assert "review them: fiden review --tests" in printed
    tests_file = re.search(r"fiden review --tests (\S+)", printed).group(1)
    with pytest.raises(SystemExit, match="review them first"):
        cli.main(["gate", "ev_proj.py:project", "--continue", "g", "--quiet"])
    from fiden.groundtruth import ExpectationStore

    store = ExpectationStore(tests_file)
    for e in store.load().values():
        store.review(e.id, "confirm", by="tester")
    assert cli.main(["gate", "ev_proj.py:project", "--continue", "g", "--quiet"]) == 0
    printed = capsys.readouterr().out
    assert "LOOK  look 2 of gate" in printed and "ACCEPTED" in printed
    saved = json.loads((tmp_path / "g" / "gate.json").read_text())
    assert saved["verdict"] == "ACCEPTED" and saved["continuation"]["decision"] == "accept"
    assert (tmp_path / "g" / "gate.look1.json").exists()  # the earlier look is kept


# -- infra noise is not evidence (fiden.attribution) -------------------------------------------------------
class RateLimitError(Exception):
    pass


NOISE: dict[bool, set[str]] = {False: set(), True: set()}  # config["good"] -> questions a rate limit hits


@fd.llm(name="model")
def _model(q):
    raise RateLimitError("Error code: 429 - rate_limit_error")


def noisy_build(config):
    def agent(q: str, hard: bool) -> str:
        if q in NOISE[config["good"]]:
            return _model(q)
        return build(config)(q, hard)

    return agent


def noisy_project(tmp_path, **kw):
    p = make_project(tmp_path, errors=fd.ErrorRules(retries=0), **kw)
    p.build = noisy_build
    return p


@pytest.fixture
def noise():
    yield NOISE
    for s in NOISE.values():
        s.clear()


def test_a_continuation_look_leaves_infra_runs_out_of_its_evidence(tmp_path, noise):
    def final(p, root):
        first = run_gate(p, {"good": True})
        _save(first, root / "g")
        generate_for_power(p, scripted_writer(), gate_dir=root / "g", groups=12, accept=True)
        return continue_gate(p, root / "g")

    clean = final(noisy_project(tmp_path / "a"), tmp_path / "a")
    noise[True].add("novel hard request 1 zeta 31 quux 7")  # a case the candidate would win hits a rate limit
    noisy = final(noisy_project(tmp_path / "b"), tmp_path / "b")
    assert clean.verdict == noisy.verdict == "ACCEPTED"
    (c_look, n_look) = (r.evidence["looks"]["looks"][-1] for r in (clean, noisy))
    assert n_look["wins"] == c_look["wins"] - 1 and n_look["losses"] == c_look["losses"] == 0
    check = {c.name: c for c in noisy.result.checks}
    assert check["infra noise"].passed and "candidate" in check["infra noise"].detail
    # the case the candidate's runs of which hit it counts at the bottom for the candidate: here a tie
    assert noisy.result.primary.n == clean.result.primary.n


def test_a_continuation_look_past_the_infra_floor_is_inconclusive_and_says_to_rerun(tmp_path, noise):
    p = noisy_project(tmp_path)
    first = run_gate(p, {"good": True})
    _save(first, tmp_path / "g")
    generate_for_power(p, scripted_writer(), gate_dir=tmp_path / "g", groups=12, accept=True)
    noise[True].update(f"novel hard request {k} zeta {k * 31} quux {k * 7}" for k in range(1, 5))
    run = continue_gate(p, tmp_path / "g")
    assert run.verdict == "INCONCLUSIVE" and "infra noise" in run.result.reason
    step = run.next_step
    assert step["kind"] == "infra" and step["runs"] == 4 and "fiden gate --continue" in step["line"]
    assert run.evidence["looks"]["looks"][-1]["wins"] < 12  # the spoiled runs were never counted


def test_the_power_plan_counts_only_runs_that_ran(tmp_path, noise, monkeypatch):
    from fiden.actions import plan_power

    waits: list[float] = []  # the rate-limited runs' backoff, on a stand-in clock
    monkeypatch.setattr("fiden.concurrency.backoff_sleep", waits.append)
    noise[False].update({"question number 0 about topic 0", "question number 5 about topic 35"})
    p = noisy_project(tmp_path)
    run = run_gate(p, {"good": True})
    assert set(run.evidence["base_scores"]) == {f"c{i}" for i in range(12)} - {"c0", "c5"}
    _save(run, tmp_path / "g")
    plan = plan_power(p, gate_dir=tmp_path / "g")
    assert plan.groups == 10 and sum(len(v) for v in plan.profile.groups.values()) == 10
    # the two rate-limited base runs were each made again 4 times (2, 4, 8, 16 s) before they were kept out
    assert sorted(waits) == [2.0, 2.0, 4.0, 4.0, 8.0, 8.0, 16.0, 16.0]
