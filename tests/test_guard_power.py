"""A guard suite too small to rule out harm is INCONCLUSIVE, not REJECTED.

The NFL SQL agent's sandbox gate (docs/guides/sandbox.md): the candidate fixed 13 of 21 test cases
(Δ +0.643 over 14 groups, permutation p=5e-05) and made none worse, and the templated-test guard,
8 cases, came out 3 better, 1 worse (Δ +0.25, CI [-0.25, +0.63]). fiden 0.2.0's first rule read a
guard that was not shown non-inferior as REJECTED, "shown worse, or not safe". It was neither: 8
groups cannot bound a drop of 0.02, whatever the candidate does to them. REJECTED needs the guard
shown worse beyond its tolerance; short of that the verdict is INCONCLUSIVE and says how many guard
groups would decide it."""

from __future__ import annotations

import json
import random
import textwrap

import pytest

from fiden.actions import run_gate
from fiden.cli import run
from fiden.evals.cases import Case
from fiden.evals.design import PairedV2
from fiden.evals.gate import GatePolicy, gate
from fiden.evals.guards import (
    GUARD_POWER,
    absorbs,
    groups_needed,
    groups_to_absorb_one,
    groups_to_pass_unchanged,
    guard_check,
    lower_floor,
    passes_unchanged,
)
from fiden.evals.runner import RunResult
from fiden.evals.stats import paired_compare
from fiden.tracing import Trace

# the 13 fixed cases: 5 single-case groups, both cases of 3 two-case groups, one of 2 others: 10 groups
# better, the group differences summing to 9 of 14 (Δ +0.643)
FIXED = {0, 1, 2, 3, 4, 7, 8, 9, 10, 11, 14, 15, 16}
TEMPLATED = {"base": [1, 0, 1, 0, 0, 1, 0, 1], "fix": [1, 1, 1, 0, 1, 1, 1, 0]}
HAND = {"base": [0, 0, 0, 0, 0, 1, 0, 0], "fix": [1, 1, 1, 1, 1, 1, 0, 0]}


def _run(scores: dict[str, float], side: str) -> RunResult:
    return RunResult({"side": side}, [Trace(f"{side}-{k}", "run", {}, case_id=k,
                                            outcome={"score": v, "passed": v >= 1}) for k, v in scores.items()])  # fmt: skip


def _nfl():
    """The NFL gate: 21 test cases in 14 groups, 13 fixed and none broken; the two 8-case guards as its
    runs scored them (results/sandbox's cache: templated 3 better / 1 worse, hand-written 5 better)."""
    groups = [f"g{i:02d}" for i in range(14)] + [f"g{i:02d}" for i in range(7)]
    test = [Case(f"t{i:02d}", {"i": i}, meta={"group": g}) for i, g in enumerate(groups)]
    fixed = {f"t{i:02d}" for i in FIXED}
    base = {c.id: 0.0 for c in test}
    cand = {c.id: 1.0 if c.id in fixed else 0.0 for c in test}
    templated = [Case(f"tpl{i}", {"i": i}) for i in range(8)]
    tb = dict(zip([c.id for c in templated], TEMPLATED["base"], strict=True))
    tc = dict(zip([c.id for c in templated], TEMPLATED["fix"], strict=True))
    hand = [Case(f"hw{i}", {"i": i}) for i in range(8)]
    hb = dict(zip([c.id for c in hand], HAND["base"], strict=True))
    hc = dict(zip([c.id for c in hand], HAND["fix"], strict=True))
    guards = {"templated test": (_run(tb, "gb"), _run(tc, "gc"), templated),
              "hand-written test": (_run(hb, "hb"), _run(hc, "hc"), hand)}  # fmt: skip
    return test, _run(base, "b"), _run(cand, "c"), guards


def _paired(test):
    return {"design": PairedV2(draws=2000), "plan": {}, "tags": {c.id: [] for c in test}}


def test_the_nfl_gate_is_inconclusive_not_rejected():
    test, base, cand, guards = _nfl()
    r = gate(base, cand, test, guards=guards, paired=_paired(test))
    by = {c.name: c for c in r.checks}
    assert by["test improvement"].passed and by["case regressions"].passed
    tpl = by["guard: templated test"]
    g = r.guards["templated test"]
    assert (g.delta, g.ci_low, g.ci_high, g.n) == (0.25, -0.25, 0.625, 8)  # the NFL gate's, exactly
    assert not tpl.passed and tpl.status == "undecided" and tpl.label == "UNDECIDED"
    assert r.verdict == "INCONCLUSIVE" and r.finding == "inconclusive" and not r.rejected
    # the reason names the guard and what would decide it, not the test split
    assert r.reason.startswith("guard templated test: not shown non-inferior or worse")
    assert "8 groups" in r.reason and "more guard groups" in r.reason
    d = r.to_dict()["inconclusive"]
    assert d["kind"] == "guard" and d["guards"]["templated test"]["groups_needed"] > 8
    assert "harm" not in r.to_dict()


def test_a_guard_shown_worse_beyond_its_tolerance_still_rejects():
    test, base, cand, _ = _nfl()
    g = [Case(f"e{i}", {"i": i}) for i in range(30)]
    worse = {"e2e": (_run({c.id: 1.0 for c in g}, "gb"), _run({c.id: 1.0 if i >= 8 else 0.0
                                                              for i, c in enumerate(g)}, "gc"), g)}  # fmt: skip
    r = gate(base, cand, test, guards=worse, paired=_paired(test))
    chk = next(c for c in r.checks if c.name == "guard: e2e")
    assert not chk.passed and chk.status == "" and "shown worse" in chk.detail
    assert r.verdict == "REJECTED"


@pytest.mark.parametrize(("broken", "verdict"), [(5, "REJECTED"), (4, "INCONCLUSIVE")])
def test_every_case_of_a_tiny_guard_broken_is_shown_worse_from_five(broken, verdict):
    """5 of 5 guard cases broken: sign test p = 1/32, shown worse. 4 of 4: p = 1/16, which chance
    gives one time in 16, so the check says 4 cases are too few rather than calling it harm."""
    test, base, cand, _ = _nfl()
    g = [Case(f"s{i}", {"i": i}) for i in range(broken)]
    guards = {"safety": (_run({c.id: 1.0 for c in g}, "gb"), _run({c.id: 0.0 for c in g}, "gc"), g)}
    r = gate(base, cand, test, guards=guards, paired=_paired(test))
    assert r.verdict == verdict and not r.accepted


def test_an_underpowered_guard_never_accepts():
    """The rule only moves REJECTED to INCONCLUSIVE: the checks that decide ACCEPTED are unchanged."""
    test, base, cand, guards = _nfl()
    for policy in (GatePolicy(), GatePolicy(guard_margin=0.0), GatePolicy(guard_margin=0.2)):
        r = gate(base, cand, test, policy, guards=guards, paired=_paired(test))
        assert not r.accepted and r.verdict == "INCONCLUSIVE"


def test_a_guard_next_to_a_test_split_shown_worse_is_rejected_for_the_test_split():
    test, base, cand, guards = _nfl()
    r = gate(cand, base, test, guards=guards, paired=_paired(test))  # the candidate undoes the 13 fixes
    assert r.verdict == "REJECTED" and r.harm


def test_the_guard_check_says_what_each_outcome_means():
    same = {str(i): 1.0 for i in range(189)}
    passed = guard_check("g", paired_compare(same, same), [0.0] * 189, GatePolicy(), {})
    assert passed.passed and passed.status == ""  # 189 unchanged groups: shown non-inferior
    tolerant = paired_compare({"a": 1.0, "b": 1.0}, {"a": 1.0, "b": 1.0})
    small = guard_check("g", tolerant, [0.0, 0.0], GatePolicy(), {})
    assert small.status == "undecided" and "about 189 groups" in small.detail  # 2 are too few to tell
    diffs = [1.0, 1.0, 1.0, -1.0, 0.0, 0.0, 0.0, 0.0]
    b = {str(i): 0.5 for i in range(8)}
    r = paired_compare(b, {k: v + d / 2 for (k, v), d in zip(b.items(), diffs, strict=True)})
    undecided = guard_check("templated test", r, [d / 2 for d in diffs], GatePolicy(), {})
    assert undecided.status == "undecided" and "can't rule out" in undecided.detail
    unscored = guard_check("g", tolerant, [0.0, 0.0], GatePolicy(), {"candidate": 1})
    assert not unscored.passed and unscored.status == ""  # a candidate that crashes on guard cases


def test_groups_needed_is_what_the_guard_rule_decides_80_percent_of_the_time():
    """The normal-approximation size, checked against the guard's own rule (the bootstrap CI's lower
    bound at -margin) on guards of that size drawn from the NFL guard's outcomes."""
    diffs = [1.0, 1.0, 1.0, -1.0, 0.0, 0.0, 0.0, 0.0]
    k = groups_needed(diffs, GatePolicy())
    assert k is not None and 30 <= k["groups"] <= 80 and k["to_show"] == "non-inferior"
    rng = random.Random(7)
    passed = 0
    for _ in range(200):
        d = [rng.choice(diffs) for _ in range(k["groups"])]
        r = paired_compare(
            {str(i): 0.0 for i in range(len(d))}, {str(i): x for i, x in enumerate(d)}, resamples=1000
        )
        passed += r.ci_low >= -0.02
    assert passed / 200 >= GUARD_POWER - 0.08  # about 80%, as planned (sampling error at 200 sims)
    assert groups_needed([-0.02] * 4, GatePolicy()) is None  # a drop at the margin: no size decides it
    worse = groups_needed([-1.0, -1.0, 0.0, 0.0], GatePolicy())
    assert worse is not None and worse["to_show"] == "worse"


def test_absorbs_is_the_number_of_worse_groups_a_guard_survives():
    assert absorbs(8, GatePolicy()) == 0  # one worse group, none better, fails an 8-group guard
    assert absorbs(400, GatePolicy()) >= 1


def test_the_guard_bound_does_not_collapse_when_no_group_changed():
    """The bootstrap of 8 unchanged groups resamples to [0, 0]; 0 of 8 worse is consistent with a third
    of them breaking, so the floor (Wilson on one observation per group) keeps the bound honest."""
    p = GatePolicy()
    z2 = 1.959963984540054**2
    assert lower_floor([0.0] * 8, p) == pytest.approx(-z2 / (8 + z2))  # about -0.33
    assert not passes_unchanged(188, p) and passes_unchanged(189, p)
    assert groups_to_pass_unchanged(p) == 189 and groups_to_absorb_one(p) == 280
    assert (
        lower_floor([1.0, 1.0, 1.0, -1.0, 0.0, 0.0, 0.0, 0.0], p) > -0.25
    )  # the NFL's: the bootstrap's is lower


@pytest.mark.parametrize(("size", "verdict"), [(8, "INCONCLUSIVE"), (188, "INCONCLUSIVE"), (189, "ACCEPTED")])
def test_a_real_gain_next_to_an_unchanged_guard_is_accepted_once_the_guard_can_show_it(size, verdict):
    """Before the floor an 8-case guard passed whenever no group came out worse, so one with 10% of its
    passing runs broken (which a run once a side often misses) let 42% of real gains through."""
    test, base, cand, _ = _nfl()
    g = [Case(f"u{i}", {"i": i}) for i in range(size)]
    same = {c.id: 1.0 if i % 3 else 0.0 for i, c in enumerate(g)}
    guards = {"other": (_run(same, "gb"), _run(same, "gc"), g)}
    r = gate(base, cand, test, guards=guards, paired=_paired(test))
    assert r.verdict == verdict and not r.rejected
    if verdict == "INCONCLUSIVE":
        chk = next(c for c in r.checks if c.name == "guard: other")
        assert chk.status == "undecided" and r.guards["other"].ci_low < -0.02 < r.guards["other"].ci_high
        need = r.to_dict()["inconclusive"]["guards"]["other"]
        assert (need["groups_needed"], need["more"]) == (189, 189 - size)


# -- end to end: fiden gate on a project with the NFL's shape ------------------------------------------
PROJECT = textwrap.dedent("""
    import fiden as fd

    TEST_GROUPS = [f"g{i:02d}" for i in range(14)] + [f"g{i:02d}" for i in range(7)]
    FIXED = {0, 1, 2, 3, 4, 7, 8, 9, 10, 11, 14, 15, 16}
    TEMPLATED = {"base": [1, 0, 1, 0, 0, 1, 0, 1], "fix": [1, 1, 1, 0, 1, 1, 1, 0]}
    HAND = {"base": [0, 0, 0, 0, 0, 1, 0, 0], "fix": [1, 1, 1, 1, 1, 1, 0, 0]}
    N_TEMPLATED = int(__import__("os").environ.get("GUARD_CASES", "8"))

    def build(config):
        fix = bool(config.get("fix"))

        def agent(kind, i):
            if kind == "test":
                return "pass" if fix and i in FIXED else "fail"
            if kind == "templated":
                row = TEMPLATED["fix" if fix else "base"]
                return "pass" if row[i % 8] else "fail"
            return "pass" if HAND["fix" if fix else "base"][i] else "fail"

        return agent

    def score(case, out, trace=None):
        return out == "pass"

    cases = [fd.Case(f"t{i:02d}", {"kind": "test", "i": i}, meta={"group": g, "split": "test"})
             for i, g in enumerate(TEST_GROUPS)]
    guards = [fd.Suite("templated test", [fd.Case(f"tpl{i}", {"kind": "templated", "i": i})
                                          for i in range(N_TEMPLATED)], score),
              fd.Suite("hand-written test", [fd.Case(f"hw{i}", {"kind": "hand", "i": i}) for i in range(8)], score)]
    project = fd.Project("nfl-shape", build, {"fix": False}, cases, score,
                         fd.SearchSpace([fd.Param("fix", [False, True])]), guards=guards,
                         max_similarity=1.01,  # the groups are the ones given: no near-duplicates merged
                         workdir=__import__("os").environ["FIDEN_TEST_WORKDIR"], code_version="v1")
""")


@pytest.fixture
def nfl_project(tmp_path, monkeypatch):
    (tmp_path / "nfl_shape.py").write_text(PROJECT)
    (tmp_path / "candidate.json").write_text(json.dumps({"fix": True}))
    monkeypatch.setenv("FIDEN_TEST_WORKDIR", str(tmp_path / ".fiden"))
    monkeypatch.chdir(tmp_path)
    monkeypatch.syspath_prepend(str(tmp_path))
    return tmp_path


def test_fiden_gate_on_the_nfl_shape_exits_inconclusive_and_says_what_to_add(nfl_project, capsys):
    code = run(["gate", "nfl_shape.py:project", "--candidate", "candidate.json", "--out", "g"])
    out = capsys.readouterr().out
    assert code == 2, out
    assert "INCONCLUSIVE" in out and "REJECTED" not in out
    assert "UNDECIDED guard: templated test" in out
    record = json.loads((nfl_project / "g" / "gate.json").read_text())
    assert record["verdict"] == "INCONCLUSIVE" and record["finding"] == "inconclusive"
    assert record["inconclusive"]["kind"] == "guard"
    step = record["inconclusive"]["next_step"]
    assert "templated test" in step and "guard" in step


def test_more_guard_cases_decide_it_and_the_test_split_is_read_again_not_looked_at_anew(
    nfl_project, monkeypatch
):
    """The fix the verdict names: grow the guard to the size it gave and gate again. The test split's
    runs come from the result cache, so the re-gate decides at the level of the look already made."""
    from fiden.project import load_project

    first = run_gate(load_project("nfl_shape.py:project"), {"fix": True})
    assert first.verdict == "INCONCLUSIVE" and first.next_step["kind"] == "guard"
    need = first.result.guard_undecided["templated test"]
    assert first.next_step["amount"] == need["more"] and first.next_step["runs"] == 2 * need["more"]
    monkeypatch.setenv("GUARD_CASES", str(need["groups_needed"]))
    again = run_gate(load_project("nfl_shape.py:project", fresh=True), {"fix": True})  # the grown guard
    assert again.verdict == "ACCEPTED", again.reasons
    assert again.evidence["level"] == pytest.approx(first.evidence["level"])  # the same look, read again
    test_phase = next(
        x for x in again.timing["phases"] if x["name"] == "gate: base and candidate, interleaved"
    )
    assert test_phase["runs_made"] == 0 and test_phase["runs_reused"] == 42  # no test run made again
    fresh = next(c for c in again.checks if c.name == "test set fresh")
    assert fresh.detail == "this test set has had 2 looks (limit 10)"  # the grown guard: a new fingerprint


def test_a_continuation_of_a_guard_undecided_gate_says_to_add_guard_cases(nfl_project):
    assert (
        run(["gate", "nfl_shape.py:project", "--candidate", "candidate.json", "--out", "g", "--quiet"]) == 2
    )
    from fiden.actions import continue_gate
    from fiden.project import load_project

    with pytest.raises(ValueError, match="only a guard suite too small"):
        continue_gate(load_project("nfl_shape.py:project"), "g")


# -- the sealed gate: verdict-only reasons --------------------------------------------------------------
def test_the_sealed_gate_says_guard_undecided_not_guard_failed():
    from types import SimpleNamespace as NS

    from fiden.sealed.gate import REASONS, coarse, coarse_record

    test, base, cand, guards = _nfl()
    r = gate(base, cand, test, guards=guards, paired=_paired(test))
    run_ = NS(verdict=r.verdict, checks=r.checks, result=r, stopped=None)
    assert coarse(run_) == ("INCONCLUSIVE", "guard_undecided", REASONS["guard_undecided"])
    seen = coarse_record(r.to_dict())  # what a proposing agent reads of the gate's record
    assert seen == {
        "verdict": "INCONCLUSIVE",
        "reason": "guard_undecided",
        "message": REASONS["guard_undecided"],
    }
    assert not any(ch.isdigit() for ch in seen["message"])  # no number about any case
    # a guard shown worse is still guard_failed, and an undecided guard never masks another rejection
    g = [Case(f"e{i}", {"i": i}) for i in range(30)]
    worse = {"e2e": (_run({c.id: 1.0 for c in g}, "gb"), _run({c.id: 0.0 for c in g}, "gc"), g)}
    r = gate(base, cand, test, guards=worse, paired=_paired(test))
    assert coarse(NS(verdict=r.verdict, checks=r.checks, result=r, stopped=None))[:2] == (
        "REJECTED",
        "guard_failed",
    )
    r = gate(cand, base, test, guards=guards, paired=_paired(test))  # shown worse on the test split
    assert coarse(NS(verdict=r.verdict, checks=r.checks, result=r, stopped=None))[:2] == (
        "REJECTED",
        "shown_worse",
    )


# -- before any run: fiden power and fiden doctor -----------------------------------------------------
def test_fiden_power_and_doctor_warn_about_a_guard_too_small_to_rule_out_harm(nfl_project, capsys):
    from fiden.actions import power_check
    from fiden.onboard.doctor import Doctor
    from fiden.project import load_project

    check = power_check(load_project("nfl_shape.py:project"))
    assert [g.name for g in check.tight_guards] == ["templated test", "hand-written test"]
    assert check.to_dict()["guards"][0] == {"name": "templated test", "groups": 8, "absorbs": 0,
                                            "to_absorb_one": check.guards[0].to_absorb_one, "margin": 0.02,
                                            "tight": True, "unchanged": False,
                                            "to_pass_unchanged": 189}  # fmt: skip
    assert check.guards[0].to_absorb_one == 280
    run(["power", "nfl_shape.py:project"])
    out = capsys.readouterr().out
    assert (
        "warning: guard templated test: 8 groups: too few to show non-inferiority (margin 0.02) even if the "
        "candidate changes none of them" in out
    )
    doc = Doctor(project="nfl_shape.py:project", environ={}).run()
    row = next(c for c in doc.checks if c.name == "guard suites")
    assert row.status == "WARN" and "'templated test'" in row.fix and "INCONCLUSIVE" in row.fix


def test_a_guard_large_enough_to_absorb_a_worse_group_passes_the_doctor(nfl_project, monkeypatch):
    from fiden.onboard.doctor import Doctor

    monkeypatch.setenv("GUARD_CASES", "400")
    doc = Doctor(project="nfl_shape.py:project", environ={}).run()
    row = next(c for c in doc.checks if c.name == "guard suites")
    assert row.status == "WARN" and "'templated test'" not in row.fix  # the hand-written one is still 8
    assert "guard templated test: 400 groups: non-inferior (margin 0.02) with up to" in row.detail
