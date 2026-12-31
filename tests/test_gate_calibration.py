"""The gate's design, as the calibration study measured it (docs/concepts/gate-statistics.md, "How
accurate is the gate"): no limit on the share of groups worse, early stopping on the improvement test
only. A flaky toy agent stands in for a real one: each case passes with probability 0.3, 0.5 or 0.7,
and the candidate fixes a share of the failing runs. No model calls."""

from __future__ import annotations

import hashlib
import json
import random
import threading

import pytest

import fiden as fd
from fiden.actions import run_gate
from fiden.evals.cases import Case
from fiden.evals.gate import GatePolicy, gate
from fiden.evals.runner import RunResult
from fiden.evals.sequential import GroupSequential, fixed_rule
from fiden.tracing import Trace

RATES = (0.3, 0.5, 0.7)


def flaky_project(tmp_path, n: int = 200, trials: int = 1) -> fd.Project:
    lock = threading.Lock()
    calls: dict[tuple[str, int], int] = {}

    def build(config):
        key = json.dumps(config, sort_keys=True)
        fix = float(config.get("fix", 0.0))

        def agent(i: int) -> str:
            with lock:
                k = calls.get((key, i), 0)
                calls[(key, i)] = k + 1
            seed = int(hashlib.sha256(f"{i}|{k}|{fix}".encode()).hexdigest()[:12], 16)
            p = RATES[i % 3] + fix * (1 - RATES[i % 3])
            return "pass" if random.Random(seed).random() < p else "fail"

        return agent

    cases = [fd.Case(f"c{i:03d}", {"i": i}) for i in range(n)]
    return fd.Project("flaky", build, {"fix": 0.0}, cases, lambda case, out, trace=None: out == "pass",
                      fd.SearchSpace([fd.Param("fix", [0.0, 0.4])]), fractions=(0.0, 0.0, 1.0),
                      workdir=str(tmp_path / ".fiden"), code_version="v1", trials=trials)  # fmt: skip


def _run(scores: dict[str, list[float]], side: str = "x") -> RunResult:
    traces = []
    for cid, runs in scores.items():
        for k, s in enumerate(runs):
            t = Trace(f"{side}-{cid}-{k}", "run", {}, case_id=cid, meta={"trial": k})
            t.outcome = {"score": s, "passed": s >= 1}
            traces.append(t)
    return RunResult({"side": side}, traces)


def test_a_real_gain_on_a_flaky_agent_is_not_stopped_or_blocked_by_the_share_of_groups_worse(tmp_path):
    """A +20-point gain on a flaky agent makes about 13% of its groups worse by chance. fiden 0.1
    stopped this gate early ("the test checks could not pass") once more than 10% of the test groups
    were worse, and could never have accepted it: the share worse by chance is the agent's."""
    run = run_gate(flaky_project(tmp_path, n=200), {"fix": 0.4}, design="paired-v1")
    r = run.result
    assert r.primary.losses > 0.10 * r.primary.n  # the old limit would have failed
    assert run.early is not None and run.early.decision != "reject"  # no stop for want of a share
    assert "few regressions" not in {c.name for c in r.checks}
    assert run.verdict == "ACCEPTED", r.reason


def test_early_stopping_reads_the_improvement_test_only():
    # 20 groups run: 8 better, 4 worse (20% worse); 20 more to come. The improvement test can still
    # pass, so stopping now would decide on something the full gate does not test
    base = {f"c{i}": (0.0 if i % 2 else 1.0) for i in range(40)}
    seq = GroupSequential(base, {}, GatePolicy(), mode="exact", batch=20, seed=0)
    first = seq.batches()[0]
    cand = {}
    fails = [c for c in first if base[c] == 0.0]
    passes = [c for c in first if base[c] == 1.0]
    for c in fails[:8]:
        cand[c] = 1.0
    for c in fails[8:]:
        cand[c] = 0.0
    for c in passes[:4]:
        cand[c] = 0.0
    for c in passes[4:]:
        cand[c] = 1.0
    assert seq.look(cand) is None and not seq.state.stopped
    # 20 better, 6 worse of 40 (15% worse): the improvement test passes, and nothing else is read
    base = {f"c{i}": (1.0 if i >= 20 else 0.0) for i in range(40)}
    cand = {**base, **{f"c{i}": 1.0 for i in range(20)}, **{f"c{i}": 0.0 for i in range(20, 26)}}
    assert fixed_rule(base, cand, {}, GatePolicy())


def test_a_net_gain_with_chance_losses_is_accepted_and_a_case_shown_worse_rejects():
    cases = [Case(f"c{i}", {}) for i in range(60)]
    # five trials a case: 30 cases fixed outright, 9 with one fewer pass (chance), the rest the same
    base = {c.id: [0.0] * 5 if i < 30 else [1.0, 1.0, 1.0, 1.0, 0.0] for i, c in enumerate(cases)}
    cand = {c.id: [1.0] * 5 if i < 30 else list(base[c.id]) for i, c in enumerate(cases)}
    for i in range(30, 39):
        cand[f"c{i}"] = [1.0, 1.0, 1.0, 0.0, 0.0]
    r = gate(_run(base, "b"), _run(cand, "c"), cases, trials=5)
    assert r.primary.losses == 9 and r.verdict == "ACCEPTED"  # 15% of groups worse, none significantly
    reg = next(c for c in r.checks if c.name == "case regressions")
    assert reg.passed and "0 of 60 cases flagged" in reg.detail
    # three cases that pass every base trial and fail every candidate trial (p = 1/252 each): over 60
    # cases Benjamini-Hochberg flags them, and more than one flagged case rejects
    for i in (57, 58, 59):
        base[f"c{i}"], cand[f"c{i}"] = [1.0] * 5, [0.0] * 5
    r = gate(_run(base, "b"), _run(cand, "c"), cases, trials=5)
    reg = next(c for c in r.checks if c.name == "case regressions")
    assert not reg.passed and "c58" in reg.detail and "c59" in reg.detail
    assert r.verdict == "REJECTED"  # a significance test that flags cases decides against the change


def test_one_run_a_case_says_no_case_can_be_flagged():
    cases = [Case(f"c{i}", {}) for i in range(20)]
    base = {c.id: [1.0 if i % 2 else 0.0] for i, c in enumerate(cases)}
    r = gate(_run(base, "b"), _run(base, "c"), cases)
    reg = next(c for c in r.checks if c.name == "case regressions")
    assert reg.passed and "no single case can be shown worse" in reg.detail


# -- paired-v2 is the default design; paired-v1 (fiden 0.1's default) is kept ---------------------------
def test_paired_v2_is_the_default_design(tmp_path):
    from fiden.evals.design import DEFAULT_DESIGN, design_args

    assert DEFAULT_DESIGN == "paired-v2" and design_args(None)["design"] == "paired-v2"
    run = run_gate(flaky_project(tmp_path, n=40), {"fix": 0.4})
    assert run.design["name"] == "paired-v2" and run.report()["design"]["name"] == "paired-v2"
    assert any("stratified permutation p=" in c.detail for c in run.checks if c.name == "test improvement")


def test_paired_v1_is_kept_for_reproducing_earlier_gates_and_says_so(tmp_path):
    from fiden.evals.design import design_args

    assert design_args({"design": "paired-v1"}) == {"design": "paired-v1"}
    run = run_gate(flaky_project(tmp_path, n=40), {"fix": 0.4}, design="paired-v1")
    assert run.report()["design"]["name"] == "paired-v1" and run.early is not None
    assert any("sign-test p=" in c.detail for c in run.checks if c.name == "test improvement")


def test_default_is_no_longer_a_design_name(tmp_path, capsys, monkeypatch):
    import pytest

    from fiden import cli, settings
    from fiden.evals.design import check_design

    with pytest.raises(ValueError, match="paired-v1"):
        check_design("default")
    (tmp_path / "fiden.toml").write_text('[gate]\ndesign = "default"\n')
    with pytest.raises(ValueError, match="fiden 0.1's default is paired-v1"):
        settings.load(tmp_path)
    monkeypatch.chdir(tmp_path)
    (tmp_path / "fiden.toml").write_text("")
    (tmp_path / "c.json").write_text("{}")  # the design is refused, not the missing candidate
    assert cli.run(["gate", "x:y", "--candidate", "c.json", "--design", "default"]) == 64
    assert "fiden 0.1's default is paired-v1" in capsys.readouterr().err


def test_a_gate_json_written_by_fiden_0_1_still_renders(capsys):
    """tests/fixtures/gate_0_1: `fiden gate --out` from fiden 0.2.0.dev at d0a87cf, the last commit with
    the share-based "few regressions" check and no design record for the default design."""
    from pathlib import Path

    from fiden import cli
    from fiden.compare import load, markdown

    where = Path(__file__).parent / "fixtures" / "gate_0_1"
    comp = load(where)
    assert comp.verdict == "INCONCLUSIVE" and comp.design_name == "paired-v1" and not comp.design
    assert "few regressions" in {c["name"] for c in comp.checks}
    assert "sign test at alpha" in markdown.report(comp)
    assert cli.run(["compare", str(where), "--limit", "2"]) == 0
    out = capsys.readouterr().out
    assert "INCONCLUSIVE" in out and "few regressions: 2 of 12 groups got worse" in out


def test_a_fresh_look_after_the_alpha_is_spent_is_not_run(tmp_path):
    """paired-v2's test spends its whole level: a re-gate on fresh runs (here: after a commit) could
    not accept at any evidence, so fiden says so before running anything, instead of running every
    case and blaming the test set's size."""
    project = flaky_project(tmp_path, n=40)
    assert run_gate(project, {"fix": 0.4}).verdict in ("ACCEPTED", "INCONCLUSIVE")
    again = flaky_project(tmp_path, n=40)
    again.code_version = "v2"
    run = run_gate(again, {"fix": 0.4})
    assert run.verdict == "INSUFFICIENT_EVIDENCE" and run.stopped == "alpha"
    assert run.result is None and run.runs == 0
    assert "spent all of its 0.05 alpha" in run.note
    # the same code reads the first look's runs again: that look's verdict, no new spend
    assert run_gate(flaky_project(tmp_path, n=40), {"fix": 0.4}).stopped is None


def test_a_paired_v2_re_gate_from_the_cache_fits_any_run_cap(tmp_path):
    # the cap counted every planned base run as new, so a re-gate the cache answers whole needed 40
    # runs for nothing and stopped as "budget"
    first = run_gate(flaky_project(tmp_path, n=40), {"fix": 0.4}, design="paired-v2")
    again = run_gate(flaky_project(tmp_path, n=40), {"fix": 0.4}, design="paired-v2", max_runs=0)
    assert again.stopped is None and again.runs == 0 and again.verdict == first.verdict


# -- fiden power: the flakiness-aware number, paired-v2, and clustered flakiness -------------------------
FLAKY_PROJECT = """
import hashlib
import random

import pytest

import fiden as fd

RATES = (0.15, 0.5, 0.85, 1.0, 0.0)
CALLS = {}


def build(config):
    fix = float(config.get("fix", 0.0))

    def agent(i):
        k = CALLS[(fix, i)] = CALLS.get((fix, i), -1) + 1  # every run a fresh draw: a flaky agent
        seed = int(hashlib.sha256(f"{i}|{k}|{fix}".encode()).hexdigest()[:12], 16)
        p = RATES[i % 5] + fix * (1 - RATES[i % 5])
        return "pass" if random.Random(seed).random() < p else "fail"

    return agent


def project():
    cases = [fd.Case(f"c{i:03d}", {"i": i}) for i in range(300)]
    return fd.Project("flakytoy", build, {"fix": 0.0}, cases, lambda case, out, trace=None: out == "pass",
                      fd.SearchSpace([fd.Param("fix", [0.0, 0.3])]), fractions=(0.3, 0.3, 0.4),
                      code_version="v1")
"""


def test_fiden_power_headlines_the_gain_a_flaky_agent_needs_and_says_when_it_cannot_know(
    tmp_path, monkeypatch, capsys
):
    """fiden 0.1's `fiden power` said "the smallest gain it can certify is about +5 points ... noise
    makes it larger" for this agent (two in five cases a coin flip); a gate on it needs about +12."""
    from fiden import cli
    from fiden.evals.power import detectable_lift

    monkeypatch.chdir(tmp_path)
    monkeypatch.syspath_prepend(str(tmp_path))
    (tmp_path / "toy_flaky.py").write_text(FLAKY_PROJECT)
    spec = "toy_flaky.py:project"
    assert cli.main(["eval", spec, "--split", "test", "--spend-test-look", "--quiet"]) == 0
    capsys.readouterr()
    assert cli.main(["power", spec]) == 0
    once = capsys.readouterr().out
    floor = detectable_lift(140)
    assert f"about +{floor * 100:.0f} points" not in once and "noise makes it larger" not in once
    assert "how flaky its cases are is not measured" in once
    assert (
        "measure it: a second base run on the test cases, fiden eval --split test --spend-test-look --trials 2"
        in once
    )
    assert cli.main(["eval", spec, "--split", "test", "--spend-test-look", "--trials", "2", "--quiet"]) == 0
    capsys.readouterr()
    assert cli.main(["power", spec]) == 0
    measured = capsys.readouterr().out
    mde = int(measured.split("detects a gain of about +")[1].split(" points")[0])
    assert 10 <= mde <= 15 and mde >= 2 * floor * 100  # the truth (simulated): +11.5
    assert "with the cases as flaky as the base config's runs show" in measured
    assert cli.main(["power", spec, "--design", "paired-v1"]) == 0
    v1 = int(capsys.readouterr().out.split("detects a gain of about +")[1].split(" points")[0])
    assert v1 >= mde  # paired-v1's sign test needs at least as much


def test_the_power_plan_predicts_paired_v2s_permutation_test():
    """The plan had no model of paired-v2: it priced every gate as paired-v1's sign test."""
    from fiden.evals.design import PairedV2, compare
    from fiden.evals.plan import Rule, group_outcome, mix, power

    rates = [(0.15, 0.5, 0.85)[i % 3] for i in range(60)]
    policy, fix, sims, accepted = GatePolicy(), 0.35, 150, 0
    for s in range(sims):
        rng = random.Random(s)
        base = {f"c{i}": [float(rng.random() < p) for _ in range(2)] for i, p in enumerate(rates)}
        cand = {
            f"c{i}": [float(rng.random() < p + fix * (1 - p)) for _ in range(2)] for i, p in enumerate(rates)
        }
        out = compare(base, cand, {c: c for c in base}, {}, PairedV2(draws=1000, seed=s), policy.alpha, 0.0)
        accepted += out.improved
    predicted = power(
        Rule.for_design(policy, "paired-v2"), mix([group_outcome((p,), fix, 2) for p in rates]), 60
    )
    assert abs(predicted - accepted / sims) < 0.1, (predicted, accepted / sims)


def test_flakiness_that_clusters_within_groups_is_modelled():
    """AppWorld: 29 of 162 tasks flipped between two runs, in 13 of 54 scenarios where 24 would if they
    were spread evenly. A case whose group-mates never flip is steadier than the pooled flakiness says."""
    from fiden.evals.plan import profile

    runs, groups = {}, {}
    for g in range(30):
        for c in range(3):
            cid = f"g{g}c{c}"
            groups[cid] = f"g{g}"
            runs[cid] = [1.0, 0.0] if g < 6 else ([1.0, 1.0] if c else [0.0, 0.0])
    scores = {c: sum(r) / len(r) for c, r in runs.items()}
    prof = profile(scores, groups, 1, runs)
    assert prof.cluster > 0.9
    steady = prof.groups["g10"]  # (0, 0), (1, 1), (1, 1): mates that never flip
    flaky = prof.groups["g0"]
    assert min(steady) < 0.05 and max(steady) > 0.95  # near what its runs show
    assert all(0.3 < p < 0.7 for p in flaky)


# -- INCONCLUSIVE, not REJECTED, while the interval still holds the planned gain ----------------------------
def _continuation_gate(wins: int, losses: int, ties: int, alpha_spent: float, target: float):
    from fiden.evals.continuation import GateLooks, Look

    base, cand = {}, {}
    for i in range(wins):  # a big gain on a few groups
        base[f"w{i}"], cand[f"w{i}"] = [0.0], [1.0]
    for i in range(losses):  # a small loss on many
        base[f"l{i}"], cand[f"l{i}"] = [0.05], [0.0]
    for i in range(ties):
        base[f"t{i}"], cand[f"t{i}"] = [0.5], [0.5]
    cases = [Case(c, {"c": c}) for c in sorted(base)]
    looks = GateLooks(
        "g", 0.05, [Look(0, "f", None, 10, 3, 0, "fixed", alpha_spent, "INCONCLUSIVE", level=0.05)]
    )
    return gate(
        _run(base, "b"),
        _run(cand, "c"),
        cases,
        GatePolicy(),
        continuation={"looks": looks, "target_effect": target},
    )


def test_a_continuation_shown_worse_by_counts_but_whose_interval_holds_the_planned_gain_is_inconclusive():
    """AppWorld proposal 1: REJECTED on 28 of 54 groups, its CI [-16.7, +11.9] holding the +8 it was
    planned for. Here the e-process reads 12 groups slightly worse against 2 much better as worse
    (loss-side e-value 24 >= 20), while the mean is +0.047 and its CI holds the +0.10 planned."""
    r = _continuation_gate(2, 12, 16, 0.0, 0.10)
    assert r.evidence["decision"] == "reject" and r.primary.ci_low <= 0.10 <= r.primary.ci_high
    assert r.verdict == "INCONCLUSIVE" and not r.harm
    assert "still contains the +0.100 the change was planned for" in r.undecided["why"]
    # planned for more than the interval holds: shown worse than that, REJECTED as before
    assert _continuation_gate(2, 12, 16, 0.0, 0.5).verdict == "REJECTED"


def test_a_continuation_with_no_alpha_left_is_not_a_rejection():
    """It used to read REJECTED ("no alpha is left"): nothing against the candidate, only no budget to
    accept it with, and paired-v2's fresh look spends the whole budget."""
    r = _continuation_gate(10, 0, 20, 0.05, 0.10)
    assert r.evidence["decision"] == "exhausted" and r.verdict == "INCONCLUSIVE" and not r.harm
    assert "judge it on a new test set" in r.undecided["next_step"]


def test_a_spent_gate_is_refused_before_cases_are_generated_or_runs_made_for_it(tmp_path):
    """A paired-v2 look that is INCONCLUSIVE spent the whole alpha. `fiden gate --continue` used to
    answer "fiden tests generate --to-power --gate DIR first": paid generation for a continuation
    that could never accept."""
    from fiden.actions import continue_gate, generate_for_power

    project = flaky_project(tmp_path, n=40)
    run = run_gate(project, {"fix": 0.0}, design="paired-v2")  # A/A
    assert run.verdict == "INCONCLUSIVE"
    shows_gain = run.result.primary.delta > 1e-9  # no gain: "don't ship it", whatever the alpha
    assert ("judge it on a new test set" in run.result.undecided["next_step"]) == shows_gain
    (tmp_path / "g").mkdir()
    (tmp_path / "g" / "gate.json").write_text(json.dumps(run.report(), default=str))
    with pytest.raises(ValueError, match="spent all of its 0.05 alpha"):
        continue_gate(project, tmp_path / "g")
    with pytest.raises(ValueError, match="spent all of its 0.05 alpha"):
        generate_for_power(project, None, gate_dir=tmp_path / "g", groups=3, accept=True)
