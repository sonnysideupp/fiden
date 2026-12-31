"""The gate's design, as the calibration study measured it (docs/concepts/gate-statistics.md, "How
accurate is the gate"): no limit on the share of groups worse, early stopping on the improvement test
only. A flaky toy agent stands in for a real one: each case passes with probability 0.3, 0.5 or 0.7,
and the candidate fixes a share of the failing runs. No model calls."""

from __future__ import annotations

import hashlib
import json
import random
import threading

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
    run = run_gate(flaky_project(tmp_path, n=200), {"fix": 0.4}, design="default")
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
