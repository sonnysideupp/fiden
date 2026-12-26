"""The optimizer must not reward fitting the training cases, and must not wear out its test set."""

import proofloop as pl
from proofloop.evals import GateLedger, GatePolicy, exact_match
from proofloop.optimize import Optimizer, Param, SearchSpace, SweepProposer

QUESTIONS = [f"what is {i} plus {i}, asked in a way that is unique number {i * 7919}" for i in range(90)]


def _project(tmp_path):
    cases = [pl.Case(f"c{i}", {"q": q}, expected=2 * i) for i, q in enumerate(QUESTIONS)]
    train_ids = {c.id for c in pl.split(cases).train}
    memorized = {c.inputs["q"]: c.expected for c in cases if c.id in train_ids}

    def build(config):
        def run(q):
            if config["mode"] == "memorize":  # perfect on train, useless elsewhere
                return memorized.get(q, -1)
            if config["mode"] == "solve":
                return 2 * int(q.split()[2])
            return 0

        return run

    return pl.Project(
        "overfit",
        build,
        {"mode": "zero"},
        cases,
        exact_match,
        SearchSpace([Param("mode", ["zero", "memorize", "solve"])]),
        code_version="t",
        workdir=str(tmp_path),
    )


def test_train_only_gain_is_caught_on_validation(tmp_path):
    p = _project(tmp_path)
    p.space = SearchSpace([Param("mode", ["zero", "memorize"])])
    report = Optimizer(p, [SweepProposer()], rounds=2, verbose=False).run()
    mem = next(e for e in report.history if e.config["mode"] == "memorize")
    assert mem.result.mean == 1.0 and mem.val is not None and mem.val.mean == 0.0
    assert report.best_config == {"mode": "zero"} and report.gate is None
    assert any("overfitting" in m for m in report.messages)


def test_real_fix_passes_and_test_budget_is_enforced(tmp_path):
    p = _project(tmp_path)
    report = Optimizer(p, [SweepProposer()], rounds=2, verbose=False).run()
    assert report.best_config == {"mode": "solve"} and report.gate.accepted
    assert any(c.name == "test set fresh" and c.passed for c in report.gate.checks)
    # Pretend many other candidates were already judged on this exact test set.
    ledger = GateLedger(tmp_path)
    for i in range(12):
        ledger.record(report.fingerprint, {"mode": f"other-{i}"})
    again = Optimizer(
        p, [SweepProposer()], rounds=2, verbose=False, policy=GatePolicy(max_test_uses=10)
    ).run()
    fresh = next(c for c in again.gate.checks if c.name == "test set fresh")
    assert not fresh.passed and not again.gate.accepted
