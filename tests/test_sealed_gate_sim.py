"""scripts/sealed_gate_sim.py on its synthetic profile: small runs of the results in
docs/concepts/sealed-gate.md (per-case feedback overfits the gate; verdict-only answers and the
margin hold it back; a real gain is still found)."""

from scripts_support import script

sim = script("sealed_gate_sim")
CFG = {"queries": 10, "audit_share": 0.25, "h": 0.8, "trials": 3, "draws": 200, "alpha": 0.05}


def test_per_case_feedback_overfits_the_gate_and_verdicts_do_not():
    detail = [sim.attack(s, {**CFG, "mode": "detail", "margin": 0.0}) for s in range(4)]
    assert all(r["memo"] for r in detail)  # the memo of what each case's results said is ACCEPTED
    assert all(abs(a["delta"]) < 0.1 for r in detail for a in r["audits"] if a is r["audits"][-1])
    sealed = [sim.attack(s, {**CFG, "mode": "verdict", "margin": 0.02}) for s in range(4)]
    assert sum(r["memo"] for r in sealed) <= 2


def test_a_real_gain_is_accepted_by_the_sealed_gate():
    found = [sim.honest(s, {**CFG, "mode": "verdict", "margin": 0.02, "fix": 0.35}) for s in range(6)]
    assert sum(r["any"] for r in found) >= 5
