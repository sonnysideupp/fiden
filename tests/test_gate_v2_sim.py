"""scripts/gate_v2_sim.py on its synthetic profile: small runs of the pinned results in
docs/guides/fast-gates.md (the paired-v2 design keeps its level and finds real effects)."""

from scripts_support import script

from fiden.evals.design import PairedV2

sim = script("gate_v2_sim")


def test_a_a_gates_rarely_accept_and_effects_are_found():
    prof = sim.synthetic()
    design = PairedV2(draws=300, must_pass=("category:adversarial",))
    aa = [sim.paired_gate(prof, dict(prof.base), design, 3, s, 0.05) for s in range(40)]
    assert sum(a for a, _, _ in aa) <= 6  # 5% of 40 is 2; 6 or more has chance below 2%
    better = sim.fix(prof, 0.35)
    found = [sim.paired_gate(prof, better, design, 3, s, 0.05, sequential=True) for s in range(10)]
    assert sum(a for a, _, _ in found) >= 8
    assert all(runs < 2 * 5 * len(prof.cases) for _, runs, _ in found)


def test_the_script_prints_its_table(capsys):
    assert sim.main(["--sims", "2", "--power-sims", "1", "--draws", "100", "--only", "nothing stored"]) == 0
    out = capsys.readouterr().out
    assert "| A/A, nothing stored | 1 |" in out and "relabellings per test" in out
