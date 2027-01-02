"""scripts/guard_sim.py: small runs of the guard table in docs/concepts/gate-statistics.md (a guard
too small to rule out harm is INCONCLUSIVE, never ACCEPTED or REJECTED for want of cases; a guard
broken badly enough is REJECTED)."""

from scripts_support import script

sim = script("guard_sim")


def _verdicts(name: str, n: int, gates: int) -> list[str]:
    cases, base = sim._profile()
    sc = next(s for s in sim.SCENARIOS if s.name == name)
    return [sim.one_gate((cases, base, n, sc, 200), s) for s in range(gates)]


def test_a_real_gain_next_to_an_unchanged_8_case_guard_is_inconclusive_not_rejected():
    v = _verdicts("test +fix 0.35, guard unchanged", 8, 12)
    assert set(v) == {"INCONCLUSIVE"}  # 8 guard groups can neither show it safe nor show it harmful


def test_a_guard_broken_badly_is_rejected_once_it_has_the_cases_to_show_it():
    v = _verdicts("test +fix 0.35, guard broken 0.3", 300, 6)  # REJECTED 100% of 1,000 gates at 300 cases
    assert v.count("REJECTED") >= 5 and "ACCEPTED" not in v


def test_the_script_prints_its_table(capsys):
    assert sim.main(["--sims", "2", "--sizes", "8", "--draws", "100", "--only", "guard churn"]) == 0
    out = capsys.readouterr().out
    assert "| test +fix 0.35, guard churn (break 0.1, fix 0.1) | 8 | 2 |" in out
