"""scripts/fidelity_sim.py: small runs of the operating-characteristics table in
docs/concepts/sandbox.md (the pass-rate shift rule fails a biased sandbox the fidelity floor passes,
and leaves a perfect one of a deterministic agent passing)."""

from scripts_support import script

sim = script("fidelity_sim")


def _passes(agent: str, sandbox: str, n: int, retest: int, sims: int, limit: float) -> tuple[int, int]:
    cell = (agent, sandbox, n, retest)
    res = [sim.one(cell, sim._seed(cell, i), (limit,)) for i in range(sims)]
    return sum(r["before"] for r in res), sum(r["after"][limit] for r in res)


def test_a_perfect_sandbox_of_a_deterministic_agent_passes_before_and_after():
    assert _passes("deterministic", "perfect", 50, 0, 5, 0.05) == (5, 5)


def test_a_sandbox_breaking_40pct_of_a_sampling_agents_cases_fails_on_its_shift():
    before, after = _passes("p=0.7", "badly wrong (40%)", 150, 1, 12, 0.25)
    assert after == 0 and before >= after  # the floor alone passes it about 1 time in 8


def test_the_script_prints_its_table(capsys):
    assert (
        sim.main(["--sims", "2", "--sizes", "20", "--retests", "1", "--limits", "0.2", "--only", "perfect"])
        == 0
    )
    out = capsys.readouterr().out
    assert "| deterministic | perfect | 20 | 1 | 1.000 | +0.000 | 100.0% | 100.0% |" in out
