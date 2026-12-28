"""Run the held-out gate on a project: the base config and a candidate on the test split (and every
guard suite), then `fiden.evals.gate.gate`. What `fiden gate` and `fd.assert_gate` share.

The gate stops before running anything it does not need:
- when the tests changed (`expected_fingerprint` differs from the project's): REJECTED, nothing run;
- when the runs it would make are more than `max_runs` (runs answered from the result cache are free):
  INCONCLUSIVE, nothing run;
- when the base config's test results show that no candidate could be accepted on this test split:
  INSUFFICIENT_EVIDENCE, the candidate not run.
`run_anyway` runs the cases in the first and last of these anyway."""

from __future__ import annotations

import dataclasses
import json
from dataclasses import dataclass, field
from pathlib import Path

from fiden.evals.gate import Check, GateLedger, GatePolicy, GateResult, gate, project_fingerprint
from fiden.evals.power import Power, best_case
from fiden.evals.runner import RunResult
from fiden.limits import UsageWait
from fiden.project import Project


@dataclass
class GateReport:
    verdict: str  # ACCEPTED, REJECTED, INCONCLUSIVE or INSUFFICIENT_EVIDENCE
    fingerprint: str  # of the test cases, scorer and guards the candidate was judged on
    expected_fingerprint: str | None
    change: dict  # the candidate's differences from the base config
    confidence: float = 0.95
    checks: list[Check] = field(default_factory=list)
    result: GateResult | None = None  # None when the gate stopped before comparing
    power: Power | None = None
    stopped: str | None = None  # "fingerprint", "budget" or "power": why nothing (more) was run
    headline: str | None = None  # why it stopped, short
    note: str | None = None  # what stopping means and what to do about it
    runs: int = 0  # agent runs made (results read from the cache are not counted)
    base_run: RunResult | None = field(default=None, repr=False)
    candidate_run: RunResult | None = field(default=None, repr=False)

    @property
    def accepted(self) -> bool:
        return self.verdict == "ACCEPTED"

    @property
    def failed_checks(self) -> list[Check]:
        return [c for c in self.checks if not c.passed]

    @property
    def reasons(self) -> list[str]:
        """Why the candidate was not accepted: each failed check, then what stopping meant."""
        out = [f"{c.name}: {c.detail}" for c in self.failed_checks]
        return out + ([self.note] if self.note else [])

    @property
    def line(self) -> str:
        """The verdict with the test improvement and its confidence interval, in one line."""
        r = self.result
        if r is None:
            return f"{self.verdict}: {self.headline or '; '.join(self.reasons)}"
        p = r.primary
        if p.n == 0:
            return f"{self.verdict}: no test case was scored on both sides"
        return (
            f"{self.verdict}: test {p.baseline:.1%} -> {p.candidate:.1%}, Δ {p.delta:+.3f}, {self.confidence:.0%} CI "
            f"[{p.ci_low:+.3f}, {p.ci_high:+.3f}] over {p.n} case groups; {p.wins} better, {p.losses} worse"
        )

    def to_dict(self) -> dict:
        if self.result is not None:
            return self.result.to_dict()
        return {
            "accepted": self.accepted,
            "verdict": self.verdict,
            "checks": [c.__dict__ for c in self.checks],
            **({"power": self.power.to_dict()} if self.power is not None else {}),
            **({"reason": self.note} if self.note else {}),
        }


def load_candidate(path: str | Path) -> tuple[dict, str | None]:
    """A candidate config file (it may hold only the changes) and, when it comes from `fiden optimize
    --out`, the fingerprint it was found against (run.json beside it)."""
    path = Path(path)
    run_file = path.with_name("run.json")
    expected = json.loads(run_file.read_text()).get("fingerprint") if run_file.exists() else None
    return json.loads(path.read_text()), expected


def planned_runs(opt, project: Project, suites: list[tuple]) -> int:
    """Agent runs the suites would make: every run, less those the result cache answers."""
    seen, total = set(), 0
    for suite, config, cases in suites:
        trials = suite.trials or project.trials
        key = opt.cache.key(project, suite, config, cases) if opt.cache is not None else None
        if key is not None and key in seen:
            continue  # the same config twice (a candidate equal to the base): run once
        seen.add(key)
        hit = opt.cache.get(key) if key is not None else None
        if hit is None:
            total += trials * len(cases)
        else:  # runs that never happened or were never scored are made again
            total += sum(
                1 for t in hit.traces if t.outcome.get("unavailable") or t.outcome.get("scorer_error")
            )
    return total


def run_gate(
    project: Project,
    candidate: dict,
    *,
    expected_fingerprint: str | None = None,
    policy: GatePolicy | None = None,
    trials: int | None = None,
    max_runs: int | None = None,
    usage_wait: UsageWait | None = None,
    run_anyway: bool = False,
    progress: bool = False,
) -> GateReport:
    """Gate `candidate` (a full config, or only its changes) against the project's base config on the
    held-out test split. See the module doc for when it stops early."""
    from fiden.optimize.engine import Optimizer, record_uses

    if trials:
        project = dataclasses.replace(project, trials=trials)
    candidate = {**project.base_config, **candidate}
    project.space.validate(candidate, project.base_config)
    policy = policy or GatePolicy()
    test = project.splits().test
    actual = project_fingerprint(project, test)
    change = {k: v for k, v in candidate.items() if project.base_config.get(k) != v}
    report = GateReport("REJECTED", actual, expected_fingerprint, change, policy.confidence)
    if expected_fingerprint is not None and expected_fingerprint != actual and not run_anyway:
        # decided before any run: a gate on different tests can only fail "tests untouched"
        report.checks = [Check("tests untouched", False, f"fingerprint {actual} != {expected_fingerprint}")]
        report.stopped = "fingerprint"
        report.headline = "the tests changed; no test case was run"
        report.note = ("the test cases, scorer or a guard suite differ from the ones this candidate is judged "
                       "against; no test case was run")  # fmt: skip
        return report
    opt = Optimizer(project, [], verbose=False, progress=progress, usage_wait=usage_wait, policy=policy)
    suites = [(project.primary, project.base_config, test), (project.primary, candidate, test)]
    suites += [(g, c, g.cases) for g in project.guards for c in (project.base_config, candidate)]
    if max_runs is not None and (need := planned_runs(opt, project, suites)) > max_runs:
        report.verdict, report.stopped = "INCONCLUSIVE", "budget"
        report.headline = f"the gate needs {need} agent runs and max_runs is {max_runs}; nothing was run"
        report.note = (f"{report.headline}. Results already in the result cache are free: allow more runs "
                       "(max_runs, --fiden-max-runs), or run the gate once without a cap")  # fmt: skip
        return report
    base_run = opt.run_suite(project.primary, project.base_config, test)
    report.base_run = base_run
    power = best_case(base_run.scores(), {c.id: c.group for c in test}, policy)
    report.power = power
    complete = {c.id for c in test} <= set(base_run.scores())
    if complete:  # the base config's own test results: what `fiden optimize` checks before searching
        GateLedger(project.workdir).save_base(actual, project.base_config, base_run.scores(),
                                              project.code_version)  # fmt: skip
    if power.possible is False and complete and not run_anyway:
        report.verdict, report.stopped, report.runs = "INSUFFICIENT_EVIDENCE", "power", opt.evaluations
        report.headline = f"{power.summary()}; the candidate was not run"
        report.note = ("on this test split no change could be accepted, so a verdict would say nothing about "
                       "the candidate: add test cases the base config fails")  # fmt: skip
        return report
    cand_run = opt.run_suite(project.primary, candidate, test)
    report.candidate_run = cand_run
    guards = {
        g.name: (opt.run_suite(g, project.base_config), opt.run_suite(g, candidate), g.cases)
        for g in project.guards
    }
    uses = record_uses(GateLedger(project.workdir), actual, candidate, project.guards)
    result = gate(
        base_run,
        cand_run,
        test,
        policy,
        guards=guards,
        test_uses=uses,
        expected_fingerprint=expected_fingerprint,
        actual_fingerprint=actual,
    )
    report.result, report.checks, report.verdict = result, result.checks, result.verdict
    report.power, report.runs = result.power, opt.evaluations
    return report
