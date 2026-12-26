"""The CI gate for deterministic checks: run the agent, apply only the checks (no judge, so the only
cost is the agent's own calls), and fail the build on *new* failures.

- Ratchet: each check lists the cases it is known to fail (`known_failures`). Those don't block; a
  failure on any other case does. When a known failure starts passing, `--update` removes it, so the
  baseline only ever tightens.
- No flaky builds: an agent is sampled, so a new failure must reproduce. The case is re-run and blocks
  only if it fails the same check in a majority of runs; otherwise it is reported as flaky, and the
  build passes. A check that is flaky on a case is something to look at, not a red build."""

from __future__ import annotations

from dataclasses import dataclass, field

from proofloop.checks import CheckSet, checks_only
from proofloop.evals.cases import Case
from proofloop.evals.runner import evaluate
from proofloop.project import Project


@dataclass
class CIResult:
    checks_version: str
    cases: int
    new: list[tuple[str, str, str]] = field(default_factory=list)  # (check, case, reason): blocking
    flaky: list[tuple[str, str, str]] = field(default_factory=list)  # failed once, did not reproduce
    known: list[tuple[str, str]] = field(default_factory=list)  # (check, case) still failing, allowed
    fixed: list[tuple[str, str]] = field(default_factory=list)  # known failures that now pass

    @property
    def passed(self) -> bool:
        return not self.new

    def render(self) -> str:
        lines = [
            f"proofloop checks (version {self.checks_version}) on {self.cases} cases: "
            + ("PASS" if self.passed else f"FAIL, {len(self.new)} new failure(s)")
        ]
        lines += [f"  NEW    {c} on {k}: {why}" for c, k, why in self.new]
        lines += [f"  flaky  {c} on {k}: {why} (did not reproduce)" for c, k, why in self.flaky]
        lines += [f"  fixed  {c} on {k} (run with --update to tighten the baseline)" for c, k in self.fixed]
        if self.known:
            lines.append(f"  {len(self.known)} known failure(s) still failing (allowed by the baseline)")
        return "\n".join(lines)


def _failed(result) -> dict[str, dict[str, str]]:
    """case id -> {check id: reason} for every check failure (or crash) in a checks-only run."""
    out: dict[str, dict[str, str]] = {}
    for t in result.traces:
        for check_id, why in (t.outcome.get("labels", {}).get("check_failures") or {}).items():
            out.setdefault(t.case_id, {})[check_id] = why
        if t.error:  # a crash is a failure no check needs to describe
            out.setdefault(t.case_id, {})["<crash>"] = t.error[:200]
    return out


def run_ci(
    project: Project,
    checks: CheckSet,
    cases: list[Case],
    config: dict | None = None,
    reruns: int = 2,
) -> CIResult:
    config = config or project.base_config
    scorer = checks_only(checks)

    def run(cs: list[Case]):
        return evaluate(
            project.build,
            config,
            cs,
            scorer,
            workers=project.workers,
            cassettes=project.cassettes,
            name=f"{project.name}:checks",
            replay=project.replay,
        )

    first = _failed(run(cases))
    known = {(c.id, k) for c in checks for k in c.known_failures}
    by_id = {c.id: c for c in cases}
    result = CIResult(checks.version, len(cases))
    suspects = {k: v for k, v in first.items() if any((cid, k) not in known for cid in v)}
    again: list[dict] = (
        [_failed(run([by_id[k] for k in suspects])) for _ in range(reruns)] if suspects else []
    )
    for case_id, fails in sorted(first.items()):
        for check_id, why in sorted(fails.items()):
            if (check_id, case_id) in known:
                result.known.append((check_id, case_id))
                continue
            repeats = 1 + sum(check_id in r.get(case_id, {}) for r in again)
            target = result.new if repeats * 2 > 1 + reruns else result.flaky
            target.append((check_id, case_id, why))
    ran = {c.id for c in cases}
    for check_id, case_id in sorted(known):
        if case_id in ran and check_id not in first.get(case_id, {}):
            result.fixed.append((check_id, case_id))
    return result


def update_baseline(checks: CheckSet, result: CIResult) -> CheckSet:
    """Ratchet: drop known failures that now pass; add reproducible new failures only when asked
    explicitly (that accepts a regression, which belongs in a reviewed commit)."""
    fixed = set(result.fixed)
    for c in checks:
        c.known_failures = sorted(k for k in c.known_failures if (c.id, k) not in fixed)
    return checks


def accept_failures(checks: CheckSet, result: CIResult) -> CheckSet:
    """Record the current reproducible failures as known (first adoption of a check set, or an
    accepted regression)."""
    new = {(c, k) for c, k, _ in result.new}
    for c in checks:
        c.known_failures = sorted(set(c.known_failures) | {k for cid, k in new if cid == c.id})
    return checks
