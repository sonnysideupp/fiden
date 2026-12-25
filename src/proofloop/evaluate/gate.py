"""The merge gate: is a candidate config really better than the baseline, on cases it never saw?

A candidate passes only if every check holds:
- it improves the held-out score, with a paired confidence interval above the margin;
- it does not lose more held-out case groups than allowed;
- every guard suite (other components, end-to-end, safety) is non-inferior;
- the cases and scorers it was judged on are byte-for-byte the ones fixed before optimizing
  (an optimizer that can rewrite its tests will "pass" them);
- the runs replayed cleanly enough to trust (few calls fell back to live execution)."""

from __future__ import annotations

import hashlib
import inspect
import json
from dataclasses import dataclass, field

from proofloop.evaluate.cases import Case
from proofloop.evaluate.runner import RunResult
from proofloop.evaluate.scoring import Scorer
from proofloop.evaluate.stats import PairedResult, paired_compare


def fingerprint(cases: list[Case], scorer: Scorer) -> str:
    """Hash of the cases and the scorer's source code."""
    h = hashlib.sha256()
    for c in sorted(cases, key=lambda c: c.id):
        h.update(json.dumps(c.to_dict(), sort_keys=True, default=str).encode())
    try:
        src = inspect.getsource(scorer)
    except (OSError, TypeError):
        src = repr(scorer)
    h.update(src.encode())
    return h.hexdigest()[:16]


@dataclass
class GatePolicy:
    min_delta: float = 0.0  # held-out improvement the CI's lower bound must exceed
    confidence: float = 0.95
    max_loss_share: float = 0.10  # at most this share of held-out groups may get worse
    guard_margin: float = 0.02  # guards may drop by at most this much (CI lower bound)
    max_replay_miss_rate: float = 0.5  # share of replayable calls that fell back to live execution


@dataclass
class Check:
    name: str
    passed: bool
    detail: str


@dataclass
class GateResult:
    accepted: bool
    primary: PairedResult
    guards: dict[str, PairedResult] = field(default_factory=dict)
    checks: list[Check] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "accepted": self.accepted,
            "primary": self.primary.to_dict(),
            "guards": {k: v.to_dict() for k, v in self.guards.items()},
            "checks": [c.__dict__ for c in self.checks],
        }


def _groups(cases: list[Case]) -> dict[str, str]:
    return {c.id: c.group for c in cases}


def _miss_rate(run: RunResult) -> float:
    hits = sum(t.meta.get("replay", {}).get("hits", 0) for t in run.traces)
    misses = run.replay_misses
    return misses / (hits + misses) if hits + misses else 0.0


def gate(
    baseline: RunResult,
    candidate: RunResult,
    cases: list[Case],
    policy: GatePolicy | None = None,
    guards: dict[str, tuple[RunResult, RunResult, list[Case]]] | None = None,
    expected_fingerprint: str | None = None,
    scorer: Scorer | None = None,
) -> GateResult:
    policy = policy or GatePolicy()
    primary = paired_compare(
        baseline.scores(), candidate.scores(), _groups(cases), confidence=policy.confidence
    )
    checks = [
        Check(
            "held-out improvement",
            primary.ci_low > policy.min_delta,
            f"Δ {primary.delta:+.3f}, {policy.confidence:.0%} CI [{primary.ci_low:+.3f}, {primary.ci_high:+.3f}], "
            f"n={primary.n}, sign-test p={primary.p_value:.3g}",
        ),
        Check(
            "few regressions",
            primary.losses <= policy.max_loss_share * max(primary.n, 1),
            f"{primary.losses} of {primary.n} groups got worse, {primary.wins} got better",
        ),
    ]
    guard_results = {}
    for name, (g_base, g_cand, g_cases) in (guards or {}).items():
        r = paired_compare(g_base.scores(), g_cand.scores(), _groups(g_cases), confidence=policy.confidence)
        guard_results[name] = r
        checks.append(
            Check(
                f"guard: {name}",
                r.ci_low >= -policy.guard_margin,
                f"Δ {r.delta:+.3f}, CI [{r.ci_low:+.3f}, {r.ci_high:+.3f}], n={r.n}",
            )
        )
    if expected_fingerprint is not None and scorer is not None:
        actual = fingerprint(cases, scorer)
        checks.append(
            Check(
                "tests untouched",
                actual == expected_fingerprint,
                f"fingerprint {actual}"
                + ("" if actual == expected_fingerprint else f" != {expected_fingerprint}"),
            )
        )
    rate = _miss_rate(candidate)
    checks.append(
        Check(
            "replay fidelity",
            rate <= policy.max_replay_miss_rate,
            f"{rate:.0%} of replayable calls ran live",
        )
    )
    return GateResult(all(c.passed for c in checks), primary, guard_results, checks)
