"""Paired statistics for comparing a candidate against a baseline on the same cases.

Both systems are scored on identical cases, so differences are compared case by case (paired), which
needs far fewer cases than comparing two independent accuracies. Cases that are variants of one
original are resampled together (cluster bootstrap), because they are not independent evidence."""

from __future__ import annotations

import math
import random
from collections import defaultdict
from dataclasses import dataclass


@dataclass
class PairedResult:
    n: int  # paired units (case groups)
    baseline: float
    candidate: float
    delta: float
    ci_low: float
    ci_high: float
    wins: int  # groups where the candidate is better
    losses: int  # groups where the candidate is worse
    p_value: float  # two-sided sign test on wins vs losses

    def to_dict(self) -> dict:
        return dict(self.__dict__)


def group_means(scores: dict[str, float], groups: dict[str, str]) -> dict[str, float]:
    acc: dict[str, list[float]] = defaultdict(list)
    for cid, v in scores.items():
        acc[groups.get(cid, cid)].append(v)
    return {g: sum(v) / len(v) for g, v in acc.items()}


def sign_test(wins: int, losses: int) -> float:
    """Exact two-sided binomial test of wins vs losses (ties dropped): McNemar's exact test when scores
    are pass/fail."""
    n = wins + losses
    if n == 0:
        return 1.0
    k = min(wins, losses)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2**n
    return min(1.0, 2 * tail)


def paired_compare(
    baseline: dict[str, float],
    candidate: dict[str, float],
    groups: dict[str, str] | None = None,
    resamples: int = 4000,
    confidence: float = 0.95,
    seed: int = 0,
) -> PairedResult:
    """`baseline` / `candidate` map case id -> score (already averaged over trials). Only cases scored
    by both are compared."""
    groups = groups or {}
    shared = sorted(set(baseline) & set(candidate))
    b = group_means({c: baseline[c] for c in shared}, groups)
    c = group_means({k: candidate[k] for k in shared}, groups)
    keys = sorted(b)
    diffs = [c[k] - b[k] for k in keys]
    n = len(diffs)
    if n == 0:
        return PairedResult(0, 0.0, 0.0, 0.0, 0.0, 0.0, 0, 0, 1.0)
    mean = sum(diffs) / n
    rng = random.Random(seed)
    boots = sorted(sum(diffs[rng.randrange(n)] for _ in range(n)) / n for _ in range(resamples))
    alpha = (1 - confidence) / 2
    lo = boots[int(alpha * (resamples - 1))]
    hi = boots[int((1 - alpha) * (resamples - 1))]
    wins = sum(d > 1e-9 for d in diffs)
    losses = sum(d < -1e-9 for d in diffs)
    return PairedResult(
        n,
        sum(b.values()) / n,
        sum(c.values()) / n,
        mean,
        lo,
        hi,
        wins,
        losses,
        sign_test(wins, losses),
    )


def wilson(passed: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson score interval for one pass rate."""
    if n == 0:
        return 0.0, 1.0
    p = passed / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return max(0.0, centre - half), min(1.0, centre + half)
