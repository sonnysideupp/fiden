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
    p_better: float = 1.0  # one-sided sign test: P(at least `wins` of the disagreeing groups by chance)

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


def sign_test_greater(wins: int, losses: int) -> float:
    """Exact one-sided binomial test that the candidate wins more often than it loses (ties dropped):
    P(at least `wins` of `wins + losses` fair coin flips). 4 wins and 0 losses give 1/16 = 0.0625."""
    n = wins + losses
    if n == 0:
        return 1.0
    return min(1.0, sum(math.comb(n, i) for i in range(wins, n + 1)) / 2**n)


def sign_alpha(confidence: float) -> float:
    """The level of the gate's one-sided sign test: 0.05 at the default 95% confidence."""
    return 1 - confidence


def shows_improvement(r: PairedResult, min_delta: float, confidence: float) -> bool:
    """The gate's improvement rule: the paired bootstrap CI's lower bound clears the margin AND the exact
    one-sided sign test is significant at `sign_alpha(confidence)`. The bootstrap alone is lenient on
    few groups (4 better and 0 worse resample to a lower bound above 0, while p = 0.0625); the sign test
    is exact at any n, so at least 5 groups must improve with none worse at the default policy."""
    return r.ci_low > min_delta and r.p_better <= sign_alpha(confidence) + 1e-12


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
        sign_test_greater(wins, losses),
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


def cluster_mean(
    values: dict[str, list[float]], resamples: int = 4000, confidence: float = 0.95, seed: int = 0
) -> tuple[float, float, float]:
    """(mean, CI low, CI high) of values that come in groups (several runs of one case group are not
    independent): the mean over all values, and a bootstrap interval that resamples whole groups."""
    groups = [v for v in values.values() if v]
    total = sum(len(v) for v in groups)
    if not total:
        return 0.0, 0.0, 1.0
    mean = sum(sum(v) for v in groups) / total
    rng = random.Random(seed)
    boots = []
    for _ in range(resamples):
        pick = [groups[rng.randrange(len(groups))] for _ in groups]
        boots.append(sum(sum(v) for v in pick) / sum(len(v) for v in pick))
    boots.sort()
    alpha = (1 - confidence) / 2
    return mean, boots[int(alpha * (resamples - 1))], boots[int((1 - alpha) * (resamples - 1))]


def _wealth(xs: list[float], c: float = 0.8) -> float:
    """Capital of a bettor who wagers, on each observation x in [-1, 1], that its mean is positive:
    wealth *= 1 + lam * x, with lam chosen from earlier observations only (aGRAPA: lam = mean /
    (variance + mean^2), clipped to [0, c]). If the true mean is <= 0 this is a nonnegative
    supermartingale, so by Ville's inequality it ever reaches 1/alpha with probability <= alpha."""
    wealth, n, total, sq = 1.0, 0, 0.0, 0.0
    for x in xs:
        mean = (total + 0.0) / (n + 1)  # shrunk toward 0 by one pseudo-observation
        var = (sq + 0.25) / (n + 1) - mean**2
        lam = min(max(mean / max(var + mean**2, 1e-9), 0.0), c)
        wealth *= 1 + lam * x
        n, total, sq = n + 1, total + x, sq + x * x
    return wealth


def sequential_decision(diffs: list[float], alpha: float = 0.05) -> str | None:
    """Anytime-valid paired decision on per-group differences (candidate - baseline) in [-1, 1].

    'win' once there is strong evidence the candidate is better, 'loss' once it is worse, None until
    then. You may call it after every group and stop at the first decision: the chance of ever
    declaring a wrong direction stays <= alpha / 2 per side. (A fixed-n test such as a bootstrap CI or
    a sign test, re-checked after every group, does not have this guarantee.) Ties move neither bettor,
    so like the sign test only disagreeing groups carry evidence; unlike it, a large mean shift counts
    for more than a small one."""
    threshold = 2 / alpha
    if _wealth([-d for d in diffs]) >= threshold:
        return "loss"
    if _wealth(diffs) >= threshold:
        return "win"
    return None
