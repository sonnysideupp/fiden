"""Paired statistics for comparing a candidate against a baseline on the same cases.

Both systems are scored on identical cases, so differences are compared case by case (paired), which
needs far fewer cases than comparing two independent accuracies. Cases that are variants of one
original are resampled together (cluster bootstrap), because they are not independent evidence."""

from __future__ import annotations

import functools
import math
import operator
import random
from collections import defaultdict
from dataclasses import dataclass
from statistics import NormalDist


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


def paired_diffs(
    baseline: dict[str, float], candidate: dict[str, float], groups: dict[str, str] | None = None
) -> tuple[list[str], list[float], dict[str, float], dict[str, float]]:
    """(group keys in sorted order, candidate - baseline per group, baseline group means, candidate
    group means) over the cases scored by both: the paired units every comparison here works on."""
    groups = groups or {}
    shared = sorted(set(baseline) & set(candidate))
    b = group_means({c: baseline[c] for c in shared}, groups)
    c = group_means({k: candidate[k] for k in shared}, groups)
    keys = sorted(b)
    return keys, [c[k] - b[k] for k in keys], b, c


def bootstrap_interval(
    diffs: list[float],
    resamples: int = 4000,
    confidence: float = 0.95,
    seed: int = 0,
    strata: list[str] | None = None,
) -> tuple[float, float]:
    """Percentile bootstrap interval of the mean of `diffs`. The resampled positions depend only on
    `seed`, `resamples`, len(diffs) and the strata, never on the values, so each bound is a
    nondecreasing function of every diff: raising any group's difference can never lower the
    interval. The early-stopping gate relies on this (`fiden.evals.sequential`).

    With `strata` (a label per diff), each resample draws within every stratum as many positions as
    it has (a stratified bootstrap): the variance between strata is not resampled, only the variance
    within them. That is the right interval when the number of groups in each stratum was fixed
    before any outcome was seen (see `fiden.evals.testsets`); strata of one group are pooled first."""
    n = len(diffs)
    layout = _layout(strata) if strata is not None else None
    if layout is None:
        picks = _resample_positions(n, resamples, seed)
    else:
        picks = _strata_positions(layout, resamples, seed)
    boots = sorted(sum(pick(diffs)) / n for pick in picks)
    alpha = (1 - confidence) / 2
    return boots[int(alpha * (resamples - 1))], boots[int((1 - alpha) * (resamples - 1))]


def _layout(strata: list[str]) -> tuple[tuple[int, ...], ...] | None:
    """Positions per stratum, strata of fewer than two pooled together; None when that leaves one."""
    by: dict[str, list[int]] = {}
    for i, s in enumerate(strata):
        by.setdefault(s, []).append(i)
    small = [i for v in by.values() if len(v) < 2 for i in v]
    parts = [tuple(v) for _, v in sorted(by.items()) if len(v) >= 2]
    if small:
        if len(small) >= 2 or not parts:
            parts.append(tuple(sorted(small)))
        else:  # one lone group: into the largest stratum
            big = max(range(len(parts)), key=lambda k: len(parts[k]))
            parts[big] = tuple(sorted(parts[big] + tuple(small)))
    return tuple(parts) if len(parts) > 1 else None


@functools.lru_cache(maxsize=16)
def _resample_positions(n: int, resamples: int, seed: int) -> tuple:
    """The positions each bootstrap resample draws (an itemgetter per resample), in the order
    random.Random(seed) draws them: one table per (n, resamples, seed), reused by every comparison
    of that size (the early-stopping gate compares at every look)."""
    rng = random.Random(seed)
    out = []
    for _ in range(resamples):
        idx = [rng.randrange(n) for _ in range(n)]
        out.append(operator.itemgetter(*idx) if n > 1 else (lambda xs: (xs[0],)))
    return tuple(out)


@functools.lru_cache(maxsize=16)
def _strata_positions(layout: tuple[tuple[int, ...], ...], resamples: int, seed: int) -> tuple:
    rng = random.Random(seed)
    n = sum(len(p) for p in layout)
    out = []
    for _ in range(resamples):
        idx = [part[rng.randrange(len(part))] for part in layout for _ in part]
        out.append(operator.itemgetter(*idx) if n > 1 else (lambda xs: (xs[0],)))
    return tuple(out)


def paired_compare(
    baseline: dict[str, float],
    candidate: dict[str, float],
    groups: dict[str, str] | None = None,
    resamples: int = 4000,
    confidence: float = 0.95,
    seed: int = 0,
    strata: dict[str, str] | None = None,
) -> PairedResult:
    """`baseline` / `candidate` map case id -> score (already averaged over trials). Only cases scored
    by both are compared. `strata` maps a group to its stratum, for a stratified bootstrap
    (`bootstrap_interval`)."""
    keys, diffs, b, c = paired_diffs(baseline, candidate, groups)
    n = len(diffs)
    if n == 0:
        return PairedResult(0, 0.0, 0.0, 0.0, 0.0, 0.0, 0, 0, 1.0)
    labels = [strata.get(k, "") for k in keys] if strata else None
    lo, hi = bootstrap_interval(diffs, resamples, confidence, seed, strata=labels)
    wins = sum(d > 1e-9 for d in diffs)
    losses = sum(d < -1e-9 for d in diffs)
    return PairedResult(
        n,
        sum(b.values()) / n,
        sum(c.values()) / n,
        sum(diffs) / n,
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


def _betacf(a: float, b: float, x: float) -> float:
    """Continued fraction of the incomplete beta function (modified Lentz)."""
    tiny, qab, qap, qam = 1e-300, a + b, a + 1, a - 1
    c, d = 1.0, 1 - qab * x / qap
    d = 1 / (d if abs(d) > tiny else tiny)
    h = d
    for m in range(1, 1000):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1 + aa * d
        d = 1 / (d if abs(d) > tiny else tiny)
        c = 1 + aa / c
        c = c if abs(c) > tiny else tiny
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1 + aa * d
        d = 1 / (d if abs(d) > tiny else tiny)
        c = 1 + aa / c
        c = c if abs(c) > tiny else tiny
        step = d * c
        h *= step
        if abs(step - 1) < 1e-14:
            break
    return h


def betainc(a: float, b: float, x: float) -> float:
    """The regularized incomplete beta function I_x(a, b): P(Beta(a, b) <= x)."""
    if x <= 0:
        return 0.0
    if x >= 1:
        return 1.0
    front = math.exp(
        math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a * math.log(x) + b * math.log1p(-x)
    )
    if x < (a + 1) / (a + b + 2):
        return front * _betacf(a, b, x) / a
    return 1 - front * _betacf(b, a, 1 - x) / b


def beta_quantile(q: float, a: float, b: float) -> float:
    """The x with P(Beta(a, b) <= x) = q, by bisection (to about 1e-12)."""
    lo, hi = 0.0, 1.0
    for _ in range(80):
        mid = (lo + hi) / 2
        if betainc(a, b, mid) < q:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


@functools.lru_cache(maxsize=4096)
def clopper_pearson(passed: int, n: int, alpha: float = 0.05) -> tuple[float, float]:
    """Exact two-sided interval for a binomial rate at level `alpha` (coverage >= 1 - alpha for every
    rate and every n: it inverts the binomial tails, no normal approximation). For a fixed sample
    looked at once, such as a frozen reference window."""
    if n <= 0:
        return 0.0, 1.0
    lo = 0.0 if passed <= 0 else beta_quantile(alpha / 2, passed, n - passed + 1)
    hi = 1.0 if passed >= n else beta_quantile(1 - alpha / 2, passed + 1, n - passed)
    return lo, hi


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


def cluster_share(
    values: dict[str, list[float]], resamples: int = 4000, confidence: float = 0.95, seed: int = 0
) -> tuple[float, float, float]:
    """(share, CI low, CI high) of values in [0, 1] that come in groups: `cluster_mean`'s bootstrap
    over whole groups, widened to at least the Wilson score interval on one observation per group.

    The bootstrap alone collapses when every value is 0 or every value is 1: 12 fixes in 12 runs
    resample to exactly 100%, yet 12 of 12 is consistent with a true rate near 75%. Wilson never
    collapses, and counting each group once (not each run) keeps it honest when runs of a group
    agree with each other, which they usually do."""
    mean, lo, hi = cluster_mean(values, resamples, confidence, seed)
    n = len([v for v in values.values() if v])
    if not n:
        return mean, lo, hi
    z = NormalDist().inv_cdf(1 - (1 - confidence) / 2)
    centre = (mean + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(mean * (1 - mean) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return mean, max(0.0, min(lo, centre - half)), min(1.0, max(hi, centre + half))


def _wealth(xs: list[float], c: float = 0.8) -> float:
    """Capital of a bettor who wagers, on each observation x in [-1, 1], that its mean is positive:
    wealth *= 1 + lam * x, with lam chosen from earlier observations only (aGRAPA: lam = mean /
    (variance + mean^2), clipped to [0, c]). If the true mean is <= 0 this is a nonnegative
    supermartingale, so by Ville's inequality it ever reaches 1/alpha with probability <= alpha."""
    if any(abs(x) > 1 + 1e-9 for x in xs):
        raise ValueError("the bet needs observations in [-1, 1]: divide by the score scale first")
    wealth, n, total, sq = 1.0, 0, 0.0, 0.0
    for x in xs:
        mean = (total + 0.0) / (n + 1)  # shrunk toward 0 by one pseudo-observation
        var = (sq + 0.25) / (n + 1) - mean**2
        lam = min(max(mean / max(var + mean**2, 1e-9), 0.0), c)
        wealth *= 1 + lam * x
        n, total, sq = n + 1, total + x, sq + x * x
    return wealth


def sequential_decision(diffs: list[float], alpha: float = 0.05, scale: float = 1.0) -> str | None:
    """Anytime-valid paired decision on per-group differences (candidate - baseline) in
    [-scale, scale] (scores on [0, scale]; 1 for the usual pass/fail or 0..1 scores).

    'win' once there is strong evidence the candidate is better, 'loss' once it is worse, None until
    then. You may call it after every group and stop at the first decision: the chance of ever
    declaring a wrong direction stays <= alpha / 2 per side. (A fixed-n test such as a bootstrap CI or
    a sign test, re-checked after every group, does not have this guarantee.) Ties move neither bettor,
    so like the sign test only disagreeing groups carry evidence; unlike it, a large mean shift counts
    for more than a small one. The differences are divided by `scale` first: the bet needs them in
    [-1, 1] (a larger value could make the wealth negative, and the guarantee would be lost)."""
    threshold = 2 / alpha
    xs = [d / scale for d in diffs] if scale != 1.0 else list(diffs)
    if _wealth([-x for x in xs]) >= threshold:
        return "loss"
    if _wealth(xs) >= threshold:
        return "win"
    return None
