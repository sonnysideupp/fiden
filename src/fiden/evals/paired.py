"""The paired-v2 gate's statistics (`fiden gate --design paired-v2`, see `fiden.evals.design`).

Three tests, each Monte Carlo with a fixed seed (or exact), so a gate gives the same verdict every
time it reads the same runs:

- `relabel_test`: the improvement test, a stratified permutation test. The unit of the statistic is
  a case group (cases that are variants of one original are one unit); its value is the mean over
  the group's cases of (the candidate's mean score - the base's), over every trial each arm has of
  the case, and the statistic is the mean over groups. Under the null that the two configs are the
  same, the runs of a case are exchangeable: which of them are the candidate's is a random choice of
  that many, independently case by case. The statistic is compared with its distribution over
  `DRAWS` such relabellings from `seed` (each case's from its own stream, `seed` and the case id),
  with p = (1 + #{T* >= T}) / (1 + draws), a valid p-value at any number of draws. With one run per
  arm per case and one case per group this is the sign-flip test; unlike a sign-flip test on the
  groups' differences it stays exact when the arms have different numbers of runs, as they do when
  stored base runs are pooled (the sign-flip test is not then: a pass-rate difference's size tells
  which arm a failure was in, and its false-accept rate rose to 6% at alpha 5% in
  scripts/gate_v2_sim.py). Unlike the sign test it counts a 0/3 -> 3/3 group for more than a
  1/3 -> 2/3 one, and ties carry no evidence either way. The confidence bounds invert the same test
  under a shift of the candidate's scores, on the same relabellings (`PermTest.low`), so "the lower
  bound is above the margin" and "the test rejects at the margin" are one statement.
- `case_regression_p`, `benjamini_hochberg` and `holm`: the regression rule. Each case's trials are
  compared on their own (an exact permutation test of the two arms' trial labels; Fisher's exact test
  when scores are pass/fail), and the cases are corrected together, so that "a case got worse" means
  a significant regression, not one unlucky run.
- `PermSequential`: the group-sequential version of `relabel_test`, with a few looks planned in
  advance, an O'Brien-Fleming-type alpha-spending function (`fiden.evals.sequential.obrien_fleming`)
  and a non-binding futility bound. The boundaries are computed on one set of relabellings shared by
  every look (a case's draws do not depend on when it is looked at), so the chance of a false accept
  at any look is at most alpha whatever the runs turn out to be.

Pure stdlib: a case's relabellings are drawn with `random.choices` over the few distinct outcomes a
relabelling can have (how many of each kind of run land on the candidate's side), so 20,000 draws
over 100 cases take a fraction of a second."""

from __future__ import annotations

import itertools
import math
import random
from dataclasses import dataclass, field

from fiden.evals.sequential import obrien_fleming

DRAWS = 20_000  # random relabellings per test
_EPS = 1e-12
_MAX_OUTCOMES = 50_000  # a case with more distinct relabelling outcomes is drawn run by run instead


# -- relabellings ------------------------------------------------------------------------------------------
@dataclass
class CaseNull:
    """One case's relabellings: for draw b, the relabelled difference (candidate mean - base mean) is
    `diff[b]`, and `coef[b]` is (the share of the candidate's draw that are its own runs) - (the share
    of the base's draw that are the candidate's runs), how the difference moves when the candidate's
    scores are shifted: shifting them by delta moves draw b's difference by -delta * coef[b], and the
    observed one by -delta (its coefficient is 1)."""

    observed: float
    diff: list[float]
    coef: list[float]


def _outcomes(cand: list[float], base: list[float]) -> list[tuple[float, float, float]]:
    """(probability, difference, coefficient) of each distinct way a relabelling can come out: how
    many runs of each kind (arm, score) are given to the candidate (a multivariate hypergeometric)."""
    nc, nb = len(cand), len(base)
    kinds: dict[tuple[bool, float], int] = {}
    for v in cand:
        kinds[(True, float(v))] = kinds.get((True, float(v)), 0) + 1
    for v in base:
        kinds[(False, float(v))] = kinds.get((False, float(v)), 0) + 1
    items = sorted(kinds.items())
    total = sum(cand) + sum(base)
    den = math.comb(nc + nb, nc)
    out: list[tuple[float, float, float]] = []

    def walk(i: int, left: int, weight: int, value: float, own: int) -> None:
        if len(out) > _MAX_OUTCOMES:
            return
        if i == len(items):
            if left == 0:
                d = value / nc - (total - value) / nb
                out.append((weight / den, d, own / nc - (nc - own) / nb))
            return
        (mine, v), count = items[i]
        rest = sum(c for _, c in items[i + 1 :])
        for k in range(max(0, left - rest), min(count, left) + 1):
            walk(i + 1, left - k, weight * math.comb(count, k), value + k * v, own + (k if mine else 0))

    walk(0, nc, 1, 0.0, 0)
    return out


def case_null(cand: list[float], base: list[float], draws: int = DRAWS, seed: object = 0) -> CaseNull:
    """`draws` random relabellings of one case's runs (from random.Random(seed), so the same seed and
    case give the same draws in every look and every gate)."""
    nc, nb = len(cand), len(base)
    observed = sum(cand) / nc - sum(base) / nb
    rng = random.Random(str(seed))
    outs = _outcomes(cand, base)
    if len(outs) <= _MAX_OUTCOMES:
        if len(outs) == 1:
            _, d, c = outs[0]
            return CaseNull(observed, [d] * draws, [c] * draws)
        cum, acc = [], 0.0
        for w, _, _ in outs:
            acc += w
            cum.append(acc)
        picks = rng.choices(range(len(outs)), cum_weights=cum, k=draws)
        return CaseNull(observed, [outs[i][1] for i in picks], [outs[i][2] for i in picks])
    runs = [(True, float(v)) for v in cand] + [(False, float(v)) for v in base]
    total = sum(v for _, v in runs)
    diff, coef = [], []
    for _ in range(draws):
        pick = rng.sample(runs, nc)
        value = sum(v for _, v in pick)
        own = sum(1 for mine, _ in pick if mine)
        diff.append(value / nc - (total - value) / nb)
        coef.append(own / nc - (nc - own) / nb)
    return CaseNull(observed, diff, coef)


@dataclass
class GroupNull:
    """A group's relabellings: the mean over its cases of their `CaseNull`s."""

    observed: float
    diff: list[float]
    coef: list[float]


def group_nulls(
    base: dict[str, list[float]],
    cand: dict[str, list[float]],
    groups: dict[str, str],
    draws: int = DRAWS,
    seed: int = 0,
) -> dict[str, GroupNull]:
    """Per group, over its cases scored on both sides: the mean of the cases' relabellings (each
    case's from its own stream, seeded by `seed` and the case id)."""
    by: dict[str, list[CaseNull]] = {}
    for cid in sorted(set(base) & set(cand)):
        if base[cid] and cand[cid]:
            by.setdefault(groups.get(cid, cid), []).append(
                case_null(cand[cid], base[cid], draws, f"{seed}:{cid}")
            )
    out = {}
    for g, nulls in by.items():
        k = len(nulls)
        if k == 1:
            n = nulls[0]
            out[g] = GroupNull(n.observed, n.diff, n.coef)
            continue
        diff = [sum(col) / k for col in zip(*(n.diff for n in nulls), strict=True)]
        coef = [sum(col) / k for col in zip(*(n.coef for n in nulls), strict=True)]
        out[g] = GroupNull(sum(n.observed for n in nulls) / k, diff, coef)
    return out


def _sums(nulls: list[GroupNull], draws: int) -> tuple[float, list[float], list[float]]:
    """(observed, per-draw differences, per-draw coefficients), each summed over the groups."""
    a, b = [0.0] * draws, [0.0] * draws
    for n in nulls:
        a = [x + y for x, y in zip(a, n.diff, strict=True)]
        b = [x + y for x, y in zip(b, n.coef, strict=True)]
    return sum(n.observed for n in nulls), a, b


# -- the improvement test ---------------------------------------------------------------------------------
@dataclass
class PermTest:
    """One stratified permutation test of mean(group differences) > margin, one-sided at `alpha`."""

    n: int  # groups
    mean: float  # mean difference (candidate - base)
    p: float  # one-sided p-value at the margin
    low: float  # one-sided (1 - alpha) lower confidence bound for the mean difference
    high: float  # one-sided (1 - alpha) upper bound (together: a 1 - 2 alpha interval)
    alpha: float
    margin: float = 0.0
    draws: int = 0
    seed: int = 0
    # the mirrored one-sided p-value: that the mean difference is below 0 (the candidate worse), at the
    # same draws (p_worse <= alpha is the same as high < 0). What paired-v2's harm rule decides on, at
    # `harm_alpha` (None: alpha / 2, `fiden.evals.design.PairedV2.harm_alpha`)
    p_worse: float = 1.0
    harm_alpha: float | None = None

    @property
    def rejects(self) -> bool:
        """The candidate is better by more than the margin: p <= alpha, which is the same as low > margin."""
        return self.p <= self.alpha + _EPS

    @property
    def harm_level(self) -> float:
        """The one-sided level of the harm rule: `harm_alpha`, else half of `alpha`."""
        return self.harm_alpha if self.harm_alpha is not None else self.alpha / 2

    @property
    def shows_worse(self) -> bool:
        """The mirrored test, at the harm level: the candidate is worse than the base, p_worse <=
        `harm_level` (stricter than acceptance's alpha by default)."""
        return self.n > 0 and self.p_worse <= self.harm_level + _EPS

    def to_dict(self) -> dict:
        return {"test": "stratified permutation (runs relabelled within each case)", "groups": self.n,
                "mean": self.mean, "p": self.p, "ci_low": self.low, "ci_high": self.high, "alpha": self.alpha,
                "margin": self.margin, "method": "monte carlo", "draws": self.draws, "seed": self.seed,
                "p_worse": self.p_worse, "harm_alpha": self.harm_level}  # fmt: skip


def _crossings(t0: float, a: list[float], b: list[float], n: int) -> tuple[list[float], int]:
    """For the shift model: draw j's T*(delta) = (a_j - delta * b_j) / n is at least T(delta) =
    (t0 - delta * n) / n exactly when delta >= (t0 - a_j) / (n - b_j) (b_j < n), so each draw has a
    crossing point; draws with b_j = n (every case's labels as they were) count at every delta."""
    points, fixed = [], 0
    for x, y in zip(a, b, strict=True):
        if n - y > 1e-9:
            points.append((t0 - x) / (n - y))
        else:
            fixed += 1
    return points, fixed


def relabel_test(
    nulls: list[GroupNull],
    alpha: float = 0.05,
    margin: float = 0.0,
    seed: int = 0,
    scale: float = 1.0,
    harm_alpha: float | None = None,
) -> PermTest:
    """The stratified permutation test on the groups' relabellings (`group_nulls`), one-sided: is the
    mean difference above `margin`? `scale` is the score scale's width (top - bottom): the bounds
    never leave [-scale, scale].

    p at delta is (1 + #{draws whose crossing point is <= delta}) / (1 + draws); the lower bound is
    the largest delta still rejected, an order statistic of the crossing points, and the upper bound
    the mirror image (draws with T*(delta) <= T(delta)). `p_worse` is that mirror's p at 0: (1 +
    #{draws whose crossing point is >= 0}) / (1 + draws), so p_worse <= alpha exactly when the upper
    bound is below 0."""
    n = len(nulls)
    if n == 0:
        return PermTest(0, 0.0, 1.0, -scale, scale, alpha, margin, 0, seed, harm_alpha=harm_alpha)
    draws = len(nulls[0].diff)
    t0, a, b = _sums(nulls, draws)
    points, fixed = _crossings(t0, a, b, n)
    below = sum(1 for x in points if x <= margin + _EPS)
    p = (1 + fixed + below) / (1 + draws)
    p_worse = (1 + fixed + sum(1 for x in points if x >= -_EPS)) / (1 + draws)
    m = math.floor(alpha * (1 + draws) + _EPS) - 1 - fixed
    ordered = sorted(points)
    low = ordered[m] if 0 <= m < len(ordered) else (-scale if m < 0 else scale)
    high = ordered[-1 - m] if 0 <= m < len(ordered) else (scale if m < 0 else -scale)
    return PermTest(
        n,
        t0 / n,
        min(1.0, p),
        max(-scale, low),
        min(scale, high),
        alpha,
        margin,
        draws,
        seed,
        min(1.0, p_worse),
        harm_alpha,
    )


# -- the regression rule -----------------------------------------------------------------------------------
def case_regression_p(candidate: list[float], base: list[float], draws: int = DRAWS, seed: int = 0) -> float:
    """One case: the exact one-sided p-value that the candidate's trials score lower than the base's,
    by permuting the trial labels (which trials are the candidate's) over every way of choosing them:
    P(mean(candidate*) - mean(base*) <= observed). With pass/fail scores this is Fisher's exact test.
    More than 200,000 labelings: `draws` random ones from `seed` instead."""
    nc, nb = len(candidate), len(base)
    if not nc or not nb:
        return 1.0
    pool = list(candidate) + list(base)
    obs = sum(candidate)
    values = sorted(set(pool))
    n = nc + nb
    if len(values) <= 2:  # two values: hypergeometric on how many of the candidate's trials are high
        hi = values[-1]
        k_total = sum(1 for v in pool if v == hi)
        x = sum(1 for v in candidate if v == hi)
        den = math.comb(n, nc)
        return min(1.0, sum(math.comb(k_total, i) * math.comb(n - k_total, nc - i)
                            for i in range(0, x + 1)) / den)  # fmt: skip
    if math.comb(n, nc) <= 200_000:
        hits = count = 0
        for idx in itertools.combinations(range(n), nc):
            s = sum(pool[i] for i in idx)
            count += 1
            hits += s <= obs + _EPS
        return hits / count
    rng = random.Random(seed)
    hits = 0
    for _ in range(draws):
        s = sum(rng.sample(pool, nc))
        hits += s <= obs + _EPS
    return (1 + hits) / (1 + draws)


def holm(pvalues: dict[str, float], alpha: float) -> list[str]:
    """Holm's step-down procedure: the keys whose null is rejected, controlling the chance of any false
    rejection at `alpha`. Sorted by p, the i-th smallest (from 0) is compared with alpha / (m - i), and
    the procedure stops at the first that is not below its threshold."""
    m = len(pvalues)
    out = []
    for i, (key, p) in enumerate(sorted(pvalues.items(), key=lambda kv: (kv[1], kv[0]))):
        if p > alpha / (m - i) + _EPS:
            break
        out.append(key)
    return out


def benjamini_hochberg(pvalues: dict[str, float], q: float) -> list[str]:
    """The Benjamini-Hochberg step-up procedure: the keys flagged at false discovery rate `q`. Sorted
    by p, the largest i (from 1) with p_(i) <= q * i / m and every key up to it are flagged."""
    m = len(pvalues)
    ordered = sorted(pvalues.items(), key=lambda kv: (kv[1], kv[0]))
    cut = 0
    for i, (_, p) in enumerate(ordered, start=1):
        if p <= q * i / m + _EPS:
            cut = i
    return [k for k, _ in ordered[:cut]]


# -- group-sequential ------------------------------------------------------------------------------------------
@dataclass
class SeqLook:
    look: int  # 1-based
    groups: int  # groups seen so far (in the planned order)
    time: float  # information time: groups / planned groups, fixed by the plan
    stat: float  # sum of the differences minus the margin, over the groups seen
    z: float  # stat / sqrt(sum of squared differences): what the futility bound reads
    boundary: float | None  # stat must exceed this to accept here (None: unreachable at this look)
    spent: float  # chance under the null of crossing at this look or an earlier one
    futility: float | None = None  # z at or below which an interim look stops for futility
    decision: str | None = None  # accept, futility, reject (last look), None: go on

    def to_dict(self) -> dict:
        return dict(self.__dict__)


@dataclass
class PermSequential:
    """A group-sequential stratified permutation test over `total` groups, run in a fixed order, at
    `looks` planned looks. Call `look(nulls)` with the relabellings (`group_nulls`) of the groups seen
    so far, in run order (None for a group left out of the comparison: it adds 0), at each planned
    look in turn.

    Efficacy: at look k, the sum of the differences (minus the margin) must exceed boundary c_k, the
    smallest value such that, over the relabellings that crossed no earlier boundary, the share at or
    above it (one more for the observed path) stays within the alpha this look may spend:
    obrien_fleming(t_k, alpha) less what the earlier looks spent. A case's relabellings are the same
    draws at every look, and under the null they are independent of the cases run before, so the
    chance of ever crossing is at most alpha (up to the Monte Carlo error of the draws, which the extra
    observed path makes conservative).

    Futility (non-binding: the efficacy boundaries ignore it, so stopping for futility only lowers the
    false-accept rate): an interim look stops when z = stat / sqrt(sum of squares) is at or below the
    look's bound."""

    total: int
    looks: int = 3
    alpha: float = 0.05
    margin: float = 0.0
    draws: int = DRAWS
    seed: int = 0
    futility: tuple[float, ...] | None = None
    history: list[SeqLook] = field(default_factory=list)

    def __post_init__(self):
        self.looks = max(1, int(self.looks))
        if self.futility is None:
            self.futility = default_futility(self.looks)

    def planned(self) -> list[int]:
        """Groups seen at each look: as equal shares of the total as whole groups allow."""
        return [max(1, round(self.total * (k + 1) / self.looks)) for k in range(self.looks)]

    def _stats(self, nulls: list[GroupNull | None], n: int) -> list[float]:
        """T* over the first n groups for every draw: the sum of (difference - margin * coefficient)."""
        out = [0.0] * self.draws
        for g in nulls[:n]:
            if g is not None:
                out = [x + d - self.margin * c for x, d, c in zip(out, g.diff, g.coef, strict=True)]
        return out

    def look(self, nulls: list[GroupNull | None]) -> SeqLook:
        k = len(self.history)
        if k >= self.looks:
            raise ValueError("every planned look has been taken")
        for g in nulls:
            if g is not None and len(g.diff) != self.draws:
                raise ValueError(f"the relabellings have {len(g.diff)} draws, not {self.draws}")
        sizes = self.planned()
        n = min(len(nulls), sizes[k])
        values = [g.observed - self.margin if g is not None else 0.0 for g in nulls[:n]]
        stat = sum(values)
        sq = sum(v * v for v in values)
        z = stat / math.sqrt(sq) if sq > 0 else 0.0
        t = sizes[k] / sizes[-1]
        alive = [True] * self.draws
        for prior in self.history:  # the earlier looks, on the same draws
            if prior.boundary is None:
                continue
            for b, v in enumerate(self._stats(nulls, prior.groups)):
                if v > prior.boundary + _EPS:
                    alive[b] = False
        spent_before = sum(1 for a in alive if not a) / self.draws
        now = self._stats(nulls, n)
        allowed = (obrien_fleming(t, self.alpha) if k < self.looks - 1 else self.alpha) - spent_before
        m = math.floor(allowed * (self.draws + 1) + _EPS) - 1
        live = sorted((v for v, a in zip(now, alive, strict=True) if a), reverse=True)
        boundary = live[m] if 0 <= m < len(live) else (None if m < 0 else -math.inf)
        crossed = sum(1 for v, a in zip(now, alive, strict=True) if a and boundary is not None
                      and v > boundary + _EPS)  # fmt: skip
        spent = spent_before + crossed / self.draws
        fut = self.futility[k] if k < self.looks - 1 and k < len(self.futility) else None
        decision = None
        if boundary is not None and stat > boundary + _EPS:
            decision = "accept"
        elif k == self.looks - 1:
            decision = "reject"
        elif fut is not None and z <= fut + _EPS:
            decision = "futility"
        out = SeqLook(k + 1, n, t, stat, z, boundary, spent, fut, decision)
        self.history.append(out)
        return out

    def to_dict(self) -> dict:
        return {"looks": self.looks, "planned_groups": self.planned(), "alpha": self.alpha,
                "spending": "O'Brien-Fleming-type (Lan-DeMets)", "futility_z": list(self.futility or ()),
                "futility": "non-binding", "test": "stratified permutation", "draws": self.draws,
                "seed": self.seed, "margin": self.margin, "history": [x.to_dict() for x in self.history]}  # fmt: skip


def default_futility(looks: int) -> tuple[float, ...]:
    """The z at or below which each interim look stops for futility: -0.5 at the first interim look,
    rising evenly to 0 at the last (a single interim look: 0). Under an effect the fixed test detects
    80% of the time, these cost about 3 to 4 points of power; under the null they stop about half of
    the gates before the last look."""
    interim = max(0, looks - 1)
    if interim == 0:
        return ()
    if interim == 1:
        return (0.0,)
    return tuple(round(-0.5 + 0.5 * i / (interim - 1), 6) for i in range(interim))
