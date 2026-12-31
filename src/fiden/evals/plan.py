"""How much more evidence would let the gate decide: `fiden power --plan`.

`fiden.evals.power` says whether a test split could accept anything. This module says what it would
take to reach a target chance of accepting a change of a given size (80% power by default), and what
that costs in agent runs, for each way of adding evidence:

- more test groups like the current ones (more production cases of the same mix);
- more test groups aimed at what the base config fails (`fiden tests generate --to-power`): a group
  the base passes on every run cannot get better, so these carry more evidence each;
- more trials per test case, on the groups there are (helps only when groups are flaky: trials cannot
  add room to improve that the groups do not have).

The model. Every test group is a set of cases, each with the base config's per-run pass probability:
estimated from its observed passes over every stored run of the base config on it (its trials, and
the runs of earlier gates and evals: `fiden.optimize.cache.ResultCache.repeats`), shrunk toward the
pooled rate so a case seen 0 of 2 times is not treated as impossible to pass by chance. How far is
how flaky the cases are, measured from the cases that ran more than once; when none did, it is not
known: the plan assumes steady cases and says so, its power an upper bound, with the power were the
cases as flaky as a real agent's, and what a second run of the base would cost to measure it. The target change fixes a share `fix` of
the base's failing runs on every case (a candidate's pass probability is p + fix * (1 - p)): a
property of the change, so it carries over from the current groups to targeted ones, whose base
failure rate is higher. From the exact distribution of each group's paired difference (the
Poisson-binomial of its runs on both sides) come the chances that a group is better, worse or tied,
and the moments of the difference. The number of better and worse groups is multinomial, and the
chance of acceptance is summed exactly over it with the gate's own rule:

- `fixed` (a fresh gate): the exact one-sided sign test at alpha and the bootstrap CI's lower bound
  above the margin (the one approximation: the CI is computed from the counts and the moments, with
  a normal quantile);
- `continue` (`fiden gate --continue`): the mixture e-value at the alpha the gate has left
  (`fiden.evals.continuation`), with the same CI condition.

`scripts/power_plan_sim.py` checks the predicted power against simulated gates run with the real
rule (bootstrap and sign test), and docs/guides/to-a-verdict.md has the table."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from functools import lru_cache
from statistics import NormalDist

from fiden.evals.continuation import log_mixture_evalue
from fiden.evals.stats import sign_alpha

TARGET_POWER = 0.8
# The beta prior's strength k when how flaky the cases are is not measured (each case ran once; see
# `profile`): cases that mostly behave the same way run to run. Power planned with it is an upper bound.
STEADY_PRIOR = 0.25
# ... and the flakiness the plan also reports then: a real agent's base config, two single-trial gates
# on 101 test cases at a 71% pass rate, 23 cases flipped (k = 1.2 by `_prior_strength`; 0.7 from five
# runs a case). At k = 1, half as many cases flip between two runs as if each were a coin of the pooled
# bias; the steady plan said 86% power there, the measured one 64%.
FLAKY_PRIOR = 1.0
MAX_GROUPS = 1024


# -- one group's paired difference --------------------------------------------------------------
def _poisson_binomial(ps: tuple[float, ...]) -> list[float]:
    dist = [1.0]
    for p in ps:
        new = [0.0] * (len(dist) + 1)
        for k, q in enumerate(dist):
            new[k] += q * (1 - p)
            new[k + 1] += q * p
        dist = new
    return dist


@dataclass(frozen=True)
class Outcome:
    """A group's paired difference (candidate - base, on the 0..1 scale): the chance it is better or
    worse, and E[D 1{better}], E[D^2 1{better}], E[|D| 1{worse}], E[D^2 1{worse}]. `vw`, `vl`, `vt`
    are E[V 1{better}], E[V 1{worse}], E[V 1{tied}] for V the variance of D over paired-v2's
    relabellings of each case's runs (None: one run a side and one case a group, where relabelling
    flips the sign of D, so V = D^2 and a tied group has none)."""

    win: float
    loss: float
    s1w: float = 0.0
    s2w: float = 0.0
    s1l: float = 0.0
    s2l: float = 0.0
    vw: float | None = None
    vl: float | None = None
    vt: float | None = None

    @property
    def tie(self) -> float:
        return max(0.0, 1.0 - self.win - self.loss)

    @property
    def mean(self) -> float:
        return self.s1w - self.s1l

    @property
    def relabel(self) -> tuple[float, float, float]:
        """(vw, vl, vt), with their default."""
        if self.vw is None:
            return self.s2w, self.s2l, 0.0
        return self.vw, self.vl or 0.0, self.vt or 0.0


def _binom(t: int, p: float) -> list[float]:
    return [math.comb(t, k) * p**k * (1 - p) ** (t - k) for k in range(t + 1)]


def _convolve(a: list[float], b: list[float]) -> list[float]:
    out = [0.0] * (len(a) + len(b) - 1)
    for i, x in enumerate(a):
        if x:
            for j, y in enumerate(b):
                out[i + j] += x * y
    return out


def _relabel_moments(
    rates: tuple[float, ...], cands: tuple[float, ...], trials: int
) -> tuple[float, float, float]:
    """E[V 1{D > 0}], E[V 1{D < 0}], E[V 1{D = 0}] for a group whose cases run `trials` times a side.
    Relabelling a case's 2T runs gives its mean difference the variance 4 q (1 - q) / (2T - 1), q the
    share of the 2T that passed; each case is relabelled on its own, so the group's V (D the mean of
    m cases' differences) is the sum of theirs over m^2. Exact: per case, its runs against the
    distribution of the other cases' summed difference."""
    m, t = len(rates), trials
    diffs, weights = [], []
    for p, c in zip(rates, cands, strict=True):
        b, k = _binom(t, p), _binom(t, c)
        h = [0.0] * (2 * t + 1)  # P(sc - sb = x - t)
        g = [0.0] * (2 * t + 1)  # E[V_c 1{sc - sb = x - t}]
        for sb, pb in enumerate(b):
            for sc, pc in enumerate(k):
                q = (sb + sc) / (2 * t)
                h[sc - sb + t] += pb * pc
                g[sc - sb + t] += pb * pc * 4 * q * (1 - q) / (2 * t - 1) / (m * m)
        diffs.append(h)
        weights.append(g)
    vw = vl = vt = 0.0
    for c in range(m):
        rest = [1.0]
        for j in range(m):
            if j != c:
                rest = _convolve(rest, diffs[j])
        off = (m - 1) * t  # rest[i] is P(the others' summed difference = i - off)
        above = [0.0] * (len(rest) + 1)  # above[i] = P(rest index >= i)
        for i in range(len(rest) - 1, -1, -1):
            above[i] = above[i + 1] + rest[i]
        for x, w in enumerate(weights[c]):
            if not w:
                continue
            own = x - t
            # D > 0 when own + other > 0: other >= 1 - own, i.e. rest index >= 1 - own + off
            hi = min(len(rest), max(0, 1 - own + off))
            lo = min(len(rest), max(0, -own + off))  # other >= -own: D >= 0
            gt, ge = above[hi], above[lo]
            vw += w * gt
            vt += w * (ge - gt)
            vl += w * (1 - ge)
    return vw, vl, vt


@lru_cache(maxsize=4096)
def group_outcome(rates: tuple[float, ...], fix: float, trials: int, harm: float = 0.0) -> Outcome:
    """The exact distribution of a group's difference when each of its cases (base pass probability
    in `rates`) runs `trials` times on each side and the candidate fixes `fix` of the failing runs
    (and breaks `harm` of the passing ones)."""
    trials = max(1, trials)
    cands = tuple(min(1.0, max(0.0, (p + fix * (1 - p)) * (1 - harm))) for p in rates)
    base = tuple(p for p in rates for _ in range(trials))
    cand = tuple(c for c in cands for _ in range(trials))
    db, dc = _poisson_binomial(base), _poisson_binomial(cand)
    n = len(base)
    win = loss = s1w = s2w = s1l = s2l = 0.0
    for sb, pb in enumerate(db):
        if pb < 1e-15:
            continue
        for sc, pc in enumerate(dc):
            q = pb * pc
            if q < 1e-15 or sc == sb:
                continue
            d = (sc - sb) / n
            if d > 0:
                win, s1w, s2w = win + q, s1w + q * d, s2w + q * d * d
            else:
                loss, s1l, s2l = loss + q, s1l - q * d, s2l + q * d * d
    return Outcome(win, loss, s1w, s2w, s1l, s2l, *_relabel_moments(rates, cands, trials))


_FIELDS = ("win", "loss", "s1w", "s2w", "s1l", "s2l")


def _average(parts: list[tuple[Outcome, float]]) -> Outcome:
    """The outcome of a group drawn from these, each with its weight."""
    tot = sum(w for _, w in parts)
    vals = [sum(getattr(o, f) * w for o, w in parts) / tot for f in _FIELDS]
    rel = [sum(o.relabel[i] * w for o, w in parts) / tot for i in range(3)]
    return Outcome(*vals, *rel)


def mix(outcomes: list[Outcome]) -> Outcome:
    """A group drawn at random from these."""
    if not outcomes:
        return Outcome(0.0, 0.0)
    return _average([(o, 1.0) for o in outcomes])


# -- the gate's rule on counts --------------------------------------------------------------------
@dataclass(frozen=True)
class Rule:
    """The gate's accept rule, on the numbers of better (W) and worse (L) groups of n."""

    kind: str = "fixed"  # "fixed" (paired-v1), "perm" (paired-v2) or "continue"
    alpha: float = 0.05  # the sign test's or permutation test's level, or the alpha left for the e-process
    min_delta: float = 0.0
    confidence: float = 0.95

    @classmethod
    def of(cls, policy, kind: str = "fixed", alpha: float | None = None) -> Rule:
        if alpha is None:
            alpha = policy.alpha if kind == "perm" else sign_alpha(policy.confidence)
        return cls(kind, alpha, policy.min_delta, policy.confidence)

    @classmethod
    def for_design(cls, policy, design: str | None) -> Rule:
        """A fresh gate's rule under this design (`fiden.evals.design`; None: the default)."""
        from fiden.evals.design import DEFAULT_DESIGN, check_design

        return cls.of(policy, "perm" if check_design(design or DEFAULT_DESIGN) == "paired-v2" else "fixed")

    @property
    def label(self) -> str:
        return {"fixed": "paired-v1 gate (sign test + CI)", "perm": "paired-v2 gate (stratified permutation test)",
                "continue": "continuation (e-process + CI)"}[self.kind]  # fmt: skip


@lru_cache(maxsize=262144)
def _log_sign_p(w: int, lose: int) -> float:
    """log of the exact one-sided sign test's p: P(Bin(w + l, 1/2) >= w)."""
    n = w + lose
    if n == 0:
        return 0.0
    logs = [math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1) for i in range(w, n + 1)]
    top = max(logs)
    return min(0.0, top + math.log(sum(math.exp(x - top) for x in logs)) - n * math.log(2))


def _ci_low(w: int, lose: int, n: int, o: Outcome, z: float) -> float:
    """The CI's lower bound from the counts: each better group contributes the mean better difference,
    each worse one the mean worse one, with the matching second moments."""
    if n == 0:
        return 0.0
    a = o.s1w / o.win if o.win > 0 else 1.0
    a2 = o.s2w / o.win if o.win > 0 else 1.0
    b = o.s1l / o.loss if o.loss > 0 else 1.0
    b2 = o.s2l / o.loss if o.loss > 0 else 1.0
    mean = (w * a - lose * b) / n
    var = max(0.0, (w * a2 + lose * b2) / n - mean * mean)
    return mean - z * math.sqrt(var / n)


def _perm_passes(rule: Rule, w: int, lose: int, n: int, o: Outcome) -> bool:
    """paired-v2's stratified permutation test on the counts, in the normal approximation with a
    continuity correction: the sum of the groups' differences (each better group the mean better
    difference, each worse one the mean worse one), less the margin and half a step of the
    relabelling distribution (the mean nonzero |D|), against z_(1 - alpha) times its relabelling
    standard deviation (each group's expected relabelling variance given whether it was better,
    worse or tied). With one run a side and one case a group it is the sign test's normal
    approximation; tests/test_gate_calibration.py and the calibration study (docs/concepts/gate-statistics.md)
    check it against the real test."""
    a = o.s1w / o.win if o.win > 0 else 1.0
    b = o.s1l / o.loss if o.loss > 0 else 1.0
    vw, vl, vt = o.relabel
    cw = vw / o.win if o.win > 0 else a * a
    cl = vl / o.loss if o.loss > 0 else b * b
    ct = vt / o.tie if o.tie > 1e-12 else 0.0
    var = w * cw + lose * cl + (n - w - lose) * ct
    if var <= 0:
        return False
    step = (w * a + lose * b) / (w + lose)
    return (w * a - lose * b - n * rule.min_delta - step) / math.sqrt(var) >= _z(rule.alpha)


@lru_cache(maxsize=64)
def _z(alpha: float) -> float:
    return NormalDist().inv_cdf(1 - alpha)


def _passes(rule: Rule, w: int, lose: int, n: int, o: Outcome, z: float) -> bool:
    if w == 0:
        return False
    if rule.kind == "perm":
        return _perm_passes(rule, w, lose, n, o)
    if rule.kind == "fixed":
        if _log_sign_p(w, lose) > math.log(rule.alpha + 1e-12):
            return False
    elif rule.alpha <= 0 or log_mixture_evalue(w, lose) < -math.log(rule.alpha) - 1e-12:
        return False
    return _ci_low(w, lose, n, o, z) > rule.min_delta


def wins_needed(rule: Rule, n: int, o: Outcome) -> list[int | None]:
    """For each number of worse groups L = 0, 1, ...: the fewest better groups that pass, up to the
    first L no number of better groups passes at (more losses never help), which is None."""
    z = NormalDist().inv_cdf(1 - (1 - rule.confidence) / 2)
    out: list[int | None] = []
    lo = 1
    for lose in range(n + 1):
        w = lo
        while w <= n - lose and not _passes(rule, w, lose, n, o, z):
            w += 1
        if w > n - lose:
            out.append(None)
            break  # more losses never help
        out.append(w)
        lo = w
    return out


# -- power ----------------------------------------------------------------------------------------
def _log_binom_pmf(k: int, n: int, p: float) -> float:
    if p <= 0:
        return 0.0 if k == 0 else -math.inf
    if p >= 1:
        return 0.0 if k == n else -math.inf
    return (math.lgamma(n + 1) - math.lgamma(k + 1) - math.lgamma(n - k + 1)
            + k * math.log(p) + (n - k) * math.log1p(-p))  # fmt: skip


def _binom_pmfs(n: int, p: float) -> list[float]:
    return [math.exp(_log_binom_pmf(k, n, p)) for k in range(n + 1)]


def _survival(n: int, p: float) -> list[float]:
    """S[k] = P(Bin(n, p) >= k), k = 0..n+1."""
    pm = _binom_pmfs(n, p)
    out = [0.0] * (n + 2)
    for k in range(n, -1, -1):
        out[k] = out[k + 1] + pm[k]
    return out


def _counts(n: int, o: Outcome) -> dict[tuple[int, int], float]:
    """P(W = w, L = l) for n independent groups like `o` (multinomial), the negligible ones left out."""
    if n == 0:
        return {(0, 0): 1.0}
    out = {}
    lp = _binom_pmfs(n, o.loss)
    r = o.win / (1 - o.loss) if o.loss < 1 else 0.0
    for lose, pl in enumerate(lp):
        if pl < 1e-13:
            continue
        for w, pw in enumerate(_binom_pmfs(n - lose, r)):
            if pl * pw >= 1e-13:
                out[(w, lose)] = pl * pw
    return out


def power(
    rule: Rule,
    existing: Outcome | None,
    n_existing: int,
    new: Outcome | None = None,
    n_new: int = 0,
    observed: tuple[int, int] | None = None,
    need: list[int | None] | None = None,
) -> float:
    """The chance the rule accepts on `n_existing` groups like `existing` (or, with `observed`, groups
    whose better/worse counts are already known) plus `n_new` groups like `new`. `need` is
    `wins_needed` for the total, when the caller has it."""
    n = n_existing + n_new
    if n == 0:
        return 0.0
    if need is None:
        need = wins_needed(rule, n, _pooled(existing, n_existing if observed is None else 0, new, n_new))
    if not need or need[0] is None:
        return 0.0
    first = {observed: 1.0} if observed is not None else _counts(n_existing, existing or Outcome(0, 0))
    if not n_new or new is None:
        return sum(
            p
            for (w, lose), p in first.items()
            if lose < len(need) and need[lose] is not None and w >= need[lose]
        )
    lp = _binom_pmfs(n_new, new.loss)
    r = new.win / (1 - new.loss) if new.loss < 1 else 0.0
    total = 0.0
    for lb, pl in enumerate(lp):
        if pl < 1e-10 or lb >= len(need) or need[lb] is None:
            continue
        surv = _survival(n_new - lb, r)
        top = n_new - lb
        for (wa, la), pa in first.items():
            lose = la + lb
            if lose >= len(need) or need[lose] is None:
                continue
            k = need[lose] - wa
            total += pa * pl * (1.0 if k <= 0 else (surv[k] if k <= top else 0.0))
    return min(1.0, total)


def _pooled(a: Outcome | None, na: int, b: Outcome | None, nb: int) -> Outcome:
    """Moments for the CI over a mix of groups: weighted by how many of each."""
    parts = [(o, float(k)) for o, k in ((a, na), (b, nb)) if o is not None and k]
    if not parts:
        return a or b or Outcome(0, 0)
    return _average(parts)


def smallest(fn, target: float = TARGET_POWER, cap: int = MAX_GROUPS) -> tuple[int | None, float]:
    """The smallest k >= 0 with fn(k) >= target, and fn there; (None, the best fn seen) when no k up to
    `cap` reaches it. fn is a chance of acceptance: it rises with k, though not strictly (the sign
    test is discrete, and a change that loses more groups than it wins never gets there), so the
    search doubles k and gives up once fn has fallen twice in a row below the target."""
    best = fn(0)
    if best >= target:
        return 0, best
    hi, prev, falls, p_hi = 1, best, 0, 0.0
    while True:
        p_hi = fn(hi)
        best = max(best, p_hi)
        if p_hi >= target:
            break
        falls = falls + 1 if p_hi < prev - 1e-9 else 0
        if falls >= 2 or hi >= cap:
            return None, best
        prev, hi = p_hi, min(cap, hi * 2)
    lo = hi // 2 if hi > 1 else 0
    while hi - lo > 1:
        mid = (lo + hi) // 2
        p_mid = fn(mid)
        if p_mid >= target:
            hi, p_hi = mid, p_mid
        else:
            lo = mid
    return hi, p_hi


# -- the base config's profile ---------------------------------------------------------------------
@dataclass
class Profile:
    """The base config's test groups: per group, its cases' estimated pass probabilities, and the
    group's observed mean score."""

    groups: dict[str, tuple[float, ...]]
    trials: int
    pass_rate: float  # mean score over cases
    per_run_var: float  # mean p(1 - p): the run-to-run variance of one case's outcome
    flaky_share: float | None  # share of cases with both passing and failing runs (None: one trial)
    source: str = "test"
    observed: dict[str, float] = field(default_factory=dict)  # group -> observed mean score
    prior_strength: float = 1.0  # the beta prior's weight, in runs (see `profile`)
    measured: bool = True  # whether the prior's strength (how flaky cases are) was measured
    repeated: int = 0  # cases with 2+ runs, which measure it
    most_runs: int = 0  # the most runs any case had
    # how far flakiness clusters within groups: the intra-group correlation of "this case flipped
    # between its runs" (0: a case's group-mates say nothing about how flaky it is; see `profile`)
    cluster: float = 0.0
    data: tuple = field(default=(), repr=False, compare=False)  # profile()'s inputs, for `with_prior`

    def with_prior(self, k: float) -> Profile:
        """This profile as if the cases were exactly this flaky (the beta prior's strength `k`)."""
        if not self.data:
            return self
        scores, groups, runs = self.data
        return profile(scores, groups, self.trials, runs, self.source, prior=k)

    @property
    def cases(self) -> int:
        return sum(len(r) for r in self.groups.values())

    @property
    def failing(self) -> dict[str, tuple[float, ...]]:
        """Groups the base config did not pass on every run (observed, not estimated)."""
        return {g: r for g, r in self.groups.items() if self.observed.get(g, sum(r) / len(r)) < 1 - 1e-9}

    def headroom(self) -> float:
        rates = [p for r in self.groups.values() for p in r]
        return sum(1 - p for p in rates) / len(rates) if rates else 0.0

    def outcome(self, fix: float, trials: int | None = None, only_failing: bool = False) -> Outcome:
        groups = self.failing if only_failing else self.groups
        return mix([group_outcome(r, fix, trials or self.trials) for r in groups.values()])

    def to_dict(self) -> dict:
        return {
            "source": self.source,
            "groups": len(self.groups),
            "failing_groups": len(self.failing),
            "cases": sum(len(r) for r in self.groups.values()),
            "trials": self.trials,
            "pass_rate": self.pass_rate,
            "per_run_variance": self.per_run_var,
            "flaky_share": self.flaky_share,
            "prior_strength": self.prior_strength,
            "flakiness_measured": self.measured,
            "cases_run_more_than_once": self.repeated,
            "most_runs_per_case": self.most_runs,
            "flakiness_cluster": self.cluster,
        }


def _prior_strength(counts: list[tuple[float, int]], mean: float) -> float | None:
    """The beta prior's strength k = (1 - rho) / rho from the overdispersion rho of the per-case pass
    counts (method of moments on the beta-binomial): small k when cases are either reliable or
    hopeless, large when every case is a coin of the same bias. None when it is not measured: fewer
    than 3 cases ran 2+ times (or every run passed, or every run failed)."""
    multi = [(x, t) for x, t in counts if t >= 2]
    if len(multi) < 3 or not 0 < mean < 1:
        return None
    t = sum(t for _, t in multi) / len(multi)
    v = sum((x / t_ - mean) ** 2 for x, t_ in multi) / (len(multi) - 1)
    rho = (t * v / (mean * (1 - mean)) - 1) / (t - 1)
    rho = min(max(rho, 0.05), 0.95)
    return (1 - rho) / rho


def _flip_cluster(per: dict[str, list[float]], groups: dict[str, str]) -> float:
    """The intra-group correlation of the cases' flip indicators (a case with 2+ runs flipped if it
    both passed and failed), by the one-way ANOVA estimator over the groups with 2+ such cases; 0 when
    fewer than 3 groups have them, or nothing flipped. Clipped to [0, 0.95]."""
    by: dict[str, list[float]] = {}
    for cid, rs in per.items():
        if len(rs) >= 2:
            by.setdefault(groups.get(cid, cid), []).append(float(0 < sum(rs) < len(rs)))
    multi = [v for v in by.values() if len(v) >= 2]
    flips = [x for v in by.values() for x in v]
    if len(multi) < 3 or not 0 < sum(flips) < len(flips):
        return 0.0
    big, n = len(by), len(flips)
    mean = sum(flips) / n
    if n <= big:
        return 0.0
    between = sum(len(v) * (sum(v) / len(v) - mean) ** 2 for v in by.values()) / (big - 1)
    within = sum((x - sum(v) / len(v)) ** 2 for v in by.values() for x in v) / (n - big)
    size = (n - sum(len(v) ** 2 for v in by.values()) / n) / (big - 1)
    denom = between + (size - 1) * within
    return min(0.95, max(0.0, (between - within) / denom)) if denom > 0 else 0.0


def _case_strengths(
    per: dict[str, list[float]], groups: dict[str, str], k: float, icc: float
) -> dict[str, float]:
    """Each case's prior strength when flakiness clusters within groups: its group-mates' flips (cases
    with 2+ runs) predict its own flip rate by the best linear predictor phi + w (mates' share - phi),
    w = m icc / (1 + (m - 1) icc) for m mates, and the rate maps to a strength through the
    beta-binomial's flip rate, proportional to k / (k + 1): a case whose mates never flip is steadier
    than the pooled k says, one whose mates flip flakier. Without mates (or icc 0) a case keeps k."""
    flips = {c: float(0 < sum(rs) < len(rs)) for c, rs in per.items() if len(rs) >= 2}
    phi = sum(flips.values()) / len(flips) if flips else 0.0
    if icc <= 0 or not 0 < phi < 1:
        return {}
    by: dict[str, list[str]] = {}
    for c in flips:
        by.setdefault(groups.get(c, c), []).append(c)
    out = {}
    for cid in per:
        mates = [m for m in by.get(groups.get(cid, cid), []) if m != cid]
        if not mates:
            continue
        w = len(mates) * icc / (1 + (len(mates) - 1) * icc)
        rate = phi + w * (sum(flips[m] for m in mates) / len(mates) - phi)
        x = min(0.99, max(0.01, rate * k / (phi * (k + 1))))
        out[cid] = x / (1 - x)
    return out


def profile(
    scores: dict[str, float],
    groups: dict[str, str],
    trials: int,
    runs: dict[str, list[float]] | None = None,
    source: str = "test",
    prior: float | None = None,
) -> Profile:
    """The base config's profile from its per-case mean scores (or, with `runs`, per-run scores: any
    number per case, from any gate or eval of the base config). `trials` is the trials per case the
    planned gate runs.

    Each case's pass probability is its posterior mean under a beta prior centred on the pooled rate:
    (passes + k * pooled) / (runs + k). When 3+ cases ran 2+ times, k is estimated from how much the
    cases differ (`_prior_strength`). Otherwise it is not identifiable and k = STEADY_PRIOR: cases that
    mostly behave the same way run to run (k = 1 would treat a case seen failing once as passing 40%
    of the time), with `measured` False so the plan says its power is an upper bound. `prior` fixes k.
    When flakiness clusters within groups (`_flip_cluster`: on AppWorld, 29 of 162 tasks flipped
    between two runs, in 13 of 54 scenarios where 24 would if they were spread evenly), each case's
    strength follows its group-mates' flips (`_case_strengths`)."""
    runs = {c: list(runs[c]) for c in scores if runs and runs.get(c)} if runs else {}
    per = {c: runs.get(c) or [scores[c]] * max(1, trials) for c in scores}  # a mean over `trials` runs
    mean = {c: sum(v) / len(v) for c, v in per.items()}
    pooled = sum(mean.values()) / len(mean) if mean else 0.0
    counts = [(sum(v), len(v)) for v in per.values()]
    measured = _prior_strength(counts, pooled)
    k = prior if prior is not None else (STEADY_PRIOR if measured is None else measured)
    icc = _flip_cluster(per, groups)
    strength = _case_strengths(per, groups, k, icc)
    by: dict[str, list[float]] = {}
    seen: dict[str, list[float]] = {}
    flaky, repeated, var = 0, 0, 0.0
    for cid in sorted(scores):
        rs = per[cid]
        kc = strength.get(cid, k)
        p = (sum(rs) + kc * pooled) / (len(rs) + kc)
        g = groups.get(cid, cid)
        by.setdefault(g, []).append(p)
        seen.setdefault(g, []).append(mean[cid])
        if len(rs) > 1:
            repeated += 1
            flaky += 0 < sum(rs) < len(rs)
        var += p * (1 - p)
    n = len(scores)
    return Profile(
        {g: tuple(v) for g, v in by.items()},
        max(1, trials),
        pooled,
        var / n if n else 0.0,
        flaky / repeated if repeated else None,
        source,
        {g: sum(v) / len(v) for g, v in seen.items()},
        k,
        measured is not None or prior is not None,
        repeated,
        max((len(v) for v in per.values()), default=0),
        icc,
        (dict(scores), dict(groups), runs),
    )


# -- the plan -------------------------------------------------------------------------------------
@dataclass
class Option:
    kind: str  # "targeted groups", "groups like these", "trials"
    amount: int | None  # groups to add, or trials per case; None: no amount reaches the target
    runs: int | None  # agent runs it costs (base and candidate)
    power: float
    command: str = ""
    note: str = ""

    def line(self) -> str:
        if self.amount is None:
            return f"{self.kind}: no amount reaches the target (at most {self.power:.0%} power){self.note}"
        if self.amount == 0:
            return f"{self.kind}: none needed ({self.power:.0%} power as it is)"
        what = {"trials": f"{self.amount} trials per case"}.get(self.kind, f"add {self.amount} {self.kind}")
        return f"{what} (~{self.runs} runs): {self.power:.0%} power{self.note}"

    def to_dict(self) -> dict:
        return dict(self.__dict__)


@dataclass
class Plan:
    rule: str  # "fixed" (paired-v1), "perm" (paired-v2) or "continue"
    alpha: float
    groups: int  # test groups now
    fix: float  # the target change fixes this share of the base's failing runs
    effect: float  # ... which is this many points on the current groups
    power_now: float  # the chance of accepting that change on the test set as it is
    mde: float | None  # the smallest effect with TARGET power on the test set as it is (points)
    mde_fix: float | None
    profile: Profile
    options: list[Option] = field(default_factory=list)
    target: float = TARGET_POWER
    observed: tuple[int, int] | None = None  # better / worse groups the candidate already showed
    assumptions: list[str] = field(default_factory=list)
    # with flakiness not measured (power_now then assumes steady cases, an upper bound): the power now if
    # the cases are as flaky as a real agent's (FLAKY_PRIOR)
    power_if_flaky: float | None = None
    mde_if_flaky: float | None = None  # ... and the minimum detectable effect then (None: none, or measured)

    @property
    def upper_bound(self) -> bool:
        """power_now is an upper bound: it assumes steady cases, and flakier ones would lower it."""
        return self.power_if_flaky is not None and self.power_if_flaky < self.power_now - 0.005

    @property
    def cheapest(self) -> Option | None:
        ok = [o for o in self.options if o.amount is not None and o.runs is not None]
        return min(ok, key=lambda o: (o.runs, o.kind != "targeted groups")) if ok else None

    @property
    def needed_groups(self) -> int | None:
        best = next((o for o in self.options if o.kind == "targeted groups"), None)
        return best.amount if best is not None else None

    def summary(self) -> list[str]:
        p = self.profile
        lines = [
            f"base config on {len(p.groups)} test groups ({p.source}): pass rate "
            f"{p.pass_rate:.1%}, per-run variance {p.per_run_var:.3f}"
            + (
                f", {p.flaky_share:.0%} of the {p.repeated} cases run more than once flipped between runs"
                if p.flaky_share is not None
                else ""
            )
            + (f" (clustered within groups: correlation {p.cluster:.2f})" if p.cluster > 0.005 else "")
            + f"; {len(p.failing)} groups not always passed",
            f"target: a change that fixes {self.fix:.0%} of the base's failing runs (+{self.effect * 100:.1f} "
            f"points here); rule: {Rule(self.rule).label} at alpha {self.alpha:.3g}",
            f"power now: {'at most ' if self.upper_bound else ''}{self.power_now:.0%} on "
            f"{self.groups} groups"
            + (
                f" ({self.power_if_flaky:.0%} if the cases are as flaky as a real agent's; not measured)"
                if self.power_if_flaky is not None and f"{self.power_if_flaky:.0%}" != f"{self.power_now:.0%}"
                else ""
            )
            + f"; minimum detectable effect at "
            f"{self.target:.0%} power: " + self._mde_text(),
        ]
        lines += [f"  option: {o.line()}" for o in self.options]
        best = self.cheapest
        if best is not None and best.amount == 0:
            lines.append(f"cheapest: nothing to add; the test set has {best.power:.0%} power as it is")
        elif best is not None:
            lines.append(f"cheapest: {best.line()}" + (f": {best.command}" if best.command else ""))
        # with nothing to add, an assumption about cases to add assumes nothing
        targeted = best is not None and best.amount == 0
        lines += [
            f"  assumes: {a}"
            for a in self.assumptions
            if not (targeted and a.startswith("new targeted cases"))
        ]
        return lines

    def _mde_text(self) -> str:
        if self.mde is None:
            return "none (even a change that fixes every failing run would not reach it)"
        text = f"+{self.mde * 100:.1f} points (fixes {self.mde_fix:.0%} of failures)"
        if self.power_if_flaky is None:  # measured, or nothing to measure
            return text
        flaky = f"+{self.mde_if_flaky * 100:.1f}" if self.mde_if_flaky is not None else "none"
        if flaky == f"+{self.mde * 100:.1f}":  # flakiness would not change it: say it once
            return f"{text}, steady cases or as flaky as a real agent's"
        return (
            f"{text} if the cases are steady, {flaky} if they are as flaky as a real agent's (not measured)"
        )

    def next_step(self) -> dict | None:
        best = self.cheapest
        if best is None:
            return None
        amount = best.amount
        what = f"add {amount} {best.kind}" if best.kind != "trials" else f"run {amount} trials per case"
        return {"action": what, "kind": best.kind, "amount": amount, "runs": best.runs, "power": best.power,
                "command": best.command, "line": f"{what} (~{best.runs} runs)"
                + (f": {best.command}" if best.command else "")}  # fmt: skip

    def to_dict(self) -> dict:
        return {
            "rule": self.rule,
            "alpha": self.alpha,
            "groups": self.groups,
            "fix": self.fix,
            "effect": self.effect,
            "power_now": self.power_now,
            "power_if_flaky": self.power_if_flaky,
            "mde_if_flaky": self.mde_if_flaky,
            "target_power": self.target,
            "mde": self.mde,
            "mde_fix": self.mde_fix,
            "observed": list(self.observed) if self.observed else None,
            "profile": self.profile.to_dict(),
            "options": [o.to_dict() for o in self.options],
            "next_step": self.next_step(),
            "assumptions": self.assumptions,
            "summary": self.summary(),
        }


def _mde_fix(r: Rule, prof: Profile, n: int, target: float) -> float | None:
    """The smallest share of the base's failing runs a change must fix for `r` to accept it with
    chance `target` on `n` groups like `prof`'s; None when fixing all of them would not do."""
    if not n or power(r, prof.outcome(1.0), n) < target:
        return None
    lo, hi = 0.0, 1.0
    for _ in range(20):
        mid = (lo + hi) / 2
        lo, hi = (lo, mid) if power(r, prof.outcome(mid), n) >= target else (mid, hi)
    return hi


def make_plan(
    prof: Profile,
    policy,
    *,
    fix: float | None = None,
    effect: float | None = None,
    rule: str | None = None,
    alpha: float | None = None,
    observed: tuple[int, int] | None = None,
    target: float = TARGET_POWER,
    commands: dict[str, str] | None = None,
    allow_trials: bool = True,
    max_trials: int = 16,
    groups_now: int | None = None,
) -> Plan:
    """The plan for a test set whose base config looks like `prof`. The target change is given as
    `fix` (the share of failing runs it fixes, default 0.5) or `effect` (points on the current groups).
    `observed`: the candidate's better/worse counts on the current groups, when it has run (a
    continuation may plan from them: the e-process does not mind). `commands` maps an option kind
    to the command that carries it out. `groups_now`: the test groups there are, when the profile
    comes from other groups (the base's train and validation runs, before any test run).

    """
    commands = commands or {}
    head = prof.headroom()
    assumptions = []
    if effect is not None:
        fix = effect / head if head > 0 else 1.0
        if fix > 1:
            assumptions.append(f"an effect of {effect:+.3f} is more than the base's failure rate allows; "
                               "planned for fixing every failing run")  # fmt: skip
    fix = min(1.0, max(1e-6, 0.5 if fix is None else fix))
    if rule is None:  # a fresh gate of the default design
        from fiden.evals.design import DEFAULT_DESIGN

        rule = Rule.for_design(policy, DEFAULT_DESIGN).kind
    r = Rule.of(policy, rule, alpha)
    n = len(prof.groups) if groups_now is None else groups_now
    here = prof.outcome(fix)
    now = power(r, here, n, observed=observed) if n else 0.0
    mde_fix = _mde_fix(r, prof, n, target)
    plan = Plan(rule, r.alpha, n, fix, fix * head, now, mde_fix * head if mde_fix is not None else None,
                mde_fix, prof, target=target, observed=observed, assumptions=assumptions)  # fmt: skip
    if not n:
        return plan
    trials = prof.trials
    cases_per_group = sum(len(v) for v in prof.groups.values()) / max(len(prof.groups), 1)
    if prof.failing:
        hard = prof.outcome(fix, only_failing=True)
        k, pw = smallest(lambda add: power(r, here, n, hard, add, observed), target)
        plan.options.append(Option("targeted groups", k, None if k is None else k * trials * 2, pw,
                                   commands.get("targeted groups", ""),
                                   " (new cases like the groups the base fails, one case per group)"))  # fmt: skip
    k, pw = smallest(lambda add: power(r, here, n, here, add, observed), target)
    runs = None if k is None else round(k * cases_per_group * trials * 2)
    plan.options.append(Option("groups like these", k, runs, pw, commands.get("groups like these", ""),
                               " (more cases of the current mix)"))  # fmt: skip
    if allow_trials and observed is None:
        best, found = 0.0, None
        t = trials * 2
        while t <= max_trials:
            pw = power(r, prof.outcome(fix, t), n)
            best = max(best, pw)
            if pw >= target:
                found = t
                break
            t *= 2
        cases = round(cases_per_group * n)
        plan.options.append(Option("trials", found, None if found is None else (found - trials) * cases * 2,
                                   best, commands.get("trials", ""),
                                   ("" if found else f" (up to {max_trials} trials per case)")))  # fmt: skip
    if prof.failing:
        assumptions.append("new targeted cases fail on the base config about as often as the test groups it "
                           "fails now; check the base pass rate on them after they run")  # fmt: skip
    if not prof.measured and prof.repeated < 3:  # not measured for want of repeats (not: all passed)
        flaky = prof.with_prior(FLAKY_PRIOR)
        plan.power_if_flaky = power(r, flaky.outcome(fix), n, observed=observed)
        flaky_fix = _mde_fix(r, flaky, n, target)
        plan.mde_if_flaky = flaky_fix * flaky.headroom() if flaky_fix is not None else None
        flips = 2 * prof.pass_rate * (1 - prof.pass_rate) * FLAKY_PRIOR / (FLAKY_PRIOR + 1)
        measure = commands.get("measure", "fiden eval --split test --spend-test-look --trials 2")
        few = "one run per case" if not prof.repeated else f"only {prof.repeated} cases ran more than once"
        bound = ", so its power is an upper bound and its amounts a lower bound" if plan.upper_bound else ""
        same = (f"{plan.power_if_flaky:.0%}" == f"{now:.0%}"
                and (plan.mde_if_flaky is None) == (plan.mde is None)
                and (plan.mde is None or plan.mde_if_flaky is None or round(plan.mde_if_flaky * 1000) == round(plan.mde * 1000)))  # fmt: skip
        if same:  # flakiness would not move this plan: nothing worth measuring
            assumptions.append(
                f"{few}: how flaky the cases are is not measured, and it would not change this plan"
            )
        else:
            assumptions.append(
                f"{few}: how flaky the cases are is not measured. The plan assumes they mostly behave "
                f"the same way run to run{bound}; were they "
                f"as flaky as a real agent's (about {flips:.0%} of cases flipping between two runs at this pass "
                f"rate), power now would be {plan.power_if_flaky:.0%}. A second run of the base on these cases "
                f"measures it (~{prof.cases} runs): {measure}"
            )
    elif prof.repeated and prof.most_runs > prof.trials:
        assumptions.append(f"how flaky the cases are is measured from {prof.repeated} cases run more than once "
                           "(this gate's trials and the base config's runs in earlier gates and evals)")  # fmt: skip
    return plan
