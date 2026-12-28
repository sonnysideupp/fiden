"""Could the gate accept anything? Checked before runs are spent, not after.

The gate accepts a change only when (a) the lower bound of a paired confidence interval over test case
groups clears a margin and (b) the exact one-sided sign test on groups better vs worse is significant
(`fiden.evals.stats.shows_improvement`). On a small test split where most groups already pass, even
a perfect fix cannot do that: with 10 groups of which 8 pass, the per-group gains of a perfect fix
are [1, 1, 0 x 8], a bootstrap resample has no improved group 11% of the time, the 95% lower bound is
0, and 2 better / 0 worse has sign-test p = 0.25. A search that ends at such a gate spends its runs to
learn nothing. At the default policy (95%, margin 0) the sign test sets the bar: 5 groups better with
none worse (p = 1/32), at any number of test groups.

- `needed_groups(n, policy)` is the fewest test groups that must improve (from fail to pass, none
  getting worse) for the gate to accept, computed with the gate's own rule.
- `estimate(...)`, before any test run: how many test groups are likely to have room to improve,
  from the base config's failure rate on train and validation, and the chance that this is enough.
  Nothing about the test cases' outcomes is read, so the test set stays unseen.
- `best_case(...)`, once the base config has run on the test cases (the gate needs those runs
  anyway): the gate's interval and sign test for a perfect candidate. If they do not pass, no
  candidate can, and the verdict is INSUFFICIENT_EVIDENCE rather than REJECTED."""

from __future__ import annotations

import functools
import math
from dataclasses import dataclass

from fiden.evals.stats import group_means, paired_compare, sign_alpha, sign_test_greater


def _binom_pmf(i: int, n: int, p: float) -> float:
    if p <= 0.0:
        return 1.0 if i == 0 else 0.0
    if p >= 1.0:
        return 1.0 if i == n else 0.0
    log = math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1)
    return math.exp(log + i * math.log(p) + (n - i) * math.log1p(-p))


def _clears(n_better: int, n: int, policy) -> bool:
    """Whether `n_better` of `n` groups improving by a full point (and none getting worse) passes the
    gate's improvement check: the exact one-sided sign test, then the CI. For 0/1 gains the bootstrap
    distribution of the mean is Binomial(n, k/n) / n, so its lower quantile is computed exactly
    instead of resampled (fast enough to search)."""
    if n_better <= 0 or sign_test_greater(n_better, 0) > sign_alpha(policy.confidence) + 1e-12:
        return False
    alpha = (1 - policy.confidence) / 2
    p, cdf = n_better / n, 0.0
    for x in range(n + 1):
        cdf += _binom_pmf(x, n, p)
        if cdf > alpha:
            return x / n > policy.min_delta
    return policy.min_delta < 1.0


def needed_groups(n: int, policy) -> int | None:
    """The fewest of `n` test groups that must go from fail to pass for the gate to accept, or None
    when even all of them would not be enough (the margin is too high for this many groups)."""
    if n <= 0 or not _clears(n, n, policy):
        return None
    lo, hi = 1, n  # the check is monotone in the number of improved groups: binary search
    while lo < hi:
        mid = (lo + hi) // 2
        if _clears(mid, n, policy):
            hi = mid
        else:
            lo = mid + 1
    return lo


def _at_least(k: int, n: int, p: float) -> float:
    """P(Binomial(n, p) >= k)."""
    if k <= 0:
        return 1.0
    p = min(max(p, 0.0), 1.0)
    return min(1.0, sum(_binom_pmf(i, n, p) for i in range(k, n + 1)))


@dataclass
class Power:
    """What the gate could certify on this test split."""

    groups: int  # test case groups (the gate's paired units)
    needed: int | None  # groups that must improve for the gate to accept; None: no number would do
    fail_share: float | None = None  # base config's share of failing groups on train + val (estimate)
    chance: float | None = None  # P(the test split has at least `needed` failing groups), from fail_share
    headroom: int | None = None  # test groups the base config does not fully pass (once it has run)
    best_ci_low: float | None = None  # the gate's CI lower bound for a perfect candidate
    min_delta: float = 0.0
    best_p: float | None = None  # the gate's one-sided sign-test p for a perfect candidate
    confidence: float = 0.95
    known_from: str | None = None  # the date of the earlier gate whose base results this reads, if any
    known_note: str | None = None  # a caveat about those results (the agent's code changed since)

    @property
    def possible(self) -> bool | None:
        """False when no candidate could be accepted; None when that is not known yet."""
        if self.needed is None:
            return False
        if self.best_ci_low is not None:
            alpha = sign_alpha(self.confidence) + 1e-12
            return self.best_ci_low > self.min_delta and (self.best_p is None or self.best_p <= alpha)
        return None

    @property
    def unlikely(self) -> bool:
        """Before the test runs: most likely no candidate could be accepted."""
        return self.possible is False or (self.chance is not None and self.chance < 0.05)

    def summary(self) -> str:
        if self.needed is None:
            return (
                f"the test split has {self.groups} case groups: too few for any change to clear the gate's "
                f"margin ({self.min_delta:+.2f}); add test cases"
            )
        line = f"the gate needs at least {self.needed} of {self.groups} test groups to improve"
        if self.headroom is not None:
            line += f"; the base config fails {self.headroom} of them"
            if self.possible is False:
                best = f"best-case CI low {self.best_ci_low:+.3f}"
                if self.best_p is not None:
                    best += f", sign-test p {self.best_p:.3g}"
                line += f", so even a perfect change could not be accepted ({best})"
        elif self.fail_share is not None and self.chance is not None:
            line += (
                f"; the base config fails {self.fail_share:.0%} of train/val groups, so about "
                f"{self.fail_share * self.groups:.1f} test groups are expected to fail "
                f"(chance of {self.needed}+: {self.chance:.0%})"
            )
        return line

    def advice(self, total_groups: int | None = None) -> str:
        """What to do about a split that is unlikely to certify a change."""
        if self.fail_share is None or self.fail_share <= 0:
            return "add test cases the base config fails before optimizing"
        policy = _Policy(self.min_delta, self.confidence)
        want = max(self.groups, 1)
        while want < 5000 and self.fail_share * want < (needed_groups(want, policy) or want + 1):
            want += max(1, want // 10)
        hint = f"about {want} test groups would be needed at this failure rate"
        if total_groups:
            share = want / total_groups
            if share <= 0.4:
                rest = (1 - share) / 2
                hint += (
                    f" (e.g. fractions ({rest:.2f}, {rest:.2f}, {share:.2f}) of the {total_groups} groups)"
                )
            else:
                hint += f", and there are {total_groups} groups in all"
        return hint + "; or add cases the base config fails"

    def to_dict(self) -> dict:
        return {**self.__dict__, "possible": self.possible}


@dataclass
class _Policy:
    min_delta: float = 0.0
    confidence: float = 0.95


def estimate(test_groups: int, base_scores: dict[str, float], groups: dict[str, str], policy) -> Power:
    """Before any test run: `base_scores` are the base config's scores on train and validation cases
    (case id -> mean score), `groups` maps case id -> group. A group fails when its mean is below 1."""
    needed = needed_groups(test_groups, policy)
    means = group_means(base_scores, groups)
    share = sum(v < 1.0 - 1e-9 for v in means.values()) / len(means) if means else None
    chance = _at_least(needed, test_groups, share) if needed is not None and share is not None else None
    return Power(test_groups, needed, share, chance, min_delta=policy.min_delta, confidence=policy.confidence)


def best_case(base_scores: dict[str, float], groups: dict[str, str], policy, top: float = 1.0) -> Power:
    """After the base config ran on the test cases: the gate's interval and sign test for a candidate
    that scores `top` on every case. Monotone: any real candidate's interval is no higher, and it has
    no more groups better and no fewer worse, so its sign-test p is no lower."""
    means = group_means(base_scores, groups)
    n = len(means)
    needed = needed_groups(n, policy)
    perfect = {cid: max(top, v) for cid, v in base_scores.items()}
    r = paired_compare(base_scores, perfect, groups, confidence=policy.confidence)
    headroom = sum(v < top - 1e-9 for v in means.values())
    return Power(
        n,
        needed,
        headroom=headroom,
        best_ci_low=r.ci_low if n else None,
        min_delta=policy.min_delta,
        best_p=r.p_better if n else None,
        confidence=policy.confidence,
    )


# -- how many cases: power for a change of a given size -------------------------------------------------
#
# `needed_groups` says how many groups must improve. The functions below turn that into the question a
# team asks before building a test set: if a change makes `win` of the groups better and `loss` of them
# worse (each group independently), how likely is the gate's rule to accept it on `n` groups, and how
# many groups would it take to be likely? With no regressions the answer is exact (the gate's own
# rule, through `needed_groups`). With regressions both of the rule's tests must pass: the exact
# one-sided sign test (its power is summed over the number of groups that changed) and the paired
# bootstrap CI (approximated by a normal interval on the mean difference). Their power is combined as
# the smaller of the two, slightly optimistic because they mostly fail together.

_EXACT_UP_TO = 400  # groups that changed: exact binomial sums up to here, normal approximations above


def _norm_cdf(x: float) -> float:
    return 0.5 * math.erfc(-x / math.sqrt(2))


def _z(confidence: float) -> float:
    from statistics import NormalDist

    return NormalDist().inv_cdf(1 - (1 - confidence) / 2)


@functools.lru_cache(maxsize=8192)
def _sign_critical(d: int, alpha: float) -> int | None:
    """The fewest wins of `d` disagreeing groups that make the one-sided sign test significant."""
    if d <= 0:
        return None
    if d <= _EXACT_UP_TO:
        tail = 0.0
        for k in range(d, -1, -1):  # P(at least k wins), growing as k falls
            tail += _binom_pmf(k, d, 0.5)
            if tail > alpha + 1e-12:
                return k + 1 if k + 1 <= d else None
        return 0
    from statistics import NormalDist

    return math.ceil(d / 2 + NormalDist().inv_cdf(1 - alpha) * math.sqrt(d) / 2 + 0.5)


def _tail(k: int, n: int, p: float) -> float:
    """P(Binomial(n, p) >= k), normal-approximated for large n."""
    if n <= _EXACT_UP_TO:
        return _at_least(k, n, p)
    sd = math.sqrt(n * p * (1 - p))
    if sd == 0:
        return 1.0 if n * p >= k else 0.0
    return 1 - _norm_cdf((k - 0.5 - n * p) / sd)


def sign_power(n: int, win: float, loss: float, alpha: float = 0.05) -> float:
    """P(the exact one-sided sign test on `n` groups is significant at `alpha`) when each group is
    better with probability `win` and worse with probability `loss`."""
    changed = win + loss
    if n <= 0 or changed <= 0 or win <= 0:
        return 0.0
    q = win / changed
    mean, sd = n * changed, math.sqrt(n * changed * (1 - changed))
    lo, hi = max(0, int(mean - 8 * sd) - 1), min(n, int(mean + 8 * sd) + 1)
    total = 0.0
    for d in range(lo, hi + 1):
        k = _sign_critical(d, alpha)
        if k is not None:
            total += _binom_pmf(d, n, changed) * _tail(k, d, q)
    return min(1.0, total)


def paired_power(
    n: int,
    win: float,
    loss: float = 0.0,
    *,
    confidence: float = 0.95,
    min_delta: float = 0.0,
    mean: float | None = None,
    sd: float | None = None,
) -> float:
    """P(the gate's improvement rule, `fiden.evals.stats.shows_improvement`, accepts a change on `n`
    paired groups) when each group comes out better with probability `win` and worse with probability
    `loss`. For pass/fail scores the per-group difference is +1, -1 or 0, so its mean and spread
    follow from `win` and `loss`; for partial-credit scores pass the differences' `mean` and `sd`."""
    if n <= 0 or win <= 0:
        return 0.0
    if loss <= 0 and mean is None:  # no regressions: the gate's exact rule
        need = needed_groups(n, _Policy(min_delta, confidence))
        return 0.0 if need is None else _at_least(need, n, win)
    mu = win - loss if mean is None else mean
    spread = math.sqrt(max(win + loss - mu * mu, 0.0)) if sd is None else sd
    if mu <= min_delta:
        return 0.0
    ci = 1.0 if spread == 0 else _norm_cdf(math.sqrt(n) * (mu - min_delta) / spread - _z(confidence))
    return min(ci, sign_power(n, win, loss, sign_alpha(confidence)))


def cases_needed(
    win: float,
    loss: float = 0.0,
    *,
    power: float = 0.8,
    confidence: float = 0.95,
    min_delta: float = 0.0,
    mean: float | None = None,
    sd: float | None = None,
    max_n: int = 1_000_000,
) -> int | None:
    """The fewest paired groups on which `paired_power` reaches `power`, or None when no number up to
    `max_n` does (the change is no improvement, or too small)."""
    kw = dict(confidence=confidence, min_delta=min_delta, mean=mean, sd=sd)

    def ok(n: int) -> bool:
        return paired_power(n, win, loss, **kw) >= power

    hi = 8
    while not ok(hi):
        if hi >= max_n:
            return None
        hi = min(max_n, hi * 2)
    lo = max(1, hi // 2)
    while lo < hi:  # power is close enough to monotone in n for a bisection
        mid = (lo + hi) // 2
        if ok(mid):
            hi = mid
        else:
            lo = mid + 1
    return lo


def detectable_lift(
    n: int, *, power: float = 0.8, confidence: float = 0.95, min_delta: float = 0.0
) -> float | None:
    """The smallest share of `n` pass/fail groups a change must fix (none breaking) for the gate to
    accept it with probability `power`: the smallest improvement this many groups can certify. None
    when even fixing every group would not do (fewer than 5 groups at the default policy)."""
    if paired_power(n, 1.0, confidence=confidence, min_delta=min_delta) < power:
        return None
    lo, hi = 0.0, 1.0
    for _ in range(40):
        mid = (lo + hi) / 2
        if paired_power(n, mid, confidence=confidence, min_delta=min_delta) >= power:
            hi = mid
        else:
            lo = mid
    return hi
