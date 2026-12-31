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
  Nothing about the test cases' outcomes is read, so the test set stays unseen. (The optimizer uses
  the base config's cached runs on the test split instead when there are any: `best_case` when they
  cover every test case, else `estimate` from the test groups they cover. Only the base config's
  outcomes are read; the gate runs it on them anyway.)
- `best_case(...)`, once the base config has run on the test cases (the gate needs those runs
  anyway): the gate's interval and sign test for a perfect candidate. If they do not pass, no
  candidate can, and the verdict is INSUFFICIENT_EVIDENCE rather than REJECTED."""

from __future__ import annotations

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
    basis: str | None = (
        None  # where `headroom` comes from, when not a gate: "its cached runs on the test split"
    )
    share_of: str = "train/val groups"  # what `fail_share` is the share of
    design: str | None = None  # the gate design the numbers are for (None: the default, paired-v2)
    # the smallest gain a gate detects 80% of the time with the cases as flaky as the base config's
    # stored runs show (`fiden.evals.plan`), when there are base runs to plan from; `flaky_mde` when how
    # flaky they are is not measured (each case ran once): the same, were they as flaky as a real
    # agent's, with `mde` then for steady cases (a lower bound)
    mde: float | None = None
    flaky_mde: float | None = None
    flakiness: str | None = None  # "measured", "not measured", or None (no base runs to plan from)
    measure: str | None = None  # how to measure it, when not measured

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
    def detectable(self) -> float | None:
        """The noise-free floor: the share of this test split's groups a change must fix, none breaking
        and no case flaky, for the gate to accept it 80% of the time (`detectable_lift`). On a flaky
        agent the real number is larger, often twice this (`mde`, from the base config's runs)."""
        if self.needed is None:
            return None
        return detectable_lift(self.groups, confidence=self.confidence, min_delta=self.min_delta,
                               design=self.design)  # fmt: skip

    def detection_line(self) -> str | None:
        """The smallest gain a gate on this split detects, as honest as the evidence allows: from the
        base config's runs and their flakiness when there are some, else the noise-free floor, said
        to be one."""
        if self.mde is not None and self.flakiness == "measured":
            return (f"a gate on it detects a gain of about +{self.mde * 100:.0f} points 80% of the time (with the "
                    "cases as flaky as the base config's runs show)")  # fmt: skip
        if self.mde is not None:
            line = f"how flaky its cases are is not measured: a gain of +{self.mde * 100:.0f} points is detected 80% of the time if they are steady"
            if self.flaky_mde is not None and round(self.flaky_mde * 100) == round(self.mde * 100):
                # how flaky they are is not measured, and would not change it: nothing worth measuring
                return (f"a gain of +{self.mde * 100:.0f} points is detected 80% of the time, the cases steady or as "
                        "flaky as a real agent's")  # fmt: skip
            elif self.flaky_mde is not None:
                line += f", +{self.flaky_mde * 100:.0f} if they are as flaky as a real agent's"
            elif self.flakiness == "not measured":
                line += ", and no gain is if they are as flaky as a real agent's"
            return line + (f"; measure it: {self.measure}" if self.measure else "")
        if (floor := self.detectable) is not None:
            return (f"with no base runs on it to read flakiness from, the noise-free floor: a gain under "
                    f"+{floor * 100:.0f} points is not detected 80% of the time even if no case is flaky "
                    "(on a flaky agent it is often about twice that)")  # fmt: skip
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
            line += f"; the base config fails {self.headroom} of them" + (
                f" ({self.basis})" if self.basis else ""
            )
            if self.possible is False:
                best = f"best-case CI low {self.best_ci_low:+.3f}"
                if self.best_p is not None:
                    best += f", sign-test p {self.best_p:.3g}"
                line += f", so even a perfect change could not be accepted ({best})"
        elif self.fail_share is not None and self.chance is not None:
            line += (
                f"; the base config fails {self.fail_share:.0%} of {self.share_of}, so about "
                f"{self.fail_share * self.groups:.1f} test groups are expected to fail "
                f"(chance of {self.needed}+: {self.chance:.0%})"
            )
        if self.possible is not False and (detect := self.detection_line()) is not None:
            line += f"; {detect}"
        return line

    def advice(self, total_groups: int | None = None, pinned: bool = False) -> str:
        """What to do about a split that is unlikely to certify a change. `pinned`: the project fixes
        its splits (`Splits.pinned`), so no fractions are suggested."""
        if self.fail_share is None or self.fail_share <= 0:
            return "add test cases the base config fails before optimizing"
        policy = _Policy(self.min_delta, self.confidence)
        want = max(self.groups, 1)
        while want < 5000 and self.fail_share * want < (needed_groups(want, policy) or want + 1):
            want += max(1, want // 10)
        hint = f"about {want} test groups would be needed at this failure rate"
        if pinned:
            hint += " (the cases pin their splits: move cases to the test split)" if total_groups else ""
        elif total_groups:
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
        return {**self.__dict__, "possible": self.possible, "noise_free_floor": self.detectable}


@dataclass
class _Policy:
    min_delta: float = 0.0
    confidence: float = 0.95


def estimate(
    test_groups: int, base_scores: dict[str, float], groups: dict[str, str], policy, top: float = 1.0
) -> Power:
    """Before any test run: `base_scores` are the base config's scores on train and validation cases
    (case id -> mean score), `groups` maps case id -> group. A group fails when its mean is below
    `top`, the scorer's highest score."""
    needed = needed_groups(test_groups, policy)
    means = group_means(base_scores, groups)
    share = sum(v < top - 1e-9 for v in means.values()) / len(means) if means else None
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
# `needed_groups` says how many groups must improve. The functions below answer the question a team
# asks before building a test set, or after an A/B elsewhere: if a change makes a share `win` of the
# groups better and `loss` of them worse (each group independently), how likely is the gate to accept
# it on `n` groups, and how many groups would make that likely? They are `fiden.evals.plan`'s exact
# sums over the numbers of better and worse groups, with the gate's improvement rule: paired-v2's
# permutation test (the default), or paired-v1's exact sign test and bootstrap CI lower bound.

MAX_CASES = 4096  # cases_needed searches up to here; past it the answer is "more than this"


def _rule(confidence: float, min_delta: float, design: str | None = None):
    from fiden.evals.gate import GatePolicy
    from fiden.evals.plan import Rule

    return Rule.for_design(GatePolicy(min_delta=min_delta, confidence=confidence), design)


def outcome(win: float, loss: float = 0.0):
    """A pass/fail group's paired difference: +1 with probability `win`, -1 with `loss`, else 0."""
    from fiden.evals.plan import Outcome

    return Outcome(win, loss, win, win, loss, loss)


def outcome_of(diffs: list[float]):
    """The observed per-group differences (candidate - base, on 0..1) as a group outcome: their share
    better and worse, and the moments the CI needs. For scores with partial credit."""
    from fiden.evals.plan import Outcome

    n = max(len(diffs), 1)
    up = [d for d in diffs if d > 1e-9]
    down = [-d for d in diffs if d < -1e-9]
    return Outcome(len(up) / n, len(down) / n, sum(up) / n, sum(d * d for d in up) / n,
                   sum(down) / n, sum(d * d for d in down) / n)  # fmt: skip


def paired_power(
    n: int,
    win: float,
    loss: float = 0.0,
    *,
    confidence: float = 0.95,
    min_delta: float = 0.0,
    group=None,
    design: str | None = None,
) -> float:
    """P(the gate accepts a change on `n` paired groups) when each group comes out better with
    probability `win` and worse with probability `loss` (or like `group`, an `outcome_of` observed
    differences), under the gate `design` (None: the default, paired-v2)."""
    from fiden.evals.plan import power

    if n <= 0:
        return 0.0
    return power(_rule(confidence, min_delta, design), group or outcome(win, loss), n)


def cases_needed(
    win: float,
    loss: float = 0.0,
    *,
    power: float = 0.8,
    confidence: float = 0.95,
    min_delta: float = 0.0,
    group=None,
    max_n: int = MAX_CASES,
    design: str | None = None,
) -> int | None:
    """The fewest paired groups on which `paired_power` reaches `power`; None when none up to `max_n`
    does: the change is too small for its noise (it breaks nearly as many groups as it fixes)."""
    from fiden.evals.plan import smallest

    if win <= loss and group is None:
        return None
    kw = dict(confidence=confidence, min_delta=min_delta, group=group, design=design)
    n, _ = smallest(lambda k: paired_power(k, win, loss, **kw), target=power, cap=max_n)
    return n


def detectable_lift(
    n: int, *, power: float = 0.8, confidence: float = 0.95, min_delta: float = 0.0, design: str | None = None
) -> float | None:
    """The smallest share of `n` pass/fail groups a change must fix (none breaking, no case flaky) for
    the gate to accept it with probability `power`: the noise-free floor of what this many groups can
    certify. None when even fixing every group would not do (fewer than 5 groups at the default policy)."""
    kw = dict(confidence=confidence, min_delta=min_delta, design=design)
    if paired_power(n, 1.0, **kw) < power:
        return None
    lo, hi = 0.0, 1.0
    for _ in range(30):
        mid = (lo + hi) / 2
        if paired_power(n, mid, **kw) >= power:
            hi = mid
        else:
            lo = mid
    return hi
