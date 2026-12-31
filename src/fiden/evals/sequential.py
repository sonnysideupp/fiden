"""Stopping the gate early: run the candidate's test groups a batch at a time, in a random order, and
stop once the verdict is clear.

The fixed gate runs the candidate on every test group, then accepts when the paired bootstrap CI's
lower bound clears the margin and the exact one-sided sign test is significant at alpha (0.05 at 95%
confidence): its improvement test (`fixed_rule`). Stopping reads that test only. The gate's other
test check, "case regressions", is a significance test per case, decided on the cases that ran;
a share of groups worse is not a reason to stop (fiden 0.1 stopped on it, and on a flaky agent that
stopped real gains: the share of groups worse by chance is the agent's, not the change's). The base
config's test runs are known before the candidate starts (cached, or run first: the power check needs
them), so after each batch only the candidate's remaining groups are unknown. Two ways to stop:

`exact` (the default): stop only when the fixed rule's verdict on the full test set is already
decided. Every unknown candidate score lies in the scorer's declared scale [lo, hi], and the rule is monotone in every group's
difference (`stats.bootstrap_interval` resamples positions that do not depend on the values; more
wins and fewer losses never raise the sign test's p), so filling the unknown groups with the worst
case and the best case bounds every possible completion:
- if even the best completion fails the rule, the improvement test could not pass: stop (REJECTED when
  the groups run show the candidate worse, else INCONCLUSIVE: not shown better, not shown worse);
- if even the worst completion passes it, the full gate must pass the improvement test: stop, and run
  the guards as usual.
So the improvement test's decision is always the one the fixed gate would reach on the full data. Nothing about the
error rates changes; only runs that could not change the verdict are skipped. (A stopped rejection
is reported REJECTED where the full run might have been INCONCLUSIVE, had a later run failed to
score or replay: it could not have been accepted either way.)

`sequential` (opt-in, `--sequential`): also accept or reject on the evidence so far, with a
group-sequential version of the gate's own sign test.
- Looks come after every batch, at information time t = groups seen / test groups (fixed in advance
  by the batch size, not by the data).
- Accept at a look when the wins so far reach that look's boundary and the CI lower bound over the
  groups seen clears the margin.
- The boundaries come from an O'Brien-Fleming-type alpha-spending function (Lan and DeMets, 1983),
  computed exactly: under the null that each disagreeing group is as likely to be a win as a loss
  (the sign test's own null), wins grow by Binomial(new disagreeing groups, 1/2) at each look, and
  each boundary is the smallest count that keeps the chance of ever crossing, up to that look, at or
  under the alpha spent by then. At the last look the whole alpha is spent, and the boundary is never
  below the fixed sign test's critical count. So the false-accept rate is at most alpha, the same
  level as the fixed gate's sign test; the CI condition only makes accepting harder.
- Stop early when the exact rule above says the improvement test could not pass, or when the e-process of
  `stats.sequential_decision` shows the candidate is worse (its "loss" side: wrongly stopping a
  candidate that is no worse has probability at most alpha / 2). Stopping to reject never adds false
  accepts.
What it does not promise: an early accept is made on part of the test set, so the fixed gate, had it
run every group, might have rejected that candidate (later groups could have been losses). How often
that happens, the false-accept rate and the runs saved are measured by `scripts/sequential_sim.py`
and pinned in `tests/test_sequential.py`.

Either way the test set is looked at once per candidate: interim looks are part of one gate, and the
gate ledger counts one use."""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from statistics import NormalDist

from fiden.evals.stats import (
    bootstrap_interval,
    paired_diffs,
    sequential_decision,
    sign_alpha,
    sign_test_greater,
)

MODES = ("exact", "sequential", "off")


def obrien_fleming(t: float, alpha: float) -> float:
    """Cumulative one-sided alpha spent by information time t in [0, 1] (the Lan-DeMets
    O'Brien-Fleming-type function): almost nothing early, all of alpha at t = 1."""
    if t >= 1:
        return alpha
    if t <= 0:
        return 0.0
    nd = NormalDist()
    return 2 * (1 - nd.cdf(nd.inv_cdf(1 - alpha / 2) / math.sqrt(t)))


def _binom(n: int) -> list[float]:
    return [math.comb(n, i) / 2**n for i in range(n + 1)]


def sign_boundaries(increments: list[int], times: list[float], alpha: float) -> tuple[list[int], float]:
    """Wins needed at each look of a group-sequential one-sided sign test, and the exact chance under
    the null of ever reaching one.

    `increments[k]` is the number of new disagreeing groups (wins + losses) at look k and `times[k]`
    its information time; the last time should be 1 when it is the last look. Under the null each
    disagreeing group is a win with probability 1/2, independently, so the wins after look k are a sum
    of binomials. Boundary k is the smallest count c with P(no earlier crossing, wins_k >= c) small
    enough that the total crossing chance stays <= obrien_fleming(times[k], alpha); when no count is
    (the alpha spent so far is too small for a discrete test) the boundary is one more than the
    disagreeing groups, i.e. unreachable, and the unspent alpha carries to later looks."""
    dist, crossed, out = [1.0], 0.0, []
    for inc, t in zip(increments, times, strict=True):
        step = _binom(inc)
        new = [0.0] * (len(dist) + inc)
        for w, p in enumerate(dist):
            if p:
                for j, q in enumerate(step):
                    new[w + j] += p * q
        dist = new
        budget = obrien_fleming(t, alpha) - crossed
        c, tail = len(dist), 0.0
        for w in range(len(dist) - 1, -1, -1):
            if tail + dist[w] > budget + 1e-12:
                break
            tail += dist[w]
            c = w
        crossed += tail
        for w in range(c, len(dist)):
            dist[w] = 0.0
        out.append(c)
    return out, crossed


def fixed_rule(
    baseline: dict[str, float],
    candidate: dict[str, float],
    groups: dict[str, str],
    policy,
    strata: dict[str, str] | None = None,
) -> bool:
    """The fixed gate's improvement test ("test improvement"), computed the same way as
    `fiden.evals.gate.gate` computes it (the same bootstrap, seed and sign test), the cheap sign test
    first. `strata` (group -> stratum) makes the bootstrap stratified, as the gate does on a
    test-set version (`fiden.evals.testsets.design_strata`)."""
    keys, diffs, _, _ = paired_diffs(baseline, candidate, groups)
    n = len(diffs)
    if not n:
        return False
    wins = sum(d > 1e-9 for d in diffs)
    losses = sum(d < -1e-9 for d in diffs)
    if sign_test_greater(wins, losses) > sign_alpha(policy.confidence) + 1e-12:
        return False
    labels = [strata.get(k, "") for k in keys] if strata else None
    return bootstrap_interval(diffs, confidence=policy.confidence, strata=labels)[0] > policy.min_delta


@dataclass
class Look:
    groups: int  # test groups seen so far
    wins: int
    losses: int
    boundary: int | None = None  # wins needed to accept here (sequential mode)
    decision: str | None = None

    def to_dict(self) -> dict:
        return dict(self.__dict__)


@dataclass
class EarlyStop:
    """What the early-stopping gate did: the order it ran the groups in, each look, and why it stopped."""

    mode: str
    total_groups: int
    batch: int
    seed: int
    order: list[str] = field(default_factory=list)
    looks: list[Look] = field(default_factory=list)
    decision: str | None = None  # "accept" or "reject" when it stopped before the last group
    reason: str = ""
    final_decision: str | None = None  # sequential mode, after the last group: "accept" or "reject"
    shown_worse: bool = False  # stopped because the candidate is shown worse, not only unable to pass
    alpha_spent: float = 0.0  # sequential mode: the exact null chance of crossing any boundary so far

    @property
    def stopped(self) -> bool:
        return self.decision is not None

    @property
    def groups_run(self) -> int:
        return self.looks[-1].groups if self.looks else 0

    def summary(self) -> str:
        if not self.stopped:
            return f"ran all {self.total_groups} test groups ({self.mode} early stopping: no early decision)"
        return f"stopped after {self.groups_run} of {self.total_groups} test groups: {self.reason}"

    def to_dict(self) -> dict:
        return {
            "mode": self.mode,
            "total_groups": self.total_groups,
            "groups_run": self.groups_run,
            "batch": self.batch,
            "seed": self.seed,
            "decision": self.decision,
            "final_decision": self.final_decision,
            "reason": self.reason,
            "shown_worse": self.shown_worse,
            "alpha_spent": self.alpha_spent,
            "order": list(self.order),  # the groups in run order: the first groups_run of them ran
            "looks": [x.to_dict() for x in self.looks],
            "summary": self.summary(),
        }


class GroupSequential:
    """The early-stopping gate's bookkeeping. Give it the base config's test scores (every case),
    the case -> group map and the policy; run the candidate on `batches()` in order and call `look`
    with all its scores so far after each. `look` returns "accept", "reject" or None (go on)."""

    def __init__(
        self,
        base: dict[str, float],
        groups: dict[str, str],
        policy,
        mode: str = "exact",
        batch: int = 4,
        seed: int = 0,
        scale: tuple[float, float] = (0.0, 1.0),
    ):
        """`scale` is the scorer's (lowest, highest) score (`fiden.evals.scoring.scale_of`): the worst
        and best completions are filled with them, so a score outside it raises ScaleError."""
        if mode not in MODES:
            raise ValueError(f"early stopping is one of {MODES}, not {mode!r}")
        self.base, self.policy, self.mode = dict(base), policy, mode
        self.groups = {cid: groups.get(cid, cid) for cid in base}
        self.by_group: dict[str, list[str]] = {}
        for cid in sorted(self.base):
            self.by_group.setdefault(self.groups[cid], []).append(cid)
        order = sorted(self.by_group)
        random.Random(seed).shuffle(order)  # fixed before any candidate run: the order says nothing
        self.batch = max(1, batch)
        self.alpha = sign_alpha(policy.confidence)
        from fiden.evals.scoring import ScaleError

        self.lo, self.top = float(scale[0]), float(scale[1])
        outside = [v for v in self.base.values() if not self.lo - 1e-9 <= v <= self.top + 1e-9]
        if outside:
            raise ScaleError(
                f"a base score of {outside[0]:g} is outside the scorer's scale [{self.lo:g}, {self.top:g}]"
            )
        self.state = EarlyStop(mode, len(order), self.batch, seed, order)
        self._increments: list[int] = []
        self._times: list[float] = []
        self._discordant = 0

    def batches(self) -> list[list[str]]:
        """Case ids to run, a batch of groups at a time, in the gate's random order."""
        o = self.state.order
        return [
            [c for g in o[i : i + self.batch] for c in self.by_group[g]] for i in range(0, len(o), self.batch)
        ]

    def _filled(self, cand: dict[str, float], known: set[str], value: float) -> dict[str, float]:
        return {cid: (cand[cid] if g in known else value) for cid, g in self.groups.items()}

    def look(self, cand: dict[str, float], unscored: bool = False) -> str | None:
        """After a batch: `cand` holds the candidate's scores so far (case id -> mean over trials);
        `unscored` says some of its runs could not be scored (then it never accepts early: the full
        gate would have no verdict)."""
        st = self.state
        seen = min(len(st.order), (len(st.looks) + 1) * self.batch)
        known = {g for g in st.order[:seen] if all(c in cand for c in self.by_group[g])}
        top = self.top
        outside = [cand[c] for g in known for c in self.by_group[g]
                   if not self.lo - 1e-9 <= cand[c] <= self.top + 1e-9]  # fmt: skip
        if outside:  # the best and worst completions would be wrong: never decide on them
            from fiden.evals.scoring import ScaleError

            raise ScaleError(f"a candidate score of {outside[0]:g} is outside the scorer's scale "
                             f"[{self.lo:g}, {self.top:g}]")  # fmt: skip
        pairs = []  # (group, candidate - base), in run order
        for g in st.order[:seen]:
            if g in known:
                ids = self.by_group[g]
                pairs.append((g, sum(cand[c] - self.base[c] for c in ids) / len(ids)))
        diffs = [d for _, d in pairs]
        wins = sum(d > 1e-9 for d in diffs)
        losses = sum(d < -1e-9 for d in diffs)
        look = Look(seen, wins, losses)
        st.looks.append(look)
        last = seen >= len(st.order)
        if self.mode == "off":
            return None
        decision, reason = None, ""
        if not fixed_rule(self.base, self._filled(cand, known, top), self.groups, self.policy):
            decision, reason = (
                "reject",
                "the improvement test could not pass, even if every remaining group scored perfectly",
            )
        elif (
            self.mode == "exact"  # sequential mode accepts only at its boundaries: alpha is theirs
            and not unscored
            and fixed_rule(self.base, self._filled(cand, known, self.lo), self.groups, self.policy)
        ):
            decision, reason = (
                "accept",
                (
                    "the fixed gate's improvement test must pass: it passes even if every remaining group "
                    "scored zero"
                ),
            )
        if self.mode == "sequential" and decision is None:
            discordant = wins + losses
            self._increments.append(discordant - self._discordant)
            self._discordant = discordant
            self._times.append(1.0 if last else seen / len(st.order))
            bounds, st.alpha_spent = sign_boundaries(self._increments, self._times, self.alpha)
            look.boundary = bounds[-1]
            if wins >= bounds[-1] and not unscored and self._observed_rule(pairs):
                decision, reason = (
                    "accept",
                    (
                        f"{wins} better / {losses} worse reaches this stage's boundary of {bounds[-1]} "
                        f"(group-sequential sign test, alpha {self.alpha:.3g}) and the CI over the "
                        "groups run clears the margin"
                    ),
                )
            elif sequential_decision(diffs, self.alpha, scale=top - self.lo) == "loss":
                decision, reason = "reject", "the candidate is clearly worse (anytime-valid e-process)"
                st.shown_worse = True
            elif last:
                decision = "reject"
        look.decision = decision
        if last:
            if self.mode == "sequential":
                st.final_decision = decision
            return None  # the last group ran: the gate decides on everything, as usual
        if decision is not None:
            st.decision, st.reason = decision, reason
        return decision

    def _observed_rule(self, pairs: list[tuple[str, float]]) -> bool:
        """The CI condition on the groups run so far (the sign test is the boundary's job), the CI over
        the groups in sorted order, as `paired_compare` takes them."""
        diffs = [d for _, d in sorted(pairs)]
        if not diffs:
            return False
        return bootstrap_interval(diffs, confidence=self.policy.confidence)[0] > self.policy.min_delta


# -- anytime-valid intervals for a rate ----------------------------------------------------------------
# The gate's sequential mode tests paired differences. Production monitoring watches a rate (the share of
# runs that pass, or that fail one way) as traffic arrives, and looks at it again on every run: a fixed-n
# interval re-checked after every batch would cross a bound by chance far more often than its level says.
# A confidence sequence is an interval that holds at every look at once.


@dataclass(frozen=True)
class RateCS:
    """A confidence sequence for a Bernoulli rate after `n` observations with `successes` of them 1:
    the chance that the true rate is ever outside [low, high], at any n, is at most `alpha`."""

    successes: int
    n: int
    alpha: float
    low: float
    high: float
    prior: tuple[float, float]

    @property
    def rate(self) -> float | None:
        return self.successes / self.n if self.n else None


def _log_marginal(successes: int, failures: int, prior: tuple[float, float]) -> float:
    """log of the Beta(a, b) prior's marginal likelihood of the data: B(a + s, b + f) / B(a, b)."""
    a, b = prior
    return (math.lgamma(a + successes) + math.lgamma(b + failures) - math.lgamma(a + b + successes + failures)
            - math.lgamma(a) - math.lgamma(b) + math.lgamma(a + b))  # fmt: skip


def log_mixture(successes: int, n: int, p: float, prior: tuple[float, float] = (0.5, 0.5)) -> float:
    """log M_n(p): the beta-binomial mixture likelihood ratio of the data against the point null `p`,
    M_n(p) = integral of prod_i q^x_i (1-q)^(1-x_i) dBeta(a, b)(q) / prod_i p^x_i (1-p)^(1-x_i).
    Under the null it is a nonnegative martingale with mean 1, so by Ville's inequality it ever
    reaches 1/alpha with probability at most alpha."""
    f = n - successes
    if (successes and p <= 0) or (f and p >= 1):
        return math.inf
    lb = _log_marginal(successes, f, prior)
    return lb - (successes * math.log(p) if successes else 0.0) - (f * math.log1p(-p) if f else 0.0)


def rate_cs(successes: int, n: int, alpha: float, prior: tuple[float, float] = (0.5, 0.5)) -> RateCS:
    """The conjugate-mixture confidence sequence {p : M_n(p) < 1/alpha} (Robbins 1970; Howard et al.
    2021). log M_n(p) is convex in p with its minimum (<= 0) at the observed rate, so the set is an
    interval; its ends are found by bisection. Valid for any prior fixed before the data: the prior
    only moves power between effect sizes."""
    if n <= 0:
        return RateCS(0, 0, alpha, 0.0, 1.0, prior)
    level = math.log(1 / alpha)
    mle = successes / n
    s, f = successes, n - successes
    lb = _log_marginal(s, f, prior)

    def above(p: float) -> bool:
        return lb - (s * math.log(p) if s else 0.0) - (f * math.log1p(-p) if f else 0.0) >= level

    def root(lo: float, hi: float, rising: bool) -> float:
        # log M crosses `level` once between lo and hi; `rising`: it is below at lo, above at hi
        for _ in range(50):
            mid = (lo + hi) / 2
            if above(mid) == rising:
                hi = mid
            else:
                lo = mid
        return (lo + hi) / 2

    low = 0.0 if successes == 0 else root(0.0, mle, rising=False)
    high = 1.0 if successes == n else root(mle, 1.0, rising=True)
    return RateCS(successes, n, alpha, low, high, prior)


def prior_around(rate: float, strength: float | None = None) -> tuple[float, float]:
    """A Beta prior centred on a reference rate, for a confidence sequence that watches for a change from
    it: most power for shifts of a few points either way. Its spread is about max(0.03, min(0.15,
    rate * (1 - rate))); both parameters are at least 0.5. Any prior chosen before the data keeps the
    sequence valid."""
    m = min(max(rate, 1e-4), 1 - 1e-4)
    if strength is None:
        sd = max(0.03, min(0.15, m * (1 - m)))
        strength = max(1.0, m * (1 - m) / sd**2 - 1)
    return max(0.5, m * strength), max(0.5, (1 - m) * strength)
