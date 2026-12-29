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

- `fixed` (a fresh gate): the exact one-sided sign test at alpha, no more than `max_loss_share`
  worse, and the bootstrap CI's lower bound above the margin (the one approximation: the CI is
  computed from the counts and the moments, with a normal quantile);
- `continue` (`fiden gate --continue`): the mixture e-value at the alpha the gate has left
  (`fiden.evals.continuation`), with the same CI and loss conditions.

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
    worse, and E[D 1{better}], E[D^2 1{better}], E[|D| 1{worse}], E[D^2 1{worse}]."""

    win: float
    loss: float
    s1w: float = 0.0
    s2w: float = 0.0
    s1l: float = 0.0
    s2l: float = 0.0

    @property
    def tie(self) -> float:
        return max(0.0, 1.0 - self.win - self.loss)

    @property
    def mean(self) -> float:
        return self.s1w - self.s1l


@lru_cache(maxsize=4096)
def group_outcome(rates: tuple[float, ...], fix: float, trials: int, harm: float = 0.0) -> Outcome:
    """The exact distribution of a group's difference when each of its cases (base pass probability
    in `rates`) runs `trials` times on each side and the candidate fixes `fix` of the failing runs
    (and breaks `harm` of the passing ones)."""
    trials = max(1, trials)
    base = tuple(p for p in rates for _ in range(trials))
    cand = tuple(min(1.0, max(0.0, (p + fix * (1 - p)) * (1 - harm))) for p in base)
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
    return Outcome(win, loss, s1w, s2w, s1l, s2l)


def mix(outcomes: list[Outcome]) -> Outcome:
    """A group drawn at random from these."""
    if not outcomes:
        return Outcome(0.0, 0.0)
    k = len(outcomes)
    return Outcome(
        *(sum(getattr(o, f) for o in outcomes) / k for f in ("win", "loss", "s1w", "s2w", "s1l", "s2l"))
    )


# -- the gate's rule on counts --------------------------------------------------------------------
@dataclass(frozen=True)
class Rule:
    """The gate's accept rule, on the numbers of better (W) and worse (L) groups of n."""

    kind: str = "fixed"  # "fixed" or "continue"
    alpha: float = 0.05  # the sign test's level, or the alpha left for the e-process
    min_delta: float = 0.0
    confidence: float = 0.95
    max_loss_share: float = 0.10

    @classmethod
    def of(cls, policy, kind: str = "fixed", alpha: float | None = None) -> Rule:
        return cls(kind, sign_alpha(policy.confidence) if alpha is None else alpha, policy.min_delta,
                   policy.confidence, policy.max_loss_share)  # fmt: skip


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


def _passes(rule: Rule, w: int, lose: int, n: int, o: Outcome, z: float) -> bool:
    if lose > rule.max_loss_share * n + 1e-9 or w == 0:
        return False
    if rule.kind == "fixed":
        if _log_sign_p(w, lose) > math.log(rule.alpha + 1e-12):
            return False
    elif rule.alpha <= 0 or log_mixture_evalue(w, lose) < -math.log(rule.alpha) - 1e-12:
        return False
    return _ci_low(w, lose, n, o, z) > rule.min_delta


def wins_needed(rule: Rule, n: int, o: Outcome) -> list[int | None]:
    """For each number of worse groups L the rule allows (at most max_loss_share * n): the fewest
    better groups that pass, or None."""
    z = NormalDist().inv_cdf(1 - (1 - rule.confidence) / 2)
    out: list[int | None] = []
    lo = 1
    for lose in range(int(rule.max_loss_share * n + 1e-9) + 1):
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
    parts = [(o, k) for o, k in ((a, na), (b, nb)) if o is not None and k]
    if not parts:
        return a or b or Outcome(0, 0)
    tot = sum(k for _, k in parts)
    return Outcome(*(sum(getattr(o, f) * k for o, k in parts) / tot
                     for f in ("win", "loss", "s1w", "s2w", "s1l", "s2l")))  # fmt: skip


def smallest(fn, target: float = TARGET_POWER, cap: int = MAX_GROUPS) -> tuple[int | None, float]:
    """The smallest k >= 0 with fn(k) >= target, and fn there; (None, the best fn seen) when no k up to
    `cap` reaches it. fn is a chance of acceptance: it rises with k until the gate's limit on worse
    groups starts to bind, then may fall, so the search doubles k and gives up once fn has fallen
    twice in a row below the target."""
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
    of the time), with `measured` False so the plan says its power is an upper bound. `prior` fixes k."""
    runs = {c: list(runs[c]) for c in scores if runs and runs.get(c)} if runs else {}
    per = {c: runs.get(c) or [scores[c]] * max(1, trials) for c in scores}  # a mean over `trials` runs
    mean = {c: sum(v) / len(v) for c, v in per.items()}
    pooled = sum(mean.values()) / len(mean) if mean else 0.0
    counts = [(sum(v), len(v)) for v in per.values()]
    measured = _prior_strength(counts, pooled)
    k = prior if prior is not None else (STEADY_PRIOR if measured is None else measured)
    by: dict[str, list[float]] = {}
    seen: dict[str, list[float]] = {}
    flaky, repeated, var = 0, 0, 0.0
    for cid in sorted(scores):
        rs = per[cid]
        p = (sum(rs) + k * pooled) / (len(rs) + k)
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
    rule: str  # "fixed" or "continue"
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
            + f"; {len(p.failing)} groups not always passed",
            f"target: a change that fixes {self.fix:.0%} of the base's failing runs (+{self.effect * 100:.1f} "
            f"points here); rule: {'fresh gate (sign test + CI)' if self.rule == 'fixed' else 'continuation (e-process + CI)'}"
            f" at alpha {self.alpha:.3g}",
            f"power now: {'at most ' if self.upper_bound else ''}{self.power_now:.0%} on "
            f"{self.groups} groups"
            + (
                f" ({self.power_if_flaky:.0%} if the cases are as flaky as a real agent's; not measured)"
                if self.power_if_flaky is not None
                else ""
            )
            + f"; minimum detectable effect at "
            f"{self.target:.0%} power: "
            + (
                f"+{self.mde * 100:.1f} points (fixes {self.mde_fix:.0%} of failures)"
                if self.mde is not None
                else "none (even a change that fixes every failing run would not reach it)"
            ),  # fmt: skip
        ]
        lines += [f"  option: {o.line()}" for o in self.options]
        best = self.cheapest
        if best is not None and best.amount == 0:
            lines.append(f"cheapest: nothing to add; the test set has {best.power:.0%} power as it is")
        elif best is not None:
            lines.append(f"cheapest: {best.line()}" + (f": {best.command}" if best.command else ""))
        lines += [f"  assumes: {a}" for a in self.assumptions]
        return lines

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


def make_plan(
    prof: Profile,
    policy,
    *,
    fix: float | None = None,
    effect: float | None = None,
    rule: str = "fixed",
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

    An option is marked fragile when the share of groups expected to get worse by chance is at least
    half the gate's limit on worse groups: power then falls off quickly if the cases are flakier
    than the base's runs so far suggest, and the plan's number is optimistic more often than not
    (`scripts/power_plan_sim.py`). More trials per case make fewer groups worse by chance."""
    commands = commands or {}
    head = prof.headroom()
    assumptions = []
    if effect is not None:
        fix = effect / head if head > 0 else 1.0
        if fix > 1:
            assumptions.append(f"an effect of {effect:+.3f} is more than the base's failure rate allows; "
                               "planned for fixing every failing run")  # fmt: skip
    fix = min(1.0, max(1e-6, 0.5 if fix is None else fix))
    r = Rule.of(policy, rule, alpha)
    n = len(prof.groups) if groups_now is None else groups_now
    here = prof.outcome(fix)
    now = power(r, here, n, observed=observed) if n else 0.0
    mde_fix = None
    if n and power(r, prof.outcome(1.0), n) >= target:
        lo, hi = 0.0, 1.0
        for _ in range(20):
            mid = (lo + hi) / 2
            lo, hi = (lo, mid) if power(r, prof.outcome(mid), n) >= target else (mid, hi)
        mde_fix = hi
    plan = Plan(rule, r.alpha, n, fix, fix * head, now, mde_fix * head if mde_fix is not None else None,
                mde_fix, prof, target=target, observed=observed, assumptions=assumptions)  # fmt: skip
    if not n:
        return plan
    limit = 0.5 * policy.max_loss_share

    def fragile(o_new: Outcome, add: int, o_here: Outcome = here) -> str:
        share = _pooled(o_here, n, o_new, add).loss
        return (f"; fragile: {share:.0%} of groups are expected to get worse by chance, near the gate's "
                f"{policy.max_loss_share:.0%} limit") if share >= limit else ""  # fmt: skip

    trials = prof.trials
    cases_per_group = sum(len(v) for v in prof.groups.values()) / max(len(prof.groups), 1)
    if prof.failing:
        hard = prof.outcome(fix, only_failing=True)
        k, pw = smallest(lambda add: power(r, here, n, hard, add, observed), target)
        plan.options.append(Option("targeted groups", k, None if k is None else k * trials * 2, pw,
                                   commands.get("targeted groups", ""),
                                   " (new cases like the groups the base fails, one case per group)"
                                   + fragile(hard, k or 0)))  # fmt: skip
    k, pw = smallest(lambda add: power(r, here, n, here, add, observed), target)
    runs = None if k is None else round(k * cases_per_group * trials * 2)
    plan.options.append(Option("groups like these", k, runs, pw, commands.get("groups like these", ""),
                               " (more cases of the current mix)" + fragile(here, k or 0)))  # fmt: skip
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
        note = fragile(prof.outcome(fix, found), 0, prof.outcome(fix, found)) if found else ""
        plan.options.append(Option("trials", found, None if found is None else (found - trials) * cases * 2,
                                   best, commands.get("trials", ""),
                                   (note if found else f" (up to {max_trials} trials per case)")))  # fmt: skip
    if prof.failing:
        assumptions.append("new targeted cases fail on the base config about as often as the test groups it "
                           "fails now; check the base pass rate on them after they run")  # fmt: skip
    if not prof.measured and prof.repeated < 3:  # not measured for want of repeats (not: all passed)
        flaky = prof.with_prior(FLAKY_PRIOR)
        plan.power_if_flaky = power(r, flaky.outcome(fix), n, observed=observed)
        flips = 2 * prof.pass_rate * (1 - prof.pass_rate) * FLAKY_PRIOR / (FLAKY_PRIOR + 1)
        measure = commands.get("measure", "fiden eval --split test --spend-test-look --trials 2")
        few = "one run per case" if not prof.repeated else f"only {prof.repeated} cases ran more than once"
        bound = ", so its power is an upper bound and its amounts a lower bound" if plan.upper_bound else ""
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
