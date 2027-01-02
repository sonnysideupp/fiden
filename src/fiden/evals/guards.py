"""Guard suites: non-inferior, shown worse beyond the tolerance, or too few groups to tell.

A guard suite protects what the optimizer is not targeting (another component, the end-to-end task,
safety cases). The gate asks of each guard whether the candidate is **non-inferior** on it: the CI of
the per-group difference (candidate − base) has its lower bound at or above −`GatePolicy.guard_margin`
(0.02). The lower bound is the paired bootstrap's, floored (`lower_floor`) by the Wilson bound on how
much worse the groups may be, counting one observation per group: the bootstrap alone collapses to
[0, 0] when no group changed, so an 8-group guard passed whenever none of its groups got worse,
though 0 of 8 is consistent with a third of them breaking. An unchanged guard is now shown
non-inferior from 189 groups (`groups_to_pass_unchanged`). A guard answers one of three things:

- **non-inferior** (PASS): the lower bound clears −margin.
- **shown worse** beyond its tolerance (REJECTED): the CI's upper bound is below −margin (the same
  95% CI, so one-sided 0.025) AND the exact one-sided sign test on worse vs better groups is
  significant at 1 − confidence (0.05): paired-v1's harm rule, with the guard's margin. The sign test
  keeps the bootstrap from "showing" harm on few groups: 3 of 8 worse with none better resample to an
  upper bound below 0, yet 3 fair coin flips all land that way 1 time in 8. 5 of 5 guard cases
  broken is shown worse (p = 1/32); 4 of 4 is not (p = 1/16), and the check says so.
- **undecided** (INCONCLUSIVE): neither. The interval can't rule out a drop past the margin, and does
  not show one. That is too little evidence, not harm: an 8-group guard on pass/fail cases fails
  non-inferiority as soon as one group gets worse with none better (one group moves its mean by
  0.125, against a margin of 0.02), so on the NFL agent a candidate that made 3 of 8 guard groups better and 1
  worse (Δ +0.25, CI [−0.25, +0.63]) beside a test gain of +0.64 at p = 5e-05 was REJECTED before
  fiden 0.2.0. The check says how many guard groups would decide it (`groups_needed`).

A guard with unscored cases fails as before (REJECTED): a candidate that crashes on guard cases must
not pass on the rest. A guard with no cases at all leaves no verdict (`fiden.evals.gate`).

A guard passes only where it passed before the floor (the floor only lowers the bound), so no
candidate that was not ACCEPTED before is ACCEPTED now; a too-small guard it stops passing is
undecided, never REJECTED for it.

Before any run, `tolerance(n, policy)` says what an n-group guard can absorb: whether it passes
unchanged, how many groups may get worse (with none better) before it fails, and about how many
groups it needs to pass unchanged and to absorb one.
`fiden power` and `fiden doctor` print it for every guard suite."""

from __future__ import annotations

import dataclasses
import math
from dataclasses import dataclass
from statistics import NormalDist

from fiden.evals.stats import PairedResult, sign_test_greater

GUARD_POWER = 0.8  # the chance the guard groups `groups_needed` plans for decide the guard
MAX_GROUPS = 4096  # no guard size past this is suggested


def ci_level(policy) -> float:
    """The one-sided level of each bound of the guard's CI: (1 − confidence) / 2, 0.025 at 95%."""
    return (1 - policy.confidence) / 2


def sign_level(policy) -> float:
    """The level of the sign test that shows a guard worse: 1 − confidence, 0.05 at 95%."""
    return 1 - policy.confidence


def shown_worse(r: PairedResult, policy) -> bool:
    """The guard's CI's upper bound below −margin, and the one-sided sign test on worse vs better
    groups significant at `sign_level`."""
    return (
        bool(r.n)
        and r.ci_high < -policy.guard_margin
        and (sign_test_greater(r.losses, r.wins) <= sign_level(policy) + 1e-12)
    )


def non_inferior(r: PairedResult, policy) -> bool:
    """The guard's CI's lower bound (`floored`, so it cannot collapse) at or above −margin."""
    return r.ci_low >= -policy.guard_margin


def _wilson_high(share: float, n: int, z: float) -> float:
    """The Wilson score interval's upper bound for a share observed on n units."""
    centre = (share + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(max(0.0, share * (1 - share)) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return min(1.0, centre + half)


def _loss(diffs: list[float]) -> float:
    """The mean loss per group: how much worse the candidate is, counting no group's gain."""
    return sum(max(0.0, -d) for d in diffs) / len(diffs)


def _drop_bound(loss: float, n: int, policy) -> float:
    """How far past the observed loss the true loss per group may be: the Wilson upper bound of the
    loss share on one observation per group, less the observed share."""
    return _wilson_high(loss, n, _z(1 - ci_level(policy))) - loss


def lower_floor(diffs: list[float], policy) -> float | None:
    """A lower bound of the guard's mean difference (0..1 scale) that never collapses: the observed mean
    less how far the loss per group may exceed its observed share (`_drop_bound`). The bootstrap
    alone resamples 0 worse groups of 8 to exactly 0 worse, so an 8-group guard passed whenever none
    of its groups came out worse, though 0 of 8 is consistent with a true loss near a third (and a
    guard with 10% of its passing runs broken passed 42% of the time). Counting each group once keeps
    it honest when a group's runs agree, which they usually do (`fiden.evals.stats.cluster_share`)."""
    if not diffs:
        return None
    return sum(diffs) / len(diffs) - _drop_bound(_loss(diffs), len(diffs), policy)


def floored(r: PairedResult, diffs: list[float], policy, scale: float = 1.0) -> PairedResult:
    """`r` with its CI's lower bound no higher than `lower_floor` (diffs on the guard's 0..1 scale,
    `scale` the score range `r` is on)."""
    low = lower_floor(diffs, policy)
    if low is None:
        return r
    return dataclasses.replace(r, ci_low=min(r.ci_low, low * scale))


def _z(p: float) -> float:
    return NormalDist().inv_cdf(p)


def groups_needed(diffs: list[float], policy, power: float = GUARD_POWER) -> dict | None:
    """About how many guard groups, coming out as these `diffs` did (candidate − base per group, on
    the guard's 0..1 scale), decide the guard `power` of the time: {"groups", "more" (than these),
    "to_show": "non-inferior" or "worse"}. None when no size up to `MAX_GROUPS` does (a mean change at
    the margin itself, or too small a difference from it).

    A normal approximation of the guard's own rules: the bootstrap bound clears −margin when
    (z_{1−a} + z_power) · sd / sqrt(n) ≤ |mean + margin| (a = `ci_level`); to show it worse, the sign
    test on the worse share q of the groups that changed needs sqrt(changed) ≥ (z_{1−s} / 2 + z_power ·
    sqrt(q(1 − q))) / (q − 1/2) as well (s = `sign_level`)."""
    n0 = len(diffs)
    if not n0:
        return None
    m, a, s = policy.guard_margin, ci_level(policy), sign_level(policy)
    mean = sum(diffs) / n0
    sd = math.sqrt(max(0.0, sum(d * d for d in diffs) / n0 - mean * mean))
    gap = mean + m
    if abs(gap) < 1e-9:
        return None
    k = ((_z(1 - a) + _z(power)) * sd / abs(gap)) ** 2 if sd > 0 else 1.0
    show = "non-inferior" if gap > 0 else "worse"
    if show == "worse":
        worse = sum(d < -1e-9 for d in diffs) / n0
        better = sum(d > 1e-9 for d in diffs) / n0
        changed = worse + better
        q = worse / changed if changed else 0.0
        if q <= 0.5:
            return None
        root = (_z(1 - s) / 2 + _z(power) * math.sqrt(q * (1 - q))) / (q - 0.5)
        k = max(k, root * root / changed)
    groups = max(n0 + 1, math.ceil(k - 1e-9))
    if show == "non-inferior":  # the floor must clear the margin too, with the same slack for chance
        loss, zp = _loss(diffs), _z(power)

        def clears(n: int) -> bool:
            return _drop_bound(loss, n, policy) + zp * sd / math.sqrt(n) <= gap + 1e-12

        if not clears(MAX_GROUPS):
            return None
        if not clears(groups):
            lo, hi = groups, MAX_GROUPS  # clears(hi), not clears(lo): the bound shrinks as n grows
            while hi - lo > 1:
                mid = (lo + hi) // 2
                lo, hi = (lo, mid) if clears(mid) else (mid, hi)
            groups = hi
    if groups > MAX_GROUPS:
        return None
    return {"groups": groups, "more": groups - n0, "to_show": show}


def _worse_quantile(n: int, p: float, q: float) -> int:
    """The `q` quantile of Binomial(n, p): the bootstrap of k worse groups in n (and no other change)
    draws Binomial(n, k/n) of them, so its bounds are computed exactly instead of resampled."""
    if p <= 0:
        return 0
    cdf = 0.0
    log_p, log_q = math.log(p), math.log1p(-p) if p < 1 else -math.inf
    for x in range(n + 1):
        if p >= 1:
            return n
        cdf += math.exp(math.lgamma(n + 1) - math.lgamma(x + 1) - math.lgamma(n - x + 1) + x * log_p
                        + (n - x) * log_q)  # fmt: skip
        if cdf >= q - 1e-12:
            return x
    return n


def _survives(k: int, n: int, policy) -> bool:
    """Whether k of n groups a full point worse (the rest unchanged) still pass non-inferiority: the
    bootstrap's bound and the `lower_floor` both at or above −margin (k = 0: an unchanged guard)."""
    m = policy.guard_margin
    if -k / n - _drop_bound(k / n, n, policy) < -m - 1e-12:
        return False
    x = _worse_quantile(n, k / n, 1 - (1 - policy.confidence) / 2)
    return -x / n >= -m - 1e-12


def passes_unchanged(n: int, policy) -> bool:
    """Whether an n-group guard the candidate leaves exactly as it was is shown non-inferior: the
    `lower_floor` of n unchanged groups, −z²/(n + z²), at or above −margin (about 189 groups at the
    default margin 0.02 and 95%)."""
    return n > 0 and _survives(0, n, policy)


def absorbs(n: int, policy) -> int:
    """How many of an n-group guard's groups may get a full point worse, with none better, before it
    fails non-inferiority (0: one worse group fails it, or it fails unchanged)."""
    k = 0
    while k < n and _survives(k + 1, n, policy):
        k += 1
    return k


def _fewest(k: int, policy) -> int | None:
    """The fewest guard groups that pass non-inferiority with k groups a full point worse and none
    better, or None past `MAX_GROUPS`."""
    key = (k, policy.guard_margin, policy.confidence)
    if key not in _FEWEST:
        _FEWEST[key] = next((n for n in range(max(1, k), MAX_GROUPS + 1) if _survives(k, n, policy)), None)
    return _FEWEST[key]


def groups_to_pass_unchanged(policy) -> int | None:
    """The fewest guard groups shown non-inferior when the candidate changes none of them (189 at the
    default margin 0.02 and 95%)."""
    return _fewest(0, policy)


def groups_to_absorb_one(policy) -> int | None:
    """The fewest guard groups that still pass non-inferiority with one group a full point worse and
    none better (280 at the default margin 0.02 and 95%), or None past `MAX_GROUPS`."""
    return _fewest(1, policy)


_FEWEST: dict[tuple[int, float, float], int | None] = {}


@dataclass
class Tolerance:
    """What an n-group guard can absorb before any run (`tolerance`)."""

    name: str
    groups: int
    absorbs: int  # groups a full point worse, with none better, it survives
    to_absorb_one: int | None  # groups it would need to survive one
    margin: float
    unchanged: bool = True  # shown non-inferior when the candidate leaves every group as it was
    to_pass_unchanged: int | None = None  # groups it would need for that

    @property
    def tight(self) -> bool:
        """One worse group (and none better) already fails it, or it cannot pass even unchanged: a
        candidate that does not improve some of its groups leaves the gate INCONCLUSIVE."""
        return self.groups > 0 and self.absorbs == 0

    def line(self) -> str:
        if not self.groups:
            return f"guard {self.name}: no cases: it protects nothing and leaves a gate no verdict"
        head = f"guard {self.name}: {self.groups} groups"
        if not self.tight:
            return (f"{head}: non-inferior (margin {self.margin:g}) with up to {self.absorbs} groups worse and none "
                    "better")  # fmt: skip
        one = (f"; about {self.to_absorb_one} groups survive one worse group" if self.to_absorb_one is not None
               else "")  # fmt: skip
        if not self.unchanged:
            need = (f"about {self.to_pass_unchanged} groups show an unchanged guard non-inferior"
                    if self.to_pass_unchanged is not None else "no affordable guard shows it")  # fmt: skip
            return (f"{head}: too few to show non-inferiority (margin {self.margin:g}) even if the candidate "
                    f"changes none of them ({self.groups} unchanged groups still allow a drop past the margin), "
                    f"so a gate is INCONCLUSIVE unless the candidate improves some of them; {need}{one}")  # fmt: skip
        return (f"{head}: one group worse with none better already fails its non-inferiority margin "
                f"({self.margin:g}), so a candidate that breaks one of its cases is INCONCLUSIVE unless it "
                f"improves several others{one}")  # fmt: skip

    def to_dict(self) -> dict:
        return {"name": self.name, "groups": self.groups, "absorbs": self.absorbs,
                "to_absorb_one": self.to_absorb_one, "margin": self.margin, "tight": self.tight,
                "unchanged": self.unchanged, "to_pass_unchanged": self.to_pass_unchanged}  # fmt: skip


def tolerance(name: str, groups: int, policy) -> Tolerance:
    return Tolerance(name, groups, absorbs(groups, policy) if groups else 0, groups_to_absorb_one(policy),
                     policy.guard_margin, passes_unchanged(groups, policy),
                     groups_to_pass_unchanged(policy))  # fmt: skip


def guard_check(name: str, r: PairedResult, diffs: list[float], policy, missing: dict[str, int],
                cases: int | None = None, extra: str = "", scale: float = 1.0):  # fmt: skip
    """The gate's "guard: NAME" check (`fiden.evals.gate.Check`) for the paired comparison `r` (on a
    score range `scale` wide) and its per-group differences `diffs` (0..1 scale), its CI's lower bound
    `floored`; `missing`: unscored guard cases per side. Undecided:
    status "undecided", which leaves the gate INCONCLUSIVE, never REJECTED or ACCEPTED."""
    from fiden.evals.gate import Check

    r = floored(r, diffs, policy, scale)  # the gate floors `r` already (and reports it so): a no-op there
    detail = f"Δ {r.delta:+.3f}, CI [{r.ci_low:+.3f}, {r.ci_high:+.3f}], n={r.n}" + extra
    if any(missing.values()):  # a candidate that crashes on guard cases must not pass on the rest
        total = cases if cases is not None else r.n
        return Check(f"guard: {name}", False, ", ".join(f"{side}: {n} of {total} unscored"
                                                        for side, n in missing.items() if n) + "; " + detail)  # fmt: skip
    if non_inferior(r, policy):
        return Check(f"guard: {name}", True, detail)
    m = policy.guard_margin
    if shown_worse(r, policy):
        p = sign_test_greater(r.losses, r.wins)
        return Check(
            f"guard: {name}",
            False,
            (
                f"{detail}; shown worse beyond its tolerance: CI upper bound {r.ci_high:+.3f} < -{m:g}, "
                f"{r.losses} worse / {r.wins} better, one-sided sign-test p={p:.3g} (<= {sign_level(policy):.3g})"
            ),
        )
    return Check(f"guard: {name}", False, f"{detail}; {undecided_line(name, r, diffs, policy)}", "undecided")


def undecided_line(name: str, r: PairedResult, diffs: list[float], policy) -> str:
    """Why a guard is undecided and what would decide it, in one line."""
    m = policy.guard_margin
    why = (f"not shown non-inferior or worse: the CI's lower bound {r.ci_low:+.3f} can't rule out a drop past "
           f"the -{m:g} margin and its upper bound {r.ci_high:+.3f} does not show one ({r.losses} worse / "
           f"{r.wins} better): {r.n} groups are too few to decide this guard, which is no evidence of harm")  # fmt: skip
    need = groups_needed(diffs, policy)
    if need is None:
        return why + f"; no guard of up to {MAX_GROUPS} groups coming out like these would decide it"
    return why + (f"; about {need['groups']} groups ({need['more']} more guard groups) coming out like these "
                  f"would show it {need['to_show']}, {GUARD_POWER:.0%} of the time")  # fmt: skip


def undecided_evidence(guards: dict[str, dict]) -> dict:
    """gate.json's `inconclusive` for guards that are undecided: {name: {"groups", "groups_needed",
    "more", "to_show", "why"}} -> why, lines, next step."""
    lines = [f"guard {k}: {v['why']}" for k, v in guards.items()]
    steps = []
    for k, v in guards.items():
        if v.get("groups_needed") is not None:
            steps.append(f"add about {v['more']} cases (new case groups) to guard suite {k!r}, "
                         f"{v['groups_needed']} groups in all, then gate again")  # fmt: skip
        else:
            steps.append(f"guard suite {k!r}: no affordable number of cases would decide it; check the change on "
                         "that suite by hand, or in a staged rollout")  # fmt: skip
    step = ("; ".join(steps) + ". The test split's runs are reused from the result cache and decided at the same "
            "alpha; the grown guard changes the test set's fingerprint, so the ledger counts the re-gate as one "
            "more look")  # fmt: skip
    # each guard's why is its check's detail already: the lines add only what to do about it
    return {"guards": guards, "lines": [f"next: {step}"], "next_step": step, "why": "; ".join(lines)}


__all__ = [
    "GUARD_POWER",
    "MAX_GROUPS",
    "Tolerance",
    "absorbs",
    "ci_level",
    "groups_needed",
    "floored",
    "groups_to_absorb_one",
    "groups_to_pass_unchanged",
    "guard_check",
    "lower_floor",
    "non_inferior",
    "passes_unchanged",
    "shown_worse",
    "sign_level",
    "tolerance",
    "undecided_evidence",
    "undecided_line",
]
