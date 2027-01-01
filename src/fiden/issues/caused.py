"""Caused by deploy: is an issue's rate associated with a deploy (or commit) boundary?

**The comparison.** A *boundary* is the first scored run of a release (its deploy id, else its commit,
else its version: `fiden.tracing.production`). Its *previous* release is the one that served the most
runs in the `hours` before it. The issue's rate (its failing runs over the scored runs) is compared
between the runs each build **served**: the previous release's runs in the `hours` before the boundary
against the new release's runs in the `hours` after it. During a rollout both builds serve traffic; a run
counts for the build that served it, never for the time it ran at. Keeping to a window around the
boundary keeps a change that happened days later from being read as the deploy's.

**The test, in two parts**, each spending half of the boundary's share alpha_b of alpha:

1. *While the new release's window fills* (every monitor run looks): the previous release's runs are a
   fixed sample (an exact Clopper-Pearson bound, upper tail alpha_b / 4) and the new release's a growing
   one, tested by a confidence sequence at alpha_b / 4 around the previous rate (the beta-binomial
   mixture of `fiden.evals.sequential.rate_cs`, as `fiden.drift` uses it: valid at every number of runs
   at once). A large rise is named within hours, at no cost for looking often.
2. *Once the window has closed* (traffic later than the boundary plus `hours` has been scored): one
   exact test, Fisher's, one-sided, on the two builds' counts, at alpha_b / 2 (the sequence takes its
   last look too). It is computed once and frozen in the issue store, so later looks never test it
   again. Fisher's test conditions on the total failures and is exact (never more false positives
   than its level) whatever the rate.

If the rate is the same on both builds, naming the boundary needs one of those to err: probability at
most alpha_b, however often anyone looks. The p-value shown is that of the part that decided (the
sequence's is anytime-valid: the smallest level at which it would have named the boundary).

**Many boundaries.** Each UTC week's boundaries take slots in the order the releases first appeared
(fixed once given, so a look never moves one): slot j gets alpha_b = alpha * 6 / (pi^2 j^2), which sums
to alpha over the week. So, per issue and per week, the chance of naming any deploy at which the issue's
rate did not rise is at most alpha (default 0.05). The named deploy is the first associated boundary;
later ones are listed too. `p_adjusted` puts each p on alpha's scale (p over the part's share of the
week's alpha): a boundary is named when it is at most alpha. `scripts/issues_sim.py` measures the false
namings and the power; docs/concepts/issues.md has the numbers.

**What it assumes, and what it does not prove.** Which runs are scored does not depend on how they turn
out (the monitor samples by a hash of the trace id), deploy times do not depend on the failures being
tested, and the rate does not change within each build's window except through the build. A rate that
rises for another reason (a provider outage, a traffic shift) within `hours` of a deploy cannot be told
from the deploy's doing: association is not causation. `fiden blame` is the causal check: it replays
the failing runs with one component swapped for a known-good one."""

from __future__ import annotations

import math
from bisect import bisect_left, bisect_right
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import UTC, datetime

from fiden.evals.sequential import prior_around, rate_cs
from fiden.evals.stats import clopper_pearson

HOUR = 3600.0


def slot_share(j: int) -> float:
    return 6 / (math.pi**2 * j * j)


def early(x_new: int, n_new: int, x_old: int, n_old: int, alpha: float) -> bool:
    """Part 1 at level `alpha`: the new build's confidence sequence (alpha / 2) is above the old build's
    exact upper bound (alpha / 2 upper tail)."""
    if n_new <= 0 or n_old <= 0 or alpha <= 0:
        return False
    a = min(1.0, alpha)
    old_high = clopper_pearson(x_old, n_old, a)[1]
    new = rate_cs(x_new, n_new, a / 2, prior_around((x_old + 0.5) / (n_old + 1)))
    return new.low > old_high


def early_p(x_new: int, n_new: int, x_old: int, n_old: int) -> float:
    """The smallest level at which `early` names the boundary (1.0 when it never would)."""
    if not early(x_new, n_new, x_old, n_old, 1.0):
        return 1.0
    lo, hi = -16.0, 0.0  # log10 alpha
    if early(x_new, n_new, x_old, n_old, 10**lo):
        return 10**lo
    for _ in range(36):
        mid = (lo + hi) / 2
        if early(x_new, n_new, x_old, n_old, 10**mid):
            hi = mid
        else:
            lo = mid
    return 10**hi


def fisher_greater(x_new: int, n_new: int, x_old: int, n_old: int) -> float:
    """Fisher's exact test, one-sided: P(at least x_new of the k = x_new + x_old failures land on the new
    build's n_new runs) when the rate is the same on both."""
    k, total = x_new + x_old, n_new + n_old
    if n_new <= 0 or n_old <= 0 or k == 0 or x_new <= max(0, k - n_old):
        # The tail is the whole distribution: exactly 1, not a float sum that lands just under it.
        return 1.0

    def lc(n: int, r: int) -> float:
        return math.lgamma(n + 1) - math.lgamma(r + 1) - math.lgamma(n - r + 1)

    base = lc(total, k)
    terms = [
        lc(n_new, x) + lc(n_old, k - x) - base for x in range(x_new, min(k, n_new) + 1) if k - x <= n_old
    ]
    if not terms:
        return 0.0
    top = max(terms)
    return min(1.0, math.exp(top) * sum(math.exp(t - top) for t in terms))


@dataclass
class Run:
    """One scored run as this test sees it."""

    at: float
    release: str | None
    failed: bool  # one of the issue's failures


@dataclass
class Boundary:
    release: str
    at: float  # its first scored run
    previous: str
    week: str
    slot: int = 0


@dataclass
class Tested:
    boundary: Boundary
    x_new: int
    n_new: int
    x_old: int
    n_old: int
    alpha: float  # this boundary's share of alpha
    stage: str = "early"  # early (the window is filling) | final (closed: the frozen exact test)
    p: float | None = None
    named: bool = False
    extra: dict = field(default_factory=dict)

    @property
    def p_adjusted(self) -> float | None:
        if self.p is None:
            return None
        return min(1.0, self.p / (slot_share(self.boundary.slot) / 2))

    def to_dict(self) -> dict:
        r = lambda v: None if v is None else round(v, 5)  # noqa: E731

        def side(x: int, n: int) -> dict:
            lo, hi = clopper_pearson(x, n, 0.05) if n else (0.0, 1.0)
            return {"x": x, "n": n, "rate": r(x / n) if n else None, "ci": [r(lo), r(hi)], "ci_level": 0.95}

        b = self.boundary
        return {"release": b.release, "previous": b.previous, "at": round(b.at, 3), "week": b.week, "slot": b.slot,
                "alpha": float(f"{self.alpha:.4g}"), "stage": self.stage, "before": side(self.x_old, self.n_old),
                "after": side(self.x_new, self.n_new), "p": None if self.p is None else float(f"{self.p:.3g}"),
                "p_adjusted": None if self.p_adjusted is None else float(f"{self.p_adjusted:.3g}"),
                "test": "Fisher's exact, one-sided" if self.stage == "final" else
                        "confidence sequence against the previous build's exact bound (anytime-valid)",
                "named": self.named, **self.extra}  # fmt: skip


def week_of(ts: float) -> str:
    y, w, _ = datetime.fromtimestamp(ts, UTC).isocalendar()
    return f"{y}-W{w:02d}"


def boundaries(runs: list[Run], hours: float, known: dict[str, dict] | None = None) -> list[Boundary]:
    """Each release's first scored run, with the release that served most runs in the `hours` before it.
    `known` ({release: {"first_seen", "week", "slot"}}) keeps slots already given; new ones are added to it."""
    known = {} if known is None else known
    by_time = sorted((r for r in runs if r.release), key=lambda r: r.at)
    times = [r.at for r in by_time]
    first: dict[str, float] = {}
    for r in by_time:
        first.setdefault(r.release, r.at)  # type: ignore[arg-type]
    order = sorted(first.items(), key=lambda kv: (kv[1], kv[0]))
    for rel, at in order:
        if rel not in known:
            wk = week_of(at)
            taken = sum(1 for v in known.values() if v.get("week") == wk)
            known[rel] = {"first_seen": round(at, 3), "week": wk, "slot": taken + 1}
    w = hours * HOUR
    out = []
    for rel, at in order:
        served: dict[str, int] = defaultdict(int)
        for r in by_time[bisect_left(times, at - w) : bisect_left(times, at)]:
            if r.release != rel:
                served[r.release] += 1  # type: ignore[index]
        if not served:
            continue  # the first release seen: nothing to compare it with
        prev = max(served.items(), key=lambda kv: (kv[1], kv[0]))[0]
        k = known[rel]
        out.append(Boundary(rel, at, prev, str(k["week"]), int(k["slot"])))
    return out


def test(runs: list[Run], bounds: list[Boundary], hours: float, alpha: float, min_runs: int = 20, *,
         now: float | None = None, frozen: dict[str, dict] | None = None, p_values: bool = True) -> list[Tested]:  # fmt: skip
    """Each boundary's comparison (see the module doc), earliest first. `now` is the latest traffic time
    scored: a boundary whose window closed before it gets its final test, once: `frozen` ({release: the
    final result}) keeps it, and a boundary found there is never tested again."""
    w = hours * HOUR
    frozen = {} if frozen is None else frozen
    by_time = sorted(runs, key=lambda r: r.at)
    times = [r.at for r in by_time]
    if now is None:
        now = times[-1] if times else 0.0
    out = []
    for b in sorted(bounds, key=lambda b: b.at):
        a = alpha * slot_share(b.slot)
        done = frozen.get(b.release)
        if done is not None and done.get("previous") == b.previous:
            out.append(Tested(b, int(done["x_new"]), int(done["n_new"]), int(done["x_old"]), int(done["n_old"]), a,
                              "final", done.get("p"), bool(done.get("named"))))  # fmt: skip
            continue
        near = by_time[bisect_left(times, b.at - w) : bisect_right(times, b.at + w)]
        new = [r for r in near if r.release == b.release and r.at >= b.at]
        old = [r for r in near if r.release == b.previous and r.at < b.at]
        xn, nn = sum(r.failed for r in new), len(new)
        xo, no = sum(r.failed for r in old), len(old)
        closed = now > b.at + w
        t = Tested(b, xn, nn, xo, no, a, "final" if closed else "early")
        if nn < min_runs or no < min_runs:
            t.extra["note"] = f"too few runs to test (at least {min_runs} on each side)"
            if closed:
                frozen[b.release] = {"previous": b.previous, "x_new": xn, "n_new": nn, "x_old": xo, "n_old": no,
                                     "p": None, "named": False}  # fmt: skip
        elif closed:  # the exact test, and the sequence's last look (both at a / 2; either names it)
            t.p = min(fisher_greater(xn, nn, xo, no), early_p(xn, nn, xo, no))
            t.named = t.p <= a / 2
            frozen[b.release] = {"previous": b.previous, "x_new": xn, "n_new": nn, "x_old": xo, "n_old": no,
                                 "p": t.p, "named": t.named}  # fmt: skip
        else:
            t.named = early(xn, nn, xo, no, a / 2)
            if p_values:
                t.p = early_p(xn, nn, xo, no)
        out.append(t)
    return out
