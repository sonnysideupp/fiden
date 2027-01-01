"""Drift and regression detection on production traffic, with false alarms controlled under repeated looks.

`fiden monitor` scores a random sample of production runs and looks at the results again on every run.
Comparing "the last week" with "the week before" by a fixed-sample test each time would raise false
alarms far more often than its level says: every look is another chance for noise to cross the line.
Here every comparison holds at every look at once.

**Windows.** Monitoring runs in epochs. An epoch freezes a *reference window* (the scored traffic of the
`reference_days` before it started, extended back until it has `min_samples` runs) and then watches the
*recent window*, all scored traffic since it started. An epoch lasts `epoch_days`; the next one takes the
traffic just before it as its reference, unless an alarm is open: then the reference is kept and the
alarm carried into the next epoch (a carried failure type is tested from its start), until the metric
is shown back or someone accepts the new level, so an unresolved regression never becomes the new
normal (`fiden.online` decides both). `fiden monitor --rebaseline` starts one now and accepts open alarms.

**The test, per metric.** For a rate (the pass rate, a component's pass rate, the share of runs failing
with one failure type) at the metric's share alpha of the family: the reference rate gets an exact
Clopper-Pearson interval at level alpha (it is frozen, so it is looked at once; each tail holds with
probability 1 - alpha/2), and the recent rate a confidence sequence at level alpha/2
(`fiden.evals.sequential.rate_cs`: a beta-binomial mixture martingale and Ville's inequality, valid at
every n at once). The metric is in **alarm** when the two are disjoint in the bad direction (pass rate
down, failure share up), **improved** when disjoint in the good one, **watch** when they overlap but the
point estimate moved the bad way by at least `min_effect`. A false alarm needs the reference interval's one tail or
the confidence sequence to miss the true rate, which together happens with probability at most alpha,
whatever the data and however often anyone looks. The difference gets the interval [recent low -
reference high, recent high - reference low], valid at every look at once with probability at least
1 - 1.5 alpha (both reference tails and the sequence must hold); reports give that level as `ci_level`.

- No metric alarms with fewer than `min_samples` runs on either side, or with an observed change smaller
  than `min_effect` (statistically clear but too small to matter).
- **Family-wise.** The epoch's alpha is split between the metric groups enabled when it started, by
  weight (pass rate 0.4, session pass rate 0.2, components 0.2, failure types 0.2, renormalized over the
  groups present). Components share their part equally. Failure types are an open set, so they take
  slots once established (`slot_after` failures): the reference's established types first (most
  frequent first), then each other type in the order it reaches `slot_after` failures in the recent
  window; slot k gets 6 / (pi^2 k^2) of the group's part (these sum to 1). A type's recent count starts
  after the run that opened its slot, so the slot is chosen before any of the data that tests it, and
  one-off failure types never take a share. By the union bound, the chance of any false alarm in an
  epoch, over every metric and every look, is at most alpha.

What it assumes: which runs are scored never depends on how they turn out, and depends on earlier
outcomes at most through what was already spent. `fiden.online` samples by a hash of the trace id, at a
rate fixed for each day, and when a run's budget is short keeps the part of its sample with the smallest
hashes, counting a free run (a crash, a repeated output) at its full cost. Under that, if no stretch of
the recent window is worse than the reference, the counts give a false alarm with probability at most
alpha, whatever the sampling rates (a quiet day sampled more heavily than a spike does not bias the
test; `Observation.weight` gives the traffic-weighted rate for reading). `scripts/drift_sim.py` measures
the false-alarm rate and the detection delay; the README has its numbers."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from typing import Any

from fiden.evals.sequential import prior_around, rate_cs
from fiden.evals.stats import clopper_pearson

GROUPS = ("pass_rate", "session_pass_rate", "components", "failure_types")
# each enabled group's weight in the epoch's alpha (renormalized over the groups an epoch has): the pass
# rate is the headline, so it gets the most power
WEIGHTS = {"pass_rate": 0.4, "session_pass_rate": 0.2, "components": 0.2, "failure_types": 0.2}


def group_alpha(epoch: dict, group: str) -> float:
    groups = epoch["groups"]
    total = sum(WEIGHTS[g] for g in groups)
    return float(epoch["alpha"]) * WEIGHTS[group] / total if group in groups and total else 0.0


DAY = 86400.0


@dataclass
class DriftPolicy:
    alpha: float = 0.05  # chance of any false alarm in an epoch, over all metrics and looks
    min_samples: int = 50  # scored runs on each side before a metric may alarm
    min_effect: float = 0.02  # smallest observed change (rate points) that is reported as drift
    reference_days: float = 7.0
    epoch_days: float = 7.0
    slot_after: int = 3  # failures of a type (in the reference, or since the epoch began) before it is tested

    def updated(self, params: dict | None) -> DriftPolicy:
        known = set(asdict(self))
        bad = set(params or {}) - known
        if bad:
            raise ValueError(f"unknown drift settings {sorted(bad)}")
        return DriftPolicy(**{**asdict(self), **(params or {})})


@dataclass
class Observation:
    """One scored unit of traffic (a run, or a whole session) as the drift test sees it."""

    at: float  # when it happened (the run's end)
    unit: str  # "trace" or "session"
    passed: bool
    failure_type: str | None = None  # its failure type's key, when it failed
    components: dict[str, bool] = field(default_factory=dict)  # component -> its judge's verdict
    weight: float = 1.0  # 1 / its chance of having been scored: how many runs of traffic it stands for
    user: str | None = None  # who it was for, as stored (hashed by default; fiden.tracing.production)
    release: str | None = None  # the build it ran on: the deploy id, else the commit, else the version


@dataclass
class Comparison:
    key: str
    kind: str  # pass_rate | session_pass_rate | component | failure_type
    label: str
    bad: str  # "down" (a pass rate) or "up" (a failure share): the direction that is a regression
    alpha: float
    ref_x: int
    ref_n: int
    x: int
    n: int
    ref_ci: tuple[float, float]
    cs: tuple[float, float]
    delta: float | None
    delta_ci: tuple[float, float]
    status: str  # insufficient | ok | watch | alarm | improved
    # the recent window's failures behind the metric: distinct users (None when no run said who it was
    # for) and their count per release (the builds they ran on, most first), for "users affected" and
    # "caused by deploy" (docs/concepts/production-context.md)
    users: int | None = None
    releases: dict[str, int] = field(default_factory=dict)

    @property
    def ref_rate(self) -> float | None:
        return self.ref_x / self.ref_n if self.ref_n else None

    @property
    def rate(self) -> float | None:
        return self.x / self.n if self.n else None

    @property
    def ci_level(self) -> float:
        """The simultaneous coverage of `delta_ci`, at every look: both ends of the reference interval
        (alpha) and the confidence sequence (alpha/2) must hold, so 1 - 1.5 alpha. (The alarm itself spends
        only alpha: one tail of each.)"""
        return 1 - 1.5 * self.alpha

    def to_dict(self) -> dict:
        r = lambda v: None if v is None else round(v, 5)  # noqa: E731
        return {
            "key": self.key, "kind": self.kind, "label": self.label, "bad": self.bad,
            "alpha": float(f"{self.alpha:.4g}"), "status": self.status,
            "reference": {"x": self.ref_x, "n": self.ref_n, "rate": r(self.ref_rate), "ci": [r(v) for v in self.ref_ci]},
            "recent": {"x": self.x, "n": self.n, "rate": r(self.rate), "cs": [r(v) for v in self.cs]},
            "delta": r(self.delta), "delta_ci": [r(v) for v in self.delta_ci], "ci_level": r(self.ci_level),
            **({"users": self.users} if self.users is not None else {}),
            **({"releases": dict(self.releases)} if self.releases else {}),
        }  # fmt: skip

    def line(self) -> str:
        def pct(v):
            return "n/a" if v is None else f"{v:.1%}"

        head = f"{self.label}: {pct(self.ref_rate)} (n={self.ref_n}) -> {pct(self.rate)} (n={self.n})"
        if self.users:
            head += f", {self.users} user{'s' if self.users != 1 else ''} affected"
        if self.delta is None:
            return head + f" [{self.status}]"
        lo, hi = self.delta_ci
        return (
            head + f", change {self.delta * 100:+.1f} pts [{lo * 100:+.1f}, {hi * 100:+.1f}] [{self.status}]"
        )


def compare(
    key: str,
    kind: str,
    label: str,
    ref: tuple[int, int],
    recent: tuple[int, int],
    alpha: float,
    bad: str,
    policy: DriftPolicy,
) -> Comparison:
    """One metric: reference (x, n) against recent (x, n) at family share `alpha` (see the module doc)."""
    (rx, rn), (x, n) = ref, recent
    # each one-sided claim spends alpha/2 on the reference (one tail of a level-alpha exact interval) and
    # alpha/2 on the recent window (a level-alpha/2 confidence sequence)
    ref_ci = clopper_pearson(rx, rn, alpha) if rn else (0.0, 1.0)
    base = (rx + 0.5) / (rn + 1)
    cs = rate_cs(x, n, alpha / 2, prior_around(base))
    c = (cs.low, cs.high)
    delta = (x / n - rx / rn) if n and rn else None
    delta_ci = (c[0] - ref_ci[1], c[1] - ref_ci[0])
    if n < policy.min_samples or rn < policy.min_samples or delta is None:
        status = "insufficient"
    else:
        down, up = delta_ci[1] < 0, delta_ci[0] > 0  # the recent rate is clearly below / above
        worse, better = (down, up) if bad == "down" else (up, down)
        big = abs(delta) >= policy.min_effect
        if worse and big:
            status = "alarm"
        elif better and big:
            status = "improved"
        elif big and (delta < 0) == (bad == "down"):
            status = "watch"  # moved the bad way, but within what chance allows so far
        else:
            status = "ok"
    return Comparison(key, kind, label, bad, alpha, rx, rn, x, n, ref_ci, c, delta, delta_ci, status)


def slot_share(k: int) -> float:
    """Slot k's (from 1) share of the failure types' alpha: 6 / (pi^2 k^2), which sums to 1 over all k."""
    return 6 / (math.pi**2 * k * k)


# -- epochs ---------------------------------------------------------------------------------------------
def counts(obs: list[Observation], components: list[str]) -> dict[str, list[int]]:
    """[x, n] per metric over a window: pass rates count passes, failure types count failures of the type
    among the runs."""
    out: dict[str, list[int]] = {}
    traces = [o for o in obs if o.unit == "trace"]
    sessions = [o for o in obs if o.unit == "session"]
    out["pass_rate"] = [sum(o.passed for o in traces), len(traces)]
    out["session_pass_rate"] = [sum(o.passed for o in sessions), len(sessions)]
    for c in components:
        judged = [o.components[c] for o in traces if c in o.components]
        out[f"component:{c}"] = [sum(judged), len(judged)]
    for o in traces:
        if not o.passed and o.failure_type:
            out.setdefault(f"failure:{o.failure_type}", [0, len(traces)])[0] += 1
    for k, v in out.items():
        if k.startswith("failure:"):
            v[1] = len(traces)
    return out


def new_epoch(
    obs: list[Observation],
    now: float,
    policy: DriftPolicy,
    components: list[str],
    sessions: bool,
    number: int = 1,
    reason: str = "first",
    keep_reference: dict | None = None,
) -> dict | None:
    """An epoch starting at `now` (traffic time), with the reference window frozen now; None when there is
    not yet enough scored traffic for a reference (fewer than `min_samples` runs before `now`)."""
    if keep_reference is not None:
        ref = keep_reference
    else:
        before = sorted((o for o in obs if o.at <= now), key=lambda o: o.at)
        start = now - policy.reference_days * DAY
        window = [o for o in before if o.at > start]
        traces = [o for o in before if o.unit == "trace"]
        if sum(o.unit == "trace" for o in window) < policy.min_samples:
            if len(traces) < policy.min_samples:
                return None
            start = traces[-policy.min_samples].at - 1e-6  # extended back to min_samples runs
            window = [o for o in before if o.at > start]
        ref = {"from": round(start, 3), "to": round(now, 3), "counts": counts(window, components)}
    groups = ["pass_rate", *(["session_pass_rate"] if sessions else []),
              *(["components"] if components else []), "failure_types"]  # fmt: skip
    return {"number": number, "start": round(now, 3), "reason": reason, "reference": ref, "alpha": policy.alpha,
            "groups": groups, "components": list(components), "alarms": {}}  # fmt: skip


class Tracker:
    """An epoch's metrics, fed the recent window one scored unit at a time (in the order they were scored);
    `comparisons()` tests every metric on what it has been fed so far. `evaluate` and the simulation in
    `scripts/drift_sim.py` both go through here."""

    def __init__(self, epoch: dict, policy: DriftPolicy, labels: dict[str, str] | None = None):
        self.epoch, self.policy, self.labels = epoch, policy, labels or {}
        self.ref: dict[str, list[int]] = epoch["reference"]["counts"]
        self.components = list(epoch["components"])
        self.n = self.passed = self.sessions = self.sessions_passed = 0
        self.comp = {c: [0, 0] for c in self.components}
        # failure types: a type is tested once it is established, `slot_after` failures in the reference
        # (those take the first slots, most frequent first) or since the epoch began (then the next slot,
        # in the order types get there). Its recent count starts after the run that opened its slot, so
        # the slot never depends on the data that tests it; one-off types never take a slot's alpha.
        self.slot_after = max(1, int(policy.slot_after))
        ref_types = sorted(
            (k for k in self.ref if k.startswith("failure:") and self.ref[k][0] >= self.slot_after),
            key=lambda k: (-self.ref[k][0], k),
        )
        # an alarm carried over from the last epoch is tested from the start (it must be able to resolve),
        # even when its type is too rare in the reference to take a slot: known before any recent data
        carried = [
            k for k in epoch.get("carried_alarms") or [] if k.startswith("failure:") and k not in ref_types
        ]
        self.slots: dict[str, tuple[int, int]] = {k: (i + 1, 0) for i, k in enumerate([*ref_types, *carried])}
        self.fails: dict[str, int] = dict.fromkeys(self.slots, 0)
        self.seen: dict[str, int] = {}  # failures so far of the types without a slot yet
        # who and which build the recent failures were, per metric: users affected, caused by deploy
        self.who: dict[str, set[str]] = {}
        self.builds: dict[str, dict[str, int]] = {}
        self.any_user = False

    def _affected(self, key: str, o: Observation) -> None:
        if o.user:
            self.who.setdefault(key, set()).add(o.user)
        if o.release:
            b = self.builds.setdefault(key, {})
            b[o.release] = b.get(o.release, 0) + 1

    def add(self, o: Observation) -> None:
        self.any_user = self.any_user or o.user is not None
        if o.unit == "session":
            self.sessions += 1
            self.sessions_passed += o.passed
            if not o.passed:
                self._affected("session_pass_rate", o)
            return
        self.n += 1
        self.passed += o.passed
        if not o.passed:
            self._affected("pass_rate", o)
        for c, ok in o.components.items():
            if c in self.comp:
                self.comp[c][0] += ok
                self.comp[c][1] += 1
                if not ok:
                    self._affected(f"component:{c}", o)
        if not o.passed and o.failure_type:
            k = f"failure:{o.failure_type}"
            if k in self.slots:
                self.fails[k] += 1
                self._affected(k, o)
            else:
                self.seen[k] = self.seen.get(k, 0) + 1
                if self.seen[k] >= self.slot_after:  # established now: counted from the next run on
                    self.slots[k] = (len(self.slots) + 1, self.n)
                    self.fails[k] = 0
                    del self.seen[k]

    def comparisons(self) -> list[Comparison]:
        ref, pol, ep = self.ref, self.policy, self.epoch
        ref_runs = ref.get("pass_rate", [0, 0])[1]
        out = [compare("pass_rate", "pass_rate", "Pass rate", _pair(ref.get("pass_rate")), (self.passed, self.n),
                       group_alpha(ep, "pass_rate"), "down", pol)]  # fmt: skip
        if "session_pass_rate" in ep["groups"]:
            out.append(compare("session_pass_rate", "session_pass_rate", "Session pass rate",
                               _pair(ref.get("session_pass_rate")), (self.sessions_passed, self.sessions),
                               group_alpha(ep, "session_pass_rate"), "down", pol))  # fmt: skip
        for c in self.components:
            k = f"component:{c}"
            out.append(compare(k, "component", f"Component {c}", _pair(ref.get(k)), tuple(self.comp[c]),
                               group_alpha(ep, "components") / len(self.components), "down", pol))  # fmt: skip
        for k, (slot, since) in sorted(self.slots.items(), key=lambda kv: kv[1][0]):
            name = self.labels.get(k.removeprefix("failure:")) or k.removeprefix("failure:")
            out.append(compare(k, "failure_type", name, (_pair(ref.get(k))[0], ref_runs),
                               (self.fails[k], self.n - since), group_alpha(ep, "failure_types") * slot_share(slot), "up", pol))  # fmt: skip
        for c in out:
            c.users = len(self.who.get(c.key, ())) if self.any_user else None
            builds = self.builds.get(c.key) or {}
            c.releases = dict(sorted(builds.items(), key=lambda kv: (-kv[1], kv[0]))[:5])
        return out


def _pair(v: Any) -> tuple[int, int]:
    return (int(v[0]), int(v[1])) if isinstance(v, list | tuple) and len(v) == 2 else (0, 0)


def evaluate(
    epoch: dict, obs: list[Observation], policy: DriftPolicy, labels: dict[str, str] | None = None
) -> list[Comparison]:
    """Every metric of the epoch on its recent window: the units of `obs` after the epoch's start, in the
    order they were scored. `labels` maps a failure type's key to its readable name."""
    t = Tracker(epoch, policy, labels)
    start = float(epoch["start"])
    for o in obs:
        if o.at > start:
            t.add(o)
    return t.comparisons()


def summarize(comparisons: list[Comparison]) -> dict[str, Any]:
    by = {}
    for c in comparisons:
        by[c.status] = by.get(c.status, 0) + 1
    return by
