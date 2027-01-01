"""What an issue's numbers are, each with the interval or error rate that goes with it.

- **Share of runs** in the recent window (`window_days`): its failing runs over all scored runs, with an
  exact (Clopper-Pearson) 95% interval. Scored runs are a uniform random sample of traffic (the
  monitor samples by a hash of the trace id), so the share estimates traffic's.
- **Users affected**: distinct users (as stored: hashed by default) among its scored failing runs. A
  sample sees only some of a user's runs, so this is a lower bound on the users traffic reached; the
  share of users seen in the window that it reached gets an exact 95% interval. Runs that say nothing
  about the user count as unknown, never as zero users.
- **Trend**: from the monitor's drift test on the issue's failure type (`fiden.drift`, anytime-valid):
  `new` and `rising` only when it alarmed, `falling` when it is shown lower, `quiet` with no failing
  run in the window, `steady` otherwise. The daily series behind the sparkline is shown as counts.
- **Severity** (`low`, `medium`, `high`, `critical`) from the share of runs (the 95% interval's lower
  end, so a handful of runs never makes an issue high), users affected, an open alarm and the
  importance of its tags (`[issues] importance`). Each level says why (`severity_reasons`).
- **Confidence**: how often a run the judge put in this issue is a real failure, measured against
  people's labels of a uniform random sample (`fiden judge label`, `fiden review`): the issue's own
  labeled runs when there are enough, else the judge's precision on every failure it called. Exact 95%
  interval. No labels: "uncalibrated", never a made-up number. A crash is recorded, not judged.
- **Blame**: with a `fiden blame` result (`<workdir>/blame.json`) covering its runs, the component whose
  counterfactual swap fixed them (cluster-bootstrap 95% interval); else the command that computes it."""

from __future__ import annotations

import fnmatch
import math
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any

from fiden.evals.stats import clopper_pearson
from fiden.tracing.span import Trace

DAY = 86400.0
LEVELS = ("low", "medium", "high", "critical")
ISSUE_LABELS_MIN = 10  # labeled runs of the issue itself before its own precision is used


@dataclass
class IssuesPolicy:
    min_events: int = 3  # scored failing runs of a type (in the horizon) before it is an issue
    window_days: float = 7.0  # the recent window: share of runs, users, severity
    horizon_days: float = 30.0  # how far back the series, first seen and caused-by look
    caused_by_alpha: float = 0.05  # per issue and week: chance of naming a deploy the rate did not rise at
    caused_by_hours: float = 48.0  # the window around a deploy that its before/after comparison reads
    caused_by_min_runs: int = 20  # scored runs on each side before a boundary is tested
    regress_after: int = (
        3  # failing runs after a resolve (alarm still open, or resolved as quiet) that reopen it
    )
    quiet_runs: int = 200  # a window this many scored runs long without one of its failures resolves it
    users_high: int = 25  # users affected that raise severity a level
    importance: dict[str, int] = field(default_factory=dict)  # tag -> severity levels it adds
    tags: dict[str, str] = field(default_factory=dict)  # a tool name (glob) its runs called -> tag
    repo_url: str | None = None  # links a commit: <repo_url>/commit/<sha>
    ui_url: str = "http://127.0.0.1:4318"  # where alerts link an issue: <ui_url>/#/issues/<id>

    KEYS = ("min_events", "window_days", "horizon_days", "caused_by_alpha", "caused_by_hours",
            "caused_by_min_runs", "regress_after", "quiet_runs", "users_high", "importance", "tags", "repo_url", "ui_url")  # fmt: skip

    @classmethod
    def from_table(cls, table: dict | None, where: str = "[issues]") -> IssuesPolicy:
        t = dict(table or {})
        bad = set(t) - set(cls.KEYS)
        if bad:
            raise ValueError(f"{where}: unknown keys {sorted(bad)}")
        p = cls(**t)
        for k in ("min_events", "caused_by_min_runs", "regress_after", "quiet_runs", "users_high"):
            v = getattr(p, k)
            if isinstance(v, bool) or not isinstance(v, int) or v < 1:
                raise ValueError(f"{where}: {k} is a whole number of at least 1")
        for k in ("window_days", "horizon_days", "caused_by_hours"):
            v = getattr(p, k)
            if isinstance(v, bool) or not isinstance(v, int | float) or v <= 0:
                raise ValueError(f"{where}: {k} is a number above 0")
        if not (isinstance(p.caused_by_alpha, int | float) and 0 < p.caused_by_alpha < 0.5):
            raise ValueError(f"{where}: caused_by_alpha is between 0 and 0.5")
        if not isinstance(p.importance, dict) or not all(
            isinstance(v, int) and not isinstance(v, bool) and 0 <= v <= 3 for v in p.importance.values()
        ):
            raise ValueError(f"{where}: importance maps a tag to 0..3 severity levels it adds")
        if not isinstance(p.tags, dict) or not all(isinstance(v, str) for v in p.tags.values()):
            raise ValueError(
                f'{where}: tags maps a tool name (a glob) to a tag, e.g. {{ "refund*" = "money" }}'
            )
        return p


@dataclass
class Unit:
    """One scored, randomly sampled unit of traffic, as the issue inbox reads it."""

    trace: Trace
    at: float
    unit: str  # trace | session
    passed: bool
    failure_type: str | None
    components: dict[str, bool]
    weight: float
    user: str | None
    session: str | None
    release: str | None
    deploy: str | None
    commit: str | None
    branch: str | None
    dirty: bool | None

    @property
    def id(self) -> str:
        return self.trace.trace_id


def units(stored: list[Trace]) -> list[Unit]:
    """The store's randomly sampled verdicts, oldest first."""
    from fiden.online import observation
    from fiden.tracing.production import production

    out = []
    for t in stored:
        o = observation(t)
        if o is None:
            continue
        c = production(t)
        out.append(Unit(t, o.at, o.unit, o.passed, o.failure_type, o.components, o.weight, c.user, c.session,
                        c.release, c.deploy, c.commit, c.branch, c.dirty))  # fmt: skip
    out.sort(key=lambda u: u.at)
    return out


def _day(ts: float) -> str:
    return datetime.fromtimestamp(ts, UTC).strftime("%Y-%m-%d")


def _r(v: float | None, k: int = 5) -> float | None:
    return None if v is None else round(v, k)


def _ci(x: int, n: int) -> list[float | None]:
    if not n:
        return [None, None]
    lo, hi = clopper_pearson(x, n, 0.05)
    return [_r(lo), _r(hi)]


def stats(members: set[str], pool: list[Unit], now: float, policy: IssuesPolicy) -> dict:
    """The issue's numbers over the recent window and the horizon (see the module doc). `members` are the
    ids of its failing units; `pool` every unit of the same kind (runs, or sessions)."""
    start = now - policy.window_days * DAY
    horizon = now - policy.horizon_days * DAY
    recent = [u for u in pool if u.at > start]
    hits = [u for u in recent if u.id in members]
    known_user = any(u.user for u in recent)
    users = {u.user for u in hits if u.user}
    seen_users = {u.user for u in recent if u.user}
    sessions = {u.session for u in hits if u.session}
    x, n = len(hits), len(recent)
    all_hits = [u for u in pool if u.id in members and u.at > horizon]
    releases: dict[str, int] = defaultdict(int)
    for u in all_hits:
        if u.release:
            releases[u.release] += 1
    # a day per bucket, over the horizon (the last `days` days up to now)
    days = max(1, min(60, math.ceil(policy.horizon_days)))
    first_day = datetime.fromtimestamp(now - (days - 1) * DAY, UTC).date()
    series: dict[str, dict] = {}
    for i in range(days):
        d = datetime.fromordinal(first_day.toordinal() + i).strftime("%Y-%m-%d")
        series[d] = {"day": d, "runs": 0, "events": 0, "users": set()}
    for u in pool:
        b = series.get(_day(u.at))
        if b is None:
            continue
        b["runs"] += 1
        if u.id in members:
            b["events"] += 1
            if u.user:
                b["users"].add(u.user)
    out_series = [{"day": b["day"], "runs": b["runs"], "events": b["events"], "users": len(b["users"]) if known_user else None}
                  for b in series.values()]  # fmt: skip
    return {
        "window_days": policy.window_days, "horizon_days": policy.horizon_days,
        "runs": n, "events": x, "rate": _r(x / n) if n else None, "rate_ci": _ci(x, n), "ci_level": 0.95,
        "estimated_events": round(sum(u.weight for u in hits), 1),
        "users": len(users) if known_user else None,
        "users_seen": len(seen_users) if known_user else None,
        "user_share": _r(len(users) / len(seen_users)) if seen_users else None,
        "user_share_ci": _ci(len(users), len(seen_users)) if seen_users else [None, None],
        "sessions": len(sessions) if any(u.session for u in recent) else None,
        "events_total": len(all_hits),
        "users_total": len({u.user for u in all_hits if u.user}) if any(u.user for u in pool) else None,
        "releases": dict(sorted(releases.items(), key=lambda kv: (-kv[1], kv[0]))[:5]),
        "series": out_series,
    }  # fmt: skip


def trend(detection: dict, st: dict, status: str) -> str:
    if status == "resolved":
        return "resolved"
    if detection.get("alarm"):
        return "new" if detection.get("kind") == "new" else "rising"
    if detection.get("status") == "improved":
        return "falling"
    if not st.get("events"):
        return "quiet"
    return "steady"


def severity(st: dict, detection: dict, tags: list[str], policy: IssuesPolicy) -> tuple[str, list[str]]:
    lo = (st.get("rate_ci") or [None])[0] or 0.0
    reasons = []
    if lo >= 0.10:
        level = 2
        reasons.append("at least 10% of runs (the 95% interval's lower end)")
    elif lo >= 0.03:
        level = 1
        reasons.append("at least 3% of runs (the 95% interval's lower end)")
    else:
        level = 0
        reasons.append("under 3% of runs, or too few runs to say more")
    users = st.get("users") or 0
    share_lo = (st.get("user_share_ci") or [None])[0] or 0.0
    if users >= policy.users_high or share_lo >= 0.05:
        level += 1
        reasons.append(f"{users} users affected" + (" (at least 5% of users)" if share_lo >= 0.05 else ""))
    if detection.get("alarm"):
        level += 1
        reasons.append("rising: the monitor's drift test alarmed")
    imp = max([policy.importance.get(t, 0) for t in tags] or [0])
    if imp:
        level += imp
        which = sorted(t for t in tags if policy.importance.get(t, 0) == imp)
        reasons.append(f"tagged {', '.join(which)} (+{imp} by [issues] importance)")
    if not st.get("events") and not detection.get("alarm"):
        level = min(level, 0)
        reasons.append("no failing run in the window")
    return LEVELS[max(0, min(3, level))], reasons


def tools_called(t: Trace) -> set[str]:
    return {s.name for s in t.spans if s.kind == "tool" and s.name}


def auto_tags(hits: list[Unit], error_class: str | None, policy: IssuesPolicy) -> list[str]:
    tags = set()
    if error_class:
        tags.add(error_class)
    if policy.tags:
        called: set[str] = set()
        for u in hits[-200:]:
            called |= tools_called(u.trace)
        for pattern, tag in policy.tags.items():
            if any(fnmatch.fnmatchcase(name, pattern) for name in called):
                tags.add(tag)
    return sorted(tags)


# -- confidence ---------------------------------------------------------------------------------------
@dataclass
class LabelIndex:
    """People's random-sample labels, matched to the store's verdicts."""

    pairs: dict[str, tuple[bool, bool]]  # trace id -> (judge passed, person passed)

    @classmethod
    def build(cls, labels_path, stored: list[Trace]) -> LabelIndex:
        from pathlib import Path

        if not labels_path or not Path(labels_path).exists():
            return cls({})
        from fiden.judge import LabelStore, output_key

        labels = {k: v for k, v in LabelStore(labels_path).load().items() if v.sampled == "random"}
        if not labels:
            return cls({})
        pairs = {}
        for t in stored:
            if t.outcome.get("passed") is None:
                continue
            lab = labels.get(output_key(t.case_id or t.trace_id, t.output))
            if lab is not None:
                pairs[t.trace_id] = (bool(t.outcome["passed"]), bool(lab.passed))
        return cls(pairs)

    @property
    def judge_failed(self) -> list[bool]:
        """For each labeled run the judge failed: did the person fail it too."""
        return [not h for j, h in self.pairs.values() if not j]


def confidence(members: list[str], index: LabelIndex, crash: bool) -> dict:
    if crash:
        return {"state": "exact", "note": "crashes are recorded, not judged: every run in it crashed"}
    mine = [not index.pairs[m][1] for m in members if m in index.pairs and not index.pairs[m][0]]
    if len(mine) >= ISSUE_LABELS_MIN:
        k, n, scope = sum(mine), len(mine), "issue"
        note = f"{k} of {n} of its runs that people labeled are failures to them too"
    else:
        judged = index.judge_failed
        if not judged:
            return {"state": "uncalibrated", "labels": len(index.pairs),
                    "note": "no labeled run the judge failed: label a random sample (fiden judge label, or "
                            "fiden review) to measure how often its failures are real"}  # fmt: skip
        k, n, scope = sum(judged), len(judged), "judge"
        note = (f"the judge's precision on every failure it called: {k} of {n} labeled are failures to people "
                f"too ({len(mine)} of this issue's runs labeled; its own figure needs {ISSUE_LABELS_MIN})")  # fmt: skip
    lo, hi = clopper_pearson(k, n, 0.05)
    return {"state": "measured", "scope": scope, "precision": _r(k / n, 4), "ci": [_r(lo, 4), _r(hi, 4)],
            "ci_level": 0.95, "labels": n, "agreeing": k, "note": note}  # fmt: skip


# -- blame --------------------------------------------------------------------------------------------
def blame_for(members: list[str], blame, command: str) -> dict:
    """The component whose swap fixed this issue's failing runs, from a `fiden blame` result."""
    if blame is None:
        return {"state": "missing", "command": command,
                "note": "no blame result: it replays the failing runs with one component swapped for a "
                        "known-good one, and names the one whose swap fixes them"}  # fmt: skip
    from fiden.evals.stats import cluster_share

    want = set(members)
    rows = [r for r in blame.runs if r.trace in want and r.fixed is not None]
    if not rows:
        return {"state": "missing", "command": command,
                "note": f"the blame result ({len(blame.failing)} failing runs) covers none of this issue's runs"}  # fmt: skip
    by: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    floor: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    for r in rows:
        (floor if r.source == "rerun" else by)[r.component][r.group].append(float(r.fixed))
    comps = []
    for comp, groups in by.items():
        mean, lo, hi = cluster_share({g: v for g, v in groups.items()})
        tried = sum(len(v) for v in groups.values())
        fixed = sum(sum(v) for v in groups.values())
        item: dict[str, Any] = {"component": comp, "fixed": round(fixed, 2), "tried": tried, "rate": _r(mean, 4),
                                "ci": [_r(lo, 4), _r(hi, 4)], "ci_level": 0.95}  # fmt: skip
        if comp in floor:
            fm, flo, fhi = cluster_share(dict(floor[comp]))
            item["chance"] = {"rate": _r(fm, 4), "ci": [_r(flo, 4), _r(fhi, 4)]}
        comps.append(item)
    comps.sort(key=lambda c: (-(c["rate"] or 0), -c["tried"]))
    best = comps[0]
    found = (best["rate"] or 0) >= 0.5 and (
        best.get("chance") is None or best["ci"][0] > best["chance"]["ci"][1]
    )
    return {"state": "found" if found else "shared", "component": best["component"] if found else None,
            "components": comps[:5], "runs": len({r.trace for r in rows}),
            **({k: best[k] for k in ("fixed", "tried", "rate", "ci", "ci_level", "chance") if k in best} if found else {}),
            "note": (f"swapping {best['component']} for a known-good one fixed {best['fixed']:g} of {best['tried']} "
                     f"of its failing runs") if found else
                    f"no single component: the best swap ({best['component']}) fixed {best['fixed']:g} of {best['tried']}"}  # fmt: skip
