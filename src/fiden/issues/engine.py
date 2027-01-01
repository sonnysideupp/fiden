"""One refresh of the issue inbox from what the monitor has scored (see `fiden.issues`)."""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any

from fiden.drift import DriftPolicy, Observation, evaluate
from fiden.issues import analysis, caused
from fiden.issues.analysis import DAY, IssuesPolicy, LabelIndex, Unit
from fiden.issues.store import Issue, IssueSet
from fiden.text import clip
from fiden.tracing.span import Trace

METRIC_TITLES = {"pass_rate": "Pass rate fell", "session_pass_rate": "Session pass rate fell"}
RANK = {s: i for i, s in enumerate(analysis.LEVELS)}


def _metric_title(key: str, label: str | None = None) -> str:
    if key in METRIC_TITLES:
        return METRIC_TITLES[key]
    if key.startswith("component:"):
        return f"Component {key.removeprefix('component:')} fails more often"
    return label or key


def _members(key: str, kind: str, us: list[Unit]) -> tuple[list[Unit], list[Unit]]:
    """(the failing units, the pool they are counted in) of an issue key."""
    traces = [u for u in us if u.unit == "trace"]
    if kind == "failure_type":
        return [u for u in traces if not u.passed and u.failure_type == key], traces
    if key == "session_pass_rate":
        pool = [u for u in us if u.unit == "session"]
        return [u for u in pool if not u.passed], pool
    if key.startswith("component:"):
        c = key.removeprefix("component:")
        pool = [u for u in traces if c in u.components]
        return [u for u in pool if not u.components[c]], pool
    return [u for u in traces if not u.passed], traces


def _similar(a: str, b: str) -> bool:
    from fiden.cluster import _similar as near

    return near(a, b)


class Refresh:
    """Everything one refresh needs; `run()` updates the issue set in place and returns its events."""

    def __init__(self, s: IssueSet, stored: list[Trace], epoch: dict | None, drift: DriftPolicy, types: dict,
                 policy: IssuesPolicy, *, labels_path=None, blame=None, workdir: Path | None = None,
                 root: Path | None = None, clock=time.time):  # fmt: skip
        self.s, self.stored, self.epoch, self.drift, self.types = s, stored, epoch, drift, types or {}
        self.policy, self.labels_path, self.blame = policy, labels_path, blame
        self.workdir, self.root, self.clock = workdir, root, clock

    def run(self) -> list[dict]:
        us = analysis.units(self.stored)
        now = us[-1].at if us else self.clock()
        self.now = now
        comparisons = {}
        if self.epoch is not None:
            obs = [Observation(u.at, u.unit, u.passed, u.failure_type, u.components, u.weight, u.user, u.release)
                   for u in us]  # fmt: skip
            labels = {k: v.get("label") or k for k, v in self.types.items()}
            comparisons = {c.key: c for c in evaluate(self.epoch, obs, self.drift, labels)}
        self.comparisons = comparisons
        alarms = dict((self.epoch or {}).get("alarms") or {})
        index = LabelIndex.build(self.labels_path, self.stored)
        runs_all = [caused.Run(u.at, u.release, False) for u in us if u.unit == "trace"]
        bounds = caused.boundaries(runs_all, self.policy.caused_by_hours, self.s.releases)
        horizon = now - self.policy.horizon_days * DAY
        bounds = [b for b in bounds if b.at > horizon]

        # which keys are issues: failure types seen often enough (or alarming), and alarming metrics
        counts: dict[str, int] = {}
        for u in us:
            if u.unit == "trace" and not u.passed and u.failure_type and u.at > horizon:
                counts[u.failure_type] = counts.get(u.failure_type, 0) + 1
        keys = {k for k, n in counts.items() if n >= self.policy.min_events}
        keys |= {k.removeprefix("failure:") for k in alarms if k.startswith("failure:")}
        metric_keys = {k for k in alarms if not k.startswith("failure:")}
        metric_keys |= {iss.keys[0] for iss in self.s.issues.values() if iss.kind == "metric"}

        events: list[dict] = []
        by_key = self.s.by_key()
        touched: set[str] = set()
        for key in sorted(keys, key=lambda k: (-counts.get(k, 0), k)):
            iss = by_key.get(key)
            created = False
            if iss is None:
                iss = self._alias(key, us)
                if iss is not None:
                    iss.keys.append(key)
                    iss.history.append({"at": round(self.clock(), 3), "status": iss.status, "by": "fiden",
                                        "note": f"now also follows {self._label(key)!r}: the same failure, worded differently"})  # fmt: skip
                else:
                    iss = self._create("failure_type", key)
                    created = True
                by_key[key] = iss
            if iss.id in touched:
                continue
            touched.add(iss.id)
            events += self._update(iss, us, index, bounds, alarms, created)
        for key in sorted(metric_keys):
            iss = by_key.get(key)
            created = False
            if iss is None:
                iss = self._create("metric", key)
                created = True
                by_key[key] = iss
            if iss.id not in touched:
                touched.add(iss.id)
                events += self._update(iss, us, index, bounds, alarms, created)
        # issues that did not come up this time (no recent failures): numbers still move with the window
        for iss in self.s.issues.values():
            if iss.id not in touched:
                events += self._update(iss, us, index, bounds, alarms, False)
        self.s.updated_at = round(self.clock(), 3)
        self.s.source = {"runs": sum(u.unit == "trace" for u in us), "sessions": sum(u.unit == "session" for u in us),
                         "traffic_at": round(now, 3) if us else None,
                         "epoch": None if self.epoch is None else {"number": self.epoch.get("number"),
                                                                    "alpha": self.epoch.get("alpha"),
                                                                    "start": self.epoch.get("start")},
                         "epoch_days": self.drift.epoch_days, "labels": len(index.pairs),
                         "blame": self.blame is not None}  # fmt: skip
        return events

    # -- identity ---------------------------------------------------------------------------------------
    def _label(self, key: str) -> str:
        info = self.types.get(key) or {}
        if key.startswith("crash:"):
            return "Crashes with " + key[len("crash:") :].strip()
        if info.get("label"):
            return str(info["label"])
        from fiden.loop import _readable

        return _readable(key)

    def _alias(self, key: str, us: list[Unit]) -> Issue | None:
        """An issue already following the same failure under other words (same error class)."""
        cls = self._error_class(key, us)
        label = self._label(key)
        for iss in self.s.issues.values():
            if iss.kind != "failure_type" or (iss.error_class and cls and iss.error_class != cls):
                continue
            if _similar(label, iss.title) or any(_similar(key, k) for k in iss.keys):
                return iss
        return None

    def _error_class(self, key: str, us: list[Unit]) -> str | None:
        from fiden.cluster import error_class

        for u in reversed(us):
            if u.unit == "trace" and not u.passed and u.failure_type == key:
                return error_class(u.trace)
        return None

    def _create(self, kind: str, key: str) -> Issue:
        now = round(self.clock(), 3)
        info = self.types.get(key) or {}
        title = self._label(key) if kind == "failure_type" else _metric_title(key)
        iss = Issue(self.s.new_id(), kind, [key], clip(title, 160), str(info.get("description") or "")[:600],
                    created_at=now, history=[{"at": now, "status": "open", "by": "fiden", "note": "first seen by the monitor"}])  # fmt: skip
        self.s.issues[iss.id] = iss
        return iss

    # -- one issue --------------------------------------------------------------------------------------
    def _update(
        self, iss: Issue, us: list[Unit], index: LabelIndex, bounds, alarms: dict, created: bool
    ) -> list[dict]:
        p = self.policy
        now = self.now
        hits: list[Unit] = []
        pool: list[Unit] = []
        for key in iss.keys:
            h, pl = _members(key, iss.kind, us)
            hits += h
            pool = pl
        hits.sort(key=lambda u: u.at)
        members = {u.id for u in hits}
        if iss.kind == "failure_type":
            info = self.types.get(iss.keys[0]) or {}
            if info.get("label") and not iss.keys[0].startswith("crash:"):
                iss.title = clip(str(info["label"]), 160)
            if info.get("description"):
                iss.description = str(info["description"])[:600]
            if iss.error_class is None and hits:
                from fiden.cluster import error_class

                iss.error_class = error_class(hits[-1].trace)
        st = analysis.stats(members, pool, now, p)
        if hits:
            iss.first_seen = round(min(hits[0].at, iss.first_seen or math.inf), 3)
            iss.last_seen = round(max(hits[-1].at, iss.last_seen or 0.0), 3)
        iss.stats = st
        iss.detection = self._detection(iss, alarms)
        st["trend"] = analysis.trend(iss.detection, st, iss.status)
        iss.auto_tags = analysis.auto_tags(hits, iss.error_class, p)
        crash = iss.kind == "failure_type" and all(k.startswith("crash:") for k in iss.keys)
        iss.confidence = analysis.confidence([u.id for u in hits], index, crash)
        iss.caused_by = self._caused(iss, pool, members, bounds) if iss.active or created else iss.caused_by
        iss.blame = analysis.blame_for([u.id for u in hits], self.blame, self._blame_command(iss, hits, pool))
        iss.examples = [{"trace_id": u.id, "at": round(u.at, 3), "release": u.release, "user": u.user,
                         "session": u.session, "detail": clip(str(u.trace.outcome.get("detail") or u.trace.error or ""), 300),
                         "input": clip(_text(u.trace.inputs), 200)} for u in reversed(hits[-5:])]  # fmt: skip
        iss.severity, iss.severity_reasons = analysis.severity(st, iss.detection, iss.all_tags, p)
        iss.updated_at = round(self.clock(), 3)
        events = self._transitions(iss, hits, created)
        st["trend"] = analysis.trend(iss.detection, st, iss.status)  # a status the transitions changed
        return events

    def _detection(self, iss: Issue, alarms: dict) -> dict:
        ep = self.epoch
        if ep is None:
            return {"alarm": False, "status": "untested",
                    "note": "the drift test starts once the monitor has a reference window"}  # fmt: skip
        ckeys = [f"failure:{k}" for k in iss.keys] if iss.kind == "failure_type" else list(iss.keys)
        cs = [self.comparisons[k] for k in ckeys if k in self.comparisons]
        raised = [(k, alarms[k]) for k in ckeys if k in alarms]
        statement = (f"at most {float(ep.get('alpha') or 0.05):.0%} chance of any false alarm per "
                     f"{self.drift.epoch_days:g}-day epoch, over every metric the monitor tests, however often it looks")  # fmt: skip
        base = {"epoch": ep.get("number"), "epoch_alpha": ep.get("alpha"), "false_alarms": statement}
        if not cs:
            return base | {"alarm": bool(raised), "status": "alarm" if raised else "untested",
                           "raised_at": raised[0][1].get("at") if raised else None,
                           "note": f"tested once {self.drift.slot_after} of its failures are seen in an epoch"}  # fmt: skip
        order = {"alarm": 0, "watch": 1, "improved": 2, "ok": 3, "insufficient": 4}
        c = min(cs, key=lambda c: (order.get(c.status, 5), -c.x))
        d = c.to_dict()
        a = alarms.get(c.key) or (raised[0][1] if raised else None)
        out = base | {"alarm": a is not None, "status": "alarm" if a is not None else c.status,
                      "raised_at": a.get("at") if a else None, "alpha": d["alpha"], "reference": d["reference"],
                      "recent": d["recent"], "delta": d["delta"], "delta_ci": d["delta_ci"], "ci_level": d["ci_level"],
                      "key": c.key}  # fmt: skip
        if a is not None:
            out["kind"] = "new" if c.ref_x == 0 else "spike"
        resolved = ((ep.get("resolved") or {}).get(c.key)) if a is None else None
        if resolved:
            out["resolved_at"] = resolved.get("at")
        return out

    def _caused(self, iss: Issue, pool: list[Unit], members: set[str], bounds) -> dict:
        p = self.policy
        trace_pool = [u for u in pool if u.unit == "trace"]
        if not trace_pool:
            return {"state": "untested", "note": "session issues are not tied to a deploy yet"}
        if not any(u.release for u in trace_pool):
            return {"state": "unknown", "note": "the runs say no deploy, commit or version: record them "
                    "(fd.configure(release=\"auto\"), or the TypeScript SDK's release: \"auto\")"}  # fmt: skip
        if not bounds:
            return {"state": "none", "tested": 0, "alpha": p.caused_by_alpha,
                    "note": "one release in the window: no deploy boundary to test"}  # fmt: skip
        runs = [caused.Run(u.at, u.release, u.id in members) for u in trace_pool]
        tested = caused.test(
            runs,
            bounds,
            p.caused_by_hours,
            p.caused_by_alpha,
            p.caused_by_min_runs,
            now=self.now,
            frozen=iss.boundaries,
        )
        named = [t for t in tested if t.named]
        rows = [t.to_dict() for t in tested]
        base = {"alpha": p.caused_by_alpha, "hours": p.caused_by_hours, "tested": len(tested),
                "statement": f"per issue and week, at most {p.caused_by_alpha:.0%} chance of naming a deploy its rate "
                             "did not rise at, however often it is checked (anytime-valid)"}  # fmt: skip
        if not named:
            scored = [t for t in tested if t.p is not None]
            best = min(scored, key=lambda t: t.p_adjusted or 1.0) if scored else None
            return base | {"state": "none", "closest": best.to_dict() if best else None,
                           "note": "no deploy boundary in the window is associated with it" if scored
                           else "no deploy boundary has enough runs on both sides yet"}  # fmt: skip
        first = named[0]
        info = self._release_info(first.boundary.release, trace_pool)
        d = first.to_dict()
        link = None
        if info.get("commit") and p.repo_url:
            link = f"{p.repo_url.rstrip('/')}/commit/{info['commit']}"
        return base | {"state": "named", **d, **info, **({"link": link} if link else {}),
                       "also": [t["release"] for t in rows if t["named"] and t["release"] != d["release"]]}  # fmt: skip

    @staticmethod
    def _release_info(release: str, pool: list[Unit]) -> dict:
        for u in pool:
            if u.release == release:
                return {k: v for k, v in {"deploy": u.deploy, "commit": u.commit, "branch": u.branch,
                                          "dirty": u.dirty}.items() if v is not None}  # fmt: skip
        return {}

    def _blame_command(self, iss: Issue, hits: list[Unit], pool: list[Unit]) -> str:
        if self.workdir is None or not hits:
            return "fiden blame --traces <the issue's runs>"
        path = Path(self.workdir) / "issues" / "runs" / f"{iss.id}.jsonl"
        path.parent.mkdir(parents=True, exist_ok=True)
        start = self.now - self.policy.window_days * DAY
        passing = [u for u in pool if u.passed and u.at > start][-50:]
        tmp = path.with_suffix(".tmp")
        tmp.write_text(
            "".join(json.dumps(u.trace.to_dict(), default=str) + "\n" for u in [*hits[-50:], *passing])
        )
        tmp.replace(path)
        shown = path
        if self.root is not None:
            try:
                shown = path.resolve().relative_to(Path(self.root).resolve())
            except ValueError:
                shown = path
        return f"fiden blame --traces {shown}"

    # -- status and events ----------------------------------------------------------------------------
    def _transitions(self, iss: Issue, hits: list[Unit], created: bool) -> list[dict]:
        det = iss.detection
        raised = det.get("raised_at") if det.get("alarm") else None
        now = round(self.clock(), 3)
        out: list[dict] = []

        def event(kind: str, marker: Any, note: str = "") -> None:
            out.append({"kind": kind, "issue": iss.id, "at": now, "marker": marker, "severity": iss.severity,
                        **({"note": note} if note else {})})  # fmt: skip

        if iss.status == "ignored":
            if raised is not None:
                iss.alerted["alarm"] = raised
            return out
        if iss.status == "resolved":
            since = [u for u in hits if iss.resolved_at and u.at > iss.resolved_at]
            again = raised is not None and iss.resolved_at is not None and raised > iss.resolved_at
            # an alarm still open, or an issue resolved for being quiet: its failures coming back is news
            lingering = (raised is not None or iss.alerted.get("quiet")) and len(
                since
            ) >= self.policy.regress_after
            if again or lingering:
                why = ("the drift test alarmed again after it was resolved" if again else
                       f"{len(since)} failing runs since it was resolved")  # fmt: skip
                iss.set_status("regressed", "monitor", why, at=now)
                iss.alerted.pop("quiet", None)
                iss.alerted["alarm"] = raised
                iss.alerted["severity"] = RANK[iss.severity]
                event("regressed", iss.resolved_at, why)
            elif det.get("resolved_at") and not iss.verified:
                iss.verified = True
                iss.history.append({"at": now, "status": "resolved", "by": "monitor",
                                    "note": "confirmed: the monitor saw its rate back at the reference"})  # fmt: skip
            return out
        # open, acknowledged, regressed
        if raised is not None and iss.alerted.get("alarm") != raised:
            kind = "new" if det.get("kind") == "new" and not iss.alerted.get("new") else "spike"
            if kind == "new":
                iss.alerted["new"] = raised
            iss.alerted["alarm"] = raised
            iss.alerted["severity"] = RANK[iss.severity]
            event(kind, raised)
        elif raised is None and det.get("resolved_at") and iss.alerted.get("alarm") is not None and \
                det["resolved_at"] > float(iss.alerted.get("alarm") or 0):  # fmt: skip
            iss.set_status(
                "resolved",
                "monitor",
                "the monitor saw its rate back at the reference (anytime-valid)",
                at=now,
            )
            iss.alerted.pop("quiet", None)
            event("resolved", det["resolved_at"])
            return out
        st = iss.stats or {}
        quiet_runs = self.policy.quiet_runs
        if raised is None and not created and st.get("events") == 0 and (st.get("runs") or 0) >= quiet_runs:
            # a whole window of traffic without one of its failures: resolved, with what that bounds
            hi = (st.get("rate_ci") or [None, None])[1]
            why = (f"no failing run in the last {st.get('window_days', 7):g} days over {st['runs']} scored runs "
                   f"(its rate is under {100 * (hi or 0):.1f}% at 95%)")  # fmt: skip
            iss.set_status("resolved", "monitor", why, at=now)
            iss.alerted["quiet"] = now
            event("resolved", iss.last_seen, why)
            return out
        rank = RANK[iss.severity]
        if created:
            iss.alerted.setdefault("severity", rank)
        # an escalation is news only about a confirmed issue: one whose drift alarm is open
        if (
            rank >= RANK["high"]
            and rank > int(iss.alerted.get("severity", -1))
            and not out
            and raised is not None
        ):
            iss.alerted["severity"] = rank
            event("escalated", rank)
        return out


def _text(inputs: Any) -> str:
    from fiden.online import _text_of

    try:
        return _text_of(inputs)
    except (TypeError, ValueError):
        return ""
