"""`fiden monitor`: online evaluation of production traffic, after ship.

Each run:
1. reads the traces that arrived since the last run (an import, `fiden collect` or the SDK keeps
   appending to the traces file);
2. **samples** them: a trace is scored when a hash of its id falls under the day's sampling rate, so the
   sample is uniform and independent of anything in the trace. A **daily budget** of judge calls caps
   the spend: when it is set, each day's rate is lowered (before the day starts, from the day before's
   volume) so the budget lasts the whole day; a day that still runs out is flagged, with the time it ran
   out, since the rest of that day is then unsampled;
3. **dedupes**: a trace already scored is never scored again, and an output identical to one already
   judged (same input, same output) reuses that verdict without a call;
4. scores each sampled trace with the project's judge (its scorer, or `[monitor] judge`) and the
   **component judges** (`[monitor] components`: one call of each component's own judge per recorded call,
   up to `component_calls`), and, with `[monitor] sessions = true`, each finished **session** as a unit
   (`fiden.judge.session`: no new turn for `session_idle_minutes`);
5. sorts the failures into failure types (`fiden.loop.FailureTypes`, shared with `fiden loop`);
6. writes the scored traces to the monitor's TraceStore (`[monitor] store`, default
   `<workdir>/monitor/scored.jsonl`): each a copy of the trace with its outcome, component verdicts and
   `meta["monitor"]` (rate, day, reused), and `meta["sample_reason"] = "random"`. Every fiden tool that
   reads judged traces (`fiden judge calibrate`, `fiden clusters`, `fiden review`) reads it as is;
7. tests for **drift** on pass rate, session pass rate, each component and each failure type
   (`fiden.drift`: anytime-valid, never on fewer than `min_samples`, effect sizes with intervals) and
   reports the alarms once, as events;
8. flags **failure types that production shows and the test set does not**: no test case is close to
   their runs' inputs (word 4-gram Jaccard similarity of at least `coverage_similarity`), and no test was
   drafted from them. Their runs are written to `<workdir>/monitor/suggested/<type>.jsonl`, ready for
   `fiden tests draft --traces ...`;
9. keeps the **annotation queue** (`fiden.judge.queue`, saved as the label plan) filled: rebuilt when most
   of it is labeled. People label it with `fiden judge label --queue`, in `fiden review`, or in fiden
   cloud's Annotation page; the labels feed the judge's calibration.

State lives in `<workdir>/monitor/` (state.json, events.jsonl, the store), so a run can come from cron,
`fiden monitor --every`, or `fiden worker` (job kind `monitor`) and pick up where the last one stopped."""

from __future__ import annotations

import contextlib
import hashlib
import json
import math
import re
import time
import urllib.request
from collections.abc import Callable
from dataclasses import asdict, dataclass, field, fields
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from fiden import history, jsonl
from fiden.drift import DriftPolicy, Observation, evaluate, new_epoch
from fiden.errors import unavailable_cause
from fiden.evals.cases import Case, similarity
from fiden.evals.scoring import as_score
from fiden.judge.session import group_sessions, session_of, session_trace, turns_key
from fiden.loop import FailureTypes, LeaseLost, read_new
from fiden.monitor import cancelled
from fiden.tracing.codec import plain
from fiden.tracing.http_api import safe_urlopen
from fiden.tracing.span import Trace
from fiden.tracing.store import TraceIndex, TraceStore

ALERT_KINDS = {"drift_alarm", "new_failure_cluster", "budget_exhausted", "error"}
DAY = 86400.0


@dataclass
class MonitorPolicy:
    sample_rate: float = 0.1  # share of new traces scored
    daily_budget: int | None = None  # judge calls per UTC day: run, component and session judges together
    components: list = field(default_factory=list)  # components with their own judge
    component_calls: int = 3  # a component's calls judged per run, at most
    sessions: bool = False  # also judge each finished session as a unit
    session_idle_minutes: float = 30.0
    min_failures: int = 5  # failures of a type in the epoch before it is checked against the test set
    coverage_similarity: float = 0.5
    queue_size: int = 30
    random_share: float = 0.2
    rebuild_queue_at: float = 0.8  # share of the queue labeled before it is rebuilt
    horizon_days: float = 30.0  # the queue and the coverage check look at this much recent traffic
    drift: DriftPolicy = field(default_factory=DriftPolicy)

    KEYS = ("sample_rate", "daily_budget", "components", "component_calls", "sessions", "session_idle_minutes",
            "min_failures", "coverage_similarity", "queue_size", "random_share", "rebuild_queue_at", "horizon_days")  # fmt: skip

    def updated(self, params: dict | None) -> MonitorPolicy:
        params = dict(params or {})
        drift_keys = set(asdict(DriftPolicy()))
        drift = self.drift.updated({k: params.pop(k) for k in list(params) if k in drift_keys})
        bad = set(params) - set(self.KEYS)
        if bad:
            raise ValueError(f"unknown monitor settings {sorted(bad)}")
        mine = {f.name: getattr(self, f.name) for f in fields(self) if f.name != "drift"}
        out = MonitorPolicy(**{**mine, **params}, drift=drift)
        if not 0 <= out.sample_rate <= 1:
            raise ValueError("sample_rate is between 0 and 1")
        out.components = [str(c) for c in out.components]
        return out


@dataclass
class MonitorState:
    offset: int = 0
    file_id: list | None = None
    day: dict = field(default_factory=dict)  # this UTC day's sampling rate and spend
    volume: dict = field(default_factory=dict)  # UTC date -> traces read that day
    types: dict = field(default_factory=dict)  # the failure-type catalog
    pending: dict = field(default_factory=dict)  # session id -> {"turns": [ids], "last": traffic time}
    judged_sessions: dict = field(default_factory=dict)  # session id -> turns key judged
    epoch: dict | None = None
    traffic_at: float = 0.0  # the latest traffic seen (seconds since the epoch)
    queued_flags: list = field(default_factory=list)  # flagged failure types when the queue was last built
    runs: int = 0
    last_run: float | None = None

    @classmethod
    def load(cls, path: Path) -> MonitorState:
        if not path.exists():
            return cls()
        data = json.loads(path.read_text())
        return cls(**{k: v for k, v in data.items() if k in {f.name for f in fields(cls)}})

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(asdict(self), indent=1, default=str))
        tmp.replace(path)


def _level(x: float) -> str:
    """A confidence level as people write it: 96%, 98.1%, 99.87% (as many digits as it takes to not round to 100)."""
    digits = 2 if x >= 0.995 else 1 if x >= 0.9 else 0
    text = f"{100 * x:.{digits}f}"
    return (text.rstrip("0").rstrip(".") if "." in text else text) + "%"


def store_path(settings) -> Path:
    """Where `fiden monitor` keeps its scored traces: `[monitor] store`, else `<workdir>/monitor/scored.jsonl`."""
    store = (getattr(settings, "monitor", None) or {}).get("store")
    return Path(store) if store else Path(settings.workdir) / "monitor" / "scored.jsonl"


def sampled(key: str, rate: float) -> bool:
    """Whether `key` (a trace or session id) is in a `rate` sample: a hash, so the same id always gets the
    same answer and nothing about the trace's content can move it."""
    return int(hashlib.sha256(key.encode()).hexdigest()[:8], 16) / 0xFFFFFFFF < rate


def content_key(t: Trace) -> str:
    """Identical runs: the same input and the same output (and the same crash, if any)."""
    body = json.dumps([plain(t.inputs), plain(t.output), t.error], sort_keys=True, default=str)
    return hashlib.sha256(body.encode()).hexdigest()[:24]


def _utc_date(ts: float) -> str:
    return datetime.fromtimestamp(ts, UTC).strftime("%Y-%m-%d")


def _slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")[:60] or "failure"


def _when(t: Trace) -> float:
    return float(t.end or t.start or 0.0)


def observation(t: Trace) -> Observation | None:
    """A stored, randomly sampled verdict as the drift test sees it; None for anything else."""
    mon = (t.meta or {}).get("monitor") or {}
    if mon.get("sampled") != "random" or t.outcome.get("passed") is None:
        return None
    comps = {name: bool(c["passed"]) for name, c in (t.outcome.get("components") or {}).items()
             if isinstance(c, dict) and c.get("passed") is not None}  # fmt: skip
    ft = (t.outcome.get("labels") or {}).get("failure_type")
    unit = "session" if (t.meta or {}).get("unit") == "session" else "trace"
    return Observation(_when(t), unit, bool(t.outcome["passed"]), ft if isinstance(ft, str) else None, comps)


def _text_of(inputs: Any) -> str:
    v = plain(inputs)
    if isinstance(v, str):
        return v
    if isinstance(v, dict):
        return "\n".join(x for x in v.values() if isinstance(x, str)) or json.dumps(v, default=str)
    return json.dumps(v, default=str)


class Monitor:
    def __init__(
        self,
        settings,
        project: Callable[[], Any] | Any | None = None,
        llm=None,
        policy: MonitorPolicy | None = None,
        judge=None,
        component_judges: dict | None = None,
        session_judge=None,
        on_event: Callable[[dict], None] | None = None,
        webhook: str | None = None,
        clock: Callable[[], float] = time.time,
        should_stop: Callable[[], bool] | None = None,
    ):
        """`project` is a fiden Project or a function returning one (its scorer is the run judge and its
        test split the coverage check's reference); `judge` replaces its scorer (a monitoring-only setup);
        `llm` sorts failures into types (without one they keep their mechanical signatures);
        `component_judges` maps a component to its scorer (`fiden.components.component_judge`),
        `session_judge` is a `fiden.judge.session.SessionJudge`. For `fiden worker`, `should_stop()` says
        the job's lease is gone: checked before each judge call and between steps, the run then raises
        `fiden.loop.LeaseLost`."""
        self.s = settings
        self._project = project
        self.llm = llm
        self.policy = policy or MonitorPolicy()
        self.judge = judge
        self.component_judges = dict(component_judges or {})
        self.session_judge = session_judge
        self.on_event, self.webhook, self.clock = on_event, webhook, clock
        self.dir = Path(settings.workdir) / "monitor"
        self.state_path = self.dir / "state.json"
        self.events_path = self.dir / "events.jsonl"
        self.store_path = store_path(settings)
        self.plan_path = Path(settings.workdir) / "label_plan.json"
        self.should_stop = should_stop
        self._pending: MonitorState | None = None  # a run's state, held until `commit` (commit=False)

    # -- events ------------------------------------------------------------------------------------
    def emit(self, kind: str, message: str, /, **data: Any) -> dict:
        ev = {"at": self.clock(), "kind": kind, "message": message, "data": data}
        jsonl.append(self.events_path, ev)
        if self.on_event is not None:
            with contextlib.suppress(Exception):
                self.on_event(ev)
        if self.webhook and kind in ALERT_KINDS:
            with contextlib.suppress(Exception):
                req = urllib.request.Request(self.webhook, json.dumps({"text": f"fiden: {message}"}).encode(),  # noqa: S310 - safe_urlopen refuses every scheme but http(s)
                                             {"Content-Type": "application/json"})  # fmt: skip
                safe_urlopen(req, timeout=10).close()
        return ev

    def events(self, n: int = 50) -> list[dict]:
        out = []
        for line in jsonl.lines(self.events_path):
            with contextlib.suppress(json.JSONDecodeError):
                out.append(json.loads(line))
        return out[-n:]

    def project(self):
        p = self._project
        return p() if callable(p) and not hasattr(p, "cases") else p

    # -- the store ---------------------------------------------------------------------------------
    def stored(self) -> list[Trace]:
        return TraceStore(self.store_path).load() if self.store_path.exists() else []

    # -- 2. the day's rate and budget ----------------------------------------------------------------
    def _day(self, state: MonitorState) -> dict:
        today = _utc_date(self.clock())
        if state.day.get("date") == today:
            return state.day
        prev = state.day
        if prev.get("date"):
            state.volume[prev["date"]] = int(prev.get("seen", 0))
            state.volume = dict(sorted(state.volume.items())[-14:])
        rate, why = self.policy.sample_rate, None
        budget = self.policy.daily_budget
        if budget is not None and prev.get("seen"):
            per = (
                (prev.get("calls", 0) / prev["scored"])
                if prev.get("scored")
                else 1 + len(self.component_judges)
            )
            expect = prev["seen"] * rate * max(per, 1.0)
            if expect > budget:
                rate = max(0.0, budget / (prev["seen"] * max(per, 1.0)))
                why = f"lowered from {self.policy.sample_rate:.1%} so {budget} judge calls last the day"
        state.day = {"date": today, "rate": rate, "rate_note": why, "calls": 0, "seen": 0, "sampled": 0, "scored": 0,
                     "reused": 0, "skipped_budget": 0, "exhausted_at": None}  # fmt: skip
        return state.day

    def _affordable(self, day: dict, calls: int) -> bool:
        b = self.policy.daily_budget
        return b is None or day["calls"] + calls <= b

    # -- 4. scoring --------------------------------------------------------------------------------
    def _scorer(self, project):
        if self.judge is not None:
            return self.judge
        return getattr(project, "scorer", None) if project is not None else None

    def _component_verdicts(self, t: Trace, day: dict) -> dict:
        from fiden.tracing.recorder import component_spans

        out: dict[str, dict] = {}
        inputs = plain(t.inputs)
        for name, judge in self.component_judges.items():
            spans = component_spans(t, name)[: max(0, self.policy.component_calls)]
            calls = []
            for k, _ in enumerate(spans):
                case = Case(f"{t.trace_id}:{name}:{k}", inputs if isinstance(inputs, dict) else {"input": inputs},
                            None, [], {"component": {"name": name, "call": k}})  # fmt: skip
                try:
                    s = as_score(judge(case, None, t))
                except Exception as exc:
                    if unavailable_cause(exc) is not None:
                        raise
                    continue
                day["calls"] += 1
                calls.append({"passed": s.passed, "detail": (s.detail or "")[:300]})
            if calls:
                out[name] = {"passed": all(c["passed"] for c in calls), "calls": calls}
        return out

    def _score(self, t: Trace, scorer, day: dict, seen: dict[str, dict]) -> Trace | None:
        """A scored copy of `t`, or None when it could not be scored."""
        copy = Trace.from_dict(t.to_dict())
        key = content_key(t)
        reused = False
        if key in seen:
            copy.outcome = json.loads(json.dumps(seen[key]))
            reused = True
            day["reused"] += 1
        elif t.error:
            copy.outcome = {"score": 0.0, "passed": False, "detail": f"crashed: {t.error[:300]}",
                            "labels": {"failure": "crashed"}}  # fmt: skip
        else:
            inputs = plain(t.inputs)
            case = Case(t.case_id or t.trace_id, inputs if isinstance(inputs, dict) else {"input": inputs})
            try:
                s = as_score(scorer(case, plain(t.output), t))
            except Exception as exc:
                if unavailable_cause(exc) is not None:
                    raise
                return None  # a run the judge cannot grade: left unscored
            day["calls"] += 1
            copy.outcome = {"score": s.value, "passed": s.passed, "detail": s.detail,
                            **({"labels": dict(s.labels)} if s.labels else {})}  # fmt: skip
            if self.component_judges:
                comps = self._component_verdicts(t, day)
                if comps:
                    copy.outcome["components"] = comps
            seen[key] = copy.outcome
        copy.meta = {**(copy.meta or {}), "sample_reason": "random",
                     "monitor": {"sampled": "random", "rate": round(day["rate"], 6), "day": day["date"],
                                 "reused": reused, "scored_at": round(self.clock(), 3), "content": key}}  # fmt: skip
        return copy

    # -- the run -----------------------------------------------------------------------------------
    def _check(self, where: str) -> None:
        if self.should_stop is not None and self.should_stop():
            raise LeaseLost(f"the job's lease was lost {where}")

    def commit(self) -> None:
        """Save the state a `run(commit=False)` held back: the traffic it read counts as read."""
        if self._pending is not None:
            self._pending.save(self.state_path)
            self._pending = None

    def run(self, rebaseline: bool = False, commit: bool = True) -> dict:
        """One monitoring run; returns its report. With `commit=False` (fiden worker), the read position
        in the trace file advances only on `commit()`, once the report has reached the server, so a
        report that never arrived is made again from the same traffic. What the judges spent and what
        they scored (the store, the failure types, the epoch) is saved at once: traffic read again is
        not judged again, and not counted twice in the day's volume."""
        self._pending = None
        state = MonitorState.load(self.state_path)
        start = (state.offset, state.file_id, dict(state.day))
        scored: list[Trace] = []

        def unread() -> MonitorState:  # the run's state, the traffic it read not counted as read yet
            held = MonitorState(**asdict(state))
            held.offset, held.file_id = start[0], start[1]
            before = start[2] if start[2].get("date") == held.day.get("date") else {}  # a new day: none yet
            for k in ("seen", "sampled", "skipped_budget"):  # the day's traffic counts, as before the run
                if k in held.day:
                    held.day[k] = before.get(k, 0)
            return held

        try:
            report = self._run(state, rebaseline, scored)
        except LeaseLost:
            TraceStore(self.store_path).save_all([t for t in scored if t.trace_id not in self._saved])
            unread().save(self.state_path)  # what the judges spent stays spent
            raise
        if commit:
            state.save(self.state_path)
        else:
            unread().save(self.state_path)
            self._pending = state
        return report

    def _run(self, state: MonitorState, rebaseline: bool, scored: list[Trace]) -> dict:
        started = self.clock()
        report: dict[str, Any] = {"kind": "monitor", "project": None, "traces_new": 0}
        stopped: list[str] = []
        self._saved: set[str] = set()

        def guard(step: str, fn: Callable[[], Any]) -> Any:
            if stopped:
                return None
            self._check(f"before {step}")
            try:
                return fn()
            except LeaseLost:
                raise
            except Exception as exc:
                cause = unavailable_cause(exc)
                if cause is not None:
                    stopped.append(step)
                    self.emit("budget_stopped", f"Stopped at {step}: {cause}. The rest waits for the next run.",
                              step=step)  # fmt: skip
                else:
                    self.emit("error", f"{step} failed: {type(exc).__name__}: {exc}"[:500], step=step)
                return None

        project = guard("loading the project", self.project) if self._project is not None else None
        report["project"] = (getattr(project, "name", None) or getattr(self.s, "name", None)
                             or getattr(self.s, "project", None))  # fmt: skip
        new, state.offset, state.file_id = read_new(self.s.traces, state.offset, state.file_id)
        report["traces_new"] = len(new)
        stored = self.stored()
        ids = {t.trace_id for t in stored}
        seen = {}
        for t in stored:
            k = ((t.meta or {}).get("monitor") or {}).get("content")
            if k and t.outcome.get("passed") is not None and (t.meta or {}).get("unit") != "session":
                seen[k] = t.outcome
        day = self._day(state)
        calls0 = day["calls"]
        scorer = self._scorer(project)
        counts = {"duplicates": 0, "cancelled": 0, "not_sampled": 0, "unscorable": 0}
        exhausted_now = False

        def score_all() -> None:
            nonlocal exhausted_now
            for t in new:
                day["seen"] += 1
                state.traffic_at = max(state.traffic_at, _when(t))
                sid = session_of(t)
                if sid is not None and self.session_judge is not None and sid not in state.judged_sessions:
                    p = state.pending.setdefault(sid, {"turns": [], "last": 0.0})
                    if t.trace_id not in p["turns"]:
                        p["turns"].append(t.trace_id)
                    p["last"] = max(p["last"], _when(t))
                if t.trace_id in ids:
                    counts["duplicates"] += 1
                    continue
                if cancelled(t):
                    counts["cancelled"] += 1
                    continue
                if scorer is None or not sampled(t.trace_id, day["rate"]):
                    counts["not_sampled"] += 1
                    continue
                day["sampled"] += 1
                need = 0 if content_key(t) in seen or t.error else 1 + len(self.component_judges)
                self._check("while scoring")
                if not self._affordable(day, need):
                    day["skipped_budget"] += 1
                    if day["exhausted_at"] is None:
                        day["exhausted_at"] = _when(t) or self.clock()
                        exhausted_now = True
                    continue
                got = self._score(t, scorer, day, seen)
                if got is None:
                    counts["unscorable"] += 1
                    continue
                ids.add(t.trace_id)
                day["scored"] += 1
                scored.append(got)

        guard("scoring", score_all)
        if exhausted_now:
            self.emit("budget_exhausted", f"The daily budget of {self.policy.daily_budget} judge calls ran out; "
                      "the rest of today's traffic is not sampled (today's rates cover the traffic before then)",
                      budget=self.policy.daily_budget, at=day["exhausted_at"])  # fmt: skip

        # 5. failure types
        failed = [t for t in scored if t.outcome.get("passed") is False]
        typer = FailureTypes(state.types, self.llm)
        types = guard("sorting failures", lambda: typer.classify(failed)) or {}
        for t in failed:
            key = types.get(t.trace_id)
            if key:
                t.outcome.setdefault("labels", {})["failure_type"] = key
        # 6. the store (whatever was scored is kept, even if a later step stopped)
        TraceStore(self.store_path).save_all(scored)
        self._saved = {t.trace_id for t in scored}
        stored += scored

        # 4b. sessions that finished
        sessions = (
            guard("judging sessions", lambda: self._sessions(state, day, typer, stored))
            if self.session_judge
            else None
        )

        report["scoring"] = {
            "rate": round(day["rate"], 6), "rate_note": day.get("rate_note"), "seen": len(new),
            "sampled_today": day["sampled"], "scored": len(scored), "reused": sum(
                ((t.meta.get("monitor") or {}).get("reused") is True) for t in scored),
            **counts, "budget": {"daily": self.policy.daily_budget, "used_today": day["calls"],
                                 "skipped_today": day["skipped_budget"], "exhausted_at": day["exhausted_at"]},
        }  # fmt: skip
        report["sessions"] = sessions

        # 7. drift
        obs = [o for t in stored if (o := observation(t)) is not None]
        report.update(guard("testing for drift", lambda: self._drift(state, obs, rebaseline)) or {})
        # 8. failure types missing from the test set
        report["clusters"] = (
            guard("checking the test set", lambda: self._clusters(state, stored, project)) or []
        )
        # 9. the annotation queue
        report["queue"] = guard(
            "filling the annotation queue", lambda: self._queue(state, stored, report["clusters"])
        )

        self._check("before reporting")
        state.runs += 1
        state.last_run = self.clock()
        report["period"] = ({"start": round(min(_when(t) for t in new), 3), "end": round(max(_when(t) for t in new), 3)}
                            if new else None)  # fmt: skip
        report["duration_s"] = round(self.clock() - started, 2)
        report["cost"] = {"judge_calls": day["calls"] - calls0}
        history.record(self.s.workdir, "monitor", traces_new=len(new), scored=len(scored),
                       alarms=[a["key"] for a in report.get("alarms") or []])  # fmt: skip
        return report

    # -- 4b. sessions ------------------------------------------------------------------------------
    def _sessions(self, state: MonitorState, day: dict, typer: FailureTypes, stored: list[Trace]) -> dict:
        idle = self.policy.session_idle_minutes * 60
        done = [sid for sid, p in state.pending.items() if state.traffic_at - p["last"] >= idle]
        index = TraceIndex(self.s.traces) if self.s.traces else None
        judged = skipped = 0
        units: list[Trace] = []
        for sid in done:
            p = state.pending.pop(sid)
            if not sampled(f"session:{sid}", day["rate"]):
                state.judged_sessions[sid] = "not sampled"
                continue
            turns = [t for tid in p["turns"] if index is not None and (t := index.get(tid)) is not None]
            turns = group_sessions(turns).get(sid) or turns
            if not turns:
                continue
            if self.should_stop is not None and self.should_stop():
                state.pending[sid] = p  # judged by the next run
                TraceStore(self.store_path).save_all(units)  # what was judged is kept: it was paid for
                self._check("while judging sessions")
            if not self._affordable(day, 1):
                state.pending[sid] = p  # waits for tomorrow's budget
                skipped += 1
                continue
            s = as_score(self.session_judge.grade(sid, turns))
            day["calls"] += 1
            unit = session_trace(sid, turns)
            unit.outcome = {"score": s.value, "passed": s.passed, "detail": s.detail,
                            **({"labels": dict(s.labels)} if s.labels else {})}  # fmt: skip
            unit.meta["sample_reason"] = "random"
            unit.meta["monitor"] = {"sampled": "random", "rate": round(day["rate"], 6), "day": day["date"],
                                    "reused": False, "scored_at": round(self.clock(), 3)}  # fmt: skip
            state.judged_sessions[sid] = turns_key(turns)
            units.append(unit)
            judged += 1
        failed = [u for u in units if u.outcome.get("passed") is False]
        for tid, key in typer.classify(failed).items():
            for u in failed:
                if u.trace_id == tid:
                    u.outcome.setdefault("labels", {})["failure_type"] = key
        TraceStore(self.store_path).save_all(units)
        stored += units
        # bounded: sessions idle for longer than the horizon are forgotten
        horizon = self.policy.horizon_days * DAY
        state.pending = {k: v for k, v in state.pending.items() if state.traffic_at - v["last"] < horizon}
        if len(state.judged_sessions) > 50_000:
            state.judged_sessions = dict(list(state.judged_sessions.items())[-25_000:])
        return {"judged": judged, "pending": len(state.pending), "waiting_for_budget": skipped}

    # -- 7. drift ----------------------------------------------------------------------------------
    def _drift(self, state: MonitorState, obs: list[Observation], rebaseline: bool) -> dict:
        pol = self.policy.drift
        now = max([o.at for o in obs], default=0.0)
        comps = list(self.component_judges) or list(self.policy.components)
        sessions = self.session_judge is not None
        ep = state.epoch
        if ep is not None and (rebaseline or now - float(ep["start"]) >= pol.epoch_days * DAY):
            keep = ep["reference"] if (ep.get("alarms") and not rebaseline) else None
            reason = (
                "rebaseline"
                if rebaseline
                else "rolled" + (" (reference kept: an alarm is open)" if keep else "")
            )
            nxt = new_epoch(obs, now, pol, comps, sessions, int(ep["number"]) + 1, reason, keep)
            if nxt is not None:
                if keep:
                    nxt["carried_alarms"] = sorted(ep["alarms"])
                ep = nxt
                self.emit(
                    "epoch_started", f"Drift epoch {ep['number']} started ({reason})", number=ep["number"]
                )
        if ep is None:
            ep = new_epoch(obs, now, pol, comps, sessions)
            if ep is not None:
                self.emit("epoch_started", "Drift monitoring started: the reference window is frozen",
                          number=1, runs=ep["reference"]["counts"]["pass_rate"][1])  # fmt: skip
        state.epoch = ep
        if ep is None:
            have = sum(o.unit == "trace" for o in obs)
            return {"epoch": None, "drift": [], "alarms": [], "open_alarms": [],
                    "drift_note": f"collecting the reference window: {have} of {pol.min_samples} scored runs"}  # fmt: skip
        labels = {k: v.get("label") or k for k, v in state.types.items()}
        comparisons = evaluate(ep, obs, pol, labels)
        new_alarms = []
        for c in comparisons:
            if c.status == "alarm" and c.key not in ep["alarms"]:
                ep["alarms"][c.key] = {"at": round(now, 3), "delta": c.delta, "delta_ci": list(c.delta_ci),
                                       "label": c.label, "kind": c.kind}  # fmt: skip
                new_alarms.append(c)
                verb = "fell" if c.bad == "down" else "rose"
                self.emit("drift_alarm", f"Drift: {c.label} {verb} from {c.ref_rate:.1%} to {c.rate:.1%} "
                          f"({c.delta * 100:+.1f} pts, anytime-valid {_level(c.ci_level)} interval "
                          f"[{c.delta_ci[0] * 100:+.1f}, {c.delta_ci[1] * 100:+.1f}]; {c.n} runs vs {c.ref_n})",
                          **c.to_dict())  # fmt: skip
            if c.status == "improved" and c.key not in ep.setdefault("improved", {}):
                ep["improved"][c.key] = {"at": round(now, 3), "delta": c.delta}
        order = {"alarm": 0, "watch": 1, "improved": 2, "ok": 3, "insufficient": 4}
        head = [c for c in comparisons if c.kind != "failure_type"]
        tail = sorted(
            (c for c in comparisons if c.kind == "failure_type"), key=lambda c: (order[c.status], -c.x)
        )
        shown = head + tail[:30]
        current = {c.key: c for c in comparisons}
        ref_runs = ep["reference"]["counts"].get("pass_rate", [0, 0])[1]
        return {
            "epoch": {"number": ep["number"], "start": ep["start"], "reason": ep["reason"], "alpha": ep["alpha"],
                      "reference": {"from": ep["reference"]["from"], "to": ep["reference"]["to"], "runs": ref_runs},
                      "min_samples": pol.min_samples, "min_effect": pol.min_effect,
                      "carried_alarms": ep.get("carried_alarms") or []},
            "drift": [c.to_dict() for c in shown],
            "alarms": [c.to_dict() for c in new_alarms],
            # each open alarm as it stands now (with when it was raised), or as raised if no longer tested
            "open_alarms": [now_.to_dict() | {"raised_at": v["at"]} if (now_ := current.get(k)) else {"key": k, **v}
                            for k, v in ep["alarms"].items()],
        }  # fmt: skip

    # -- 8. failure types the test set misses ------------------------------------------------------
    def _clusters(self, state: MonitorState, stored: list[Trace], project) -> list[dict]:
        ep = state.epoch
        if ep is None:
            return []
        start = float(ep["start"])
        recent = [
            t
            for t in stored
            if _when(t) > start and observation(t) is not None and (t.meta or {}).get("unit") != "session"
        ]
        by: dict[str, list[Trace]] = {}
        for t in recent:
            ft = (t.outcome.get("labels") or {}).get("failure_type")
            if t.outcome.get("passed") is False and isinstance(ft, str):
                by.setdefault(ft, []).append(t)
        ref = ep["reference"]["counts"]
        test_texts: dict[str, str] = {}
        other_texts: dict[str, str] = {}
        drafted: dict[str, str] = {}
        if project is not None:
            from fiden.evals.cases import case_text

            try:
                splits = project.splits()
                test_texts = {c.id: case_text(c) for c in splits.test}
                other_texts = {c.id: case_text(c) for c in [*splits.train, *splits.val]}
            except Exception:  # noqa: BLE001 - a project that cannot split still gets the other checks
                test_texts = {}
        if getattr(self.s, "tests", None) and Path(self.s.tests).exists():
            from fiden.groundtruth import ExpectationStore

            for e in ExpectationStore(self.s.tests).load().values():
                if e.source_trace and e.status != "rejected":
                    drafted[e.source_trace] = e.status
        out = []
        for key, runs in sorted(by.items(), key=lambda kv: -len(kv[1])):
            if len(runs) < self.policy.min_failures:
                continue
            info = state.types.get(key, {})
            in_ref = int((ref.get(f"failure:{key}") or [0])[0])
            texts = [_text_of(t.inputs) for t in runs[:20]]

            case, sim = _nearest(texts, test_texts) if test_texts else (None, 0.0)
            covered_test = None if not test_texts else sim >= self.policy.coverage_similarity
            elsewhere = None
            if covered_test is False and other_texts:
                oc, osim = _nearest(texts, other_texts)
                elsewhere = oc if osim >= self.policy.coverage_similarity else None
            n_drafted = sum(1 for t in runs if t.trace_id in drafted)
            alarm = f"failure:{key}" in (ep.get("alarms") or {})
            flags = []
            if not in_ref:
                flags.append("new in production")
            if alarm:
                flags.append("drifting")
            if covered_test is False and not n_drafted:
                flags.append("not in the test set")
            item = {"key": key, "label": info.get("label") or key, "description": info.get("description") or "",
                    "count": len(runs), "rate": round(len(runs) / max(1, len([t for t in recent])), 5),
                    "in_reference": in_ref, "covered": {"test": covered_test, "nearest_case": case,
                                                         "similarity": round(sim, 3), "other_split_case": elsewhere,
                                                         "drafted": n_drafted},
                    "flags": flags, "suggestion": None}  # fmt: skip
            if "not in the test set" in flags:
                path = self.dir / "suggested" / f"{_slug(key)}.jsonl"
                path.parent.mkdir(parents=True, exist_ok=True)
                tmp = path.with_suffix(".tmp")
                tmp.write_text("".join(json.dumps(t.to_dict(), default=str) + "\n" for t in runs[:20]))
                tmp.replace(path)
                # what leaves the machine: a path relative to the project, never one under a home directory
                shown = _relative(path, getattr(self.s, "root", None))
                item["suggestion"] = (f"Add {min(20, len(runs))} of its runs as test cases: fiden tests draft --traces "
                                      f"{shown} --failed, then confirm them in fiden review")  # fmt: skip
                item["suggested_file"] = str(path)
                flagged = state.types.setdefault(key, {}).setdefault("flagged_epochs", [])
                if ep["number"] not in flagged:  # once per epoch
                    flagged.append(ep["number"])
                    self.emit("new_failure_cluster", f"Failure type in production but not in the test set: "
                              f"{item['label']} ({len(runs)} runs this epoch). {item['suggestion']}",
                              key=key, label=item["label"], count=len(runs), flags=flags)  # fmt: skip
            out.append(item)
        return out

    # -- 9. the annotation queue -------------------------------------------------------------------
    def _queue(self, state: MonitorState, stored: list[Trace], clusters: list[dict]) -> dict:
        from fiden.judge import LabelStore
        from fiden.judge.queue import QueuePolicy, build_queue, queue_view
        from fiden.judge.triage import Plan

        labels = (
            LabelStore(self.s.labels).load()
            if getattr(self.s, "labels", None) and Path(self.s.labels).exists()
            else {}
        )
        plan = Plan.load(self.plan_path)
        flagged = {c["key"]: ", ".join(c["flags"]) for c in clusters if c["flags"]}
        rebuild = plan is None
        if plan is not None and plan.kind == "queue":
            done = sum(1 for i in plan.items if i.key in labels)
            # rebuilt when mostly labeled, or when a failure type was flagged since it was built (a new
            # cluster's outputs are what most needs a person)
            rebuild = (not plan.items or done >= self.policy.rebuild_queue_at * len(plan.items)
                       or bool(set(flagged) - set(state.queued_flags)))  # fmt: skip
        if rebuild:
            horizon = max([_when(t) for t in stored], default=0.0) - self.policy.horizon_days * DAY
            pool = [t for t in stored if _when(t) >= horizon and observation(t) is not None]
            state.queued_flags = sorted(flagged)
            new = build_queue(pool, labels, flagged, QueuePolicy(n=self.policy.queue_size,
                                                                 random_share=self.policy.random_share), history=stored)  # fmt: skip
            if new.items:
                new.save(self.plan_path)
                plan = new
        if plan is None:
            return {
                "kind": None,
                "queue": 0,
                "labeled": 0,
                "target": 0,
                "strata": {},
                "random_waiting": 0,
                "items": [],
            }
        view = queue_view(plan, labels)
        view["rebuilt"] = bool(rebuild and plan.kind == "queue")
        view["items"] = [{"key": i.key, "trace_id": i.trace_id, "stratum": i.stratum, "random": i.random,
                          "reasons": list(i.reasons), "unit": i.unit} for i in plan.items if i.key not in labels]  # fmt: skip
        return view


def _relative(path: Path, root: Path | str | None) -> str:
    try:
        return str(Path(path).resolve().relative_to(Path(root or Path.cwd()).resolve()))
    except ValueError:
        return str(path)


def _nearest(texts: list[str], cases: dict[str, str]) -> tuple[str | None, float]:
    """The case most similar to any of `texts`, and that similarity."""
    best, sim = None, 0.0
    for cid, ct in cases.items():
        for tx in texts:
            v = similarity(tx, ct)
            if v > sim:
                best, sim = cid, v
    return best, sim


def item_view(t: Trace, redact_keys: tuple[str, ...] = (), limit: int = 4000) -> dict:
    """A queued output as a person reads it (never the judge's verdict): the request, the reply, the tool
    calls, and for a session every turn."""
    from fiden.groundtruth import redact
    from fiden.judge.session import said

    def cut(v: Any, n: int) -> str:
        text = v if isinstance(v, str) else json.dumps(v, indent=1, default=str, ensure_ascii=False)
        return text if len(text) <= n else text[:n] + f" … [{len(text) - n} more characters]"

    if (t.meta or {}).get("unit") == "session":
        turns = [{"user": cut(r.get("user"), limit // 2), "agent": cut(r.get("agent"), limit // 2)}
                 for r in (plain(t.output) or [])[:20] if isinstance(r, dict)]  # fmt: skip
        return {"unit": "session", "title": cut(_text_of(t.inputs), 160), "turns": turns}
    steps = []
    for s in t.spans:
        if s.kind in ("tool", "retriever"):
            steps.append({"name": s.name, "input": cut(plain(s.inputs), 600),
                          "output": cut(f"ERROR {s.error}" if s.error else plain(s.output), 900)})  # fmt: skip
        if len(steps) >= 12:
            break
    # a turn that is one message (a dict with one text field) reads as that message, as the user sent it
    return {"unit": "trace", "title": cut(_text_of(t.inputs), 160), "input": said(t.inputs, limit),
            "output": said(redact(plain(t.output), redact_keys), limit), "error": t.error, "steps": steps}  # fmt: skip


def rate_text(x: float | None) -> str:
    return "n/a" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:.1%}"


def queued_traces(settings) -> dict[str, Trace]:
    """The traces the annotation queue points at, by trace id: the monitor's scored copies, else the raw
    production traces."""
    from fiden.judge.triage import Plan

    plan = Plan.load(Path(settings.workdir) / "label_plan.json")
    if plan is None:
        return {}
    want = {i.trace_id for i in plan.items}
    path = store_path(settings)
    out = {t.trace_id: t for t in (TraceStore(path).load() if path.exists() else []) if t.trace_id in want}
    if getattr(settings, "traces", None) and Path(settings.traces).exists():
        raw = TraceIndex(Path(settings.traces))
        for tid in want - set(out):
            if (t := raw.get(tid)) is not None:
                out[tid] = t
    return out


def apply_labels(settings, labels: list[dict]) -> list[str]:
    """Store labels people gave elsewhere (fiden cloud's annotation queue): each names a queued output by
    its key. Written to the label store as if given in `fiden review`, as a random-sample label when the
    output was in the queue's random slice. Returns the ids of the labels stored; a label whose output is
    no longer queued here is skipped."""
    from fiden.judge import Label, LabelStore
    from fiden.judge.triage import Plan

    plan = Plan.load(Path(settings.workdir) / "label_plan.json")
    if plan is None:
        return []
    by_key = {i.key: i for i in plan.items}
    traces = queued_traces(settings)
    store = LabelStore(settings.labels)
    done = []
    for lab in labels:
        item = by_key.get(str(lab.get("key")))
        t = traces.get(item.trace_id) if item is not None else None
        if t is None or not isinstance(lab.get("passed"), bool):
            continue
        at = lab.get("at")
        store.add(Label(t.case_id or t.trace_id, t.output, lab["passed"], by=str(lab.get("by") or "cloud")[:120],
                        sampled=item.sampled(), note=str(lab.get("note") or "")[:2000],
                        at=float(at) if isinstance(at, int | float) and not isinstance(at, bool) else time.time()))  # fmt: skip
        done.append(str(lab.get("id")))
    return done
