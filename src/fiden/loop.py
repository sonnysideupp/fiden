"""`fiden loop`: the improvement loop, running on its own next to a production agent.

Each tick:
1. reads the traces that arrived since the last tick (the collector or an import keeps appending);
2. scores a sample of the unscored ones with the project's scorer (usually an `llm_judge`);
3. sorts failures into failure types: crashes and tool errors by their mechanical signature, judged
   failures (free-text reasons) by asking a model to place each in a known type or name a new one;
4. tracks each type over a rolling window and reports the ones that are new or growing;
5. drafts expected outcomes for those failures and leaves them for people to confirm (`fiden review`);
6. once enough tests have been confirmed since the last search, runs the optimizer, whose gate
   decides on cases it never saw;
7. ships an accepted change as a pull request (or a local branch), and then waits: no new search
   while a shipped change is open, and it notices when that change is merged or closed.

Nothing reaches production without two human steps: confirming tests and merging the change.
State lives in `<workdir>/loop/` (state.json, events.jsonl), so a tick can be run by cron, by
`fiden loop --every`, or by `fiden worker` for fiden cloud, and pick up where the last one stopped.
A budget that runs out stops the tick cleanly; the rest waits for the next one."""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import re
import time
import urllib.request
from collections import Counter
from collections.abc import Callable
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any

from fiden import history, jsonl, monitor
from fiden.behavior import text as behavior_text
from fiden.behavior import with_brief
from fiden.cluster import signature
from fiden.errors import Unavailable, unavailable_cause
from fiden.evals.cases import Case
from fiden.evals.scoring import as_score
from fiden.llm import ChatModel, extract_json
from fiden.tracing.codec import plain
from fiden.tracing.http_api import safe_urlopen
from fiden.tracing.span import Trace
from fiden.tracing.store import TraceStore


class LeaseLost(Exception):  # noqa: N818 - a state, not a failure of fiden's
    """The job this tick runs for is no longer this worker's (fiden cloud gave it to another, or it
    was cancelled): stop at the next step, ship nothing, and keep nothing but a change already shipped."""


ALERT_KINDS = {"new_failure_type", "growing_failure_type", "change_shipped", "change_rejected", "error"}


@dataclass
class LoopPolicy:
    window: int = 500  # recent traces the failure types and pass rate are computed over
    min_cases: int = 5  # failures of a type before it is reported and drafted for
    growth: float = 1.5  # a type whose rate grew this many times since it was reported is reported again
    judge_sample: float = 0.2  # share of unscored new traces scored with the project's scorer
    draft_per_tick: int = 20  # expected outcomes drafted per tick, at most
    min_confirmed: int = 10  # tests confirmed since the last search before a new search
    rounds: int = 3  # optimizer rounds per search
    max_runs: int | None = None  # agent runs per search (the gate's are reserved)

    def updated(self, params: dict | None) -> LoopPolicy:
        known = {f.name for f in fields(self)}
        bad = set(params or {}) - known
        if bad:
            raise ValueError(f"unknown loop settings {sorted(bad)}")
        return LoopPolicy(**{**asdict(self), **(params or {})})


@dataclass
class LoopState:
    offset: int = 0  # bytes of the trace file already read
    file_id: list | None = None  # (device, inode) of that file, to notice it was replaced
    window: list = field(default_factory=list)  # [trace_id, status, type key or None]
    types: dict = field(default_factory=dict)  # key -> label, description, first_seen, reported_rate
    confirmed_at_search: int = 0
    change: dict | None = None  # the shipped change waiting to be merged or closed
    notices: list = field(default_factory=list)  # one-time notices already given (e.g. needs_llm)
    ticks: int = 0
    last_tick: float | None = None

    @classmethod
    def load(cls, path: Path) -> LoopState:
        if not path.exists():
            return cls()
        data = json.loads(path.read_text())
        return cls(**{k: v for k, v in data.items() if k in {f.name for f in fields(cls)}})

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(asdict(self), indent=1, default=str))
        tmp.replace(path)


def _slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")[:60] or "failure"


def _sampled(trace_id: str, share: float) -> bool:
    return int(hashlib.sha256(trace_id.encode()).hexdigest()[:8], 16) / 0xFFFFFFFF < share


def _spend(llm) -> tuple[int, float]:
    """Model calls and dollars so far, from the budget wrapper or the adapter's own usage counter."""
    seen = 0
    while llm is not None and seen < 8:
        budget = getattr(llm, "budget", None)
        if budget is not None and hasattr(budget, "calls"):
            return budget.calls, budget.usd
        usage = getattr(llm, "usage", None)
        if isinstance(usage, dict) and "calls" in usage:
            return int(usage["calls"]), float(usage.get("cost_usd") or 0)
        llm, seen = getattr(llm, "inner", None), seen + 1
    return 0, 0.0


def read_new(path, offset: int, file_id: list | None) -> tuple[list[Trace], int, list | None]:
    """Traces appended to the JSONL file at `path` since byte `offset`: (traces, new offset, file id).
    A file that was replaced or truncated is read from the start; a last line still being written is left
    for the next read. Lines that are not traces are skipped."""
    if path is None or not Path(path).exists():
        return [], offset, file_id
    st = os.stat(path)
    fid = [st.st_dev, st.st_ino]
    if file_id != fid or st.st_size < offset:  # replaced or truncated: start over
        offset, file_id = 0, fid
    out = []
    with open(path, "rb") as f:
        f.seek(offset)
        pos = offset
        for line in f:
            if not line.endswith(b"\n"):  # still being written: read it next time
                break
            pos += len(line)
            if line.strip():
                with contextlib.suppress(json.JSONDecodeError, KeyError, TypeError):
                    d = json.loads(line)
                    if isinstance(d, dict) and "trace_id" in d:
                        out.append(Trace.from_dict(d))
    return out, pos, file_id


def _next_line(gate_run, gate_dir) -> str | None:
    """A gate without a verdict: the single cheapest next step (`GateRun.next_step`), for its gate dir."""
    step = getattr(gate_run, "next_step", None)
    if gate_run is None or gate_run.verdict not in ("INSUFFICIENT_EVIDENCE", "INCONCLUSIVE") or not step:
        return None
    return step["line"].replace("{gate}", str(gate_dir))


def _readable(key: str) -> str:
    """A failure signature as a label: the judge's or the trace's own words for a labelled failure."""
    if key.startswith("labelled: "):
        text = key.removeprefix("labelled: ").strip()
        return text[:1].upper() + text[1:] if text else key
    return key


class FailureTypes:
    """A catalog of failure types (`types`: key -> label, description, first_seen, examples, ...), and the
    sorting of failed runs into it: crashes and tool errors by their mechanical signature, judged failures
    (free-text reasons) by asking `llm` to place each in a known type or name a new one. Shared by
    `fiden loop` and `fiden monitor`; the catalog is the caller's to keep."""

    def __init__(self, types: dict, llm: ChatModel | None):
        self.types, self.llm = types, llm

    def _known(self, key: str) -> None:
        self.types.setdefault(key, {"label": _readable(key), "description": "", "first_seen": time.time(),
                                    "reported_rate": None, "examples": []})  # fmt: skip

    def classify(self, failed: list[Trace]) -> dict[str, str]:
        """trace_id -> type key."""
        out: dict[str, str] = {}
        judged: list[Trace] = []
        for t in failed:
            sig = signature(t)
            if sig.startswith("wrong:") and self.llm is not None:
                judged.append(t)
            else:
                out[t.trace_id] = sig
                self._known(sig)
        for i in range(0, len(judged), 20):
            out.update(self.assign(judged[i : i + 20]))
        for t in failed:
            ex = self.types[out[t.trace_id]].setdefault("examples", [])
            if len(ex) < 3:
                ex.append(t.summary(1200))
        return out

    def assign(self, batch: list[Trace]) -> dict[str, str]:
        known = {k: v for k, v in self.types.items() if k.startswith("type:")}
        catalog = "\n".join(f"- {k}: {v['label']}. {v.get('description', '')}" for k, v in known.items())
        runs = "\n\n".join(
            f"## Run {i}\nwhy it failed: {t.outcome.get('detail') or 'wrong output'}\n{t.summary(900)}"
            for i, t in enumerate(batch)
        )
        prompt = (
            "Failed runs of an AI agent, each with the reason it was judged a failure. Put each run in "
            "one failure type: what the agent got wrong (not the symptom), in a few words. Use a known "
            "type when it fits; otherwise name a new one and describe it in one sentence.\n\n"
            f"Known types:\n{catalog or '(none yet)'}\n\n{runs}\n\n"
            'Reply with JSON only: [{"run": 0, "type": "type:<known key>"} or '
            '{"run": 1, "new": "<label>", "description": "<one sentence>"}, ...], one entry per run.'
        )
        try:
            items = extract_json(self.llm.complete([{"role": "user", "content": prompt}]))
        except Unavailable:
            raise
        except (ValueError, RuntimeError):
            items = []
        out: dict[str, str] = {}
        for item in items if isinstance(items, list) else []:
            if not isinstance(item, dict) or not isinstance(item.get("run"), int):
                continue
            i = item["run"]
            if not 0 <= i < len(batch) or batch[i].trace_id in out:
                continue
            key = item.get("type")
            if not (isinstance(key, str) and key in self.types):
                # a new type, or a known-looking key the model made up: either way its name is a label
                label = str(item.get("new") or (key if isinstance(key, str) else "") or "").strip()
                label = label.removeprefix("type:").replace("-", " ").strip()[:80]
                label = label[:1].upper() + label[1:]
                if not label:
                    continue  # nothing to go on: the run keeps its mechanical signature below
                key = f"type:{_slug(label)}"
                self.types.setdefault(key, {"label": label, "description": str(item.get("description") or "")[:300],
                                            "first_seen": time.time(), "reported_rate": None, "examples": []})  # fmt: skip
            out[batch[i].trace_id] = key
        for t in batch:  # anything the model skipped keeps its mechanical signature
            if t.trace_id not in out:
                sig = signature(t)
                out[t.trace_id] = sig
                self._known(sig)
        return out

    def name(self, key: str) -> None:
        """A readable label for a mechanical signature, once, when it is first reported."""
        info = self.types[key]
        if key.startswith("type:") or info.get("named") or self.llm is None:
            return
        prompt = (
            "Failed runs of an AI agent that share one failure signature. Name the underlying failure "
            "type in a few words (what the agent got wrong) and describe it in one sentence.\n"
            f"Signature: {key}\n\n" + "\n\n".join(info.get("examples", [])) +
            '\n\nReply with JSON only: {"label": "...", "description": "..."}'
        )  # fmt: skip
        try:
            got = extract_json(self.llm.complete([{"role": "user", "content": prompt}]))
        except Unavailable:
            raise
        except (ValueError, RuntimeError):
            return
        if isinstance(got, dict) and got.get("label"):
            info["label"], info["description"] = (
                str(got["label"])[:1].upper() + str(got["label"])[1:80],
                str(got.get("description") or "")[:300],
            )
            info["named"] = True


class Loop:
    def __init__(
        self,
        settings,
        project: Callable[[], Any] | Any | None = None,
        llm: ChatModel | None = None,
        policy: LoopPolicy | None = None,
        shipper=None,
        on_event: Callable[[dict], None] | None = None,
        webhook: str | None = None,
        should_stop: Callable[[], bool] | None = None,
        confirm_lease: Callable[[], bool] | None = None,
        gate: dict | None = None,
    ):
        """`project` is a fiden Project or a function returning a fresh one (so tests confirmed
        between ticks are picked up); without it the loop only monitors and drafts.

        For `fiden worker`: `should_stop()` says the job's lease is gone (checked between steps: the
        tick raises LeaseLost); `confirm_lease()` checks it with the server right before shipping
        (a pull request cannot be taken back), and nothing is shipped unless it says True.

        `gate` is the search's gate design (`fiden.evals.design.design_args`); default: `[gate]` in the settings, as `fiden gate` and `fiden optimize` read it. A
        cloud job's params cannot change it: the design is this machine's."""
        from fiden.evals.design import design_args

        self.s = settings
        self.gate = gate if gate is not None else design_args(getattr(settings, "gate", None))
        self._project = project
        self.llm = llm
        self.policy = policy or LoopPolicy()
        self.shipper = shipper
        self.on_event = on_event
        self.webhook = webhook
        self.dir = Path(settings.workdir) / "loop"
        self.state_path = self.dir / "state.json"
        self.events_path = self.dir / "events.jsonl"
        self.should_stop, self.confirm_lease = should_stop, confirm_lease
        self._pending: LoopState | None = None  # a tick's state, held until `commit` (commit=False)

    # -- events ------------------------------------------------------------------------------------
    def emit(self, kind: str, message: str, /, **data: Any) -> dict:
        ev = {"at": time.time(), "kind": kind, "message": message, "data": data}
        jsonl.append(self.events_path, ev)
        if self.on_event is not None:
            with contextlib.suppress(Exception):  # reporting never breaks the loop
                self.on_event(ev)
        if self.webhook and kind in ALERT_KINDS:
            with contextlib.suppress(Exception):
                req = urllib.request.Request(self.webhook, json.dumps({"text": f"fiden: {message}"}).encode(),  # noqa: S310 - safe_urlopen refuses every scheme but http(s)
                                             {"Content-Type": "application/json"})  # fmt: skip
                safe_urlopen(req, timeout=10).close()
        return ev

    def events(self, n: int = 50) -> list[dict]:
        if not self.events_path.exists():
            return []
        out = []
        for line in jsonl.lines(self.events_path):
            with contextlib.suppress(json.JSONDecodeError):
                out.append(json.loads(line))
        return out[-n:]

    def project(self):
        p = self._project
        return p() if callable(p) and not hasattr(p, "cases") else p

    # -- 1. new traces -----------------------------------------------------------------------------
    def _read_new(self, state: LoopState) -> list[Trace]:
        out, state.offset, state.file_id = read_new(self.s.traces, state.offset, state.file_id)
        return out

    # -- 2. scoring --------------------------------------------------------------------------------
    def _score(self, traces: list[Trace], project, scored: list[str] | None = None) -> int:
        """Score a random share of the unscored traces; their ids go in `scored` (a random sample)."""
        scorer = getattr(project, "scorer", None) if project is not None else None
        if scorer is None:
            return 0
        n = 0
        known = self._monitor_verdicts(traces)
        for t in traces:
            if t.outcome.get("passed") is not None or t.error:
                continue
            if (
                t.trace_id in known
            ):  # `fiden monitor` already judged it (a random sample too): not paid for twice
                t.outcome = json.loads(json.dumps(known[t.trace_id], default=str))
                n += 1
                if scored is not None:
                    scored.append(t.trace_id)
                continue
            if not _sampled(t.trace_id, self.policy.judge_sample):
                continue
            inputs = plain(t.inputs)
            case = Case(t.case_id or t.trace_id, inputs if isinstance(inputs, dict) else {"input": inputs})
            try:
                s = as_score(scorer(case, plain(t.output), t))
            except Exception as exc:
                if unavailable_cause(exc) is not None:
                    raise
                continue  # a case the scorer cannot judge (no expected answer, say): left unscored
            t.outcome = {"score": s.value, "passed": s.passed, "detail": s.detail,
                         **({"labels": s.labels} if s.labels else {})}  # fmt: skip
            n += 1
            if scored is not None:
                scored.append(t.trace_id)
        return n

    def _monitor_verdicts(self, traces: list[Trace]) -> dict[str, dict]:
        """The outcomes `fiden monitor` stored for any of these traces, by trace id."""
        from fiden.online import store_path

        path = store_path(self.s)
        want = {t.trace_id for t in traces if t.outcome.get("passed") is None and not t.error}
        if not want or not path.exists():
            return {}
        out = {}
        for t in TraceStore(path):
            if t.trace_id in want and t.outcome.get("passed") is not None:
                out[t.trace_id] = {k: v for k, v in t.outcome.items() if k != "components"}
        return out

    # -- 3. failure types --------------------------------------------------------------------------
    def _classify(self, failed: list[Trace], state: LoopState) -> dict[str, str]:
        """trace_id -> type key."""
        return FailureTypes(state.types, self.llm).classify(failed)

    def _name(self, key: str, state: LoopState) -> None:
        FailureTypes(state.types, self.llm).name(key)

    def _type_stats(self, state: LoopState, recent: list | None = None) -> list[dict]:
        """Counts over the window; status from the latest traffic (`recent`, this run's traces), so a
        type that stopped happening after a fix shows as fading at once, not when the window rolls."""
        scored = [w for w in state.window if w[1] != "unscored"]
        counts = Counter(w[2] for w in state.window if w[1] == "fail" and w[2])
        recent_scored = [w for w in recent or [] if w[1] != "unscored"]
        recent_counts = Counter(w[2] for w in recent_scored if w[1] == "fail" and w[2])
        out = []
        for key, info in state.types.items():
            n = counts.get(key, 0)
            rate = n / len(scored) if scored else 0.0
            now = recent_counts.get(key, 0) / len(recent_scored) if recent_scored else rate
            reported = info.get("reported_rate")
            if reported is None:
                status = "new" if n >= self.policy.min_cases else "steady"
            elif now >= reported * self.policy.growth and n >= self.policy.min_cases:
                status = "growing"
            elif now < reported / self.policy.growth:
                status = "fading"
            else:
                status = "steady"
            out.append({"key": key, "label": info["label"], "description": info.get("description", ""),
                        "count": n, "rate": round(rate, 4), "recent": recent_counts.get(key, 0),
                        "recent_rate": round(now, 4), "status": status})  # fmt: skip
        return sorted(out, key=lambda x: -x["count"])

    # -- the tick ----------------------------------------------------------------------------------
    def _check(self, where: str) -> None:
        if self.should_stop is not None and self.should_stop():
            raise LeaseLost(f"the job's lease was lost {where}")

    def commit(self) -> None:
        """Save the state a `tick(commit=False)` held back: the traces it read count as read."""
        if self._pending is not None:
            self._pending.save(self.state_path)
            self._pending = None

    def tick(self, force_optimize: bool = False, commit: bool = True) -> dict:
        """One run of the loop; returns its report. With `commit=False` (fiden worker), the read
        position in the trace file and the window advance only on `commit()`, once the report has
        reached the server: a report that never arrived is made again from the same traffic. What
        else the tick changed (failure types, a shipped change) is saved at once."""
        loaded = LoopState.load(self.state_path)
        held = (loaded.offset, loaded.file_id, list(loaded.window))
        state = LoopState.load(self.state_path)
        self._pending = None

        def unread() -> LoopState:  # the tick's state, the traffic it read not counted yet
            return LoopState(**{**asdict(state), "offset": held[0], "file_id": held[1], "window": held[2]})

        try:
            report = self._tick(state, force_optimize)
        except LeaseLost:
            if state.change != loaded.change:  # shipped before the lease went: never forget it
                unread().save(self.state_path)
            raise
        if commit:
            state.save(self.state_path)
        else:
            unread().save(self.state_path)
            self._pending = state
        return report

    def _tick(self, state: LoopState, force_optimize: bool) -> dict:
        started = time.time()
        calls0, usd0 = _spend(self.llm)
        report: dict[str, Any] = {"project": None, "traces_new": 0, "scored": 0, "types": [],
                                  "tests": None, "optimize": None, "change": state.change}  # fmt: skip
        stopped = False

        def guard(step: str, fn: Callable[[], Any]) -> Any:
            nonlocal stopped
            if stopped:
                return None
            try:
                return fn()
            except LeaseLost:
                raise
            except Exception as exc:
                cause = unavailable_cause(exc)
                if cause is not None:
                    stopped = True
                    self.emit("budget_stopped", f"Stopped at {step}: {cause}. The rest waits for the next run.",
                              step=step)  # fmt: skip
                else:
                    self.emit("error", f"{step} failed: {type(exc).__name__}: {exc}"[:500], step=step)
                return None

        project = guard("loading the project", self.project) if self._project is not None else None
        report["project"] = (getattr(project, "name", None) or getattr(self.s, "name", None)
                             or getattr(self.s, "project", None))  # fmt: skip

        new = guard("reading traces", lambda: self._read_new(state)) or []
        report["traces_new"] = len(new)
        scored_here: list[str] = []
        report["scored"] = guard("scoring", lambda: self._score(new, project, scored_here)) or 0

        failed = [t for t in new if t.error or t.outcome.get("passed") is False]
        types = guard("sorting failures", lambda: self._classify(failed, state)) or {}
        recent: list = []
        for t in new:
            status = "fail" if t.trace_id in types or t.error or t.outcome.get("passed") is False else (
                "pass" if t.outcome.get("passed") else "unscored")  # fmt: skip
            recent.append([t.trace_id, status, types.get(t.trace_id)])
        state.window = (state.window + recent)[-self.policy.window :]
        self._check("after sorting failures")

        stats = self._type_stats(state, recent)
        active = set()
        for ty in stats:
            if ty["status"] not in ("new", "growing"):
                continue
            active.add(ty["key"])
            guard("naming a failure type", lambda k=ty["key"]: self._name(k, state))
            info = state.types[ty["key"]]
            ty["label"], ty["description"] = info["label"], info.get("description", "")
            verb = "New failure type" if ty["status"] == "new" else "Growing failure type"
            self.emit(f"{ty['status']}_failure_type",
                      f"{verb}: {ty['label']} ({ty['count']} runs, {ty['rate']:.1%} of scored traffic)",
                      key=ty["key"], label=ty["label"], count=ty["count"], rate=ty["rate"])  # fmt: skip
            info["reported_rate"], info["reported_at"] = ty["recent_rate"], time.time()
        report["types"] = [t for t in stats if t["count"] or t["status"] != "steady"]
        for ty in report["types"]:  # kept local unless the project opts in ([worker] examples)
            ty["examples"] = list(state.types.get(ty["key"], {}).get("examples", []))[:2]

        # 5. tests for the failures of new and growing types
        to_draft = (
            [t for t in failed if types.get(t.trace_id) in active] if self.policy.draft_per_tick > 0 else []
        )
        if to_draft:
            guard("drafting tests", lambda: self._draft(to_draft, project, report, state))
            self._check("after drafting tests")
        report["tests"] = self._test_counts(report)

        # 7a. the open change: merged or closed since?
        if state.change and self.shipper is not None:
            guard("checking the shipped change", lambda: self._follow(state))
            report["change"] = state.change

        # 6. a search, when there is enough new ground truth and nothing shipped is waiting
        confirmed = (report["tests"] or {}).get("confirmed", 0)
        need = self.policy.min_confirmed - (confirmed - state.confirmed_at_search)
        waiting = bool(state.change and state.change.get("state") == "open")
        if project is not None and not waiting and (force_optimize or need <= 0):
            report["optimize"] = guard("optimizing", lambda: self._optimize(project, state))
            self._check("after the search")
            # counted even when it failed: a broken search is not retried every tick at full cost
            # (the next one waits for more confirmed tests, or `--optimize-now`)
            state.confirmed_at_search = confirmed
            report["change"] = state.change
        elif need > 0 and to_draft and (report["tests"] or {}).get("draft"):
            self.emit("needs_review", f"{report['tests']['draft']} drafted tests wait for review; "
                      f"{need} more confirmed tests start the next search (fiden review)",
                      draft=report["tests"]["draft"], need=need)  # fmt: skip

        state.ticks += 1
        state.last_tick = time.time()
        scored = [w for w in state.window if w[1] != "unscored"]
        report["window"] = {
            "total": len(state.window),
            "passed": sum(w[1] == "pass" for w in state.window),
            "failed": sum(w[1] == "fail" for w in state.window),
            "unscored": len(state.window) - len(scored),
        }
        # this run's new traffic on its own: after a fix, the window still holds the traffic before it
        report["recent"] = {
            "total": len(recent),
            "passed": sum(w[1] == "pass" for w in recent),
            "failed": sum(w[1] == "fail" for w in recent),
            "unscored": sum(w[1] == "unscored" for w in recent),
        }
        # beside quality: speed, outcomes, usage and how the verdicts were sampled (fiden.monitor)
        report.update(monitor.run_stats(new, scored_here))

        def measure(step: str, fn: Callable[[], Any]) -> Any:  # no model calls: runs even after a budget stop
            try:
                return fn()
            except Exception as exc:
                self.emit("error", f"{step} failed: {type(exc).__name__}: {exc}"[:500], step=step)
                return None

        report["judge"] = measure("checking the judge", lambda: monitor.judge_health(self.s, new, project))
        report["graph"] = measure("mapping the system graph", lambda: self._graph(new, types, state, project))
        report["labeling"] = measure("counting the label queue", lambda: monitor.labeling(self.s))
        report["duration_s"] = round(time.time() - started, 2)
        calls1, usd1 = _spend(self.llm)
        report["cost"] = {"llm_calls": calls1 - calls0, "usd": round(usd1 - usd0, 4),
                          "agent_runs": (report["optimize"] or {}).get("runs", 0)}  # fmt: skip
        history.record(self.s.workdir, "loop", **{k: report[k] for k in ("traces_new", "scored", "window")},
                       types=[{k: t[k] for k in ("key", "label", "count", "rate", "status")} for t in report["types"]],
                       verdict=(report["optimize"] or {}).get("verdict"))  # fmt: skip
        return report

    def _graph(self, traces: list[Trace], types: dict[str, str], state: LoopState, project) -> dict | None:
        """The system graph of this run's new traffic (`fiden.graph`), as the worker may send it: per
        node its traffic, pass rate, latency, tokens, the failure types of the failing runs through it,
        what tunes it and its accepted changes, and blame from the latest `fiden blame` if there is one."""
        from fiden.cluster import Cluster
        from fiden.graph import SystemGraph, summary

        g = SystemGraph.from_traces(traces)
        if not g.nodes:
            return None
        if project is not None:
            g.attach_project(project)
            g.attach_changes(history.load(self.s.workdir), project)
        blamed = Path(self.s.workdir) / "blame.json"
        if blamed.exists():
            from fiden.blame import Blame

            with contextlib.suppress(Exception):  # an unreadable blame file only leaves the badge out
                g.attach_blame(Blame.load(blamed))
                g.attached["blame"]["at"] = blamed.stat().st_mtime
        by_type: dict[str, list[Trace]] = {}
        for t in traces:
            key = types.get(t.trace_id)
            if key:
                by_type.setdefault(key, []).append(t)
        g.attach_clusters([Cluster(k, state.types.get(k, {}).get("label") or k, v, keys=[k])
                           for k, v in by_type.items()])  # fmt: skip
        return summary(g)

    # -- 5. drafting -------------------------------------------------------------------------------
    def _draft(self, traces: list[Trace], project, report: dict, state: LoopState) -> None:
        if self.llm is None:
            if "needs_llm" not in state.notices:  # once, not on every run with new failures
                state.notices.append("needs_llm")
                self.emit(
                    "needs_llm", "Drafting tests needs a model: set [draft] llm in fiden.toml or pass --llm"
                )
            return
        if "needs_llm" in state.notices:
            state.notices.remove("needs_llm")
        from fiden.groundtruth import ExpectationStore, GroundTruthSpec, draft_many

        gt = getattr(project, "groundtruth", None)
        gt = gt if isinstance(gt, GroundTruthSpec) else GroundTruthSpec()
        drafter = gt.drafter(
            self.llm,
            name="loop",
            brief=with_brief(self.s.draft_brief or None, behavior_text(settings=self.s)),
            redact_keys=self.s.redact,
        )
        store = ExpectationStore(self.s.tests)
        errors: list[Exception] = []
        made = draft_many(traces, drafter, store, limit=self.policy.draft_per_tick,
                          on_error=lambda t, e: errors.append(e))  # fmt: skip
        for e in errors:
            if unavailable_cause(e) is not None:
                raise e
        report["drafted_now"] = len(made)
        if made:
            self.emit("drafted_tests", f"Drafted {len(made)} tests from new failures; they wait for review",
                      count=len(made))  # fmt: skip

    def _test_counts(self, report: dict) -> dict | None:
        if self.s.tests is None:
            return None
        from fiden.groundtruth import ExpectationStore

        store = ExpectationStore(self.s.tests)
        return {"draft": len(store.with_status("draft")), "confirmed": len(store.with_status("confirmed")),
                "drafted_now": report.get("drafted_now", 0)}  # fmt: skip

    # -- 6. search and gate ------------------------------------------------------------------------
    def _optimize(self, project, state: LoopState) -> dict:
        from fiden.evals.gate import GatePolicy
        from fiden.optimize import Optimizer, ReflectiveProposer, SweepProposer
        from fiden.ship import write_outputs

        proposers = [SweepProposer()] + ([ReflectiveProposer(self.llm)] if self.llm is not None else [])
        self.emit("optimize_started", f"Searching for a better config ({self.policy.rounds} rounds)")
        opt = Optimizer(project, proposers, rounds=self.policy.rounds, max_runs=self.policy.max_runs,
                        verbose=False, policy=GatePolicy.from_settings(self.s), **self.gate)  # fmt: skip
        rep = opt.run()
        out = self.dir / "candidates" / time.strftime("%Y%m%d-%H%M%S")
        paths = write_outputs(rep, out, opt.gate_run)
        g = rep.gate
        change = {k: v for k, v in rep.best_config.items() if rep.base_config.get(k) != v}
        result = {
            "verdict": g.verdict if g else "NO_CHANGE",
            "base": g.primary.baseline if g else None,
            "candidate": g.primary.candidate if g else None,
            "delta": g.primary.delta if g else None,
            "ci": [g.primary.ci_low, g.primary.ci_high] if g else None,
            "change": change,
            "runs": (rep.cost or {}).get("runs", 0),
            "report": str(paths["report"]),
            "gate_dir": str(out) if "gate" in paths else None,
            "next_step": _next_line(opt.gate_run, out),
        }
        history.record(project.workdir, "optimize", project=project.name, verdict=result["verdict"],
                       base_mean=result["base"], cand_mean=result["candidate"], delta=result["delta"],
                       ci=result["ci"], change=change, cost=rep.cost, report=result["report"], by="loop")  # fmt: skip
        if not change or g is None or g.verdict != "ACCEPTED":
            if not change:
                why = "no candidate beat the current config"
            elif g is None and getattr(project, "sealed", None) is not None:  # the test split is not here
                why = (f"the test split is sealed, so the loop does not gate: fiden gate --candidate "
                       f"{paths['config']} judges it in the sealed gate's own process")  # fmt: skip
            else:
                why = f"the gate said {result['verdict']}"
            self.emit(
                "change_rejected", f"No change shipped: {why}", **{k: result[k] for k in ("verdict", "delta")}
            )
            return result
        self.emit("change_accepted", f"The gate accepted a change: {result['base']:.1%} -> {result['candidate']:.1%} "
                  f"on unseen cases", base=result["base"], candidate=result["candidate"], change=change)  # fmt: skip
        if self.shipper is not None:
            self._check("before shipping")
            if self.confirm_lease is not None and not self.confirm_lease():
                self._check("before shipping")  # the server said it is gone: LeaseLost
                self.emit("error", "Not shipped: the job's lease could not be confirmed with the server "
                          "(the network?), so nothing was shipped", step="shipping")  # fmt: skip
                return result
            shipped = self.shipper.ship(rep, paths)
            state.change = {**shipped, "config": rep.best_config, "at": time.time()}
            where = shipped.get("url") or shipped.get("branch")
            self.emit("change_shipped", f"Opened {where} for review", **shipped)
        return result

    def _follow(self, state: LoopState) -> None:
        now = self.shipper.status(state.change)
        if now == state.change.get("state"):
            return
        state.change["state"] = now
        where = state.change.get("url") or state.change.get("branch")
        if now == "merged":
            self.emit(
                "change_merged", f"{where} was merged", **{k: state.change.get(k) for k in ("url", "branch")}
            )
            state.change = None
        elif now == "closed":
            self.emit("change_closed", f"{where} was closed without merging",
                      **{k: state.change.get(k) for k in ("url", "branch")})  # fmt: skip
            state.change = None
