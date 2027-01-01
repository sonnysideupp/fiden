"""The runs `fiden ui` knows about, and the events that tell open pages what changed.

Runs come from two places. The traces file is read once and then followed as it grows (a run the SDK
or `fiden collect` appends shows up within a second; a file rewritten in place is read again). Live
runs arrive while they happen: fiden's SDK posts each span as it starts and ends (`/v1/live`,
`fiden.tracing.live`), and any OpenTelemetry exporter posts spans as they end (`/v1/traces`). A live
run is kept in memory until the traces file has it.

`Events` fans each change out to the pages that are open (server-sent events). Each event has an id;
a page that reconnects with the last id it saw gets what it missed, or a `reset` when that is no
longer kept.
"""

from __future__ import annotations

import contextlib
import json
import os
import queue
import threading
import time
from collections import OrderedDict, deque
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from fiden.tracing.span import Span, Trace
from fiden.ui.views import Privacy, run_summary, span_view, trace_view

KEEP_EVENTS = 5000  # events kept for pages that reconnect
PAGE_QUEUE = 4000  # events waiting for one slow page; past it the page is told to reload
MAX_LIVE = 300  # live runs kept in memory
MAX_STREAMED = 200_000  # characters of streamed text kept per span


class Events:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._seq = 0
        self._ring: deque[tuple[int, str]] = deque(maxlen=KEEP_EVENTS)
        self._pages: set[queue.Queue] = set()

    @property
    def last(self) -> int:
        return self._seq

    def publish(self, kind: str, data: Any) -> None:
        with self._lock:
            self._seq += 1
            frame = f"id: {self._seq}\nevent: {kind}\ndata: {json.dumps(data, default=str)}\n\n"
            self._ring.append((self._seq, frame))
            for q in list(self._pages):
                try:
                    q.put_nowait(frame)
                except queue.Full:  # a page that stopped reading: it reloads when it reconnects
                    self._pages.discard(q)
                    with contextlib.suppress(queue.Full):
                        q.put_nowait(None)

    def subscribe(self, after: int | None) -> tuple[queue.Queue, list[str]]:
        """A queue of frames from now on, and the frames after `after` it missed (a `reset` frame
        when they are no longer kept)."""
        q: queue.Queue = queue.Queue(PAGE_QUEUE)
        with self._lock:
            missed: list[str] = []
            if after is not None and after < self._seq:
                oldest = self._ring[0][0] if self._ring else self._seq + 1
                if after + 1 < oldest:
                    missed = [f"id: {self._seq}\nevent: reset\ndata: {{}}\n\n"]
                else:
                    missed = [f for i, f in self._ring if i > after]
            self._pages.add(q)
        return q, missed

    def unsubscribe(self, q: queue.Queue) -> None:
        with self._lock:
            self._pages.discard(q)

    def close(self) -> None:
        with self._lock:
            for q in self._pages:
                with contextlib.suppress(queue.Full):
                    q.put_nowait(None)
            self._pages.clear()

    @property
    def pages(self) -> int:
        return len(self._pages)


@dataclass
class Live:
    trace: Trace
    source: str  # sdk | otlp
    done: bool = False
    updated: float = field(default_factory=time.time)
    streamed: dict[str, str] = field(default_factory=dict)  # span id -> text streamed so far


def _trace_from(d: dict) -> Trace:
    """A live run's trace from the head the SDK sent (a name and a start are all it may have)."""
    return Trace.from_dict({"name": "run", **{k: v for k, v in d.items() if k != "spans"}, "spans": []})


class Runs:
    """Stored runs (the traces file) and live ones."""

    def __init__(self, path: Path | None, privacy: Privacy, events: Events,
                 prepare: Callable[[list[Trace]], None] | None = None):  # fmt: skip
        self.path = path
        self.privacy = privacy
        self.events = events
        self.prepare = prepare or (lambda ts: None)  # e.g. pass/fail from a feedback score
        self._lock = threading.RLock()
        self._stamp: tuple | None = None
        self._offset = 0
        self._offsets: dict[str, int] = {}
        self._summaries: OrderedDict[str, dict] = OrderedDict()
        self._live: OrderedDict[str, Live] = OrderedDict()
        self.version = 0  # bumped when the stored runs change (analysis views are recomputed)
        self.bad_lines = 0

    # -- the traces file -----------------------------------------------------------------------------
    def refresh(self) -> bool:
        """Read what was added to the traces file since the last call. True when anything changed."""
        if self.path is None:
            return False
        try:
            st = os.stat(self.path)
        except OSError:
            if self._stamp is not None:
                with self._lock:
                    self._reset_stored()
                self.events.publish("reset", {})
                return True
            return False
        with self._lock:
            ino = (st.st_dev, st.st_ino)
            if self._stamp is not None and (self._stamp[0] != ino or st.st_size < self._offset):
                self._reset_stored()  # replaced or rewritten (a merge refreshing a trace): read it all again
                reset = True
            else:
                reset = False
            if st.st_size == self._offset and not reset:
                self._stamp = (ino, st.st_size)
                return False
            added = self._read_from(self._offset)
            self._stamp = (ino, st.st_size)
            if not added and not reset:
                return False
            self.version += 1
        if reset:
            self.events.publish("reset", {})
        else:
            for s in added:
                self.events.publish("run", s)
        self.events.publish("analysis", {"version": self.version})
        return True

    def _reset_stored(self) -> None:
        self._offset, self._offsets, self._summaries, self._stamp = 0, {}, OrderedDict(), None
        self.version += 1

    def _read_from(self, offset: int) -> list[dict]:
        if self.path is None:
            return []
        added: list[dict] = []
        traces: list[tuple[int, Trace]] = []
        with self.path.open("rb") as f:
            f.seek(offset)
            pos = offset
            for line in f:
                if not line.endswith(b"\n"):  # still being written
                    break
                start, pos = pos, pos + len(line)
                if not line.strip():
                    continue
                try:
                    d = json.loads(line)
                except json.JSONDecodeError:
                    self.bad_lines += 1
                    continue
                if isinstance(d, dict) and "trace_id" in d:
                    try:
                        traces.append((start, Trace.from_dict(d)))
                    except (TypeError, KeyError, ValueError):
                        self.bad_lines += 1
        self._offset = pos
        self.prepare([t for _, t in traces])
        for start, t in traces:
            self._offsets[t.trace_id] = start
            s = run_summary(t, self.privacy.scrubber())
            self._summaries[t.trace_id] = s
            self._summaries.move_to_end(t.trace_id)
            if t.trace_id in self._live:  # the file has it now: the stored copy is the run
                del self._live[t.trace_id]
            added.append(s)
        return added

    def stored(self, trace_id: str) -> Trace | None:
        with self._lock:
            pos = self._offsets.get(trace_id)
            if pos is None or self.path is None:
                return None
            try:
                with self.path.open("rb") as f:
                    f.seek(pos)
                    t = Trace.from_dict(json.loads(f.readline()))
            except (OSError, ValueError, KeyError, TypeError):
                return None
        self.prepare([t])
        return t

    def all_stored(self) -> list[Trace]:
        from fiden.tracing.store import TraceStore

        if self.path is None or not self.path.exists():
            return []
        traces = TraceStore(self.path).load()
        self.prepare(traces)
        return traces

    # -- listing -----------------------------------------------------------------------------------
    def rows(self, q: str = "", status: str = "", limit: int = 500) -> dict:
        with self._lock:
            live = [self._live_summary(lv) for lv in reversed(self._live.values())]
            stored = list(reversed(self._summaries.values()))
        rows = live + stored
        counts: dict[str, int] = {}
        for r in rows:
            counts[r["status"]] = counts.get(r["status"], 0) + 1
        if status:
            want = set(status.split(","))
            rows = [r for r in rows if r["status"] in want]
        if q:
            words = q.lower().split()
            rows = [r for r in rows if all(w in _haystack(r) for w in words)]
        return {"runs": rows[:limit], "total": len(rows), "all": len(live) + len(stored), "counts": counts,
                "event": self.events.last}  # fmt: skip

    def detail(self, trace_id: str) -> dict | None:
        with self._lock:
            lv = self._live.get(trace_id)
            if lv is not None:
                return trace_view(lv.trace, self.privacy.scrubber(), running=not lv.done, source=lv.source,
                                  streamed=dict(lv.streamed), updated=lv.updated)  # fmt: skip
        t = self.stored(trace_id)
        return trace_view(t, self.privacy.scrubber()) if t is not None else None

    def _live_summary(self, lv: Live) -> dict:
        return run_summary(lv.trace, self.privacy.scrubber(), running=not lv.done, source=lv.source,
                           updated=lv.updated)  # fmt: skip

    # -- live runs ----------------------------------------------------------------------------------
    def _live_run(self, trace_id: str, source: str, head: dict | None = None) -> Live | None:
        if trace_id in self._offsets:
            return None  # already stored: nothing live to show
        lv = self._live.get(trace_id)
        if lv is None:
            d = head or {"trace_id": trace_id, "name": "run"}
            lv = Live(_trace_from({**d, "spans": []}), source)
            self._live[trace_id] = lv
            while len(self._live) > MAX_LIVE:
                oldest = next((k for k, v in self._live.items() if v.done), next(iter(self._live)))
                del self._live[oldest]
        lv.updated = time.time()
        self._live.move_to_end(trace_id)
        return lv

    def ingest(self, events: list[dict]) -> int:
        """fiden's live events (`fiden.tracing.live`): trace, span, delta, end. Returns how many were used."""
        used = 0
        changed_runs: dict[str, Live] = {}
        changed_spans: dict[str, dict[str, Span]] = {}
        deltas: dict[tuple[str, str], Live] = {}
        with self._lock:
            for e in events:
                if not isinstance(e, dict):
                    continue
                kind = e.get("type")
                try:
                    if kind == "trace" and isinstance(e.get("trace"), dict):
                        d = e["trace"]
                        lv = self._live_run(str(d["trace_id"]), "sdk", d)
                    elif kind == "span" and isinstance(e.get("span"), dict):
                        lv = self._live_run(str(e["trace_id"]), "sdk")
                        if lv is not None:
                            sp = Span.from_dict(e["span"])
                            _upsert(lv.trace, sp)
                            changed_spans.setdefault(lv.trace.trace_id, {})[sp.span_id] = sp
                    elif kind == "delta":
                        lv = self._live_run(str(e["trace_id"]), "sdk")
                        if lv is not None:
                            sid = str(e["span_id"])
                            text = lv.streamed.get(sid, "") + str(e.get("text") or "")
                            lv.streamed[sid] = text[-MAX_STREAMED:]
                            deltas[(lv.trace.trace_id, sid)] = lv
                    elif kind == "end" and isinstance(e.get("trace"), dict):
                        lv = self._live_run(str(e["trace"]["trace_id"]), "sdk")
                        if lv is not None:
                            lv.trace, lv.done = Trace.from_dict(e["trace"]), True
                            self.prepare([lv.trace])
                            changed_spans.setdefault(lv.trace.trace_id, {}).update(
                                {s.span_id: s for s in lv.trace.spans}
                            )
                    else:
                        continue
                except (KeyError, TypeError, ValueError):
                    continue
                used += 1
                if lv is not None:
                    changed_runs[lv.trace.trace_id] = lv
            frames = self._frames(changed_runs, changed_spans, deltas)
        for kind, data in frames:
            self.events.publish(kind, data)
        return used

    def ingest_partial(self, traces: list[Trace], done: bool = False) -> None:
        """Runs from OTLP spans, as far as they have arrived (`done`: the collector wrote them)."""
        changed_runs: dict[str, Live] = {}
        changed_spans: dict[str, dict[str, Span]] = {}
        with self._lock:
            for t in traces:
                lv = self._live_run(t.trace_id, "otlp")
                if lv is None:
                    continue
                before = {
                    s.span_id: json.dumps(s.to_dict(), sort_keys=True, default=str) for s in lv.trace.spans
                }
                lv.trace, lv.done = t, done or lv.done
                if done:
                    self.prepare([t])
                changed_spans[t.trace_id] = {
                    s.span_id: s for s in t.spans
                    if before.get(s.span_id) != json.dumps(s.to_dict(), sort_keys=True, default=str)
                }  # fmt: skip
                changed_runs[t.trace_id] = lv
            frames = self._frames(changed_runs, changed_spans, {})
        for kind, data in frames:
            self.events.publish(kind, data)

    def _frames(self, runs: dict[str, Live], spans: dict[str, dict[str, Span]],
                deltas: dict[tuple[str, str], Live]) -> list[tuple[str, Any]]:  # fmt: skip
        out: list[tuple[str, Any]] = []
        for tid, lv in runs.items():
            out.append(("run", self._live_summary(lv)))
            changed = spans.get(tid)
            if changed:
                scrub = self.privacy.scrubber()
                t0 = lv.trace.start or min((s.start for s in lv.trace.spans if s.start), default=0.0)
                depth = _depths(lv.trace)
                out.append(("spans", {"trace": tid, "done": lv.done, "spans": [
                    span_view(s, depth.get(s.span_id, 0), scrub, t0, lv.streamed.get(s.span_id))
                    for s in changed.values()]}))  # fmt: skip
        for (tid, sid), lv in deltas.items():
            out.append(("delta", {"trace": tid, "span": sid,
                                  "text": self.privacy.scrubber().text(lv.streamed.get(sid, ""))}))  # fmt: skip
        return out

    def stalled(self, after: float = 600.0) -> None:
        """Forget SDK runs that have sent nothing for `after` seconds and will never end (a killed process)."""
        now = time.time()
        with self._lock:
            for k in [k for k, v in self._live.items() if v.done and now - v.updated > after * 6]:
                del self._live[k]


def _upsert(t: Trace, sp: Span) -> None:
    for i, s in enumerate(t.spans):
        if s.span_id == sp.span_id:
            t.spans[i] = sp
            return
    t.spans.append(sp)
    if not t.start or (sp.start and sp.start < t.start):
        t.start = sp.start


def _depths(t: Trace) -> dict[str, int]:
    parent = {s.span_id: s.parent_id for s in t.spans}
    out: dict[str, int] = {}
    for sid in parent:
        d, p, seen = 0, parent.get(sid), {sid}
        while p is not None and p in parent and p not in seen:
            seen.add(p)
            d, p = d + 1, parent.get(p)
        out[sid] = d
    return out


def _haystack(r: dict) -> str:
    return " ".join(
        str(r.get(k) or "") for k in ("id", "name", "title", "case", "status", "error", "source")
    ).lower() + (" " + " ".join(r.get("models") or []).lower())
