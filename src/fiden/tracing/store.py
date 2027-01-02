"""Trace storage: append-only JSONL files in the user's own filesystem (or a mounted bucket).

Nothing is sent anywhere. A store is a single .jsonl file; one trace per line."""

from __future__ import annotations

import contextlib
import json
import re
import threading
from collections.abc import Iterable, Iterator
from pathlib import Path

from fiden import jsonl
from fiden.errors import TracesUnreadable
from fiden.tracing.span import Trace


class TraceStore:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        # a directory (existing, or a name with no extension) holds traces.jsonl; any other name is
        # the file itself ("runs.jsonl", "runs.jsonl.tmp")
        if self.path.is_dir() or (not self.path.suffix and not self.path.is_file()):
            self.path = self.path / "traces.jsonl"
        self._lock = threading.Lock()

    def save(self, trace: Trace) -> None:
        jsonl.append(self.path, trace.to_dict())

    def save_all(self, traces: Iterable[Trace]) -> None:
        traces = [t.to_dict() for t in traces]
        if traces:
            jsonl.append(self.path, *traces)

    def __iter__(self) -> Iterator[Trace]:
        """Traces in order. JSON records that are not traces (a result cache's config header) are
        skipped; a file that is not JSON Lines raises `TracesUnreadable` naming the line."""
        not_traces = f"fiden: {self.path}: not a traces file (JSON Lines, one trace per line)"
        try:
            rows = jsonl.numbered(self.path)
        except UnicodeDecodeError:
            raise TracesUnreadable(f"{not_traces}: it is not UTF-8 text") from None
        for n, line in rows:
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise TracesUnreadable(f"{not_traces}: line {n} is not JSON ({exc.msg})") from None
            if not (isinstance(record, dict) and "trace_id" in record):
                continue
            try:
                trace = Trace.from_dict(record)
            except (KeyError, TypeError, ValueError, AttributeError) as exc:
                raise TracesUnreadable(
                    f"{not_traces}: line {n} is not a trace ({type(exc).__name__})"
                ) from None
            yield trace

    def load(self) -> list[Trace]:
        return list(self)

    def merge(self, traces: Iterable[Trace]) -> tuple[list[Trace], list[Trace]]:
        """Import `traces`: the ones the store does not have are added, and the ones it has are
        refreshed with what arrived since they were stored (`refreshed`: late feedback and scores).
        One step under the file's lock. Returns (added, refreshed)."""
        traces = list(traces)
        with jsonl.locked(self.path) as fd:
            raw = jsonl.lines(self.path)
            records = [json.loads(line) for line in raw]
            stored: dict[str, Trace] = {}
            for r in records:
                if isinstance(r, dict) and "trace_id" in r:
                    stored.setdefault(r["trace_id"], Trace.from_dict(r))
            added = [t for t in traces if t.trace_id not in stored]
            updates: dict[str, Trace] = {}
            for t in traces:
                if t.trace_id in stored:
                    new = refreshed(updates.get(t.trace_id) or stored[t.trace_id], t)
                    if new is not None:
                        updates[t.trace_id] = new
            if not updates:  # the usual case: append, as save_all does
                jsonl.write(fd, [t.to_dict() for t in added])
                return added, []
            tid = lambda r: r.get("trace_id") if isinstance(r, dict) else None  # noqa: E731
            out = [json.dumps(updates[tid(r)].to_dict(), default=str) if tid(r) in updates else line
                   for line, r in zip(raw, records, strict=True)]  # fmt: skip
            jsonl.replace_all(self.path, [*out, *(json.dumps(t.to_dict(), default=str) for t in added)])
        return added, list(updates.values())

    def by_case(self) -> dict[str, list[Trace]]:
        out: dict[str, list[Trace]] = {}
        for t in self:
            if t.case_id is not None:
                out.setdefault(t.case_id, []).append(t)
        return out

    def failures(self) -> list[Trace]:
        return [t for t in self if t.error or t.passed is False]


def refreshed(old: Trace, new: Trace) -> Trace | None:
    """`old` (stored) with what `new`, a later import of the same trace, knows that it did not, or
    None when nothing changed. The platform's feedback and scores are merged in, a later value
    winning; the verdict drawn from them is the new import's, unless fiden scored the trace itself
    (`outcome["scorer"]`, `fiden rescore --in-place`), whose verdict stands. Nothing else of the
    stored trace changes."""
    feedback = {**(old.outcome.get("feedback") or {}), **(new.outcome.get("feedback") or {})}
    outcome = dict(old.outcome) if old.outcome.get("scorer") else {**old.outcome, **new.outcome}
    if feedback:
        outcome["feedback"] = feedback
    if outcome == old.outcome:
        return None
    out = Trace.from_dict(old.to_dict())
    out.outcome = outcome
    return out


_ID = re.compile(r'^\{"trace_id": "([^"]+)"')


class TraceIndex:
    """Trace lookup by id in a JSONL store without loading it: an offset index, rebuilt when the
    file changes. Loading every trace (for label sampling) is done once per file version."""

    def __init__(self, path: Path | None):
        self.path = path
        self._lock = threading.Lock()
        self._stamp: tuple | None = None
        self._offsets: dict[str, int] = {}
        self._all: list[Trace] | None = None

    def _fresh(self) -> None:
        if self.path is None or not self.path.exists():
            self._offsets, self._all, self._stamp = {}, [], None
            return
        st = self.path.stat()
        stamp = (st.st_size, st.st_mtime_ns)
        if stamp == self._stamp:
            return
        offsets: dict[str, int] = {}
        with self.path.open("rb") as f:
            pos = 0
            for line in f:
                m = _ID.match(line[:120].decode("utf-8", "replace"))
                if m:
                    offsets[m.group(1)] = pos
                elif line.strip():
                    with contextlib.suppress(json.JSONDecodeError, KeyError):
                        offsets[json.loads(line)["trace_id"]] = pos
                pos += len(line)
        self._offsets, self._all, self._stamp = offsets, None, stamp

    def get(self, trace_id: str | None) -> Trace | None:
        if not trace_id:
            return None
        with self._lock:
            self._fresh()
            pos = self._offsets.get(trace_id)
            if pos is None:
                return None
            with self.path.open("rb") as f:  # type: ignore[union-attr]
                f.seek(pos)
                return Trace.from_dict(json.loads(f.readline()))

    def ids(self) -> list[str]:
        """Every trace id, in file order, without loading the traces."""
        with self._lock:
            self._fresh()
            return list(self._offsets)

    def all(self) -> list[Trace]:
        with self._lock:
            self._fresh()
            if self._all is None:
                self._all = []
                if self.path is not None and self.path.exists():
                    from fiden.tracing.store import TraceStore

                    self._all = TraceStore(self.path).load()
            return self._all
