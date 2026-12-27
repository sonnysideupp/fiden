"""Trace storage: append-only JSONL files in the user's own filesystem (or a mounted bucket).

Nothing is sent anywhere. A store is a single .jsonl file; one trace per line."""

from __future__ import annotations

import json
import threading
from collections.abc import Iterable, Iterator
from pathlib import Path

from fiden import jsonl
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
        """Traces in order. Lines that are not traces (a result cache's config header) are skipped."""
        for line in jsonl.lines(self.path):
            record = json.loads(line)
            if isinstance(record, dict) and "trace_id" in record:
                yield Trace.from_dict(record)

    def load(self) -> list[Trace]:
        return list(self)

    def by_case(self) -> dict[str, list[Trace]]:
        out: dict[str, list[Trace]] = {}
        for t in self:
            if t.case_id is not None:
                out.setdefault(t.case_id, []).append(t)
        return out

    def failures(self) -> list[Trace]:
        return [t for t in self if t.error or t.passed is False]
