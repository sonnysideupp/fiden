"""Trace storage: append-only JSONL files in the user's own filesystem (or a mounted bucket).

Nothing is sent anywhere. A store is a single .jsonl file; one trace per line."""

from __future__ import annotations

import json
import threading
from collections.abc import Iterable, Iterator
from pathlib import Path

from proofloop.tracing.span import Trace


class TraceStore:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        if self.path.suffix != ".jsonl":
            self.path = self.path / "traces.jsonl"
        self._lock = threading.Lock()

    def save(self, trace: Trace) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        line = json.dumps(trace.to_dict(), default=str)
        with self._lock, self.path.open("a") as f:
            f.write(line + "\n")

    def save_all(self, traces: Iterable[Trace]) -> None:
        for t in traces:
            self.save(t)

    def __iter__(self) -> Iterator[Trace]:
        if not self.path.exists():
            return
        with self.path.open() as f:
            for line in f:
                if line.strip():
                    yield Trace.from_dict(json.loads(line))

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
