"""fiden's own trace files (`fiden.tracing.store.TraceStore`, one `Trace` per JSON line)."""

from __future__ import annotations

from typing import Any

from fiden.tracing.sources import TraceSource
from fiden.tracing.span import Trace


def _detect(first: dict) -> bool:
    return "trace_id" in first and "spans" in first


def _to_traces(
    records: list[Any], feedback: str | None = None, threshold: float = 0.5, **_: Any
) -> list[Trace]:
    return [Trace.from_dict(r) for r in records]


SOURCE = TraceSource("fiden", "fiden traces", _detect, _to_traces, order=90)
