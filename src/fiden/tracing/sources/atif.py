"""ATIF 2.0 trajectories documents (`.atif.jsonl`): Harbor, the ATIF SDK's adapters (Claude Code,
Codex, Cursor, OpenTelemetry) and Raindrop's trace downloads write them. The mapping is
`fiden.tracing.atif`'s; this registers it as `fiden import FILE --format atif` (and detects it)."""

from __future__ import annotations

from typing import Any

from fiden.tracing.atif import from_atif, is_atif
from fiden.tracing.sources import TraceSource
from fiden.tracing.span import Trace


def _to_traces(
    records: list[Any], feedback: str | None = None, threshold: float = 0.5, **_: Any
) -> list[Trace]:
    return from_atif(records)  # ATIFError (a ValueError) says what to do with a document it does not read


SOURCE = TraceSource("atif", "an ATIF document", is_atif, _to_traces, order=20)
