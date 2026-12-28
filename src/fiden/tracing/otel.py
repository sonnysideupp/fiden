"""Export traces as OTLP/JSON spans so they can sit next to existing observability tooling.

Attribute names follow the OpenTelemetry GenAI semantic conventions where they exist (those
conventions are still marked "Development", so the mapping is kept in this one place). Replay-only
detail that OTel has no field for is kept under the `fiden.*` prefix."""

from __future__ import annotations

import json
from typing import Any

from fiden.tracing.codec import plain
from fiden.tracing.span import Trace

_OPERATION = {"llm": "chat", "tool": "execute_tool", "agent": "invoke_agent", "retriever": "retrieve"}


def _attr(key: str, value: Any) -> dict:
    if isinstance(value, bool):
        return {"key": key, "value": {"boolValue": value}}
    if isinstance(value, int):
        return {"key": key, "value": {"intValue": str(value)}}
    if isinstance(value, float):
        return {"key": key, "value": {"doubleValue": value}}
    text = value if isinstance(value, str) else json.dumps(value, default=str)
    return {"key": key, "value": {"stringValue": text}}


def to_otlp(trace: Trace, service: str = "agent") -> dict:
    trace_id = trace.trace_id.ljust(32, "0")[:32]
    spans = []
    for s in trace.spans:
        attrs = [
            _attr("gen_ai.operation.name", _OPERATION.get(s.kind, s.kind)),
            _attr("fiden.kind", s.kind),
            _attr("fiden.inputs", plain(s.inputs)),
            _attr("fiden.output", plain(s.output)),
        ]
        if s.kind == "tool":
            attrs.append(_attr("gen_ai.tool.name", s.name))
        if s.model:
            attrs.append(_attr("gen_ai.request.model", s.model))
        if s.error_type:
            attrs.append(_attr("error.type", s.error_type))
        if s.finish_reason:
            attrs.append(_attr("gen_ai.response.finish_reasons", [s.finish_reason]))
        if s.replay:
            attrs.append(_attr("fiden.replay", s.replay))
        if s.component:
            attrs.append(_attr("fiden.component", s.component))
        if s.attempt:
            attrs.append(_attr("fiden.attempt", s.attempt))
        spans.append(
            {
                "traceId": trace_id,
                "spanId": s.span_id.ljust(16, "0")[:16],
                "parentSpanId": (s.parent_id or "").ljust(16, "0")[:16] if s.parent_id else "",
                "name": s.name,
                "startTimeUnixNano": str(int(s.start * 1e9)),
                "endTimeUnixNano": str(int(s.end * 1e9)),
                "attributes": attrs,
                "status": {"code": 2, "message": s.error} if s.error else {"code": 1},
            }
        )
    return {
        "resourceSpans": [
            {
                "resource": {"attributes": [_attr("service.name", service)]},
                "scopeSpans": [{"scope": {"name": "fiden"}, "spans": spans}],
            }
        ]
    }
