"""Export traces as OTLP/JSON spans so they can sit next to existing observability tooling.

Attribute names follow the OpenTelemetry GenAI semantic conventions where they exist (those
conventions are still marked "Development", so the mapping is kept in this one place). Replay-only
detail that OTel has no field for is kept under the `fiden.*` prefix."""

from __future__ import annotations

import json
from typing import Any

from fiden.tracing.codec import plain
from fiden.tracing.production import otel_attributes, production
from fiden.tracing.span import Span, Trace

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
    ctx = production(trace)
    first_root = next((s for s in trace.spans if not s.parent_id), None)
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
        attrs += [_attr(k, v) for k, v in _usage_attrs(s).items()]
        if s is first_root:  # the run's production context (fiden.tracing.production.from_otel reads it back)
            attrs += [_attr(k, v) for k, v in otel_attributes(ctx).items()]
            attrs += _run_attrs(trace)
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


def _run_attrs(trace: Trace) -> list[dict]:
    """The run's tags, properties, case id and feedback, under the names the TypeScript SDK writes."""
    out = []
    if tags := trace.meta.get("tags"):
        values = [{"stringValue": str(t)} for t in tags]
        out.append({"key": "tag.tags", "value": {"arrayValue": {"values": values}}})
    if props := trace.meta.get("properties"):
        out.append(_attr("fiden.properties", plain(props)))
    if trace.case_id:
        out.append(_attr("fiden.case_id", trace.case_id))
    for name, score in (trace.outcome.get("feedback") or {}).items():
        if isinstance(score, (int, float)) and not isinstance(score, bool):
            out.append(_attr(f"fiden.feedback.{name}", float(score)))
    return out


def _usage_attrs(s: Span) -> dict[str, Any]:
    """A span's token counts (GenAI `gen_ai.usage.*`), cost (OpenInference `llm.cost.total`) and the
    tools a model call was given (`fiden.tools`, JSON)."""
    out: dict[str, Any] = {}
    u = plain(s.usage)
    if isinstance(u, dict):
        for key, attr in (("input_tokens", "gen_ai.usage.input_tokens"), ("output_tokens", "gen_ai.usage.output_tokens"),
                          ("cache_read_input_tokens", "gen_ai.usage.cache_read.input_tokens"),
                          ("cache_write_input_tokens", "gen_ai.usage.cache_write.input_tokens"),
                          ("reasoning_tokens", "gen_ai.usage.reasoning.output_tokens")):  # fmt: skip
            if isinstance(u.get(key), int) and not isinstance(u.get(key), bool):
                out[attr] = u[key]
    cost = s.attrs.get("cost_usd")
    if isinstance(cost, (int, float)) and not isinstance(cost, bool):
        out["llm.cost.total"] = float(cost)
        if isinstance(s.attrs.get("cost_source"), str):
            out["fiden.cost_source"] = s.attrs["cost_source"]
    if "tools" in s.attrs:
        out["fiden.tools"] = json.dumps(plain(s.attrs["tools"]), default=str)
        if isinstance(s.attrs.get("tools_source"), str):
            out["fiden.tools_source"] = s.attrs["tools_source"]
    return out
