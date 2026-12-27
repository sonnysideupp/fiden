"""Traces from where teams already keep them: OpenTelemetry (OTLP/JSON), LangSmith and Langfuse.

Nobody re-instruments a production agent to try a tool, so fiden reads the traces you already have.
Each importer returns fiden `Trace`s: a tree of spans with the agent's inputs and outputs, every
model and tool call, errors, timings and the model name.

- OTLP/JSON reads the OpenTelemetry GenAI conventions (`gen_ai.*`, both the current message
  attributes and the older prompt/completion events), OpenInference (Arize Phoenix: `input.value`,
  `openinference.span.kind`), OpenLLMetry (`gen_ai.prompt.0.content`) and fiden's own export.
  Any OTel-instrumented agent works, in any language.
- LangSmith reads runs as returned by `Client.list_runs` (one JSON object per run).
- Langfuse reads traces with their observations, nested or as a separate list.

Production feedback can mark a trace as failed: pass `feedback="name"` and a trace whose score of
that name is below `threshold` fails (thumbs down is 0). Traces that crashed fail regardless. Without
feedback, a trace that did not crash is left unscored rather than called a pass.
"""

from __future__ import annotations

import json
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any

from fiden.tracing.codec import encode
from fiden.tracing.span import Span, Trace

# -- shared --------------------------------------------------------------------------------------------


def _time(value: Any) -> float:
    """Seconds since the epoch from an ISO string, epoch seconds/milliseconds, or OTLP nanoseconds."""
    if value is None or value == "":
        return 0.0
    if isinstance(value, (int, float)) or (isinstance(value, str) and value.strip().isdigit()):
        x = float(value)
        return x / 1e9 if x > 1e14 else x / 1e3 if x > 1e11 else x
    try:
        return datetime.fromisoformat(str(value).replace("Z", "+00:00")).timestamp()
    except ValueError:
        return 0.0


def _nanos(value: Any) -> float:
    """OTLP times are always nanoseconds since the epoch."""
    try:
        return int(value or 0) / 1e9
    except (TypeError, ValueError):
        return 0.0


def _maybe_json(value: Any) -> Any:
    if isinstance(value, str) and value[:1] in "[{":
        try:
            return json.loads(value)
        except ValueError:
            return value
    return value


def _outcome(error: str | None, scores: dict[str, float], feedback: str | None, threshold: float) -> dict:
    out: dict = {}
    if scores:
        out["feedback"] = scores
    if error:
        out.update(passed=False, score=0.0, detail=f"crashed: {error}"[:500])
    elif feedback and feedback in scores:
        s = scores[feedback]
        out.update(passed=s >= threshold, score=s, detail=f"{feedback} = {s:g}")
    return out


def _finish(trace: Trace) -> Trace:
    trace.spans.sort(key=lambda s: (s.start, s.end))
    if trace.spans:
        trace.start = trace.start or min(s.start for s in trace.spans)
        trace.end = trace.end or max(s.end for s in trace.spans)
    return trace


# -- OpenTelemetry ---------------------------------------------------------------------------------------

_OTEL_KIND = {
    "chat": "llm",
    "text_completion": "llm",
    "generate_content": "llm",
    "completion": "llm",
    "execute_tool": "tool",
    "invoke_agent": "agent",
    "create_agent": "agent",
    "retrieve": "retriever",
    "embeddings": "retriever",
}
_OPENINFERENCE_KIND = {
    "LLM": "llm",
    "TOOL": "tool",
    "AGENT": "agent",
    "RETRIEVER": "retriever",
    "EMBEDDING": "retriever",
    "CHAIN": "component",
    "RERANKER": "retriever",
}


def _any(v: dict) -> Any:
    """An OTLP AnyValue."""
    if not isinstance(v, dict):
        return v
    if "stringValue" in v:
        return v["stringValue"]
    if "intValue" in v:
        return int(v["intValue"])
    if "doubleValue" in v:
        return float(v["doubleValue"])
    if "boolValue" in v:
        return bool(v["boolValue"])
    if "arrayValue" in v:
        return [_any(x) for x in v["arrayValue"].get("values", [])]
    if "kvlistValue" in v:
        return {kv["key"]: _any(kv.get("value", {})) for kv in v["kvlistValue"].get("values", [])}
    if "bytesValue" in v:
        return v["bytesValue"]
    return None


def _attrs(items: list[dict] | None) -> dict[str, Any]:
    return {a["key"]: _any(a.get("value", {})) for a in items or [] if "key" in a}


def _indexed(attrs: dict, prefix: str) -> list[dict] | None:
    """OpenLLMetry flattens messages: gen_ai.prompt.0.role, gen_ai.prompt.0.content, ..."""
    rows: dict[int, dict] = defaultdict(dict)
    for k, v in attrs.items():
        if k.startswith(prefix + "."):
            idx, _, field = k[len(prefix) + 1 :].partition(".")
            if idx.isdigit() and field:
                rows[int(idx)][field] = v
    return [rows[i] for i in sorted(rows)] or None


def _event(events: list[dict], name: str, key: str) -> Any:
    for e in events or []:
        if e.get("name") == name:
            a = _attrs(e.get("attributes"))
            if key in a:
                return _maybe_json(a[key])
    return None


def _otel_io(attrs: dict, events: list[dict]) -> tuple[Any, Any]:
    if "fiden.inputs" in attrs or "fiden.output" in attrs:  # fiden's own export: exact values
        return _maybe_json(attrs.get("fiden.inputs")), _maybe_json(attrs.get("fiden.output"))
    inputs = next(
        (
            _maybe_json(attrs[k])
            for k in (
                "gen_ai.input.messages",
                "gen_ai.tool.call.arguments",
                "input.value",
                "gen_ai.prompt",
                "tool_arguments",  # logfire / pydantic-ai
            )
            if k in attrs
        ),
        None,
    )
    output = next(
        (
            _maybe_json(attrs[k])
            for k in (
                "gen_ai.output.messages",
                "gen_ai.tool.call.result",
                "output.value",
                "gen_ai.completion",
                "tool_response",  # logfire / pydantic-ai
                "final_result",
            )
            if k in attrs
        ),
        None,
    )
    if inputs is None:
        inputs = _indexed(attrs, "gen_ai.prompt") or _event(events, "gen_ai.content.prompt", "gen_ai.prompt")
    if output is None:
        output = _indexed(attrs, "gen_ai.completion") or _event(
            events, "gen_ai.content.completion", "gen_ai.completion"
        )
    return inputs, output


def _otel_kind(attrs: dict, name: str = "") -> str:
    if attrs.get("fiden.kind") in ("agent", "llm", "tool", "retriever", "component"):
        return attrs["fiden.kind"]
    if attrs.get("logfire.span_type") == "log":
        return "component"
    op = attrs.get("gen_ai.operation.name")
    if op in _OTEL_KIND:
        return _OTEL_KIND[op]
    oi = str(attrs.get("openinference.span.kind", "")).upper()
    if oi in _OPENINFERENCE_KIND:
        return _OPENINFERENCE_KIND[oi]
    if "gen_ai.tool.name" in attrs or "tool.name" in attrs:
        return "tool"
    if any(
        k in attrs for k in ("gen_ai.request.model", "llm.model_name", "gen_ai.system")
    ) or name.startswith("chat "):
        return "llm"
    if "gen_ai.agent.name" in attrs or "agent_name" in attrs:
        return "agent"
    return "component"


def otel_usage(attrs: dict) -> dict | None:
    """Token counts of a model-call span, in GenAI (`gen_ai.usage.*`), OpenInference
    (`llm.token_count.*`) or OpenLLMetry (`llm.usage.*`) attributes."""
    pairs = (
        ("gen_ai.usage.input_tokens", "gen_ai.usage.output_tokens"),
        ("gen_ai.usage.prompt_tokens", "gen_ai.usage.completion_tokens"),
        ("llm.token_count.prompt", "llm.token_count.completion"),
        ("llm.usage.prompt_tokens", "llm.usage.completion_tokens"),
    )
    for i, o in pairs:
        if attrs.get(i) is not None or attrs.get(o) is not None:
            return {"input_tokens": int(attrs.get(i) or 0), "output_tokens": int(attrs.get(o) or 0)}
    return None


def otel_model(attrs: dict) -> str | None:
    return (
        attrs.get("gen_ai.request.model") or attrs.get("gen_ai.response.model") or attrs.get("llm.model_name")
    )


def otel_name(attrs: dict, default: str) -> str:
    """A span's name: the tool or agent it is, when the attributes say."""
    return str(
        attrs.get("gen_ai.tool.name") or attrs.get("tool.name") or attrs.get("gen_ai.agent.name")
        or attrs.get("agent_name") or default
    )  # fmt: skip


# Public names for integrations (fiden.integrations.otel maps live spans with the same rules).
otel_io = _otel_io
otel_kind = _otel_kind


def otlp_spans(doc: Any) -> list[dict]:
    """Flat OTLP span dicts (with their resource attributes) from one OTLP/JSON export request."""
    out = []
    for rs in (doc or {}).get("resourceSpans", []):
        resource = _attrs((rs.get("resource") or {}).get("attributes"))
        for ss in rs.get("scopeSpans", rs.get("instrumentationLibrarySpans", [])):
            for s in ss.get("spans", []):
                out.append({**s, "_resource": resource})
    return out


def from_otlp(
    docs: list[Any] | Any, feedback: str | None = None, threshold: float = 0.5, min_spans: int = 1
) -> list[Trace]:
    """Traces from OTLP/JSON export requests (a dict, or a list of them: one per batch)."""
    raw = [s for d in (docs if isinstance(docs, list) else [docs]) for s in otlp_spans(d)]
    by_trace: dict[str, list[dict]] = defaultdict(list)
    for s in raw:
        by_trace[s.get("traceId", "")].append(s)
    traces = []
    for tid, rows in by_trace.items():
        ids = {r.get("spanId") for r in rows}
        spans, scores = [], {}
        for r in rows:
            attrs = _attrs(r.get("attributes"))
            inputs, output = _otel_io(attrs, r.get("events") or [])
            kind = _otel_kind(attrs, r.get("name", ""))
            name = attrs.get("gen_ai.tool.name") or attrs.get("tool.name") or r.get("name", "span")
            status = r.get("status") or {}
            error = (
                (status.get("message") or "error") if status.get("code") in (2, "STATUS_CODE_ERROR") else None
            )
            parent = r.get("parentSpanId") or None
            model = otel_model(attrs)
            usage = otel_usage(attrs) if kind == "llm" else None
            for k, v in attrs.items():  # feedback recorded as span attributes, e.g. fiden.feedback.thumbs
                if k.startswith(("fiden.feedback.", "feedback.")) and isinstance(v, (int, float)):
                    scores[k.rsplit(".", 1)[1]] = float(v)
            spans.append(
                Span(
                    span_id=r.get("spanId", ""),
                    parent_id=parent if parent in ids else None,
                    name=str(name),
                    kind=kind,
                    inputs=encode(inputs),
                    output=encode(output),
                    error=error,
                    start=_nanos(r.get("startTimeUnixNano")),
                    end=_nanos(r.get("endTimeUnixNano")),
                    attrs={
                        **({"model": model} if model else {}),
                        **({"usage": encode(usage)} if usage else {}),
                    },
                    replay=attrs.get("fiden.replay"),
                )
            )
        if len(spans) < min_spans:
            continue
        roots = [s for s in spans if s.parent_id is None]
        root = min(roots or spans, key=lambda s: s.start)
        # the root is the run itself, not a component of it, unless it is a bare model or tool call
        body = [s for s in spans if s is not root] if root.kind in ("agent", "component") else spans
        for s in body:
            if s.parent_id == root.span_id and root not in body:
                s.parent_id = None
        service = rows[0]["_resource"].get("service.name")
        trace = Trace(
            trace_id=tid,
            name=root.name,
            inputs=root.inputs,
            output=root.output,
            error=root.error,
            start=root.start,
            end=root.end,
            spans=body,
            meta={"source": "otlp", **({"service": service} if service else {})},
        )
        trace.outcome = _outcome(trace.error, scores, feedback, threshold)
        traces.append(_finish(trace))
    return sorted(traces, key=lambda t: t.start)


# -- LangSmith -------------------------------------------------------------------------------------------

_LANGSMITH_KIND = {
    "llm": "llm",
    "chat_model": "llm",
    "tool": "tool",
    "retriever": "retriever",
    "embedding": "retriever",
    "chain": "component",
    "prompt": "component",
    "parser": "component",
}


def _langsmith_scores(run: dict) -> dict[str, float]:
    out = {}
    for name, stats in (run.get("feedback_stats") or {}).items():
        avg = stats.get("avg") if isinstance(stats, dict) else stats
        if isinstance(avg, (int, float)):
            out[name] = float(avg)
    for fb in run.get("feedback") or []:  # explicitly attached feedback rows
        if isinstance(fb.get("score"), (int, float, bool)):
            out[fb.get("key", "feedback")] = float(fb["score"])
    return out


def _langsmith_model(run: dict) -> str | None:
    extra = run.get("extra") or {}
    params = extra.get("invocation_params") or {}
    meta = extra.get("metadata") or {}
    return params.get("model") or params.get("model_name") or meta.get("ls_model_name")


def from_langsmith(runs: list[dict], feedback: str | None = None, threshold: float = 0.5) -> list[Trace]:
    """Traces from LangSmith runs (any order; child runs are grouped under their trace)."""
    by_trace: dict[str, list[dict]] = defaultdict(list)
    for r in runs:
        by_trace[str(r.get("trace_id") or r.get("id"))].append(r)
    traces = []
    for tid, rows in by_trace.items():
        ids = {str(r.get("id")) for r in rows}
        root = next(
            (r for r in rows if not r.get("parent_run_id") or str(r["parent_run_id"]) not in ids), rows[0]
        )
        spans = []
        for r in rows:
            if r is root:
                continue
            parent = str(r["parent_run_id"]) if r.get("parent_run_id") else None
            model = _langsmith_model(r)
            spans.append(
                Span(
                    span_id=str(r.get("id")),
                    parent_id=None if parent == str(root.get("id")) or parent not in ids else parent,
                    name=str(r.get("name", "run")),
                    kind=_LANGSMITH_KIND.get(str(r.get("run_type")), "component"),
                    inputs=encode(r.get("inputs")),
                    output=encode(r.get("outputs")),
                    error=r.get("error") or None,
                    start=_time(r.get("start_time")),
                    end=_time(r.get("end_time")),
                    attrs={"model": model} if model else {},
                )
            )
        trace = Trace(
            trace_id=tid,
            name=str(root.get("name", "run")),
            inputs=encode(root.get("inputs")),
            output=encode(root.get("outputs")),
            error=root.get("error") or None,
            start=_time(root.get("start_time")),
            end=_time(root.get("end_time")),
            spans=spans,
            meta={"source": "langsmith", **({"tags": root["tags"]} if root.get("tags") else {})},
        )
        scores = {}
        for r in rows:
            scores.update(_langsmith_scores(r))
        trace.outcome = _outcome(trace.error, scores, feedback, threshold)
        traces.append(_finish(trace))
    return sorted(traces, key=lambda t: t.start)


# -- Langfuse --------------------------------------------------------------------------------------------

_LANGFUSE_KIND = {
    "GENERATION": "llm",
    "TOOL": "tool",
    "AGENT": "agent",
    "RETRIEVER": "retriever",
    "EMBEDDING": "retriever",
    "SPAN": "component",
    "CHAIN": "component",
    "EVENT": "component",
    "EVALUATOR": "component",
    "GUARDRAIL": "component",
}


def from_langfuse(
    traces: list[dict],
    observations: list[dict] | None = None,
    feedback: str | None = None,
    threshold: float = 0.5,
) -> list[Trace]:
    """Traces from Langfuse trace objects; observations nested in each trace or passed separately."""
    loose: dict[str, list[dict]] = defaultdict(list)
    for o in observations or []:
        loose[str(o.get("traceId"))].append(o)
    out = []
    for t in traces:
        tid = str(t.get("id"))
        obs = [o for o in t.get("observations") or [] if isinstance(o, dict)] + loose.get(tid, [])
        ids = {str(o.get("id")) for o in obs}
        spans, errors = [], []
        for o in obs:
            parent = str(o["parentObservationId"]) if o.get("parentObservationId") else None
            error = (o.get("statusMessage") or "error") if o.get("level") == "ERROR" else None
            if error:
                errors.append(error)
            model = o.get("model") or o.get("providedModelName")
            spans.append(
                Span(
                    span_id=str(o.get("id")),
                    parent_id=parent if parent in ids else None,
                    name=str(o.get("name") or o.get("type", "observation")).strip(),
                    kind=_LANGFUSE_KIND.get(str(o.get("type", "")).upper(), "component"),
                    inputs=encode(o.get("input")),
                    output=encode(o.get("output")),
                    error=error,
                    start=_time(o.get("startTime")),
                    end=_time(o.get("endTime") or o.get("startTime")),
                    attrs={"model": model} if model else {},
                )
            )
        scores = {}
        for s in t.get("scores") or []:
            if isinstance(s, dict) and isinstance(s.get("value"), (int, float, bool)):
                scores[str(s.get("name", "score"))] = float(s["value"])
        # a trace's own error is not a field in Langfuse: an ERROR-level top-level observation is
        top_errors = [s.error for s in spans if s.error and s.parent_id is None]
        trace = Trace(
            trace_id=tid,
            name=str(t.get("name") or "trace"),
            inputs=encode(t.get("input")),
            output=encode(t.get("output")),
            error=top_errors[0] if top_errors else None,
            start=_time(t.get("timestamp")),
            spans=spans,
            meta={
                "source": "langfuse",
                **({"tags": t["tags"]} if t.get("tags") else {}),
                **({"session": t["sessionId"]} if t.get("sessionId") else {}),
            },
        )
        trace.outcome = _outcome(trace.error, scores, feedback, threshold)
        out.append(_finish(trace))
    return sorted(out, key=lambda t: t.start)


# -- files -----------------------------------------------------------------------------------------------


def read_json_records(path: str | Path) -> list[Any]:
    """A JSON file (an object or an array) or JSON Lines, as a list of records."""
    text = Path(path).read_text()
    stripped = text.lstrip()
    if not stripped:
        return []
    try:
        doc = json.loads(stripped)
        return doc if isinstance(doc, list) else [doc]
    except ValueError:
        return [json.loads(line) for line in text.splitlines() if line.strip()]


def detect(records: list[Any]) -> str:
    """Which source a list of records came from: otlp, langsmith, langfuse, or fiden."""
    first = next((r for r in records if isinstance(r, dict)), {})
    if "resourceSpans" in first:
        return "otlp"
    if "data" in first and isinstance(first["data"], list):  # Langfuse API page
        return "langfuse"
    if "run_type" in first or "parent_run_id" in first:
        return "langsmith"
    if "observations" in first or ("timestamp" in first and "id" in first and "spans" not in first):
        return "langfuse"
    if "trace_id" in first and "spans" in first:
        return "fiden"
    raise ValueError("unrecognized trace format: expected OTLP/JSON, LangSmith runs or Langfuse traces")


def import_file(
    path: str | Path,
    fmt: str | None = None,
    feedback: str | None = None,
    threshold: float = 0.5,
    observations: str | Path | None = None,
) -> tuple[str, list[Trace]]:
    records = read_json_records(path)
    fmt = fmt or detect(records)
    if fmt == "otlp":
        return fmt, from_otlp(records, feedback, threshold)
    if fmt == "langsmith":
        return fmt, from_langsmith(records, feedback, threshold)
    if fmt == "langfuse":
        rows = [x for r in records for x in (r["data"] if isinstance(r, dict) and "data" in r else [r])]
        obs = read_json_records(observations) if observations else None
        if obs and isinstance(obs[0], dict) and "data" in obs[0]:
            obs = [x for r in obs for x in r["data"]]
        return fmt, from_langfuse(rows, obs, feedback, threshold)
    if fmt == "fiden":
        return fmt, [Trace.from_dict(r) for r in records]
    raise ValueError(f"unknown format {fmt!r}")
