"""Traces from where teams already keep them: OpenTelemetry (OTLP/JSON), LangSmith and Langfuse.

Nobody re-instruments a production agent to try a tool, so fiden reads the traces you already have.
Each importer returns fiden `Trace`s: a tree of spans with the agent's inputs and outputs, every
model and tool call, errors, timings and the model name.

- OTLP/JSON reads the OpenTelemetry GenAI conventions (`gen_ai.*`, both the current message
  attributes and the older prompt/completion events), OpenInference (Arize Phoenix: `input.value`,
  `openinference.span.kind`), OpenLLMetry (`gen_ai.prompt.0.content`) and fiden's own export.
  Any OTel-instrumented agent works, in any language.
- LangSmith reads v2 run rows (`POST /api/v2/runs/query`, what `client.runs.query_v2` returns) and
  feedback, rebuilding each trace's tree and grouping its turns by thread; dumps of the deprecated
  `Client.list_runs` still import. `fiden.tracing.langsmith_api` fetches them.
- Langfuse reads v4 observation rows (`/api/public/v2/observations`) with v3 scores, rebuilding each
  trace's tree and grouping its turns by session; exports of the removed v3 API (traces with nested
  or separate observations) still import. `fiden.tracing.langfuse_api` fetches them.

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
from fiden.tracing.langfuse_api import FIDEN_ENVIRONMENT, FIDEN_SCORE_PREFIX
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


parse_time = _time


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


# -- Langfuse --------------------------------------------------------------------------------------------
#
# Langfuse v4 (Cloud since 2026-11-16) has no trace or session objects: one flat, append-only table of
# observations, each row carrying its trace's attributes (session, user, tags, release, trace name).
# Rows come from GET /api/public/v2/observations (cursor pages, newest first) and scores from
# GET /api/public/v3/scores, where a score names what it is about in `subject`. Traces are rebuilt
# here: rows grouped by `traceId`, the tree from `parentObservationId`, the trace's input and output
# from its root observation (https://langfuse.com/faq/all/deprecated-api-migration).
# Exports of the removed v3 API (trace objects with nested or separately listed observations and
# scores) still import: every row is classified on its own, so a file may mix the two.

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


def langfuse_row_kind(r: Any) -> str | None:
    """What one Langfuse record is: "observation" (a v2/v4 observation row), "score", "experiment_item",
    "trace" (a v3 trace object), or None."""
    if not isinstance(r, dict):
        return None
    if "experimentItemId" in r:
        return "experiment_item"
    if "dataType" in r or ("value" in r and "name" in r and "source" in r and "startTime" not in r):
        return "score"
    if "observations" in r or "timestamp" in r:
        return "trace"
    if "traceId" in r and "startTime" in r:
        return "observation"
    return None


def langfuse_records(doc: Any) -> list[dict]:
    """The rows in one record of a Langfuse file: an API page (`{"data": [...], "meta": ...}`), a
    `fiden import langfuse --save-raw` bundle, or a row itself."""
    if isinstance(doc, list):
        return [x for d in doc for x in langfuse_records(d)]
    if not isinstance(doc, dict):
        return []
    if isinstance(doc.get("data"), list) and "id" not in doc:
        return [x for x in doc["data"] if isinstance(x, dict)]
    if "id" not in doc and any(isinstance(doc.get(k), list) for k in _BUNDLE_KEYS):
        return [x for k in _BUNDLE_KEYS for x in doc.get(k) or [] if isinstance(x, dict)]
    return [doc]


_BUNDLE_KEYS = ("observations", "scores", "experimentItems")


def _merge_rows(rows: list[dict]) -> list[dict]:
    """One row per observation id. Pages can repeat a row (the API is read while ingestion updates
    it): copies are applied oldest `updatedAt` first, each filling in or replacing fields, so the
    newest, most complete version is kept."""
    by_id: dict[str, dict] = {}
    for r in sorted(rows, key=lambda r: _time(r.get("updatedAt"))):  # stable: file order among equals
        key = str(r.get("id"))
        by_id[key] = {**by_id[key], **{k: v for k, v in r.items() if v is not None}} if key in by_id else r
    return list(by_id.values())


def _lf_usage(o: dict) -> dict | None:
    """Token counts: `usageDetails` (keys `input`/`output`, as Langfuse's model-usage docs and SDKs
    write them, or OpenAI-style names), the flat `inputUsage`/`outputUsage`, or v3's `usage`."""
    d = o.get("usageDetails") or o.get("usage") or {}
    if not isinstance(d, dict):
        d = {}

    def first(*vals: Any) -> int | None:
        return next((int(v) for v in vals if isinstance(v, (int, float)) and not isinstance(v, bool)), None)

    i = first(d.get("input"), d.get("input_tokens"), d.get("prompt_tokens"), d.get("promptTokens"),
              o.get("inputUsage"), o.get("promptTokens"))  # fmt: skip
    out = first(d.get("output"), d.get("output_tokens"), d.get("completion_tokens"),
                d.get("completionTokens"), o.get("outputUsage"), o.get("completionTokens"))  # fmt: skip
    total = first(d.get("total"), d.get("total_tokens"), d.get("totalTokens"), o.get("totalUsage"))
    if i is None and out is None and total is None:
        return None
    usage = {"input_tokens": i or 0, "output_tokens": out or 0}
    if total is not None:
        usage["total_tokens"] = total
    return usage


def _lf_value(value: Any) -> Any:
    """An input, output or expected output. The v2 observations API returns them as the raw stored
    strings, JSON-serialized, so a string value arrives quoted; plain text that is not JSON is kept."""
    if isinstance(value, str) and value[:1] == '"':
        try:
            return json.loads(value)
        except ValueError:
            return value
    return _maybe_json(value)


def _lf_num(v: Any) -> float | None:
    if isinstance(v, bool):
        return None
    try:
        x = float(v)
    except (TypeError, ValueError):
        return None
    return x if x == x and x >= 0 else None  # not NaN, not negative


def _lf_span(o: dict, parent: str | None) -> Span:
    kind_raw = str(o.get("type") or "SPAN").upper()
    level = str(o.get("level") or "DEFAULT").upper()
    error = (o.get("statusMessage") or "error") if level == "ERROR" else None
    start = _time(o.get("startTime"))
    end = _time(o.get("endTime"))
    latency = _lf_num(o.get("latency"))
    if not end:  # still running when read, or a point event: use the reported latency if any
        end = start + (latency or 0.0)
    model = o.get("model") or o.get("providedModelName")
    usage = _lf_usage(o)
    cost = _lf_num(o.get("totalCost") if o.get("totalCost") is not None else o.get("calculatedTotalCost"))
    ttft = _lf_num(o.get("timeToFirstToken"))
    attrs: dict[str, Any] = {"langfuse_type": kind_raw.lower()}
    if model:
        attrs["model"] = model
    if usage:
        attrs["usage"] = encode(usage)
    if cost is not None:
        attrs["cost_usd"] = cost
    if ttft is not None:
        attrs["ttft_s"] = ttft
    if level == "WARNING":
        attrs["warning"] = o.get("statusMessage") or "warning"
    if o.get("promptName"):
        attrs["prompt"] = {"name": o["promptName"], "version": o.get("promptVersion")}
    return Span(
        span_id=str(o.get("id")),
        parent_id=parent,
        name=str(o.get("name") or kind_raw.lower()).strip(),
        kind=_LANGFUSE_KIND.get(kind_raw, "component"),
        inputs=encode(_lf_value(o.get("input"))),
        output=encode(_lf_value(o.get("output"))),
        error=error,
        start=start,
        end=max(end, start),
        attrs=attrs,
    )


class _Scores:
    """Scores by what they are about. A trace's feedback is its own scores, then its observations'
    (an evaluator on the final generation), then its session's (a thumbs-up on the conversation);
    for each name the most specific wins, and among equals the newest."""

    def __init__(self) -> None:
        self.by: dict[tuple[str, str], list[dict]] = defaultdict(list)

    def add(self, s: dict, trace_id: str | None = None) -> None:
        if str(s.get("name") or "").startswith(FIDEN_SCORE_PREFIX):
            return  # fiden's own results, written back by `fiden push`: never feedback
        subject = s.get("subject") if isinstance(s.get("subject"), dict) else None
        if subject:  # v3: {kind: trace|observation|session|experiment, id, traceId?}
            kind, sid = str(subject.get("kind", "")), subject.get("id")
            if kind == "observation":
                tid = subject.get("traceId") or s.get("traceId") or trace_id
                if tid:
                    self.by[("observation", str(tid))].append(s)
                elif sid:  # traceId is optional on an observation subject: resolved from the rows
                    self.by[("observation_id", str(sid))].append(s)
            elif kind in ("trace", "session") and sid:
                self.by[(kind, str(sid))].append(s)
            return
        if s.get("observationId") and (s.get("traceId") or trace_id):  # v1/v2 rows: flat ids
            self.by[("observation", str(s.get("traceId") or trace_id))].append(s)
        elif s.get("traceId") or trace_id:
            self.by[("trace", str(s.get("traceId") or trace_id))].append(s)
        elif s.get("sessionId"):
            self.by[("session", str(s["sessionId"]))].append(s)

    def resolve(self, trace_of: dict[str, str]) -> None:
        """File scores that named only an observation under that observation's trace."""
        for key in [k for k in self.by if k[0] == "observation_id"]:
            if key[1] in trace_of:
                self.by[("observation", trace_of[key[1]])] += self.by.pop(key)

    def for_trace(self, tid: str, session: str | None) -> tuple[dict[str, float], dict[str, str], str | None]:
        """(numeric scores, categorical and text scores, the newest non-empty correction)."""
        levels = [("trace", tid), ("observation", tid)] + ([("session", session)] if session else [])
        numeric: dict[str, float] = {}
        labels: dict[str, str] = {}
        correction = None
        for level in reversed(levels):  # least specific first, so more specific ones overwrite
            for s in sorted(self.by.get(level, []), key=lambda s: _time(s.get("timestamp"))):
                name, value = str(s.get("name") or "score"), s.get("value")
                dtype = str(s.get("dataType") or "").upper()
                if dtype == "CORRECTION":  # text, or (LangSmith) a corrected JSON output
                    text = s.get("stringValue") if value is None else value
                    if text not in (None, "", {}):
                        correction = text
                elif isinstance(value, bool) or (isinstance(value, (int, float)) and dtype != "CATEGORICAL"):
                    numeric[name] = float(value)
                elif isinstance(value, str) or s.get("stringValue"):
                    labels[name] = str(value if isinstance(value, str) else s.get("stringValue"))
                    numeric.pop(name, None)
        return numeric, labels, correction


def _lf_trace(
    tid: str,
    rows: list[dict],
    head: dict | None,
    scores: _Scores,
    experiments: dict[str, dict],
    feedback: str | None,
    threshold: float,
) -> Trace:
    """One trace from its observation rows. `head` is a v3 trace object (name, input, output,
    session); without one (v4) those come from the root observation and the rows' trace attributes."""
    ids = {str(o.get("id")) for o in rows}

    def parent_of(o: dict) -> str | None:
        p = o.get("parentObservationId")
        return str(p) if p else None

    # The root: the SDK's logical root (which may keep an external parent), else a row without a
    # parent, else the earliest row. A trace with several roots is an integration issue (Langfuse docs);
    # the earliest is the run and the others stay top-level spans.
    roots = [o for o in rows if o.get("isRootObservation") is True]
    if not roots:
        roots = [o for o in rows if parent_of(o) is None]
    root = min(roots or rows, key=lambda o: _time(o.get("startTime"))) if rows and head is None else None
    orphans = 0
    spans = []
    for o in rows:
        p = parent_of(o)
        if p is not None and p not in ids:
            orphans += o is not root  # its parent was not exported (another service, outside the window)
            p = None
        spans.append(_lf_span(o, p))
    root_span = next((s for s in spans if root is not None and s.span_id == str(root.get("id"))), None)

    if head is not None:
        name, inputs, output = head.get("name"), head.get("input"), head.get("output")
        start = _time(head.get("timestamp"))
        # v3 had no trace error field: an ERROR-level top-level observation is the trace's crash
        top_errors = [s.error for s in spans if s.error and s.parent_id is None]
        error = top_errors[0] if top_errors else None
        attrs_src = head
        end = 0.0
    else:
        assert root is not None and root_span is not None
        name = root.get("traceName") or root.get("name")
        inputs, output = _lf_value(root.get("input")), _lf_value(root.get("output"))
        start, error = root_span.start, root_span.error
        end = max(s.end for s in spans)  # a child can outlive the root (a detached tool call)
        attrs_src = next((o for o in rows if o.get("sessionId")), root)
        # the root is the run itself, not a component of it, unless it is a bare model or tool call
        if root_span.kind in ("agent", "component"):
            spans = [s for s in spans if s is not root_span]
            for s in spans:
                if s.parent_id == root_span.span_id:
                    s.parent_id = None
    session = attrs_src.get("sessionId")
    meta: dict[str, Any] = {"source": "langfuse", "langfuse_api": "v3" if head is not None else "v4"}
    for key, field_ in (("user", "userId"), ("environment", "environment"), ("release", "release"),
                        ("version", "version")):  # fmt: skip
        if attrs_src.get(field_):
            meta[key] = attrs_src[field_]
    if attrs_src.get("tags"):
        meta["tags"] = attrs_src["tags"]
    if session:  # one conversation is one statistical unit: its turns share a split and a bootstrap draw
        meta["session"] = str(session)
        meta["group"] = f"langfuse-session:{session}"
    costs = [s.attrs["cost_usd"] for s in spans if "cost_usd" in s.attrs]
    if root_span is not None and root_span not in spans and "cost_usd" in root_span.attrs:
        costs.append(root_span.attrs["cost_usd"])
    if costs:
        meta["cost_usd"] = sum(costs)
    if orphans:
        meta["orphan_spans"] = orphans
    trace = Trace(
        trace_id=tid,
        name=str(name or "trace"),
        inputs=encode(inputs),
        output=encode(output),
        error=error,
        start=start,
        end=end,
        spans=spans,
        meta=meta,
    )
    if head is not None:
        for s in head.get("scores") or []:
            if isinstance(s, dict):
                scores.add(s, tid)
    numeric, labels, correction = scores.for_trace(tid, meta.get("session"))
    trace.outcome = _outcome(trace.error, numeric, feedback, threshold)
    if labels:
        trace.outcome["feedback_labels"] = labels
    item = experiments.get(tid)
    if item is not None:
        meta["experiment"] = {k: item[f] for k, f in (("id", "experimentId"), ("name", "experimentName"),
                              ("item", "experimentItemId")) if item.get(f)}  # fmt: skip
        if item.get("expectedOutput") is not None:
            trace.outcome["expected"] = _lf_value(item["expectedOutput"])
    if correction is not None and "expected" not in trace.outcome:
        trace.outcome["expected"] = _lf_value(correction)  # a reviewer's corrected output
    return _finish(trace)


def from_langfuse(
    records: list[dict],
    observations: list[dict] | None = None,
    feedback: str | None = None,
    threshold: float = 0.5,
) -> list[Trace]:
    """Traces from Langfuse records in any mix: v4 observation rows (`/v2/observations`), scores
    (`/v3/scores` or older), experiment items (`/experiment-items`), and v3 trace objects with their
    observations nested or in `observations`. API pages and saved bundles are unpacked first."""
    rows: list[dict] = []
    heads: dict[str, dict] = {}
    scores = _Scores()
    experiments: dict[str, dict] = {}
    for r in langfuse_records(list(records) + list(observations or [])):
        kind = langfuse_row_kind(r)
        if kind == "observation" and r.get("environment") == FIDEN_ENVIRONMENT:
            continue  # a gate's experiment trace that `fiden push` wrote, not the agent's traffic
        if kind == "observation":
            rows.append(r)
        elif kind == "score":
            scores.add(r)
        elif kind == "experiment_item" and r.get("traceId"):
            experiments[str(r["traceId"])] = r
        elif kind == "trace" and r.get("id") is not None:
            heads[str(r["id"])] = r
            rows += [{**o, "traceId": o.get("traceId") or r["id"]}
                     for o in r.get("observations") or [] if isinstance(o, dict)]  # fmt: skip
    by_trace: dict[str, list[dict]] = defaultdict(list)
    for o in _merge_rows(rows):
        if o.get("traceId"):
            by_trace[str(o["traceId"])].append(o)
    scores.resolve({str(o.get("id")): tid for tid, obs in by_trace.items() for o in obs})
    out = []
    for tid in dict.fromkeys([*heads, *by_trace]):
        if tid in heads or by_trace[tid]:
            out.append(_lf_trace(tid, by_trace.get(tid, []), heads.get(tid), scores, experiments,
                                 feedback, threshold))  # fmt: skip
    return sorted(out, key=lambda t: t.start)


# -- LangSmith -------------------------------------------------------------------------------------------
#
# Runs come from POST /api/v2/runs/query (`client.runs.query_v2`; cursor pages of `items`, newest
# first) or from dumps of the deprecated `Client.list_runs` (removed after 2027-02-15). Every record
# is read on its own, so a file may mix the two:
# - v2 writes enums in upper case (run_type LLM, TOOL, ...; status SUCCESS, ERROR, PENDING,
#   CANCELLED, INTERRUPTED), names a run's ancestors root-first in `parent_run_ids`, keeps user
#   metadata in `metadata`, the project in `project_id` and the conversation in `thread_id`.
# - list_runs wrote lower case, the direct parent in `parent_run_id`, metadata in `extra.metadata` and
#   the project in `session_id` (which is not a conversation).
# - Both carry `dotted_order`: one `<%Y%m%dT%H%M%S%fZ><run id>` segment per ancestor, joined by dots.
# The tree is rebuilt from whichever of these a row has. Feedback is the runs' `feedback_stats`, plus
# feedback rows (GET /api/v1/feedback, or a dump's `feedback` lists), attached most specific first as
# Langfuse scores are.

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
# Stopped on purpose (a user's cancel, a graph's human-in-the-loop interrupt) or still running: the run
# did not finish, which says nothing about whether the agent gets it right.
_LANGSMITH_NOT_RUN = ("cancelled", "interrupted", "pending")
# Metadata keys LangSmith groups a conversation's traces by (https://docs.langchain.com/langsmith/threads);
# conversation_id is accepted as older LangSmith docs listed it.
_LANGSMITH_THREAD_KEYS = ("thread_id", "session_id", "conversation_id")
_LANGSMITH_BUNDLE_KEYS = ("runs", "feedback")


def langsmith_row_kind(r: Any) -> str | None:
    """What one LangSmith record is: "run" (v2 or list_runs), "feedback", or None."""
    if not isinstance(r, dict) or "spans" in r:
        return None
    if any(k in r for k in ("run_type", "dotted_order", "parent_run_ids", "parent_run_id")):
        return "run"
    if (
        "key" in r
        and any(k in r for k in ("score", "value", "correction"))
        and any(k in r for k in ("run_id", "trace_id", "feedback_thread_id", "feedback_source"))
    ):
        return "feedback"
    if "id" in r and "trace_id" in r and ("start_time" in r or "name" in r):
        return "run"
    return None


def langsmith_records(doc: Any) -> list[dict]:
    """The rows in one record of a LangSmith file: a v2 query page (`{"items": [...], "next_cursor"}`),
    a `fiden import langsmith --save-raw` bundle, or a row itself."""
    if isinstance(doc, list):
        return [x for d in doc for x in langsmith_records(d)]
    if not isinstance(doc, dict):
        return []
    if "id" not in doc and isinstance(doc.get("items"), list):
        return [x for x in doc["items"] if isinstance(x, dict)]
    if "id" not in doc and any(isinstance(doc.get(k), list) for k in _LANGSMITH_BUNDLE_KEYS):
        return [x for k in _LANGSMITH_BUNDLE_KEYS for x in doc.get(k) or [] if isinstance(x, dict)]
    return [doc]


def _is_langsmith_page(r: dict) -> bool:
    return "id" not in r and (
        (isinstance(r.get("items"), list) and "next_cursor" in r) or r.get("source") == "langsmith"
    )


def _ls_lower(v: Any) -> str:
    return str(v).strip().lower() if v is not None else ""


def _ls_dotted(r: dict) -> list[str]:
    """Run ids along `dotted_order`, root first, ending with the run itself."""
    d = r.get("dotted_order")
    if not isinstance(d, str) or not d:
        return []
    return [seg.partition("Z")[2] for seg in d.split(".") if "Z" in seg]


def _ls_ancestors(r: dict) -> list[str]:
    """The run's ancestors, root first: `parent_run_ids` (v2), else `dotted_order`, else the one
    `parent_run_id` (list_runs)."""
    ids = r.get("parent_run_ids")
    if isinstance(ids, list) and ids:
        return [str(x) for x in ids]
    path = _ls_dotted(r)
    if len(path) > 1:
        return path[:-1]
    return [str(r["parent_run_id"])] if r.get("parent_run_id") else []


def _ls_trace_id(r: dict) -> str:
    if r.get("trace_id"):
        return str(r["trace_id"])
    up = _ls_ancestors(r)
    return up[0] if up else str(r.get("id"))


def _ls_metadata(r: dict) -> dict:
    extra = r.get("extra") if isinstance(r.get("extra"), dict) else {}
    old = extra.get("metadata") if isinstance(extra.get("metadata"), dict) else {}
    new = r.get("metadata") if isinstance(r.get("metadata"), dict) else {}
    return {**old, **new}


def _ls_thread(r: dict) -> str | None:
    """The conversation a run belongs to: v2's `thread_id`, else the thread metadata LangSmith groups
    by. Never a list_runs row's top-level `session_id`: that is the project."""
    if r.get("thread_id"):
        return str(r["thread_id"])
    meta = _ls_metadata(r)
    return next((str(meta[k]) for k in _LANGSMITH_THREAD_KEYS if meta.get(k) not in (None, "")), None)


def _ls_is_v2(r: dict) -> bool:
    return any(str(r.get(k) or "").isupper() for k in ("run_type", "status")) or "project_id" in r


def _langsmith_model(run: dict) -> str | None:
    extra = run.get("extra") or {}
    params = extra.get("invocation_params") or {}
    meta = _ls_metadata(run)
    return params.get("model") or params.get("model_name") or meta.get("ls_model_name")


def _ls_usage(r: dict) -> dict | None:
    def num(k: str) -> int | None:
        v = r.get(k)
        return int(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else None

    i, o, total = num("prompt_tokens"), num("completion_tokens"), num("total_tokens")
    if i is None and o is None and total is None:
        return None
    usage = {"input_tokens": i or 0, "output_tokens": o or 0}
    if total is not None:
        usage["total_tokens"] = total
    for side, key in (("input", "prompt_token_details"), ("output", "completion_token_details")):
        d = r.get(key)
        d = d.get("raw") if isinstance(d, dict) and isinstance(d.get("raw"), dict) else d
        if isinstance(d, dict) and d:
            usage[f"{side}_details"] = d
    return usage


def _ls_cost(r: dict) -> float | None:
    total = _lf_num(r.get("total_cost"))
    if total is not None:
        return total
    parts = [x for x in (_lf_num(r.get("prompt_cost")), _lf_num(r.get("completion_cost"))) if x is not None]
    return sum(parts) if parts else None


def _ls_merge(rows: list[dict]) -> list[dict]:
    """One row per run id. A run read twice (once pending, once finished) keeps the finished copy's
    fields: copies are applied unfinished first, then by `inserted_at`."""

    def order(r: dict) -> tuple:
        return (r.get("end_time") is not None, _time(r.get("inserted_at")))

    by_id: dict[str, dict] = {}
    for r in sorted(rows, key=order):
        key = str(r.get("id"))
        by_id[key] = {**by_id[key], **{k: v for k, v in r.items() if v is not None}} if key in by_id else r
    return list(by_id.values())


def _ls_span(r: dict, parent: str | None) -> Span:
    run_type = _ls_lower(r.get("run_type")) or "chain"
    kind = _LANGSMITH_KIND.get(run_type, "component")
    status = _ls_lower(r.get("status"))
    stopped = status in _LANGSMITH_NOT_RUN
    error = (
        None
        if stopped
        else (r.get("error") or r.get("error_preview") or ("error" if status == "error" else None))
    )
    start = _time(r.get("start_time"))
    end = _time(r.get("end_time"))
    latency = _lf_num(r.get("latency_seconds"))
    if not end:
        end = start + (latency or 0.0)
    attrs: dict[str, Any] = {"langsmith_type": run_type}
    if status and status not in ("success", "error"):
        attrs["status"] = status
        if r.get("error"):
            attrs["status_detail"] = str(r["error"])[:500]
    model = _langsmith_model(r)
    if model:
        attrs["model"] = model
    if kind == "llm":  # chains may carry their subtree's totals: counting them again would double them
        usage, cost = _ls_usage(r), _ls_cost(r)
        if usage:
            attrs["usage"] = encode(usage)
        if cost is not None:
            attrs["cost_usd"] = cost
        first = _time(r.get("first_token_time"))
        if first and start and first >= start:
            attrs["ttft_s"] = first - start
    return Span(
        span_id=str(r.get("id")),
        parent_id=parent,
        name=str(r.get("name") or run_type),
        kind=kind,
        inputs=encode(r.get("inputs")),
        output=encode(r.get("outputs")),
        error=str(error) if error else None,
        start=start,
        end=max(end, start),
        attrs=attrs,
    )


def _ls_stat_scores(run: dict, subject: dict) -> list[dict]:
    """A run's `feedback_stats` as scores about `subject`: the mean of each numeric key, the most
    common label of a categorical one. Undated, so a feedback row on the same subject overrides them."""
    out = []
    for name, stats in (run.get("feedback_stats") or {}).items():
        avg = stats.get("avg") if isinstance(stats, dict) else stats
        values = stats.get("values") if isinstance(stats, dict) else None
        if isinstance(avg, (int, float)):
            out.append({"name": name, "value": avg, "dataType": "NUMERIC", "subject": subject})
        elif isinstance(values, dict) and values:
            label = min(values, key=lambda v: (-(values[v] or 0), v))
            out.append({"name": name, "value": label, "dataType": "CATEGORICAL", "subject": subject})
    return out


def _ls_score_rows(f: dict, run_trace: dict[str, str], roots: set[str]) -> list[dict]:
    """A LangSmith feedback row as the scores `_Scores` files by subject: on the trace (its root run
    or the trace), on one of its runs, or on the thread."""
    run_id = str(f["run_id"]) if f.get("run_id") else None
    tid = str(f["trace_id"]) if f.get("trace_id") else run_trace.get(run_id or "")
    if run_id and tid and run_id not in roots and run_id != tid:
        subject = {"kind": "observation", "id": run_id, "traceId": tid}  # one of the trace's runs
    elif tid:
        subject = {"kind": "trace", "id": tid}
    elif f.get("feedback_thread_id"):
        subject = {"kind": "session", "id": str(f["feedback_thread_id"])}
    else:
        return []  # feedback on a run not read, or on the whole project
    name = str(f.get("key") or "feedback")
    when = f.get("modified_at") or f.get("created_at")
    base = {"name": name, "subject": subject, "timestamp": when}
    out = []
    score, value = f.get("score"), f.get("value")
    if isinstance(score, (int, float)):  # bools too
        out.append({**base, "value": score, "dataType": "NUMERIC"})
    elif isinstance(value, str) and value:
        out.append({**base, "value": value, "dataType": "CATEGORICAL"})
    elif isinstance(value, (int, float)):
        out.append({**base, "value": value, "dataType": "NUMERIC"})
    if f.get("correction") not in (None, "", {}):
        out.append({**base, "value": f["correction"], "dataType": "CORRECTION"})
    return out


def from_langsmith(records: list[dict], feedback: str | None = None, threshold: float = 0.5) -> list[Trace]:
    """Traces from LangSmith records in any mix and order: v2 run rows (`/api/v2/runs/query`, pages or
    rows), `Client.list_runs` dumps, feedback rows, and `fiden import langsmith --save-raw` bundles."""
    runs: list[dict] = []
    fb_rows: list[dict] = []
    for r in langsmith_records(list(records)):
        kind = langsmith_row_kind(r)
        if kind == "run" and r.get("id") is not None:
            runs.append(r)
            for f in r.get("feedback") or []:  # explicitly attached to a dumped run
                if isinstance(f, dict):
                    fb_rows.append({"run_id": r["id"], "trace_id": _ls_trace_id(r), **f})
        elif kind == "feedback":
            fb_rows.append(r)
    by_trace: dict[str, list[dict]] = defaultdict(list)
    for r in _ls_merge(runs):
        by_trace[_ls_trace_id(r)].append(r)
    run_trace = {str(r.get("id")): tid for tid, rows in by_trace.items() for r in rows}

    built = []
    for tid, rows in by_trace.items():
        ids = {str(r.get("id")) for r in rows}

        def parent_of(r: dict, ids: set[str] = ids) -> tuple[str | None, bool]:
            """(nearest exported ancestor, whether the direct parent was missing)."""
            up = _ls_ancestors(r)
            for i, a in enumerate(reversed(up)):
                if a in ids:
                    return a, i > 0
            return None, bool(up)

        tops = [r for r in rows if parent_of(r)[0] is None]
        root = min(
            tops or rows,
            key=lambda r: (str(r.get("id")) != tid, _time(r.get("start_time")), str(r.get("id"))),
        )
        built.append((tid, rows, root, parent_of))
    roots = {str(root.get("id")) for _, _, root, _ in built}

    # feedback, most specific first (as Langfuse scores): the trace's own (its root run's stats and
    # rows), then its other runs', then its thread's
    scores = _Scores()
    for tid, rows, root, _ in built:
        for r in rows:
            subject = (
                {"kind": "trace", "id": tid}
                if r is root
                else {"kind": "observation", "id": str(r.get("id")), "traceId": tid}
            )
            for sc in _ls_stat_scores(r, subject):
                scores.add(sc)
    for f in fb_rows:
        for s in _ls_score_rows(f, run_trace, roots):
            scores.add(s)

    traces = []
    for tid, rows, root, parent_of in built:
        orphans, spans = 0, []
        for r in rows:
            p, missing = parent_of(r)
            orphans += missing and r is not root  # its parent was not read (outside the window)
            spans.append(_ls_span(r, None if r is root else p))
        root_span = next(s for s in spans if s.span_id == str(root.get("id")))
        status = _ls_lower(root.get("status"))
        if root_span.kind in ("agent", "component"):  # the root is the run itself, unless a bare call
            spans = [s for s in spans if s is not root_span]
            for s in spans:
                if s.parent_id == root_span.span_id:
                    s.parent_id = None
        thread = _ls_thread(root) or next((t for t in map(_ls_thread, rows) if t), None)
        meta: dict[str, Any] = {"source": "langsmith", "langsmith_api": "v2" if _ls_is_v2(root) else "v1"}
        if root.get("tags"):
            meta["tags"] = root["tags"]
        project = root.get("project_id") or root.get("session_id")
        if project:
            meta["project"] = str(project)
        if root.get("reference_example_id"):
            meta["reference_example"] = str(root["reference_example_id"])
        if status:
            meta["status"] = status
        if thread:  # one conversation is one statistical unit: its turns share a split and a bootstrap draw
            meta["thread"] = thread
            meta["group"] = f"langsmith-thread:{thread}"
        # what the model calls cost; else what LangSmith totalled on the root (subtree usage)
        costs = [s.attrs["cost_usd"] for s in spans if "cost_usd" in s.attrs]
        cost = sum(costs) if costs else _ls_cost(root)
        if cost is not None:
            meta["cost_usd"] = cost
        if orphans:
            meta["orphan_spans"] = orphans
        trace = Trace(
            trace_id=tid,
            name=str(root.get("name") or "run"),
            inputs=encode(root.get("inputs")),
            output=encode(root.get("outputs")),
            error=root_span.error,
            start=root_span.start,
            end=max([root_span.end, *(s.end for s in spans)]),
            spans=spans,
            meta=meta,
        )
        numeric, labels, correction = scores.for_trace(tid, thread)
        if status in _LANGSMITH_NOT_RUN:  # stopped or still running: unscored, never a failure
            trace.outcome = _outcome(None, numeric, None, threshold)
            what = "still running when read" if status == "pending" else f"{status}, did not finish"
            detail = what + (f": {root.get('error')}" if root.get("error") else "")
            trace.outcome.update(score=None, passed=None, unavailable=True, detail=detail[:500])
        else:
            trace.outcome = _outcome(trace.error, numeric, feedback, threshold)
        if labels:
            trace.outcome["feedback_labels"] = labels
        if correction is not None:
            trace.outcome["expected"] = correction  # a reviewer's corrected output
        traces.append(_finish(trace))
    return sorted(traces, key=lambda t: t.start)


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
    if _is_langsmith_page(first):  # a v2 query page or a saved bundle
        return "langsmith"
    if "id" not in first and any(isinstance(first.get(k), list) for k in _BUNDLE_KEYS):  # saved bundle
        return "langfuse"
    if langsmith_row_kind(first) is not None:
        return "langsmith"
    if "spans" not in first and langfuse_row_kind(first) is not None:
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
        obs = read_json_records(observations) if observations else None
        return fmt, from_langfuse(records, obs, feedback, threshold)
    if fmt == "fiden":
        return fmt, [Trace.from_dict(r) for r in records]
    raise ValueError(f"unknown format {fmt!r}")
