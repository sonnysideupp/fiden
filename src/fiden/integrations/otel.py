"""OpenTelemetry spans, live, into the active fiden trace.

Any OTel-instrumented framework (pydantic-ai and logfire, OpenInference instrumentors such as
smolagents', OpenLLMetry, GenAI semantic conventions) becomes fiden spans inside `fd.trace(...)`,
in-process, with no collector:

    from opentelemetry.sdk.trace import TracerProvider
    from fiden.integrations.otel import FidenSpanProcessor

    provider = TracerProvider()
    provider.add_span_processor(FidenSpanProcessor())
    # hand `provider` to the instrumentation (or logfire.configure(additional_span_processors=[...]))

    with fd.trace("run", inputs, case_id=case.id):
        agent.run(...)

A root OTel span joins the fiden trace that is active on the thread that starts it, under the
active fiden span; its children follow OTel's parent links, whatever thread they end on. Spans
started outside any fiden trace are ignored. Kinds, inputs and outputs, model names and token counts
are mapped with the same rules as `fiden import` uses for OTLP files. Needs `opentelemetry-sdk`
only to be passed to a TracerProvider; the mapping itself is plain Python."""

from __future__ import annotations

import json
import threading
from typing import Any

from fiden.tracing.codec import encode, plain
from fiden.tracing.recorder import current_span_id, current_trace, end_span, start_span
from fiden.tracing.sources.otlp import otel_io, otel_kind, otel_model, otel_name, otel_span_attrs, otel_usage
from fiden.tracing.span import Span

try:  # subclass the SDK's processor when it is installed, so the SDK's own hooks have defaults
    from opentelemetry.sdk.trace import SpanProcessor as _Base
except ImportError:  # pragma: no cover - only without opentelemetry-sdk
    _Base = object  # type: ignore[assignment,misc]


def _plain(v: Any) -> Any:
    """An attribute value as data: OTel attributes carry JSON strings, logfire may carry objects."""
    if isinstance(v, str) and v[:1] in '[{"':
        try:
            return json.loads(v)
        except json.JSONDecodeError:
            return v
    if hasattr(v, "model_dump"):
        try:
            return v.model_dump(mode="json")
        except Exception:  # noqa: BLE001
            return repr(v)
    if isinstance(v, (list, tuple)):
        return [_plain(x) for x in v]
    return v


def _last_user_text(messages: Any) -> Any:
    """The last user message's text in pydantic-ai's `all_messages` attribute."""
    for m in reversed(messages if isinstance(messages, list) else []):
        if isinstance(m, dict) and m.get("role") == "user":
            parts = [
                p.get("content")
                for p in m.get("parts", [])
                if isinstance(p, dict) and p.get("type") == "text"
            ]
            if parts:
                return "\n".join(str(t) for t in parts)
    return None


def _id(span: Any) -> int | None:
    ctx = span.get_span_context() if hasattr(span, "get_span_context") else getattr(span, "context", None)
    return getattr(ctx, "span_id", None)


def _error(span: Any) -> str | None:
    error = None
    status = getattr(span, "status", None)
    code = getattr(getattr(status, "status_code", None), "name", None)
    if code == "ERROR":
        error = getattr(status, "description", None) or "error"
    for ev in getattr(span, "events", None) or []:
        if getattr(ev, "name", None) == "exception":
            a = dict(getattr(ev, "attributes", None) or {})
            error = f"{a.get('exception.type', 'Error')}: {a.get('exception.message', '')}".strip()
    return error


class FidenSpanProcessor(_Base):
    """An OTel SpanProcessor that records spans into the active fiden trace (see the module doc).

    `skip` names plumbing spans (pydantic-ai's "running tools"): not recorded, their children move
    up. `annotate(otel_span_id, inputs=..., output=..., **attrs)` lets a model adapter attach what
    the model actually saw and said to its OTel span."""

    def __init__(self, skip: set[str] | None = None, source: str = "otel"):
        self.skip = {"running tools"} if skip is None else set(skip)
        self.source = source
        self._lock = threading.Lock()
        self._open: dict[int, Span] = {}  # otel span id -> open fiden span
        self._attach: dict[int, tuple[Any, str | None]] = {}  # otel span id -> (trace, fiden parent id)
        self._notes: dict[int, dict] = {}  # annotations, applied when the span ends
        self._closed: dict[int, Span] = {}  # recently ended spans, for a late annotation

    # -- the SDK's SpanProcessor interface ---------------------------------------------------------
    def on_start(self, span: Any, parent_context: Any = None) -> None:
        sid = _id(span)
        parent = getattr(span, "parent", None)
        pid = getattr(parent, "span_id", None) if parent is not None else None
        with self._lock:
            if pid is not None and pid in self._attach:
                trace, parent_id = self._attach[pid]
            else:
                trace, parent_id = current_trace(), current_span_id()
                if trace is None:
                    return
            if span.name in self.skip:
                self._attach[sid] = (trace, parent_id)
                return
            fs = start_span(
                "component", span.name, parent=parent_id, trace=trace, attrs={"source": self.source}
            )
            self._open[sid] = fs
            self._attach[sid] = (trace, fs.span_id)

    def on_end(self, span: Any) -> None:
        sid = _id(span)
        with self._lock:
            fs = self._open.pop(sid, None)
            self._attach.pop(sid, None)
            note = self._notes.pop(sid, None)
        if fs is None:
            return
        attrs = dict(getattr(span, "attributes", None) or {})
        fs.kind = otel_kind(attrs, span.name)
        fs.name = (
            otel_name(attrs, span.name)
            if fs.kind in ("tool", "agent")
            else str(attrs.get("logfire.msg") or span.name)
        )
        inputs, output = otel_io(attrs, [])
        if fs.kind == "agent" and "pydantic_ai.all_messages" in attrs and inputs is None:
            inputs = {"prompt": _last_user_text(_plain(attrs.get("pydantic_ai.all_messages")))}
        if fs.kind == "component" and inputs is None and output is None:
            inputs = {
                k: _plain(v) for k, v in attrs.items() if not k.startswith(("logfire.", "code."))
            } or None
        extra: dict[str, Any] = {}
        if (model := otel_model(attrs)) is not None:
            extra["model"] = model
        if (usage := otel_usage(attrs)) is not None:
            extra["usage"] = usage
        elif fs.kind == "agent" and attrs.get("gen_ai.aggregated_usage.input_tokens") is not None:
            extra["usage"] = {"input_tokens": attrs.get("gen_ai.aggregated_usage.input_tokens"),
                              "output_tokens": attrs.get("gen_ai.aggregated_usage.output_tokens")}  # fmt: skip
        # the rest of what an import keeps: the convention and original kind, cost, provider, tool
        # calls, documents, the prompt template and the execution-graph node
        for k, v in otel_span_attrs(attrs, fs.kind).items():
            extra.setdefault(k, plain(v))
        fs.inputs = encode(_plain(inputs))
        end_span(fs, _plain(output), _error(span), **extra)
        if note:
            self._apply(fs, note)
        with self._lock:
            self._closed[sid] = fs
            if len(self._closed) > 1000:
                del self._closed[next(iter(self._closed))]

    def shutdown(self) -> None:
        pass

    def force_flush(self, timeout_millis: int = 30000) -> bool:
        return True

    # -- for model adapters ------------------------------------------------------------------------
    def annotate(self, otel_span_id: int, **attrs: Any) -> None:
        """Attach the exact prompt (`inputs`), reply (`output`) and attributes to an OTel span's fiden
        span, now or when it ends."""
        with self._lock:
            fs = self._closed.get(otel_span_id)
            if fs is None:  # open or not started yet: applied when it ends, after the OTel mapping
                self._notes.setdefault(otel_span_id, {}).update(attrs)
                return
        self._apply(fs, dict(attrs))

    @staticmethod
    def _apply(fs: Span, attrs: dict) -> None:
        if "inputs" in attrs:
            fs.inputs = encode(attrs.pop("inputs"))
        if "output" in attrs:
            fs.output = encode(attrs.pop("output"))
        fs.attrs.update({k: encode(v) for k, v in attrs.items()})
