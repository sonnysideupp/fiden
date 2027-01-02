"""Run an OpenAI Agents SDK app on any fiden ChatModel, and trace it into fiden.

    from fiden.integrations.openai_agents import FidenModelProvider, use_fiden_tracing

    use_fiden_tracing()                       # once: SDK spans -> fiden spans, nothing sent to OpenAI
    provider = FidenModelProvider(make_llm("claude-code:haiku"))
    with fd.trace("run", {"question": q}, case_id=case.id):
        result = await Runner.run(triage_agent, q, run_config=RunConfig(model_provider=provider))

- `PromptedToolModel` implements the SDK's `Model` over a fiden ChatModel with `fiden.toolcall`:
  tools and handoffs (handoffs are tool calls in this SDK) are listed in the system prompt, and the
  reply's calls become `function_call` output items, so the runner executes tools and handoffs as
  usual. A call whose arguments can't be read goes to the SDK as written, which answers it with the
  same tool error a native model would get.
- `FidenTraceWriter` is the production path, one line in the app: `add_trace_processor(
  FidenTraceWriter("traces/prod.jsonl"))`. Each SDK trace, when it ends, is written as one fiden
  trace (`fiden.tracing.sources.openai_agents` maps it, the same mapping `fiden import
  openai-agents` applies to exported JSONL), with end-user ids stored hashed; the SDK's own exporter
  keeps running beside it. It also records what the SDK's export leaves out: a Responses API call's
  model, input and output, and a tool's result as the value it returned rather than its `str()`.
- `FidenProcessor` is an SDK `TracingProcessor` that records the SDK's own spans (agent, generation,
  function, handoff, guardrail) into the active `fd.trace(...)`, nested as the SDK nests them, with
  token usage and the reply's text tool-call trouble on llm spans. `use_fiden_tracing()` installs it
  with `set_trace_processors`, *replacing* the SDK's default exporter: tracing keeps running, and no
  trace leaves the machine.

Needs `openai-agents`."""

from __future__ import annotations

import asyncio
import contextlib
import json
import threading
import uuid
import weakref
from collections.abc import AsyncIterator
from typing import Any

try:
    from agents import Model, ModelProvider, ModelResponse, Usage
    from agents.tracing import TracingProcessor, generation_span, set_trace_processors
    from openai.types.responses import ResponseFunctionToolCall, ResponseOutputMessage, ResponseOutputText
except ImportError as exc:  # pragma: no cover - exercised only without the extra installed
    raise ImportError(
        "fiden.integrations.openai_agents needs the OpenAI Agents SDK: pip install openai-agents"
    ) from exc

from fiden import toolcall
from fiden.integrations._convert import responses_messages
from fiden.tracing.recorder import current_span_id, current_trace, end_span, start_span
from fiden.tracing.span import Span

_PROCESSORS: weakref.WeakSet = weakref.WeakSet()


def _specs(tools: list, handoffs: list) -> list[dict]:
    specs = [{"name": t.name, "description": getattr(t, "description", "") or "",
              "parameters": getattr(t, "params_json_schema", None) or {"type": "object", "properties": {}}}
             for t in tools if getattr(t, "name", None)]  # fmt: skip
    specs += [{"name": h.tool_name, "description": h.tool_description, "parameters": h.input_json_schema}
              for h in handoffs]  # fmt: skip
    return specs


class PromptedToolModel(Model):
    """The SDK's Model interface over a fiden ChatModel, with tool calling in text."""

    def __init__(
        self, chat: Any, model: str | None = None, max_tokens: int | None = None, reprompts: int = 1
    ):
        self.chat, self.max_tokens, self.reprompts = chat, max_tokens, reprompts
        self.model = model or toolcall.model_label(chat)

    async def get_response(
        self, system_instructions, input, model_settings, tools, output_schema, handoffs, tracing,
        *, previous_response_id=None, conversation_id=None, prompt=None, **kwargs,
    ) -> ModelResponse:  # fmt: skip
        specs = _specs(tools, handoffs)
        messages = responses_messages(system_instructions, input, specs)
        names = [s["name"] for s in specs]
        with generation_span(model=self.model, input=messages, disabled=tracing.is_disabled()) as span:
            turn = await asyncio.to_thread(
                toolcall.complete_tools, self.chat, messages, names, model=self.model,
                reprompts=self.reprompts, max_tokens=self.max_tokens,
            )  # fmt: skip
            reply = turn.reply
            output: list = []
            if reply.content or not reply.calls:
                output.append(ResponseOutputMessage(
                    id=f"msg_{uuid.uuid4().hex[:12]}", type="message", role="assistant", status="completed",
                    content=[ResponseOutputText(text=reply.content, type="output_text", annotations=[], logprobs=[])],
                ))  # fmt: skip
            for c in reply.calls:
                args = c.arguments if isinstance(c.arguments, str) else json.dumps(c.arguments)
                output.append(ResponseFunctionToolCall(
                    id=f"fc_{uuid.uuid4().hex[:12]}", call_id=c.id, type="function_call", name=c.name, arguments=args,
                ))  # fmt: skip
            i, o, _ = turn.usage
            span.span_data.output = [{"role": "assistant", "content": turn.text}]
            span.span_data.usage = {"input_tokens": i, "output_tokens": o}
            for proc in list(_PROCESSORS):
                proc.annotate(span.span_id, **turn.attrs())
            usage = Usage(requests=turn.calls, input_tokens=i, output_tokens=o, total_tokens=i + o)
            return ModelResponse(output=output, usage=usage, response_id=None)

    async def stream_response(self, *args, **kwargs) -> AsyncIterator:  # pragma: no cover
        raise NotImplementedError("PromptedToolModel does not stream; use Runner.run")
        yield  # makes this an async generator


class FidenModelProvider(ModelProvider):
    """Every agent's model resolves to one fiden ChatModel, or to `models[name]` when an agent
    names one (`Agent(model="sonnet")` with `models={"sonnet": make_llm("claude-code:sonnet")}`)."""

    def __init__(self, chat: Any, models: dict[str, Any] | None = None, **kw: Any):
        self._default = PromptedToolModel(chat, **kw)
        self._models = {name: PromptedToolModel(m, **kw) for name, m in (models or {}).items()}

    def get_model(self, model_name: str | None) -> Model:
        return self._models.get(model_name or "", self._default)


_KIND = {"agent": "agent", "generation": "llm", "response": "llm", "function": "tool",
         "handoff": "component", "guardrail": "component", "custom": "component", "mcp_tools": "component"}  # fmt: skip


class FidenProcessor(TracingProcessor):
    """SDK spans -> fiden spans in the fiden trace that was active when the SDK trace started."""

    def __init__(self):
        self._lock = threading.Lock()
        self._traces: dict[str, tuple[Any, str | None]] = {}  # sdk trace id -> (fiden trace, parent span id)
        self._spans: dict[str, Span] = {}  # sdk span id -> open fiden span
        self._attach: dict[str, tuple[Any, str | None]] = {}  # sdk span id -> (trace, fiden parent id)
        self._notes: dict[str, dict] = {}
        _PROCESSORS.add(self)

    def on_trace_start(self, trace) -> None:
        t = current_trace()
        if t is not None:
            with self._lock:
                self._traces[trace.trace_id] = (t, current_span_id())

    def on_trace_end(self, trace) -> None:
        with self._lock:
            self._traces.pop(trace.trace_id, None)

    def on_span_start(self, span) -> None:
        with self._lock:
            if span.parent_id and span.parent_id in self._attach:
                t, parent = self._attach[span.parent_id]
            elif span.trace_id in self._traces:
                t, parent = self._traces[span.trace_id]
            else:
                return
            data = span.span_data
            kind = _KIND.get(data.type)
            if kind is None:  # task / turn spans are plumbing: children attach to the nearest recorded parent
                self._attach[span.span_id] = (t, parent)
                return
            name = {
                "agent": lambda: str(data.name),
                "generation": lambda: str(getattr(data, "model", None) or "llm"),
                "response": lambda: "llm",
                "function": lambda: data.name,
                "handoff": lambda: "handoff",
                "guardrail": lambda: f"guardrail:{data.name}",
            }.get(data.type, lambda: str(getattr(data, "name", data.type)))()
            s = start_span(
                kind, name, parent=parent, trace=t, attrs={"source": "openai-agents", "sdk_type": data.type}
            )
            self._spans[span.span_id] = s
            self._attach[span.span_id] = (t, s.span_id)

    def on_span_end(self, span) -> None:
        with self._lock:
            s = self._spans.pop(span.span_id, None)
            self._attach.pop(span.span_id, None)
            note = self._notes.pop(span.span_id, None)
        if s is None:
            return
        data = span.span_data
        error = f"{span.error.get('message')}: {span.error.get('data')}" if span.error else None
        if data.type == "generation":
            s.inputs = _encode({"messages": data.input})
            end_span(s, data.output, error, model=data.model, usage=data.usage, **(note or {}))
        elif data.type == "function":
            try:
                s.inputs = _encode(json.loads(data.input or "{}"))
            except (json.JSONDecodeError, TypeError):
                s.inputs = _encode(data.input)
            out = (
                data.output
                if isinstance(data.output, (str, int, float, dict, list, type(None)))
                else str(data.output)
            )
            end_span(s, out, error)
        elif data.type == "handoff":
            s.name = f"handoff:{data.from_agent}->{data.to_agent}"
            s.inputs = _encode({"from": data.from_agent})
            end_span(s, {"to": data.to_agent}, error)
        else:
            exported = data.export() or {}
            end_span(s, None, error, **{k: v for k, v in exported.items() if k not in ("type", "name")})

    def annotate(self, sdk_span_id: str, **attrs: Any) -> None:
        """Extra attributes for a span, recorded when it ends."""
        with self._lock:
            self._notes.setdefault(sdk_span_id, {}).update(attrs)

    def shutdown(self) -> None:
        pass

    def force_flush(self) -> None:
        pass


def _encode(value: Any) -> Any:
    from fiden.tracing.codec import encode

    return encode(value)


def use_fiden_tracing() -> FidenProcessor:
    """Replace the SDK's default OpenAI trace exporter with fiden: no trace leaves the machine."""
    proc = FidenProcessor()
    set_trace_processors([proc])
    return proc


class FidenTraceWriter(TracingProcessor):
    """Every SDK trace, when it ends, as one fiden trace appended to `path` (a `TraceStore`):

        from agents import add_trace_processor
        from fiden.integrations.openai_agents import FidenTraceWriter

        add_trace_processor(FidenTraceWriter("traces/prod.jsonl"))

    `user_ids` is how the end user in the trace's metadata (`user_id`) is stored: "hash" (default;
    keyed with FIDEN_USER_ID_SALT), "keep" or "drop", as `[privacy] user_ids` in fiden.toml. What
    a span records follows the SDK's own switch (`RunConfig(trace_include_sensitive_data=False)`
    keeps model inputs and outputs out of spans, and so out of the file). A trace still open when the
    app shuts down is written as far as it got, marked `meta["unfinished"]`."""

    def __init__(self, path: str | Any = "traces/prod.jsonl", *, user_ids: str = "hash"):
        import os

        from fiden.tracing.production import SALT_ENV, UserIds
        from fiden.tracing.store import TraceStore

        self._store = TraceStore(path)
        self._policy = UserIds(user_ids, (os.environ.get(SALT_ENV) or "").strip() or None)
        self._lock = threading.Lock()
        self._open: dict[
            str, tuple[dict | None, list[dict]]
        ] = {}  # sdk trace id -> (its export, span exports)

    def on_trace_start(self, trace) -> None:
        head = trace.export()
        with self._lock:
            _, rows = self._open.get(trace.trace_id, (None, []))
            self._open[trace.trace_id] = (head, rows)

    def on_trace_end(self, trace) -> None:
        with self._lock:
            head, rows = self._open.pop(trace.trace_id, (None, []))
        self._write(trace.export() or head, rows)

    def on_span_start(self, span) -> None:
        pass

    def on_span_end(self, span) -> None:
        row = span.export()
        if row is None:  # tracing disabled for this span
            return
        data, sd = span.span_data, row.get("span_data") or {}
        if data.type == "response":  # what the SDK's export leaves on the live span
            if getattr(data, "response", None) is not None:
                sd["response"] = data.response.model_dump(mode="json", exclude_none=True)
            if getattr(data, "input", None) is not None:
                sd["input"] = _jsonable(data.input)
        elif data.type == "function" and data.output is not None:
            sd["output"] = _jsonable(data.output)  # the value, not its str()
        row["span_data"] = sd
        with self._lock:
            head, rows = self._open.get(span.trace_id, (None, []))
            rows.append(row)
            self._open[span.trace_id] = (head, rows)

    def _write(self, head: dict | None, rows: list[dict], unfinished: bool = False) -> None:
        from fiden.tracing.production import apply_user_ids
        from fiden.tracing.sources.openai_agents import from_openai_agents

        traces = from_openai_agents(([head] if head else []) + rows)
        apply_user_ids(traces, self._policy)
        for t in traces:
            if unfinished:
                t.meta["unfinished"] = True
            self._store.save(t)

    def shutdown(self) -> None:
        with self._lock:
            pending, self._open = self._open, {}
        for head, rows in pending.values():
            if rows:
                self._write(head, rows, unfinished=True)

    def force_flush(self) -> None:
        pass


def _jsonable(value: Any) -> Any:
    """`value` as JSON data: itself when it is, a pydantic model's `model_dump`, else its text."""
    try:
        json.dumps(value)
        return value
    except (TypeError, ValueError):
        pass
    if hasattr(value, "model_dump"):
        with contextlib.suppress(Exception):  # a model that cannot dump itself is kept as text
            return value.model_dump(mode="json")
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    return str(value)
