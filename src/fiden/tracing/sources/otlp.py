"""OpenTelemetry (OTLP/JSON): OpenInference (every span kind, sessions, the execution graph, inline
annotations), the OpenTelemetry GenAI conventions (`gen_ai.*`, both the current message attributes
and the older prompt/completion events), OpenLLMetry / Traceloop (`traceloop.*` workflow, task,
agent and tool spans, association properties, and the flattened `gen_ai.prompt.0.content` messages
of its releases before 0.50) and fiden's own export, detecting per span which one it uses. Any
OTel-instrumented agent works, in any language. Phoenix (`fiden.tracing.sources.phoenix`) is read
through `otel_traces` here."""

from __future__ import annotations

from collections import defaultdict
from typing import Any

from fiden.tracing.codec import encode
from fiden.tracing.langfuse_api import FIDEN_SCORE_PREFIX
from fiden.tracing.production import from_otel, otel_tools
from fiden.tracing.sources import TraceSource, report
from fiden.tracing.sources._common import finish_trace, maybe_json, nanos, number, placement, run_outcome
from fiden.tracing.span import KINDS, Span, Trace
from fiden.tracing.tree import detach_root, pick_root

# -- OpenTelemetry: OpenInference and the GenAI conventions ---------------------------------------------
#
# A span says what it is in one of two vocabularies. fiden reads both and records which it saw in
# `attrs.semconv`; a span carrying both (Phoenix keeps the GenAI originals next to its conversion)
# is read OpenInference first, as Phoenix does on a conflict.
#
# - OpenInference (https://github.com/Arize-ai/openinference/tree/main/spec, Apache-2.0):
#   `openinference.span.kind` is one of the kinds in OPENINFERENCE_KINDS, lists of objects are
#   flattened (`llm.input_messages.0.message.role`), `session.id` names the conversation and
#   `graph.node.*` places the span in the agent's execution graph.
# - OpenTelemetry GenAI (https://github.com/open-telemetry/semantic-conventions-genai):
#   `gen_ai.operation.name` says what ran, messages are JSON (`gen_ai.input.messages`) and
#   `gen_ai.conversation.id` names the conversation.
#
# - OpenLLMetry / Traceloop (https://github.com/traceloop/openllmetry, Apache-2.0; the names are
#   `opentelemetry.semconv_ai.SpanAttributes`, package opentelemetry-semantic-conventions-ai 0.5):
#   `traceloop.span.kind` (workflow, task, agent, tool) marks the spans its decorators make, with the
#   function's arguments and return value as JSON in `traceloop.entity.input` / `.output` (the input
#   is `{"args": [...], "kwargs": {...}}`), `traceloop.entity.name` and `traceloop.workflow.name`;
#   `traceloop.association.properties.<key>` carries what `Traceloop.set_association_properties`
#   was given (`user_id`, `session_id`, ...) on every span below it. Its instrumentations write the
#   GenAI conventions since 0.50; before, model calls said `llm.request.type` (chat, completion,
#   embedding, rerank) and flattened messages: `gen_ai.prompt.N.role` / `.content` / `.tool_call_id`
#   / `.tool_calls.M.{id,name,arguments}`, the same under `gen_ai.completion.N` with
#   `.finish_reason`, and the tools given as `llm.request.functions.N.{name,description,parameters}`
#   (opentelemetry-instrumentation-openai 0.40, shared/chat_wrappers.py).
#
# The older GenAI prompt and completion events, logfire's attributes and fiden's own export
# (`fiden.*`) are read too.

# Every value of `openinference.span.kind` in the current spec (spec/general/span-kinds.md), and
# what each is to fiden. The original stays in `attrs["openinference.span.kind"]`.
OPENINFERENCE_KINDS = {
    "LLM": "llm",
    "DECISION": "llm",  # a decision model: a model call whose answers are typed rather than text
    "TOOL": "tool",
    "AGENT": "agent",
    "RETRIEVER": "retriever",
    "RERANKER": "retriever",
    "EMBEDDING": "retriever",
    "CHAIN": "component",
    "PROMPT": "component",  # the rendering of a prompt template
    "GUARDRAIL": "component",
    "EVALUATOR": "component",
}  # UNKNOWN (an SDK's fallback) is left to the attributes, like a span with no kind
# `gen_ai.operation.name` values (model/gen-ai/registry.yaml); unlisted ones (memory writes, user
# speech) are components. The original stays in `attrs["gen_ai.operation.name"]`.
GENAI_OPERATIONS = {
    "chat": "llm",
    "text_completion": "llm",
    "generate_content": "llm",
    "completion": "llm",  # pre-1.0 instrumentations
    "realtime_inference": "llm",
    "embeddings": "retriever",
    "retrieval": "retriever",
    "retrieve": "retriever",
    "search_memory": "retriever",
    "execute_tool": "tool",
    "invoke_agent": "agent",
    "create_agent": "agent",
    "plan": "agent",
    "invoke_runner": "agent",
    "invoke_workflow": "component",
}
# `traceloop.span.kind` values (TraceloopSpanKindValues); a workflow is the run, a task a step in it.
TRACELOOP_KINDS = {"workflow": "component", "task": "component", "agent": "agent", "tool": "tool"}
# `llm.request.type` values (LLMRequestTypeValues) of OpenLLMetry's model-call spans before 0.50
LLM_REQUEST_TYPES = {"chat": "llm", "completion": "llm", "embedding": "retriever", "rerank": "retriever"}
TRACELOOP_PROPS = "traceloop.association.properties."
GRAPH_KEYS = ("graph.node.id", "graph.node.parent_id", "graph.node.name")
_OI_KEYS = ("openinference.", "llm.model_name", "llm.input_messages", "llm.output_messages", "llm.token_count.",
            "llm.cost.", "llm.provider", "llm.system", "llm.invocation_parameters", "llm.prompt_template.",
            "llm.tools", "input.value", "output.value", "retrieval.", "reranker.",
            "embedding.", "decision.", "tool.name", "tool.id", "session.id", "graph.node.", "agent.name",
            "annotations.", "evaluations.", "trace.annotations.", "trace.evaluations.")  # fmt: skip


def _any(v: dict) -> Any:
    """An OTLP AnyValue."""
    if not isinstance(v, dict):
        return v
    if "stringValue" in v:
        return v["stringValue"]
    try:
        if "intValue" in v:
            return int(v["intValue"])
        if "doubleValue" in v:
            return float(v["doubleValue"])
    except (TypeError, ValueError):  # a malformed number: kept as sent, never a crash
        return v.get("intValue", v.get("doubleValue"))
    if "boolValue" in v:
        return bool(v["boolValue"])
    if "arrayValue" in v:
        inner = v["arrayValue"] if isinstance(v["arrayValue"], dict) else {}
        return [_any(x) for x in _list(inner.get("values"))]
    if "kvlistValue" in v:
        inner = v["kvlistValue"] if isinstance(v["kvlistValue"], dict) else {}
        return _attrs(inner.get("values"))
    if "bytesValue" in v:
        return v["bytesValue"]
    return None


def _list(value: Any) -> list:
    return value if isinstance(value, list) else []


def _attrs(items: list[dict] | None) -> dict[str, Any]:
    return {
        str(a["key"]): _any(a.get("value", {})) for a in _list(items) if isinstance(a, dict) and "key" in a
    }


def _indexed(attrs: dict, prefix: str) -> list[dict] | None:
    """Flattened lists: `prefix.0.role`, `prefix.0.content`, ... as [{"role": ..., "content": ...}]
    (OpenLLMetry's prompts, every OpenInference list of objects)."""
    rows: dict[int, dict] = defaultdict(dict)
    for k, v in attrs.items():
        if k.startswith(prefix + "."):
            idx, _, field = k[len(prefix) + 1 :].partition(".")
            if idx.isdigit() and field:
                rows[int(idx)][field] = v
    return [rows[i] for i in sorted(rows)] or None


def _count(v: Any) -> int | None:
    x = number(v)
    return int(x) if x is not None else None


def _event_attrs(e: dict) -> dict:
    a = e.get("attributes")
    return a if isinstance(a, dict) else _attrs(a)


def _event(events: list[dict], name: str, key: str) -> Any:
    for e in events or []:
        if e.get("name") == name:
            a = _event_attrs(e)
            if key in a:
                return maybe_json(a[key])
    return None


def semconv(attrs: dict) -> str | None:
    """Which conventions a span's attributes follow: "openinference", "genai", both, or None; with
    "+traceloop" (or "traceloop" alone) when OpenLLMetry's own `traceloop.*` attributes are there."""
    oi = any(k.startswith(_OI_KEYS) for k in attrs)
    genai = any(k.startswith("gen_ai.") for k in attrs)
    base = "openinference+genai" if oi and genai else "openinference" if oi else "genai" if genai else None
    if any(k.startswith("traceloop.") or k == "llm.request.type" for k in attrs):
        return f"{base}+traceloop" if base else "traceloop"
    return base


def _ol_messages(attrs: dict, prefix: str) -> list[dict] | None:
    """OpenLLMetry's flattened messages before 0.50 (`gen_ai.prompt.0.role`, `.content`,
    `.tool_call_id`, `.tool_calls.0.name`, ...) as chat messages with their tool calls."""
    rows = _indexed(attrs, prefix)
    if not rows:
        return None
    out = []
    for r in rows:
        m = {k: maybe_json(v) if k == "content" else v for k, v in r.items() if "." not in k}
        if calls := _indexed(r, "tool_calls"):
            m["tool_calls"] = [
                {k: maybe_json(v) if k == "arguments" else v for k, v in c.items()} for c in calls
            ]
        out.append(m)
    return out


def _traceloop_entity(value: Any, inputs: bool) -> Any:
    """A Traceloop decorator's recorded arguments (`{"args": [...], "kwargs": {...}}`) as what the
    function was called with: its keyword arguments, or its one positional argument, else both as
    recorded; a return value is kept as it is."""
    v = maybe_json(value)
    if not inputs or not isinstance(v, dict) or set(v) - {"args", "kwargs"}:
        return v
    args = v.get("args") if isinstance(v.get("args"), list) else []
    kwargs = v.get("kwargs") if isinstance(v.get("kwargs"), dict) else {}
    if not args:
        return kwargs
    if len(args) == 1 and not kwargs:
        return args[0]
    return v


def _oi_tool_call(c: dict) -> dict:
    call = {
        "id": c.get("tool_call.id"),
        "name": c.get("tool_call.function.name"),
        "arguments": maybe_json(c.get("tool_call.function.arguments")),
    }
    return {k: v for k, v in call.items() if v is not None}


def _oi_messages(attrs: dict, prefix: str) -> list[dict] | None:
    """OpenInference messages (`llm.input_messages.0.message.role`, ...) as chat messages: role,
    content (or the content parts), name, tool calls, the tool call answered."""
    rows = _indexed(attrs, prefix)
    if not rows:
        v = maybe_json(attrs.get(prefix))
        return v if isinstance(v, list) and v else None
    out = []
    for r in rows:
        m = {dst: r[src] for src, dst in (("message.role", "role"), ("message.content", "content"),
             ("message.name", "name"), ("message.tool_call_id", "tool_call_id")) if r.get(src) is not None}  # fmt: skip
        parts = _indexed(r, "message.contents")
        if parts and "content" not in m:
            m["content"] = [{k.removeprefix("message_content."): v for k, v in p.items()} for p in parts]
        if calls := _indexed(r, "message.tool_calls"):
            m["tool_calls"] = [_oi_tool_call(c) for c in calls]
        if r.get("message.function_call_name"):
            m["function_call"] = {"name": r["message.function_call_name"],
                                  "arguments": maybe_json(r.get("message.function_call_arguments_json"))}  # fmt: skip
        out.append(m)
    return out


def _oi_documents(attrs: dict, prefix: str) -> list[dict] | None:
    """OpenInference documents (`retrieval.documents.0.document.content`, ...) as
    [{"id", "content", "score", "metadata"}]; metadata may be a JSON string or flattened further."""
    rows = _indexed(attrs, prefix)
    if not rows:
        v = maybe_json(attrs.get(prefix))
        return v if isinstance(v, list) and v else None
    docs = []
    for r in rows:
        d: dict[str, Any] = {}
        for k, v in r.items():
            key = k.removeprefix("document.")
            if key.startswith("metadata."):
                d.setdefault("metadata", {})[key[len("metadata.") :]] = v
            else:
                d[key] = maybe_json(v) if key == "metadata" else v
        docs.append(d)
    return docs


def _genai_messages(attrs: dict, key: str) -> Any:
    """`gen_ai.input.messages` with `gen_ai.system_instructions` in front as a system message: the
    current GenAI conventions keep the system prompt apart from the messages."""
    messages = maybe_json(attrs.get(key))
    system = maybe_json(attrs.get("gen_ai.system_instructions"))
    if key == "gen_ai.input.messages" and system is not None and isinstance(messages, list):
        parts = system if isinstance(system, list) else [{"type": "text", "content": system}]
        return [{"role": "system", "parts": parts}, *messages]
    return messages


def _otel_io(attrs: dict, events: list[dict]) -> tuple[Any, Any]:
    if "fiden.inputs" in attrs or "fiden.output" in attrs:  # fiden's own export: exact values
        return maybe_json(attrs.get("fiden.inputs")), maybe_json(attrs.get("fiden.output"))
    if (
        "traceloop.entity.input" in attrs or "traceloop.entity.output" in attrs
    ):  # a Traceloop decorator's span
        return (_traceloop_entity(attrs.get("traceloop.entity.input"), True),
                _traceloop_entity(attrs.get("traceloop.entity.output"), False))  # fmt: skip
    inputs: Any = None
    for k in (
        "input.value",
        "gen_ai.input.messages",
        "gen_ai.tool.call.arguments",
        "gen_ai.prompt",
        "tool_arguments",
    ):  # fmt: skip  (the last: logfire / pydantic-ai)
        if k in attrs:
            inputs = _genai_messages(attrs, k)
            break
    output = next(
        (
            maybe_json(attrs[k])
            for k in (
                "output.value",
                "gen_ai.output.messages",
                "gen_ai.tool.call.result",
                "gen_ai.completion",
                "tool_response",  # logfire / pydantic-ai
                "final_result",
            )
            if k in attrs
        ),
        None,
    )
    if inputs is None:
        inputs = (
            _oi_messages(attrs, "llm.input_messages")
            or maybe_json(attrs.get("gen_ai.retrieval.query.text"))
            or maybe_json(attrs.get("reranker.query"))
            or _embedding_texts(attrs)
            or maybe_json(attrs.get("llm.prompt_template.variables"))
            or _ol_messages(attrs, "gen_ai.prompt")
            or _event(events, "gen_ai.content.prompt", "gen_ai.prompt")
        )
    if output is None:
        output = (
            _oi_messages(attrs, "llm.output_messages")
            or _oi_documents(attrs, "retrieval.documents")
            or _oi_documents(attrs, "reranker.output_documents")
            or maybe_json(attrs.get("gen_ai.retrieval.documents"))
            or _ol_messages(attrs, "gen_ai.completion")
            or _event(events, "gen_ai.content.completion", "gen_ai.completion")
        )
    return inputs, output


def _embedding_texts(attrs: dict) -> list[str] | None:
    """The texts an embedding call embedded (never the vectors: they are bulk, not behavior)."""
    rows = _indexed(attrs, "embedding.embeddings") or []
    texts = [r["embedding.text"] for r in rows if r.get("embedding.text") is not None]
    return texts or None


def _otel_kind(attrs: dict, name: str = "") -> str:
    if attrs.get("fiden.kind") in KINDS:
        return attrs["fiden.kind"]
    if attrs.get("logfire.span_type") == "log":
        return "component"
    oi = str(attrs.get("openinference.span.kind", "")).upper()
    if oi in OPENINFERENCE_KINDS:
        return OPENINFERENCE_KINDS[oi]
    # before the GenAI fallbacks: OpenLLMetry puts `gen_ai.agent.name` on every span inside an agent
    tl = str(attrs.get("traceloop.span.kind") or "").lower()
    if tl in TRACELOOP_KINDS:
        return TRACELOOP_KINDS[tl]
    req = str(attrs.get("llm.request.type") or "").lower()
    if req in LLM_REQUEST_TYPES:
        return LLM_REQUEST_TYPES[req]
    op = attrs.get("gen_ai.operation.name")
    if op in GENAI_OPERATIONS:
        return GENAI_OPERATIONS[op]
    if op:
        return "component"
    if "gen_ai.tool.name" in attrs or "tool.name" in attrs:
        return "tool"
    if "decision.model_name" in attrs:
        return "llm"
    if any(
        k in attrs for k in ("gen_ai.request.model", "llm.model_name", "gen_ai.system")
    ) or name.startswith("chat "):
        return "llm"
    if "gen_ai.agent.name" in attrs or "agent_name" in attrs or "agent.name" in attrs:
        return "agent"
    return "component"


# (input, output, total, cache read, reasoning) token-count attributes, OpenInference first
_USAGE = (
    ("llm.token_count.prompt", "llm.token_count.completion", "llm.token_count.total",
     "llm.token_count.prompt_details.cache_read", "llm.token_count.completion_details.reasoning"),
    ("decision.token_count.input", "decision.token_count.output", None, None, None),
    ("gen_ai.usage.input_tokens", "gen_ai.usage.output_tokens", None,
     "gen_ai.usage.cache_read.input_tokens", "gen_ai.usage.reasoning.output_tokens"),
    ("gen_ai.usage.prompt_tokens", "gen_ai.usage.completion_tokens", None, None, None),
    ("llm.usage.prompt_tokens", "llm.usage.completion_tokens", "llm.usage.total_tokens", None, None),
)  # fmt: skip


# cache writes, which the table above leaves out: GenAI, then OpenInference, then OpenLLMetry's names
# (`cache_creation.input_tokens` since semconv-ai 0.5, `cache_creation_input_tokens` before)
_CACHE_WRITE = ("gen_ai.usage.cache_write.input_tokens", "llm.token_count.prompt_details.cache_write",
                "gen_ai.usage.cache_creation.input_tokens", "gen_ai.usage.cache_creation_input_tokens")  # fmt: skip
# what a row of the table leaves out, under the other names OpenLLMetry has used for it
_USAGE_ALT = {
    "total_tokens": ("gen_ai.usage.total_tokens", "llm.usage.total_tokens"),
    "cache_read_input_tokens": ("gen_ai.usage.cache_read.input_tokens", "gen_ai.usage.cache_read_input_tokens"),
    "reasoning_tokens": ("gen_ai.usage.reasoning.output_tokens", "gen_ai.usage.reasoning_tokens",
                         "llm.usage.reasoning_tokens"),
}  # fmt: skip


def otel_usage(attrs: dict) -> dict | None:
    """Token counts of a model-call span, in OpenInference (`llm.token_count.*`, or
    `decision.token_count.*` on a decision span), GenAI (`gen_ai.usage.*`) or OpenLLMetry
    (`llm.usage.*`) attributes."""
    for i, o, total, cached, reasoning in _USAGE:
        if attrs.get(i) is None and attrs.get(o) is None and (total is None or attrs.get(total) is None):
            continue
        usage = {"input_tokens": _count(attrs.get(i)) or 0, "output_tokens": _count(attrs.get(o)) or 0}
        for key, attr in (("total_tokens", total), ("cache_read_input_tokens", cached),
                          ("reasoning_tokens", reasoning)):  # fmt: skip
            if attr and (n := _count(attrs.get(attr))) is not None:
                usage[key] = n
        for key, alts in _USAGE_ALT.items():
            if (
                key not in usage
                and (n := next((c for a in alts if (c := _count(attrs.get(a))) is not None), None))
                is not None
            ):
                usage[key] = n
        if (
            n := next((c for k in _CACHE_WRITE if (c := _count(attrs.get(k))) is not None), None)
        ) is not None:
            usage["cache_write_input_tokens"] = n
        return usage
    return None


def otel_model(attrs: dict) -> str | None:
    """The model a span called: OpenInference's LLM, decision, embedding or reranker model, else
    the GenAI request's (what was configured) or response's model."""
    for k in ("llm.model_name", "llm.response.model_name", "llm.request.model_name", "decision.model_name",
              "decision.response.model_name", "decision.request.model_name", "embedding.model_name",
              "reranker.model_name", "gen_ai.request.model", "gen_ai.response.model"):  # fmt: skip
        if attrs.get(k):
            return str(attrs[k])
    return None


def otel_cost(attrs: dict) -> float | None:
    """A model call's cost in USD (OpenInference `llm.cost.*`; the GenAI conventions have none)."""
    total = number(attrs.get("llm.cost.total"))
    if total is not None:
        return total
    parts = [
        x
        for x in (number(attrs.get("llm.cost.prompt")), number(attrs.get("llm.cost.completion")))
        if x is not None
    ]
    return sum(parts) if parts else None


def otel_session(attrs: dict) -> str | None:
    """The conversation a span belongs to: OpenInference `session.id`, GenAI `gen_ai.conversation.id`,
    or the `session_id` OpenLLMetry's association properties carry."""
    s = (
        attrs.get("session.id")
        or attrs.get("gen_ai.conversation.id")
        or attrs.get(TRACELOOP_PROPS + "session_id")
    )
    return str(s) if s not in (None, "") else None


def otel_name(attrs: dict, default: str) -> str:
    """A span's name: the tool or agent it is, when the attributes say."""
    return str(
        attrs.get("gen_ai.tool.name") or attrs.get("tool.name") or attrs.get("gen_ai.agent.name")
        or attrs.get("agent.name") or attrs.get("agent_name") or default
    )  # fmt: skip


_GENAI_AGENT_OPS = ("invoke_agent ", "create_agent ")


def _run_name(attrs: dict, default: str) -> str:
    """A run's name: the one its code gave it (the agent's name, the Vercel AI SDK's `functionId`,
    OpenLLMetry's workflow name) over the span name, which GenAI spans build from the model
    (`invoke_agent gpt-5`)."""
    for key in ("gen_ai.agent.name", "ai.telemetry.functionId", "traceloop.workflow.name", "agent.name"):
        if attrs.get(key) not in (None, ""):
            return str(attrs[key])
    return default


def _tool_calls(attrs: dict) -> list[dict] | None:
    """The tool calls a model call asked for, from its output messages in either convention."""
    calls = [c for m in _oi_messages(attrs, "llm.output_messages") or [] if isinstance(m, dict)
             for c in m.get("tool_calls") or []]  # fmt: skip
    if not calls:  # OpenLLMetry before 0.50: gen_ai.completion.N.tool_calls.M.*
        calls = [c for m in _ol_messages(attrs, "gen_ai.completion") or [] for c in m.get("tool_calls") or []]
    if not calls:
        out = maybe_json(attrs.get("gen_ai.output.messages"))
        for m in out if isinstance(out, list) else []:
            for p in (m.get("parts") or []) if isinstance(m, dict) else []:
                if isinstance(p, dict) and p.get("type") == "tool_call":
                    call = {
                        "id": p.get("id"),
                        "name": p.get("name"),
                        "arguments": maybe_json(p.get("arguments")),
                    }
                    calls.append({k: v for k, v in call.items() if v is not None})
    return calls or None


def _prompt(attrs: dict) -> dict | None:
    """The prompt template a span rendered or used (OpenInference `llm.prompt_template.*`,
    `prompt.*`; GenAI `gen_ai.prompt.name`/`version`)."""
    p = {
        "name": attrs.get("gen_ai.prompt.name"),
        "id": attrs.get("prompt.id"),
        "version": attrs.get("llm.prompt_template.version") or attrs.get("gen_ai.prompt.version"),
        "template": attrs.get("llm.prompt_template.template"),
        "variables": maybe_json(
            attrs.get("llm.prompt_template.variables") or attrs.get("gen_ai.prompt.variables")
        ),
        "url": attrs.get("prompt.url"),
        "vendor": attrs.get("prompt.vendor"),
    }
    p = {k: v for k, v in p.items() if v not in (None, "")}
    return p or None


def otel_span_attrs(attrs: dict, kind: str) -> dict[str, Any]:
    """What fiden keeps of a span's attributes: the convention and the original kind, the model,
    tokens (`usage`), cost (`cost_usd`), provider, tool call id, the tool calls a model asked for,
    retrieved documents, the prompt template, and the execution-graph node (`graph.node.*`)."""
    out: dict[str, Any] = {}
    if conv := semconv(attrs):
        out["semconv"] = conv
    oi = str(attrs.get("openinference.span.kind") or "").upper()
    if oi:
        out["openinference.span.kind"] = oi
    if op := attrs.get("gen_ai.operation.name"):
        out["gen_ai.operation.name"] = str(op)
    if model := otel_model(attrs):
        out["model"] = model
    model_call = kind == "llm" or oi in ("EMBEDDING", "RERANKER") or op == "embeddings"
    if model_call and (usage := otel_usage(attrs)):
        out["usage"] = encode(usage)
    if (cost := otel_cost(attrs)) is not None:
        out["cost_usd"] = cost
    provider = (attrs.get("llm.provider") or attrs.get("decision.provider") or attrs.get("gen_ai.provider.name")
                or attrs.get("llm.system") or attrs.get("decision.system") or attrs.get("gen_ai.system"))  # fmt: skip
    if provider:
        out["provider"] = str(provider)
    if call_id := attrs.get("tool.id") or attrs.get("gen_ai.tool.call.id"):
        out["tool_call_id"] = str(call_id)
    if calls := _tool_calls(attrs):
        out["tool_calls"] = encode(calls)
    if model_call:  # the tools the call was given (absent: unknown; []: none), fiden.tracing.production
        tools, tools_source = otel_tools(attrs)
        if tools is not None:
            out["tools"] = encode(tools)
            if tools_source:
                out["tools_source"] = tools_source
    if attrs.get("fiden.cost_source") or attrs.get("llm.cost.source"):
        out["cost_source"] = str(attrs.get("fiden.cost_source") or attrs.get("llm.cost.source"))
    if kind == "retriever" and (
        docs := _oi_documents(attrs, "retrieval.documents")
        or _oi_documents(attrs, "reranker.output_documents")
        or maybe_json(attrs.get("gen_ai.retrieval.documents"))
    ):
        out["documents"] = encode(docs)
    if prompt := _prompt(attrs):
        out["prompt"] = encode(prompt)
    for k in GRAPH_KEYS:
        if attrs.get(k) not in (None, ""):
            out[k] = str(attrs[k])
    out.update(otel_placement(attrs))
    reasons = maybe_json(attrs.get("gen_ai.response.finish_reasons"))
    for k in (
        "gen_ai.response.finish_reason",
        "llm.response.finish_reason",
        "gen_ai.completion.0.finish_reason",
    ):
        reasons = reasons or attrs.get(k)  # OpenLLMetry's singular forms
    if reasons and model_call:  # why the model stopped: max tokens, a content filter (fiden.attribution)
        first = reasons[0] if isinstance(reasons, (list, tuple)) else reasons
        out["finish_reason"] = str(first)
    return out


def otel_placement(attrs: dict) -> dict[str, Any]:
    """The component and attempt a span's attributes give: fiden's own export (`fiden.component`,
    `fiden.attempt`), the agent's execution-graph node (OpenInference `graph.node.name`, else its id),
    the agent it ran in (GenAI `gen_ai.agent.name`, OpenInference `agent.name`), LangGraph's node in
    the run's `metadata` (OpenInference's LangChain instrumentor), and an HTTP call's resend count
    (`http.request.resend_count`: the attempt of a request that was sent again)."""
    out: dict[str, Any] = {}
    for k in ("fiden.component", "graph.node.name", "graph.node.id", "gen_ai.agent.name", "agent.name",
              "agent_name"):  # fmt: skip
        v = attrs.get(k)
        if isinstance(v, (str, int)) and not isinstance(v, bool) and str(v).strip():
            out["component"] = str(v).strip()
            break
    else:
        if comp := placement(attrs.get("metadata")).get("component"):
            out["component"] = comp
    for k in ("fiden.attempt", "http.request.resend_count"):
        v = attrs.get(k)
        if isinstance(v, int) and not isinstance(v, bool) and v >= 0:
            out["attempt"] = v
            break
    return out


# Public names for integrations (fiden.integrations.otel maps live spans with the same rules).
otel_io = _otel_io
otel_kind = _otel_kind


def _otel_error(status: dict, events: list[dict], attrs: dict) -> str | None:
    """A failed span's error: the status message, else the recorded exception, else `error.type`."""
    if status.get("code") not in (2, "2", "STATUS_CODE_ERROR", "ERROR"):
        return None
    if status.get("message"):
        return str(status["message"])
    for e in events or []:
        if e.get("name") == "exception":
            a = _event_attrs(e)
            t, m = a.get("exception.type"), a.get("exception.message")
            if t or m:
                return f"{t}: {m}" if t and m else str(m or t)
    return str(attrs.get("error.type") or "error")


def otel_error_type(events: list[dict], attrs: dict) -> str | None:
    """The exception type a failed span recorded (`exception.type` in its exception event, else
    `error.type`): kept beside the status message, which often leaves it out, so the error can be
    classified (`fiden.attribution`)."""
    for e in events or []:
        if e.get("name") == "exception" and (t := _event_attrs(e).get("exception.type")):
            return str(t)
    return str(attrs["error.type"]) if attrs.get("error.type") else None


# -- feedback recorded on spans --------------------------------------------------------------------------


def otel_feedback(attrs: dict, events: list[dict] | None = None) -> list[dict]:
    """Annotations and evaluations a span carries (OpenInference spec/feedback/annotations.md): span
    (`annotations.0.annotation.*`), trace (`trace.annotations.*`) and session (`session.annotations.*`)
    scoped, in annotation or evaluation terms, and GenAI `gen_ai.evaluation.result` events."""
    out = []
    for scope, pre in (("span", ""), ("trace", "trace."), ("session", "session.")):
        for coll, item in (("annotations", "annotation"), ("evaluations", "evaluation")):
            for r in _indexed(attrs, pre + coll) or []:
                f = {k.removeprefix(item + "."): v for k, v in r.items()}
                if f.get("name") and any(f.get(x) is not None for x in ("score", "label", "explanation")):
                    keep = ("name", "score", "label", "explanation", "annotator_kind", "identifier")
                    out.append({"scope": scope, **{k: f[k] for k in keep if f.get(k) is not None}})
    for e in events or []:
        if e.get("name") == "gen_ai.evaluation.result":
            a = _event_attrs(e)
            if a.get("gen_ai.evaluation.name"):
                f = {"scope": "span", "name": a["gen_ai.evaluation.name"], "score": a.get("gen_ai.evaluation.score.value"),
                     "label": a.get("gen_ai.evaluation.score.label"),
                     "explanation": a.get("gen_ai.evaluation.explanation")}  # fmt: skip
                out.append({k: v for k, v in f.items() if v is not None})
    return out


class Feedback:
    """Feedback by what it is about. A trace's feedback is its own, then its spans' (an evaluator on
    the final answer), then its session's (a thumbs-up on the conversation): for each name the most
    specific wins, and among equals the newest. Numeric scores (booleans as 0/1) are the trace's
    `feedback`, labels its `feedback_labels`; a result may have both."""

    LEVELS = ("trace", "span", "session")

    def __init__(self) -> None:
        self.by: dict[tuple[str, str], list[dict]] = defaultdict(list)

    def add(self, level: str, target: str | None, result: dict, at: float = 0.0) -> None:
        if str(result.get("name") or "").startswith(FIDEN_SCORE_PREFIX):
            return  # fiden's own results, written back by `fiden push`: never feedback
        if level in self.LEVELS and target and result.get("name"):
            self.by[(level, str(target))].append({**result, "at": at})

    def for_trace(
        self, tid: str, session: str | None
    ) -> tuple[dict[str, float], dict[str, str], dict[str, str]]:
        """(numeric scores, labels, annotator kinds) by name."""
        levels = [("trace", tid), ("span", tid)] + ([("session", session)] if session else [])
        numeric: dict[str, float] = {}
        labels: dict[str, str] = {}
        kinds: dict[str, str] = {}
        for level in reversed(levels):  # least specific first, so more specific ones overwrite
            for r in sorted(self.by.get(level, []), key=lambda r: r["at"]):
                name, score, label = str(r["name"]), r.get("score"), r.get("label")
                if score is None and label is None:
                    continue  # an explanation alone (a note) is no verdict
                numeric.pop(name, None)
                labels.pop(name, None)
                if (x := number(score)) is not None or isinstance(score, bool):
                    numeric[name] = float(score) if isinstance(score, bool) else x  # type: ignore[assignment]
                if label not in (None, ""):
                    labels[name] = str(label)
                if r.get("annotator_kind"):
                    kinds[name] = str(r["annotator_kind"])
        return numeric, labels, kinds

    def reasons(self, tid: str, session: str | None) -> dict[str, str]:
        """The explanation that came with each name's winning result (an evaluator's reason)."""
        levels = [("trace", tid), ("span", tid)] + ([("session", session)] if session else [])
        out: dict[str, str] = {}
        for level in reversed(levels):
            for r in sorted(self.by.get(level, []), key=lambda r: r["at"]):
                if r.get("score") is None and r.get("label") is None:
                    continue
                out.pop(str(r["name"]), None)
                if str(r.get("explanation") or "").strip():
                    out[str(r["name"])] = str(r["explanation"]).strip()[:2000]
        return out


# -- what the mapping reads, for the import report ---------------------------------------------------------

# Attribute names (or prefixes) something above reads, or that need no place of their own (a value's MIME
# type, OpenTelemetry's own `telemetry.*`); every other attribute is left out, and named in the report.
_READ = ("fiden.", "openinference.", "llm.input_messages", "llm.output_messages", "llm.token_count.", "llm.cost.",
         "llm.model_name", "llm.response.model_name", "llm.request.model_name", "llm.provider", "llm.system",
         "llm.tools.", "llm.prompt_template.", "llm.invocation_parameters", "input.", "output.", "retrieval.",
         "reranker.", "embedding.", "decision.", "tool.name", "tool.id", "session.", "graph.node.", "agent.name",
         "agent_name", "annotations.", "evaluations.", "trace.annotations.", "trace.evaluations.", "user.id",
         "enduser.id", "tag.tags", "metadata", "gen_ai.input.messages", "gen_ai.output.messages",
         "gen_ai.system_instructions", "gen_ai.tool.call.", "gen_ai.tool.name", "gen_ai.tool.definitions",
         "gen_ai.prompt", "gen_ai.completion", "gen_ai.request.model", "gen_ai.response.model", "gen_ai.usage.",
         "gen_ai.operation.name", "gen_ai.provider.name", "gen_ai.system", "gen_ai.conversation.id",
         "gen_ai.agent.name", "gen_ai.retrieval.", "gen_ai.response.finish_reason", "gen_ai.evaluation.",
         "gen_ai.user", "llm.user", "llm.usage.", "llm.request.type", "llm.request.functions.",
         "llm.response.finish_reason", "traceloop.span.kind", "traceloop.entity.input", "traceloop.entity.output",
         "traceloop.entity.name", "traceloop.workflow.name", TRACELOOP_PROPS, "ai.telemetry.functionId",
         "ai.prompt.tools", "logfire.span_type", "tool_arguments", "tool_response", "final_result", "error.type",
         "exception.", "http.request.resend_count", "feature_flag.", "feedback.", "deployment.", "service.",
         "vcs.", "raindrop.", "prompt.", "telemetry.")  # fmt: skip


def _report_unmapped(attrs: dict) -> None:
    """Name each attribute no mapping reads, list indexes folded (`llm.request.functions.N.strict`)."""
    import re

    for k in attrs:
        if not k.startswith(_READ):
            report.unmapped(re.sub(r"\.\d+(?=\.|$)", ".N", k))


def _association_properties(rows: list[dict]) -> dict[str, Any]:
    """OpenLLMetry's association properties other than the user and the session (which are the
    production context's): `customer_id`, `chat_id`, ... as the run's properties, the root's first."""
    out: dict[str, Any] = {}
    for r in reversed(rows):  # the root last, so it wins
        for k, v in r["attrs"].items():
            if k.startswith(TRACELOOP_PROPS) and k[len(TRACELOOP_PROPS) :] not in ("user_id", "session_id"):
                out[k[len(TRACELOOP_PROPS) :]] = v
    return out


# -- OpenTelemetry spans to traces -----------------------------------------------------------------------


def otlp_spans(doc: Any) -> list[dict]:
    """Flat OTLP span dicts (with their resource attributes) from one OTLP/JSON export request."""
    out = []
    for rs in (doc or {}).get("resourceSpans", []):
        resource = _attrs((rs.get("resource") or {}).get("attributes"))
        for ss in rs.get("scopeSpans", rs.get("instrumentationLibrarySpans", [])):
            for s in ss.get("spans", []):
                out.append({**s, "_resource": resource})
    return out


def _otlp_row(s: dict) -> dict:
    """One OTLP span in the form `otel_traces` reads."""
    return {
        "trace_id": s.get("traceId", ""),
        "span_id": s.get("spanId", ""),
        "parent_id": s.get("parentSpanId") or None,
        "name": s.get("name", "span"),
        "start": nanos(s.get("startTimeUnixNano")),
        "end": nanos(s.get("endTimeUnixNano")),
        "status": s.get("status") if isinstance(s.get("status"), dict) else {},
        "attrs": _attrs(s.get("attributes")),
        "events": [
            {"name": e.get("name"), "attributes": _attrs(e.get("attributes"))}
            for e in _list(s.get("events"))
            if isinstance(e, dict)
        ],
        "links": [
            {"trace_id": ln.get("traceId"), "span_id": ln.get("spanId")}
            for ln in _list(s.get("links"))
            if isinstance(ln, dict)
        ],
        "resource": s.get("_resource") or {},
    }


def _is_carrier(row: dict) -> bool:
    """A post-hoc feedback carrier: an EVALUATOR span linked to a span in another trace. Its
    feedback is about the linked trace, not its own (OpenInference spec/feedback/annotations.md)."""
    kind = str(row["attrs"].get("openinference.span.kind") or "").upper()
    return kind == "EVALUATOR" and any(
        ln.get("trace_id") and ln["trace_id"] != row["trace_id"] for ln in row["links"]
    )


def otel_traces(
    rows: list[dict],
    source: str,
    feedback: str | None = None,
    threshold: float = 0.5,
    min_spans: int = 1,
    results: Feedback | None = None,
) -> list[Trace]:
    """Traces from spans in the form `_otlp_row` makes (any order), with the feedback the spans carry
    added to `results` (feedback known from elsewhere, such as an API's annotations)."""
    results = results if results is not None else Feedback()
    by_trace: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        by_trace[str(r["trace_id"])].append(r)
        attrs = r["attrs"]
        target = r["trace_id"]
        if _is_carrier(r):
            target = next(
                ln["trace_id"] for ln in r["links"] if ln.get("trace_id") and ln["trace_id"] != r["trace_id"]
            )
        for f in otel_feedback(attrs, r["events"]):
            scope = f.pop("scope")
            results.add(scope, otel_session(attrs) if scope == "session" else target, f)
        for k, v in attrs.items():  # feedback recorded as span attributes, e.g. fiden.feedback.thumbs
            if k.startswith(("fiden.feedback.", "feedback.")) and isinstance(v, (int, float)):
                results.add("trace", r["trace_id"], {"name": k.rsplit(".", 1)[1], "score": float(v)})
    traces = []
    reporting = report.current() is not None
    for tid, group in by_trace.items():
        if all(_is_carrier(r) for r in group):
            report.dropped(
                "evaluation spans about another trace (their scores were applied to it)", len(group)
            )
            continue  # only evaluations of other traces
        ids = {r["span_id"] for r in group}
        spans, orphans = [], 0
        for r in group:
            attrs = r["attrs"]
            if reporting:
                _report_unmapped(attrs)
            inputs, output = _otel_io(attrs, r["events"])
            kind = _otel_kind(attrs, r["name"])
            error = _otel_error(r["status"], r["events"], attrs)
            span_attrs = otel_span_attrs(attrs, kind)  # its typed keys (model, usage, ...) go to Span fields
            if error and (etype := otel_error_type(r["events"], attrs)) and etype != error:
                span_attrs["error_type"] = etype
            parent = r["parent_id"]
            if parent and parent not in ids:
                orphans += 1  # its parent was not exported (another service, outside the time window)
            spans.append(
                Span(
                    span_id=r["span_id"],
                    parent_id=parent if parent in ids else None,
                    name=str(
                        attrs.get("gen_ai.tool.name")
                        or attrs.get("tool.name")
                        or attrs.get("traceloop.entity.name")  # a decorator's span is named `refunds.agent`
                        # a GenAI agent span is named after the model ("invoke_agent gpt-5"): its agent's name reads better
                        or (
                            _run_name(attrs, r["name"])
                            if str(r["name"]).startswith(_GENAI_AGENT_OPS)
                            else r["name"]
                        )
                    ),  # fmt: skip
                    kind=kind,
                    inputs=encode(inputs),
                    output=encode(output),
                    error=error,
                    start=r["start"],
                    end=max(r["end"], r["start"]),
                    attrs=span_attrs,
                    replay=attrs.get("fiden.replay"),
                )
            )
        if len(spans) < min_spans:
            report.dropped(f"traces with fewer than {min_spans} spans", 1)
            continue
        # the run is the true root (a span with no parent at all), the earliest one if several; only
        # without one is it an orphan (a span whose parent was not exported), which may start earlier
        true_roots = {r["span_id"] for r in group if not r["parent_id"]}
        tiers = (
            [s for s in spans if s.span_id in true_roots],
            [s for s in spans if s.parent_id is None],
            spans,
        )
        root = pick_root(tiers, key=lambda s: s.start)
        orphans -= next((1 for r in group if r["span_id"] == root.span_id and r["parent_id"]), 0)
        # the root is the run itself, not a component of it, unless it is a bare model or tool call
        body = detach_root(spans, root)
        root_row = next(r for r in group if r["span_id"] == root.span_id)
        ordered = [root_row, *(r for r in group if r is not root_row)]
        meta: dict[str, Any] = {"source": source}
        if root not in body:  # the run's own kind and graph node, which no span keeps now
            keep = ("openinference.span.kind", "gen_ai.operation.name", *GRAPH_KEYS)
            meta.update({k: root.attrs[k] for k in keep if k in root.attrs})
        if service := root_row["resource"].get("service.name") or group[0]["resource"].get("service.name"):
            meta["service"] = service
        if session := next((s for r in ordered if (s := otel_session(r["attrs"]))), None):
            # one conversation is one statistical unit: its turns share a split and a bootstrap draw
            meta["session"] = session
            meta["group"] = f"session:{session}"
        # who, which conversation and which build: user ids are stored raw here and hashed by
        # `fiden import` / `fiden collect` as [privacy] user_ids says (fiden.tracing.production)
        ctx = from_otel(ordered, root_row["resource"] or group[0]["resource"])
        if ctx.user is not None and ctx.user_id != "hashed":
            meta["user"] = ctx.user
            ctx.user = ctx.user_id = None
        if ctx.to_dict():
            meta["production"] = ctx.to_dict()
        if tags := next((r["attrs"]["tag.tags"] for r in ordered if r["attrs"].get("tag.tags")), None):
            meta["tags"] = list(tags) if isinstance(tags, (list, tuple)) else [tags]
        props = _association_properties(ordered)
        if isinstance(own := maybe_json(root_row["attrs"].get("fiden.properties")), dict):
            props.update(own)  # what the SDK's `properties` said about the run
        if props:
            meta["properties"] = props
        case_id = root_row["attrs"].get("fiden.case_id")
        costs = [s.attrs["cost_usd"] for s in spans if "cost_usd" in s.attrs]
        if costs:
            meta["cost_usd"] = sum(costs)
        if orphans > 0:
            meta["orphan_spans"] = orphans
            report.note(
                "some spans' parents were not in the export; they hang off the run (meta.orphan_spans)"
            )
        trace = Trace(
            trace_id=tid,
            name=_run_name(root_row["attrs"], root.name),
            inputs=root.inputs,
            output=root.output,
            error=root.error,
            start=root.start,
            end=max(s.end for s in spans),  # a child can outlive the root (a detached tool call)
            spans=body,
            case_id=str(case_id) if case_id not in (None, "") else None,
            meta=meta,
        )
        apply_feedback(trace, results, feedback, threshold)
        traces.append(finish_trace(trace))
    return sorted(traces, key=lambda t: t.start)


def apply_feedback(trace: Trace, results: Feedback, feedback: str | None, threshold: float) -> None:
    numeric, labels, kinds = results.for_trace(trace.trace_id, trace.meta.get("session"))
    trace.outcome = {**trace.outcome, **run_outcome(trace.error, numeric, feedback, threshold)}
    if labels:
        trace.outcome["feedback_labels"] = labels
    if kinds:
        trace.meta["annotators"] = kinds  # who judged: HUMAN, LLM, CODE, ...
    if reasons := results.reasons(trace.trace_id, trace.meta.get("session")):
        trace.outcome["feedback_reasons"] = reasons  # an evaluator's explanation, by score name


def from_otlp(
    docs: list[Any] | Any, feedback: str | None = None, threshold: float = 0.5, min_spans: int = 1
) -> list[Trace]:
    """Traces from OTLP/JSON export requests (a dict, or a list of them: one per batch)."""
    raw = [s for d in (docs if isinstance(docs, list) else [docs]) for s in otlp_spans(d)]
    return otel_traces([_otlp_row(s) for s in raw], "otlp", feedback, threshold, min_spans)


def _detect(first: dict) -> bool:
    return "resourceSpans" in first


def _to_traces(
    records: list[Any], feedback: str | None = None, threshold: float = 0.5, **_: Any
) -> list[Trace]:
    return from_otlp(records, feedback, threshold)


SOURCE = TraceSource("otlp", "OTLP", _detect, _to_traces, order=10)
# The same reader under the names of what the spans carry, for `fiden import openinference FILE` and
# `fiden import traceloop FILE`: detection never picks them (the file is OTLP/JSON either way).
OPENINFERENCE = TraceSource(
    "openinference", "OTLP/JSON with OpenInference spans", lambda _: False, _to_traces, order=11
)
TRACELOOP = TraceSource(
    "traceloop", "OTLP/JSON from OpenLLMetry (Traceloop)", lambda _: False, _to_traces, order=12
)
