"""Traces from where teams already keep them: OpenTelemetry (OTLP/JSON), Phoenix, LangSmith, Langfuse
and Braintrust.

Nobody re-instruments a production agent to try a tool, so fiden reads the traces you already have.
Each importer returns fiden `Trace`s: a tree of spans with the agent's inputs and outputs, every
model and tool call, errors, timings and the model name.

- OTLP/JSON reads OpenInference (every span kind, sessions, the execution graph, inline
  annotations), the OpenTelemetry GenAI conventions (`gen_ai.*`, both the current message
  attributes and the older prompt/completion events), OpenLLMetry (`gen_ai.prompt.0.content`) and
  fiden's own export, detecting per span which one it uses. Any OTel-instrumented agent works, in
  any language.
- Phoenix reads the spans, annotations, dataset examples and experiment runs of Phoenix's REST API
  (OpenInference underneath). `fiden.tracing.phoenix_api` fetches them.
- LangSmith reads v2 run rows (`POST /api/v2/runs/query`, what `client.runs.query_v2` returns) and
  feedback, rebuilding each trace's tree and grouping its turns by thread; dumps of the deprecated
  `Client.list_runs` still import. `fiden.tracing.langsmith_api` fetches them.
- Langfuse reads v4 observation rows (`/api/public/v2/observations`) with v3 scores, rebuilding each
  trace's tree and grouping its turns by session; exports of the removed v3 API (traces with nested
  or separate observations) still import. `fiden.tracing.langfuse_api` fetches them.
- Braintrust reads span rows of project logs and experiments, with their scores and expected outputs,
  and dataset records. `fiden.tracing.braintrust_api` fetches them.

Production feedback can mark a trace as failed: pass `feedback="name"` and a trace whose score of
that name is below `threshold` fails (thumbs down is 0). Traces that crashed fail regardless. Without
feedback, a trace that did not crash is left unscored rather than called a pass.
"""

from __future__ import annotations

import json
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from fiden.tracing.braintrust_api import FIDEN_SCORE_PREFIX as BRAINTRUST_FIDEN_PREFIX
from fiden.tracing.braintrust_api import is_fiden_experiment, latest
from fiden.tracing.codec import encode
from fiden.tracing.langfuse_api import FIDEN_ENVIRONMENT, FIDEN_SCORE_PREFIX
from fiden.tracing.own import FIDEN_EXPERIMENT_PREFIX, FIDEN_RUN_KEY
from fiden.tracing.span import KINDS, Span, Trace
from fiden.tracing.tree import assign

# -- shared --------------------------------------------------------------------------------------------


def _time(value: Any) -> float:
    """Seconds since the epoch from an ISO string, epoch seconds/milliseconds, or OTLP nanoseconds.
    An ISO time without a zone (LangSmith's run rows) is UTC, never the machine's local time."""
    if value is None or value == "":
        return 0.0
    if isinstance(value, (int, float)) or (isinstance(value, str) and value.strip().isdigit()):
        x = float(value)
        return x / 1e9 if x > 1e14 else x / 1e3 if x > 1e11 else x
    try:
        when = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    except ValueError:
        return 0.0
    if when.tzinfo is None:  # no zone: UTC, as every API fiden reads means it (never the local zone)
        when = when.replace(tzinfo=UTC)
    return when.timestamp()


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
    return assign(trace)  # each span's component and attempt, where its own record left them out


# Run metadata that says which agent or role a step belongs to, and which try of it this is, in the
# platforms' row metadata (LangSmith, Langfuse, Braintrust): LangGraph's node (`langgraph_node`, which
# LangChain's callbacks pass down to every model and tool call inside the node), an agent's name, and
# fiden's own keys. First found wins.
META_COMPONENT = ("fiden.component", "fiden_component", "langgraph_node", "agent_name", "gen_ai.agent.name",
                  "agent.name")  # fmt: skip
META_ATTEMPT = ("fiden.attempt", "fiden_attempt", "attempt")


def placement(meta: Any) -> dict[str, Any]:
    """`{"component": ..., "attempt": ...}` from a row's metadata, with what it says (see
    META_COMPONENT); `Span.set` routes them to the span's fields."""
    meta = _maybe_json(meta)
    if not isinstance(meta, dict):
        return {}
    out: dict[str, Any] = {}
    comp = next((meta[k] for k in META_COMPONENT if isinstance(meta.get(k), str) and meta[k].strip()), None)
    if comp is not None:
        out["component"] = comp.strip()
    for k in META_ATTEMPT:
        v = meta.get(k)
        if isinstance(v, int) and not isinstance(v, bool) and v >= 0:
            out["attempt"] = v
            break
    return out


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
# OpenLLMetry's flattened prompts (`gen_ai.prompt.0.content`), the older GenAI prompt and completion
# events, logfire's attributes and fiden's own export (`fiden.*`) are read too.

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


def _num(v: Any) -> float | None:
    if isinstance(v, bool) or v is None:
        return None
    try:
        x = float(v)
    except (TypeError, ValueError):
        return None
    return x if x == x else None  # not NaN


def _count(v: Any) -> int | None:
    x = _num(v)
    return int(x) if x is not None else None


def _event_attrs(e: dict) -> dict:
    a = e.get("attributes")
    return a if isinstance(a, dict) else _attrs(a)


def _event(events: list[dict], name: str, key: str) -> Any:
    for e in events or []:
        if e.get("name") == name:
            a = _event_attrs(e)
            if key in a:
                return _maybe_json(a[key])
    return None


def semconv(attrs: dict) -> str | None:
    """Which conventions a span's attributes follow: "openinference", "genai", both, or None."""
    oi = any(k.startswith(_OI_KEYS) for k in attrs)
    genai = any(k.startswith("gen_ai.") for k in attrs)
    return "openinference+genai" if oi and genai else "openinference" if oi else "genai" if genai else None


def _oi_tool_call(c: dict) -> dict:
    call = {
        "id": c.get("tool_call.id"),
        "name": c.get("tool_call.function.name"),
        "arguments": _maybe_json(c.get("tool_call.function.arguments")),
    }
    return {k: v for k, v in call.items() if v is not None}


def _oi_messages(attrs: dict, prefix: str) -> list[dict] | None:
    """OpenInference messages (`llm.input_messages.0.message.role`, ...) as chat messages: role,
    content (or the content parts), name, tool calls, the tool call answered."""
    rows = _indexed(attrs, prefix)
    if not rows:
        v = _maybe_json(attrs.get(prefix))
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
                                  "arguments": _maybe_json(r.get("message.function_call_arguments_json"))}  # fmt: skip
        out.append(m)
    return out


def _oi_documents(attrs: dict, prefix: str) -> list[dict] | None:
    """OpenInference documents (`retrieval.documents.0.document.content`, ...) as
    [{"id", "content", "score", "metadata"}]; metadata may be a JSON string or flattened further."""
    rows = _indexed(attrs, prefix)
    if not rows:
        v = _maybe_json(attrs.get(prefix))
        return v if isinstance(v, list) and v else None
    docs = []
    for r in rows:
        d: dict[str, Any] = {}
        for k, v in r.items():
            key = k.removeprefix("document.")
            if key.startswith("metadata."):
                d.setdefault("metadata", {})[key[len("metadata.") :]] = v
            else:
                d[key] = _maybe_json(v) if key == "metadata" else v
        docs.append(d)
    return docs


def _genai_messages(attrs: dict, key: str) -> Any:
    """`gen_ai.input.messages` with `gen_ai.system_instructions` in front as a system message: the
    current GenAI conventions keep the system prompt apart from the messages."""
    messages = _maybe_json(attrs.get(key))
    system = _maybe_json(attrs.get("gen_ai.system_instructions"))
    if key == "gen_ai.input.messages" and system is not None and isinstance(messages, list):
        parts = system if isinstance(system, list) else [{"type": "text", "content": system}]
        return [{"role": "system", "parts": parts}, *messages]
    return messages


def _otel_io(attrs: dict, events: list[dict]) -> tuple[Any, Any]:
    if "fiden.inputs" in attrs or "fiden.output" in attrs:  # fiden's own export: exact values
        return _maybe_json(attrs.get("fiden.inputs")), _maybe_json(attrs.get("fiden.output"))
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
            _maybe_json(attrs[k])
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
            or _maybe_json(attrs.get("gen_ai.retrieval.query.text"))
            or _maybe_json(attrs.get("reranker.query"))
            or _embedding_texts(attrs)
            or _maybe_json(attrs.get("llm.prompt_template.variables"))
            or _indexed(attrs, "gen_ai.prompt")
            or _event(events, "gen_ai.content.prompt", "gen_ai.prompt")
        )
    if output is None:
        output = (
            _oi_messages(attrs, "llm.output_messages")
            or _oi_documents(attrs, "retrieval.documents")
            or _oi_documents(attrs, "reranker.output_documents")
            or _maybe_json(attrs.get("gen_ai.retrieval.documents"))
            or _indexed(attrs, "gen_ai.completion")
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
    total = _num(attrs.get("llm.cost.total"))
    if total is not None:
        return total
    parts = [
        x
        for x in (_num(attrs.get("llm.cost.prompt")), _num(attrs.get("llm.cost.completion")))
        if x is not None
    ]
    return sum(parts) if parts else None


def otel_session(attrs: dict) -> str | None:
    """The conversation a span belongs to: OpenInference `session.id` or GenAI `gen_ai.conversation.id`."""
    s = attrs.get("session.id") or attrs.get("gen_ai.conversation.id")
    return str(s) if s not in (None, "") else None


def otel_name(attrs: dict, default: str) -> str:
    """A span's name: the tool or agent it is, when the attributes say."""
    return str(
        attrs.get("gen_ai.tool.name") or attrs.get("tool.name") or attrs.get("gen_ai.agent.name")
        or attrs.get("agent.name") or attrs.get("agent_name") or default
    )  # fmt: skip


def _tool_calls(attrs: dict) -> list[dict] | None:
    """The tool calls a model call asked for, from its output messages in either convention."""
    calls = [c for m in _oi_messages(attrs, "llm.output_messages") or [] if isinstance(m, dict)
             for c in m.get("tool_calls") or []]  # fmt: skip
    if not calls:
        out = _maybe_json(attrs.get("gen_ai.output.messages"))
        for m in out if isinstance(out, list) else []:
            for p in (m.get("parts") or []) if isinstance(m, dict) else []:
                if isinstance(p, dict) and p.get("type") == "tool_call":
                    call = {
                        "id": p.get("id"),
                        "name": p.get("name"),
                        "arguments": _maybe_json(p.get("arguments")),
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
        "variables": _maybe_json(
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
    if kind == "retriever" and (
        docs := _oi_documents(attrs, "retrieval.documents")
        or _oi_documents(attrs, "reranker.output_documents")
        or _maybe_json(attrs.get("gen_ai.retrieval.documents"))
    ):
        out["documents"] = encode(docs)
    if prompt := _prompt(attrs):
        out["prompt"] = encode(prompt)
    for k in GRAPH_KEYS:
        if attrs.get(k) not in (None, ""):
            out[k] = str(attrs[k])
    out.update(otel_placement(attrs))
    reasons = _maybe_json(attrs.get("gen_ai.response.finish_reasons"))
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
                if (x := _num(score)) is not None or isinstance(score, bool):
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
        "start": _nanos(s.get("startTimeUnixNano")),
        "end": _nanos(s.get("endTimeUnixNano")),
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
    for tid, group in by_trace.items():
        if all(_is_carrier(r) for r in group):
            continue  # only evaluations of other traces
        ids = {r["span_id"] for r in group}
        spans, orphans = [], 0
        for r in group:
            attrs = r["attrs"]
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
                    name=str(attrs.get("gen_ai.tool.name") or attrs.get("tool.name") or r["name"]),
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
            continue
        # the run is the true root (a span with no parent at all), the earliest one if several; only
        # without one is it an orphan (a span whose parent was not exported), which may start earlier
        true_roots = {r["span_id"] for r in group if not r["parent_id"]}
        roots = [s for s in spans if s.span_id in true_roots] or [s for s in spans if s.parent_id is None]
        root = min(roots or spans, key=lambda s: s.start)
        orphans -= next((1 for r in group if r["span_id"] == root.span_id and r["parent_id"]), 0)
        # the root is the run itself, not a component of it, unless it is a bare model or tool call
        body = [s for s in spans if s is not root] if root.kind in ("agent", "component") else spans
        for s in body:
            if s.parent_id == root.span_id and root not in body:
                s.parent_id = None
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
        if user := next((r["attrs"]["user.id"] for r in ordered if r["attrs"].get("user.id")), None):
            meta["user"] = str(user)
        if tags := next((r["attrs"]["tag.tags"] for r in ordered if r["attrs"].get("tag.tags")), None):
            meta["tags"] = list(tags) if isinstance(tags, (list, tuple)) else [tags]
        costs = [s.attrs["cost_usd"] for s in spans if "cost_usd" in s.attrs]
        if costs:
            meta["cost_usd"] = sum(costs)
        if orphans > 0:
            meta["orphan_spans"] = orphans
        trace = Trace(
            trace_id=tid,
            name=root.name,
            inputs=root.inputs,
            output=root.output,
            error=root.error,
            start=root.start,
            end=max(s.end for s in spans),  # a child can outlive the root (a detached tool call)
            spans=body,
            meta=meta,
        )
        _apply_feedback(trace, results, feedback, threshold)
        traces.append(_finish(trace))
    return sorted(traces, key=lambda t: t.start)


def _apply_feedback(trace: Trace, results: Feedback, feedback: str | None, threshold: float) -> None:
    numeric, labels, kinds = results.for_trace(trace.trace_id, trace.meta.get("session"))
    trace.outcome = {**trace.outcome, **_outcome(trace.error, numeric, feedback, threshold)}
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


# -- Phoenix ---------------------------------------------------------------------------------------------
#
# Spans as Phoenix's REST API returns them (GET /v1/projects/{project}/spans): OpenInference spans
# with the attributes flattened and the kind in `span_kind`; span, trace and session annotations
# (GET /v1/projects/{project}/{span,trace,session}_annotations); and, from a dataset, its examples
# (GET /v1/datasets/{id}/examples) and experiment runs (GET /v1/experiments/{id}/json).
# `fiden.tracing.phoenix_api` fetches them; a saved bundle or the API pages import offline.

_PHOENIX_BUNDLE_KEYS = ("spans", "span_annotations", "trace_annotations", "session_annotations", "datasets")


def phoenix_row_kind(r: Any) -> str | None:
    """What one Phoenix record is: "span", "span_annotation", "trace_annotation",
    "session_annotation", "example", "experiment_run", or None."""
    if not isinstance(r, dict):
        return None
    if isinstance(r.get("context"), dict) and "span_kind" in r:
        return "span"
    if "annotator_kind" in r and ("result" in r or "name" in r):
        for key in ("span_id", "trace_id", "session_id"):
            if r.get(key):
                return key.removesuffix("_id") + "_annotation"
    if "example_id" in r and "repetition_number" in r:
        return "experiment_run"
    if "_dataset" in r:
        return "example"
    return None


def is_phoenix(doc: Any) -> bool:
    """A Phoenix record, API page (`{"data": [...], "next_cursor": ...}`) or saved bundle."""
    if not isinstance(doc, dict):
        return False
    if doc.get("source") == "phoenix":
        return True
    if "next_cursor" in doc and isinstance(doc.get("data"), list):
        return not doc["data"] or phoenix_row_kind(doc["data"][0]) is not None
    return phoenix_row_kind(doc) is not None


def phoenix_records(doc: Any) -> list[dict]:
    """The rows in a Phoenix file record: an API page, a `fiden import phoenix --save-raw` bundle
    (its datasets' examples and runs tagged with their dataset and experiment), or a row itself."""
    if isinstance(doc, list):
        return [x for d in doc for x in phoenix_records(d)]
    if not isinstance(doc, dict):
        return []
    if "next_cursor" in doc and isinstance(doc.get("data"), list):
        return [x for x in doc["data"] if isinstance(x, dict)]
    if doc.get("source") == "phoenix" or any(isinstance(doc.get(k), list) for k in _PHOENIX_BUNDLE_KEYS):
        rows = [x for k in _PHOENIX_BUNDLE_KEYS[:4] for x in doc.get(k) or [] if isinstance(x, dict)]
        for d in doc.get("datasets") or []:
            ds = d.get("dataset") or {}
            tag = {"id": ds.get("id"), "name": ds.get("name")}
            rows += [{**ex, "_dataset": tag} for ex in d.get("examples") or [] if isinstance(ex, dict)]
            rows += [x for x in d.get("spans") or [] if isinstance(x, dict)]  # the runs' spans
            for e in d.get("experiments") or []:
                exp = e.get("experiment") or {}
                info = {"id": exp.get("id"), "name": exp.get("name"), "dataset": ds.get("name")}
                rows += [{**run, "_experiment": info} for run in e.get("runs") or [] if isinstance(run, dict)]
        return rows
    return [doc]


def _phoenix_row(s: dict) -> dict:
    """One Phoenix REST span in the form `otel_traces` reads."""
    ctx = s.get("context") or {}
    attrs = dict(s.get("attributes") or {})
    if s.get("span_kind") and str(s["span_kind"]).upper() != "UNKNOWN":
        # Phoenix lifts the kind out of the attributes, and says UNKNOWN for a span that had none
        attrs["openinference.span.kind"] = s["span_kind"]
    return {
        "trace_id": str(ctx.get("trace_id") or ""),
        "span_id": str(ctx.get("span_id") or ""),
        "parent_id": s.get("parent_id") or None,
        "name": s.get("name") or "span",
        "start": _time(s.get("start_time")),
        "end": _time(s.get("end_time")),
        "status": {"code": s.get("status_code"), "message": s.get("status_message")},
        "attrs": attrs,
        "events": [
            {"name": e.get("name"), "attributes": e.get("attributes") or {}} for e in s.get("events") or []
        ],
        "links": [],
        "resource": {},
    }


def _phoenix_result(a: dict) -> dict:
    res = a.get("result") if isinstance(a.get("result"), dict) else a
    f = {"name": a.get("name"), "score": res.get("score"), "label": res.get("label"),
         "explanation": res.get("explanation"), "annotator_kind": a.get("annotator_kind")}  # fmt: skip
    return {k: v for k, v in f.items() if v is not None}


def from_phoenix(records: list[Any], feedback: str | None = None, threshold: float = 0.5) -> list[Trace]:
    """Traces from Phoenix records in any mix: spans, annotations, dataset examples and experiment
    runs, as API pages, saved bundles or rows. Annotations are the traces' feedback (`Feedback`
    says which wins). A dataset example made from a span gives that span's trace its expected output;
    an experiment run gives its trace the experiment and the reference output, and a run whose trace
    was not read becomes a trace of its own."""
    spans: dict[str, dict] = {}
    notes: list[tuple[str, dict]] = []
    examples: list[dict] = []
    runs: list[dict] = []
    for r in phoenix_records(list(records)):
        kind = phoenix_row_kind(r)
        if kind == "span":
            row = _phoenix_row(r)
            spans[row["span_id"]] = row  # pages may repeat a span: the last copy read wins
        elif kind and kind.endswith("_annotation"):
            notes.append((kind, r))
        elif kind == "example":
            examples.append(r)
        elif kind == "experiment_run" and not str((r.get("_experiment") or {}).get("name") or "").startswith(
            FIDEN_EXPERIMENT_PREFIX
        ):  # a gate run `fiden push phoenix` wrote is not an experiment of the agent's
            runs.append(r)
    trace_of = {sid: row["trace_id"] for sid, row in spans.items()}
    results = Feedback()
    for kind, a in notes:
        at = _time(a.get("updated_at") or a.get("created_at"))
        if kind == "span_annotation":
            results.add("span", trace_of.get(str(a["span_id"])), _phoenix_result(a), at)
        elif kind == "trace_annotation":
            results.add("trace", str(a["trace_id"]), _phoenix_result(a), at)
        else:
            results.add("session", str(a["session_id"]), _phoenix_result(a), at)

    def run_trace_id(run: dict) -> str:  # its trace, or the run itself when no trace was recorded
        exp_id = (run.get("_experiment") or {}).get("id")
        return str(
            run.get("trace_id")
            or f"phoenix-run:{exp_id}:{run.get('example_id')}:{run.get('repetition_number')}"
        )

    for run in runs:  # an experiment's evaluations are about its run's trace
        for a in run.get("annotations") or []:
            if isinstance(a, dict):
                results.add("trace", run_trace_id(run), _phoenix_result(a), _time(a.get("end_time")))
    traces = otel_traces(list(spans.values()), "phoenix", feedback, threshold, results=results)
    by_id = {t.trace_id: t for t in traces}
    for ex in examples:  # an example curated from a production span: its trace's expected output
        source = ex.get("source") if isinstance(ex.get("source"), dict) else {}
        t = by_id.get(trace_of.get(str(source.get("span_id")), ""))
        if t is not None:
            t.meta["dataset"] = {"id": ex["_dataset"].get("id"), "name": ex["_dataset"].get("name"),
                                 "example": ex.get("id")}  # fmt: skip
            t.outcome.setdefault("expected", ex.get("output"))
    for run in runs:
        info = {**{k: v for k, v in (run.get("_experiment") or {}).items() if v},
                "example": run.get("example_id"), "repetition": run.get("repetition_number")}  # fmt: skip
        t = by_id.get(str(run.get("trace_id")))
        if t is None:  # the run's trace was not read: the run is the trace
            tid = run_trace_id(run)
            t = Trace(trace_id=tid, name=str(info.get("name") or "experiment run"), inputs=encode(run.get("input")),
                      output=encode(run.get("output")), error=run.get("error") or None,
                      start=_time(run.get("start_time")), end=_time(run.get("end_time")),
                      meta={"source": "phoenix"})  # fmt: skip
            _apply_feedback(t, results, feedback, threshold)
            by_id[tid] = t
            traces.append(t)
        t.meta["experiment"] = info
        if run.get("reference_output") is not None:
            t.outcome["expected"] = run["reference_output"]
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
    attrs.update(placement(o.get("metadata")))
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

    def reasons(self, tid: str, session: str | None) -> dict[str, str]:
        """The comment that came with each name's winning score (an evaluator's reason)."""
        levels = [("trace", tid), ("observation", tid)] + ([("session", session)] if session else [])
        out: dict[str, str] = {}
        for level in reversed(levels):
            for s in sorted(self.by.get(level, []), key=lambda s: _time(s.get("timestamp"))):
                if str(s.get("dataType") or "").upper() == "CORRECTION":
                    continue
                name = str(s.get("name") or "score")
                out.pop(name, None)
                if str(s.get("comment") or "").strip():
                    out[name] = str(s["comment"]).strip()[:2000]
        return out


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
        # the run ends with its last observation; without any, at start + the trace's `latency` (s)
        latency = _num(head.get("latency"))
        end = max((s.end for s in spans), default=start + (latency if latency and latency > 0 else 0.0))
        end = max(end, start)
    else:
        if root is None or root_span is None:
            raise ValueError("a Langfuse trace with neither a head row nor observations")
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
    if reasons := scores.reasons(tid, meta.get("session")):
        trace.outcome["feedback_reasons"] = reasons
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
    read = {t.trace_id for t in out}
    for tid, item in experiments.items():  # an item whose trace was not read: the item is the trace
        if tid not in read:
            out.append(_lf_item_trace(tid, item, scores, feedback, threshold))
    return sorted(out, key=lambda t: t.start)


def _lf_item_trace(
    tid: str,
    item: dict,
    scores: _Scores,
    feedback: str | None,
    threshold: float,
) -> Trace:
    """An experiment item as a trace of its own, when its trace's observations were not read (only
    the experiment's items and scores were, as `fiden verify` does): its input, output and expected
    output, its experiment, and the scores given on its trace. It has no spans."""
    level = str(item.get("level") or "").upper()
    trace = Trace(
        trace_id=tid,
        name=str(item.get("experimentName") or "experiment item"),
        inputs=encode(_lf_value(item.get("input"))),
        output=encode(_lf_value(item.get("output"))),
        error=(item.get("statusMessage") or "ERROR") if level == "ERROR" else None,
        start=_time(item.get("startTime")),
        end=_time(item.get("endTime")),
        meta={"source": "langfuse", "langfuse_api": "v4"},
    )
    if item.get("environment"):
        trace.meta["environment"] = item["environment"]
    numeric, labels, correction = scores.for_trace(tid, None)
    trace.outcome = _outcome(trace.error, numeric, feedback, threshold)
    if labels:
        trace.outcome["feedback_labels"] = labels
    if reasons := scores.reasons(tid, None):
        trace.outcome["feedback_reasons"] = reasons
    trace.meta["experiment"] = {k: item[f] for k, f in (("id", "experimentId"), ("name", "experimentName"),
                                ("item", "experimentItemId")) if item.get(f)}  # fmt: skip
    if item.get("expectedOutput") is not None:
        trace.outcome["expected"] = _lf_value(item["expectedOutput"])
    elif correction is not None:
        trace.outcome["expected"] = _lf_value(correction)
    return trace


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
    attrs.update(placement(_ls_metadata(r)))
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
    base = {"name": name, "subject": subject, "timestamp": when, "comment": f.get("comment")}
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
    for tid in [t for t, rows in by_trace.items() if any(FIDEN_RUN_KEY in _ls_metadata(r) for r in rows)]:
        del by_trace[tid]  # a gate run's item that `fiden push langsmith` uploaded, not the agent's traffic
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
            meta["container"] = str(project)  # where `fiden push langsmith` files feedback on this trace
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
        if reasons := scores.reasons(tid, thread):
            trace.outcome["feedback_reasons"] = reasons
        if correction is not None:
            trace.outcome["expected"] = correction  # a reviewer's corrected output
        traces.append(_finish(trace))
    return sorted(traces, key=lambda t: t.start)


# -- Braintrust ------------------------------------------------------------------------------------------
#
# Braintrust keeps one row per span, in project logs, experiments and datasets alike
# (ProjectLogsEvent, ExperimentEvent and DatasetEvent in the OpenAPI spec): `span_id`, `root_span_id`
# (the trace) and `span_parents` (the parent span ids) place it in its trace; `span_attributes` say
# what it is (`type` llm, tool, function, task, eval, score, ...); `metrics.start`/`end` are Unix
# seconds and `metrics.prompt_tokens`/`completion_tokens`/`tokens` its usage; `scores` maps a name to a
# number in [0, 1] (or null); `expected` is the reference output. Every write is a new version of its
# row (`_xact_id`), so a row read twice keeps its newest version.
#
# A fiden span id is the row's `id` and a trace's id is its root row's `id`: those are what Braintrust
# addresses a score to, so `fiden push braintrust --scores` can write back to them. The Braintrust
# `root_span_id` stays in `meta.braintrust.root_span_id`.

_BRAINTRUST_KIND = {
    "llm": "llm",
    "decision": "llm",
    "tool": "tool",
    "task": "agent",
    "eval": "agent",
    "function": "component",
    "score": "component",
    "classifier": "component",
    "facet": "component",
    "preprocessor": "component",
    "automation": "component",
    "review": "component",
    "question": "component",
    "log": "component",
}
_BRAINTRUST_BUNDLE_KEYS = ("logs", "experiments", "datasets")
_BRAINTRUST_SESSION_KEYS = (
    "thread_id",
    "session_id",
    "conversation_id",
)  # metadata a conversation is grouped by


def braintrust_row_kind(r: Any) -> str | None:
    """What one Braintrust record is: "event" (a span row of logs or an experiment), "record" (a
    dataset row), or None."""
    if not isinstance(r, dict) or not r.get("id"):
        return None
    if "dataset_id" in r and "span_id" in r and "experiment_id" not in r:
        return "record"
    if (
        "span_id" in r
        and "root_span_id" in r
        and any(k in r for k in ("_xact_id", "log_id", "span_attributes"))
    ):
        return "event"
    return None


def is_braintrust(doc: Any) -> bool:
    """A Braintrust bundle (`fiden import braintrust --save-raw`), a /fetch page, or a row."""
    if not isinstance(doc, dict):
        return False
    if doc.get("source") == "braintrust":
        return True
    if isinstance(doc.get("events"), list) and "id" not in doc:
        return not doc["events"] or braintrust_row_kind(doc["events"][0]) is not None
    return braintrust_row_kind(doc) is not None


def _bt_object(r: dict) -> dict:
    """Which Braintrust object a row is in: {type, id[, name]}."""
    if isinstance(r.get("_object"), dict):
        return r["_object"]
    if r.get("experiment_id"):
        return {"type": "experiment", "id": str(r["experiment_id"])}
    if r.get("dataset_id"):
        return {"type": "dataset", "id": str(r["dataset_id"])}
    return {"type": "project_logs", "id": str(r.get("project_id") or "")}


def braintrust_records(doc: Any) -> list[dict]:
    """The rows in one record of a Braintrust file, each tagged with the object it is in (`_object`)."""
    if isinstance(doc, list):
        return [x for d in doc for x in braintrust_records(d)]
    if not isinstance(doc, dict):
        return []
    if "id" not in doc and isinstance(doc.get("events"), list):  # a /fetch page
        return [x for x in doc["events"] if isinstance(x, dict)]
    if doc.get("source") == "braintrust" or (
        "id" not in doc and any(isinstance(doc.get(k), list) for k in _BRAINTRUST_BUNDLE_KEYS)
    ):
        pid = str((doc.get("project") or {}).get("id") or "")
        rows = [{**r, "_object": {"type": "project_logs", "id": str(r.get("project_id") or pid)}}
                for r in doc.get("logs") or [] if isinstance(r, dict)]  # fmt: skip
        for e in doc.get("experiments") or []:
            exp = e.get("experiment") or {}
            if is_fiden_experiment(exp):
                continue
            tag = {"type": "experiment", "id": str(exp.get("id") or ""), "name": exp.get("name")}
            rows += [{**r, "_object": tag} for r in e.get("events") or [] if isinstance(r, dict)]
        for d in doc.get("datasets") or []:
            ds = d.get("dataset") or {}
            tag = {"type": "dataset", "id": str(ds.get("id") or ""), "name": ds.get("name")}
            rows += [{**r, "_object": tag} for r in d.get("events") or [] if isinstance(r, dict)]
        return rows
    return [doc]


def _bt_span(r: dict, parent: str | None) -> Span:
    sa = r.get("span_attributes") if isinstance(r.get("span_attributes"), dict) else {}
    m = r.get("metrics") if isinstance(r.get("metrics"), dict) else {}
    meta = r.get("metadata") if isinstance(r.get("metadata"), dict) else {}
    btype = str(sa.get("type") or "").lower()
    kind = _BRAINTRUST_KIND.get(btype, "component")
    start = _lf_num(m.get("start")) or _time(r.get("created"))
    end = _lf_num(m.get("end")) or start
    attrs: dict[str, Any] = {"braintrust_type": btype or None, **placement(meta)}
    if meta.get("model"):
        attrs["model"] = str(meta["model"])
    if kind == "llm":
        i, o, total = (m.get(k) for k in ("prompt_tokens", "completion_tokens", "tokens"))
        if any(isinstance(x, (int, float)) for x in (i, o, total)):
            usage = {"input_tokens": int(i or 0), "output_tokens": int(o or 0)}
            if isinstance(total, (int, float)):
                usage["total_tokens"] = int(total)
            if isinstance(m.get("prompt_cached_tokens"), (int, float)):
                usage["input_details"] = {"cache_read": int(m["prompt_cached_tokens"])}
            attrs["usage"] = encode(usage)
        cost = _lf_num(m.get("estimated_cost"))
        if cost is not None:
            attrs["cost_usd"] = cost
        ttft = _lf_num(m.get("time_to_first_token"))
        if ttft is not None:
            attrs["ttft_s"] = ttft
    error = r.get("error")
    if error is not None and not isinstance(error, str):
        error = json.dumps(error, default=str)
    return Span(
        span_id=str(r["id"]),
        parent_id=parent,
        name=str(sa.get("name") or btype or "span"),
        kind=kind,
        inputs=encode(r.get("input")),
        output=encode(r.get("output")),
        error=str(error)[:2000] if error else None,
        start=start,
        end=max(end, start),
        attrs={k: v for k, v in attrs.items() if v is not None},
    )


def _bt_scores(r: dict, subject: dict) -> list[dict]:
    """A row's scores as the scores `_Scores` files by subject; fiden's own (fiden_*) are left out."""
    out = []
    for name, value in (r.get("scores") or {}).items():
        if str(name).startswith((BRAINTRUST_FIDEN_PREFIX, FIDEN_SCORE_PREFIX)):
            continue  # what `fiden push braintrust` wrote: never feedback
        if isinstance(value, (int, float)):
            out.append({"name": str(name), "value": value, "dataType": "NUMERIC", "subject": subject,
                        "timestamp": r.get("created")})  # fmt: skip
    return out


def from_braintrust(records: list[Any], feedback: str | None = None, threshold: float = 0.5) -> list[Trace]:
    """Traces from Braintrust records in any mix: log and experiment rows (BTQL or /fetch pages, or
    rows), dataset records, and `fiden import braintrust --save-raw` bundles. Scores on a trace's root
    row are its own feedback, then its other spans' (a scorer's span), then its conversation's. A
    dataset record gives the trace it was curated from (its `origin`), or the experiment rows that ran
    it, their expected output."""
    events: list[dict] = []
    dataset: dict[str, dict] = {}
    for r in braintrust_records(list(records)):
        kind = braintrust_row_kind(r)
        if kind == "event":
            sa = r.get("span_attributes") if isinstance(r.get("span_attributes"), dict) else {}
            if sa.get("purpose") == "scorer":
                continue  # an online scoring automation's own work, not the agent's
            events.append(r)
        elif kind == "record":
            dataset[str(r["id"])] = r
    by_trace: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for r in latest(events):
        obj = _bt_object(r)
        by_trace[(f"{obj['type']}:{obj['id']}", str(r.get("root_span_id")))].append(r)
    curated = {}  # a log row's id -> the dataset record curated from it
    for rec in dataset.values():
        origin = rec.get("origin") if isinstance(rec.get("origin"), dict) else {}
        if origin.get("id") and origin.get("object_type") in ("project_logs", "experiment"):
            curated[str(origin["id"])] = rec

    scores = _Scores()
    built = []
    for (container, root_sid), rows in by_trace.items():
        row_of = {str(r.get("span_id")): str(r["id"]) for r in rows}
        roots = [r for r in rows if str(r.get("span_id")) == root_sid]
        root_read = bool(roots)
        roots = roots or [r for r in rows if not r.get("span_parents")] or rows
        root = min(roots, key=lambda r: (_lf_num((r.get("metrics") or {}).get("start")) or 0, str(r["id"])))
        tid = str(root["id"])
        for r in rows:
            subject = (
                {"kind": "trace", "id": tid}
                if r is root
                else {"kind": "observation", "id": str(r["id"]), "traceId": tid}
            )
            for s in _bt_scores(r, subject):
                scores.add(s)
        built.append((container, root_sid, rows, root, root_read, row_of))

    traces = []
    for container, root_sid, rows, root, root_read, row_of in built:
        tid, orphans, spans = str(root["id"]), 0, []
        for r in rows:
            parents = [row_of[p] for p in (r.get("span_parents") or []) if p in row_of]
            if r is not root and (r.get("span_parents") or []) and not parents:
                orphans += 1  # its parent was not read
            spans.append(_bt_span(r, None if r is root else (parents[-1] if parents else None)))
        root_span = next(s for s in spans if s.span_id == tid)
        if root_span.kind in ("agent", "component"):  # the root is the run itself, unless a bare call
            spans = [s for s in spans if s is not root_span]
            for s in spans:
                if s.parent_id == root_span.span_id:
                    s.parent_id = None
        obj = _bt_object(root)
        rmeta = root.get("metadata") if isinstance(root.get("metadata"), dict) else {}
        meta: dict[str, Any] = {
            "source": "braintrust",
            "braintrust": {"root_span_id": root_sid, "object": obj["type"]},
        }
        if root_read:  # where `fiden push braintrust --scores` writes this trace's scores
            meta["container"] = container
        if obj["type"] == "experiment":
            meta["experiment"] = {k: v for k, v in (("id", obj.get("id")), ("name", obj.get("name"))) if v}
        if obj.get("id") and obj["type"] == "project_logs":
            meta["project"] = obj["id"]
        if root.get("tags"):
            meta["tags"] = list(root["tags"])
        session = next(
            (str(rmeta[k]) for k in _BRAINTRUST_SESSION_KEYS if rmeta.get(k) not in (None, "")), None
        )
        if session:  # one conversation is one statistical unit: its turns share a split and a bootstrap draw
            meta["session"] = session
            meta["group"] = f"braintrust-session:{session}"
        costs = [s.attrs["cost_usd"] for s in spans if "cost_usd" in s.attrs]
        if costs:
            meta["cost_usd"] = sum(costs)
        if orphans:
            meta["orphan_spans"] = orphans
        trace = Trace(
            trace_id=tid,
            name=str((root.get("span_attributes") or {}).get("name") or obj.get("name") or "trace"),
            inputs=encode(root.get("input")),
            output=encode(root.get("output")),
            error=root_span.error,
            start=root_span.start,
            end=max([root_span.end, *(s.end for s in spans)]),
            spans=spans,
            meta=meta,
        )
        numeric, labels, _ = scores.for_trace(tid, None)
        trace.outcome = _outcome(trace.error, numeric, feedback, threshold)
        if labels:
            trace.outcome["feedback_labels"] = labels
        origin = root.get("origin") if isinstance(root.get("origin"), dict) else {}
        rec = curated.get(tid) or (
            dataset.get(str(origin.get("id"))) if origin.get("object_type") == "dataset" else None
        )
        if rec is not None:
            meta["dataset"] = {"id": str(rec.get("dataset_id") or ""), "record": str(rec["id"]),
                               **({"name": rec["_object"]["name"]} if (rec.get("_object") or {}).get("name") else {})}  # fmt: skip
        elif origin.get("object_type") == "dataset" and origin.get("id"):  # the record it ran, not read
            meta["dataset"] = {"id": str(origin.get("object_id") or ""), "record": str(origin["id"])}
        if root.get("expected") is not None:
            trace.outcome["expected"] = root["expected"]
        elif rec is not None and rec.get("expected") is not None:
            trace.outcome["expected"] = rec["expected"]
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
    """Which source a list of records came from: otlp, braintrust, phoenix, langsmith, langfuse, or fiden."""
    first = next((r for r in records if isinstance(r, dict)), {})
    if "resourceSpans" in first:
        return "otlp"
    if is_braintrust(first):  # before Phoenix and Langfuse: a bundle has `datasets` too
        return "braintrust"
    if is_phoenix(first):  # before Langfuse: both APIs page as {"data": [...]}
        return "phoenix"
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
    raise ValueError(
        "unrecognized trace format: expected OTLP/JSON, Braintrust rows, Phoenix spans, LangSmith runs or "
        "Langfuse traces"
    )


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
    if fmt == "phoenix":
        return fmt, from_phoenix(records, feedback, threshold)
    if fmt == "langsmith":
        return fmt, from_langsmith(records, feedback, threshold)
    if fmt == "braintrust":
        return fmt, from_braintrust(records, feedback, threshold)
    if fmt == "langfuse":
        obs = read_json_records(observations) if observations else None
        return fmt, from_langfuse(records, obs, feedback, threshold)
    if fmt == "fiden":
        return fmt, [Trace.from_dict(r) for r in records]
    raise ValueError(f"unknown format {fmt!r}")
