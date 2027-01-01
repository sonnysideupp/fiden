"""Trace a LangChain or LangGraph agent without editing it.

Pass a `FidenTracer` in the run's callbacks, inside a fiden `trace(...)` block:

    with fd.trace("run", inputs, case_id=case.id):
        graph.invoke(state, config={"callbacks": [FidenTracer()]})

Every chat-model call, tool call and retriever call becomes a fiden span with its inputs and
output, nested as LangChain nests them, and under whichever fiden span was active when the run
started. Of the many chain runs LangChain reports, only the graph itself and its named LangGraph nodes
become spans; the rest are plumbing, and their children are attached to the nearest recorded parent.

Callbacks observe; they cannot answer a call. So these spans are never replayed from a cassette. For
replay, wrap the tool functions themselves with `fd.tool` (or `fd.instrument`) before building the
tools, and those calls are both traced and replayable."""

from __future__ import annotations

import threading
import uuid
from typing import Any
from uuid import UUID

try:
    from langchain_core.callbacks import BaseCallbackHandler
    from langchain_core.language_models import BaseChatModel
    from langchain_core.messages import AIMessage, BaseMessage
    from langchain_core.outputs import ChatGeneration, ChatResult
    from langchain_core.utils.function_calling import convert_to_openai_tool
    from pydantic import ConfigDict
except ImportError as exc:  # pragma: no cover - exercised only without the extra installed
    from fiden.onboard.install import install_command

    raise ImportError(
        f"fiden.integrations.langchain needs langchain-core: {install_command('langchain')}"
    ) from exc

from fiden import toolcall
from fiden.tracing.recorder import current_span_id, current_trace, end_span, start_span
from fiden.tracing.span import Span, Trace


def _message(m: Any) -> dict:
    """A LangChain message as plain data: role, text and any tool calls."""
    out: dict[str, Any] = {"role": getattr(m, "type", type(m).__name__), "content": getattr(m, "content", m)}
    if getattr(m, "tool_calls", None):
        out["tool_calls"] = [{"name": c["name"], "args": c["args"], "id": c.get("id")} for c in m.tool_calls]
    if getattr(m, "tool_call_id", None):
        out["tool_call_id"] = m.tool_call_id
    if getattr(m, "name", None):
        out["name"] = m.name
    return out


def _tool_output(output: Any) -> Any:
    content = getattr(output, "content", None)  # a ToolMessage, or a Command carrying one
    return content if content is not None else output


class FidenTracer(BaseCallbackHandler):
    """LangChain callback handler that records runs into a fiden trace (the active one, by
    default). One tracer per trace; safe to share across the threads LangGraph runs tools on."""

    raise_error = True  # a tracing bug should surface, not silently drop spans

    def __init__(self, trace: Trace | None = None):
        self.trace = trace or current_trace()
        if self.trace is None:
            raise RuntimeError("FidenTracer needs a trace: create it inside `with fd.trace(...)`")
        self._root_parent = current_span_id()  # the fiden span active when the tracer was made
        self._spans: dict[UUID, Span] = {}
        self._attach: dict[UUID, str | None] = {}  # run id -> span id its children nest under
        self._lock = threading.Lock()
        self._claimed: set[str] = set()  # fd.tool spans already matched to a callback's tool run

    # -- bookkeeping ----------------------------------------------------------------------------------
    def _parent_of(self, parent_run_id: UUID | None) -> str | None:
        if parent_run_id is None:
            return self._root_parent
        return self._attach.get(parent_run_id, self._root_parent)

    def _open(self, run_id: UUID, parent_run_id: UUID | None, name: str, kind: str, inputs: Any, **attrs):
        node = (attrs.pop("metadata", None) or {}).get("langgraph_node")
        if node and "component" not in attrs:  # the graph node it ran in: LangGraph's metadata says
            attrs["component"] = node
        with self._lock:
            span = start_span(
                kind, name, inputs, parent=self._parent_of(parent_run_id), trace=self.trace,
                attrs={"source": "langchain", **attrs},
            )  # fmt: skip
            self._spans[run_id] = span
            self._attach[run_id] = span.span_id

    def _skip(self, run_id: UUID, parent_run_id: UUID | None) -> None:
        with self._lock:
            self._attach[run_id] = self._parent_of(parent_run_id)

    def _close(self, run_id: UUID, output: Any = None, error: BaseException | None = None, **attrs) -> None:
        with self._lock:
            span = self._spans.pop(run_id, None)
            if span is None:
                return
            if span.kind in ("tool", "retriever") and self._recorded_by_fiden(span):
                return
            if error is not None:
                end_span(span, error=error, **attrs)
            else:
                end_span(span, output, **attrs)

    def _recorded_by_fiden(self, span: Span) -> bool:
        """The function behind this tool is wrapped with fd.tool, which recorded the call itself (and
        can replay it): drop the callback's copy, so the run shows each call once. Children move up."""
        own = [s for s in self.trace.spans if s.kind == span.kind and s.name.rsplit(".", 1)[-1] == span.name and s.start >= span.start
               and s.attrs.get("source") != "langchain" and s.span_id not in self._claimed]  # fmt: skip
        if not own:
            return False
        self._claimed.add(own[0].span_id)
        self.trace.spans.remove(span)
        for s in self.trace.spans:
            if s.parent_id == span.span_id:
                s.parent_id = span.parent_id
        return True

    # -- chains: the graph and its nodes ---------------------------------------------------------------
    def on_chain_start(self, serialized, inputs, *, run_id, parent_run_id=None, metadata=None, **kw):
        name = kw.get("name") or (serialized or {}).get("name") or "chain"
        node = (metadata or {}).get("langgraph_node")
        if parent_run_id is None:
            self._open(run_id, None, name, "agent", _chain_io(inputs))
        elif node and node == name:
            self._open(run_id, parent_run_id, name, "component", _chain_io(inputs), node=node, component=node)
        else:
            self._skip(run_id, parent_run_id)

    def on_chain_end(self, outputs, *, run_id, **kw):
        self._close(run_id, _chain_io(outputs))

    def on_chain_error(self, error, *, run_id, **kw):
        self._close(run_id, error=error)

    # -- model calls -----------------------------------------------------------------------------------
    def on_chat_model_start(self, serialized, messages, *, run_id, parent_run_id=None, **kw):
        params = kw.get("invocation_params") or {}
        name = (kw.get("metadata") or {}).get("ls_model_name") or params.get("model") or kw.get("name")
        self._open(
            run_id,
            parent_run_id,
            name or (serialized or {}).get("name") or "chat_model",
            "llm",
            {
                "messages": [_message(m) for m in messages[0]],
                "tools": [t.get("function", t).get("name") for t in params.get("tools") or []],
            },
            metadata=kw.get("metadata"),
        )

    def on_llm_start(self, serialized, prompts, *, run_id, parent_run_id=None, **kw):
        self._open(
            run_id,
            parent_run_id,
            kw.get("name") or (serialized or {}).get("name") or "llm",
            "llm",
            {"prompts": prompts},
            metadata=kw.get("metadata"),
        )

    def on_llm_end(self, response, *, run_id, **kw):
        gen = response.generations[0][0] if response.generations and response.generations[0] else None
        msg = getattr(gen, "message", None)
        output = _message(msg) if msg is not None else getattr(gen, "text", None)
        usage = getattr(msg, "usage_metadata", None) or (response.llm_output or {}).get("token_usage")
        protocol = (getattr(msg, "response_metadata", None) or {}).get("tool_protocol")
        self._close(run_id, output, usage=usage, tool_protocol=protocol)

    def on_llm_error(self, error, *, run_id, **kw):
        self._close(run_id, error=error)

    # -- tools and retrievers --------------------------------------------------------------------------
    def on_tool_start(self, serialized, input_str, *, run_id, parent_run_id=None, inputs=None, **kw):
        name = kw.get("name") or (serialized or {}).get("name") or "tool"
        self._open(run_id, parent_run_id, name, "tool", inputs if inputs is not None else input_str,
                   metadata=kw.get("metadata"))  # fmt: skip

    def on_tool_end(self, output, *, run_id, **kw):
        self._close(run_id, _tool_output(output))

    def on_tool_error(self, error, *, run_id, **kw):
        self._close(run_id, error=error)

    def on_retriever_start(self, serialized, query, *, run_id, parent_run_id=None, **kw):
        name = kw.get("name") or (serialized or {}).get("name") or "retriever"
        self._open(run_id, parent_run_id, name, "retriever", {"query": query}, metadata=kw.get("metadata"))

    def on_retriever_end(self, documents, *, run_id, **kw):
        self._close(run_id, [{"page_content": d.page_content, "metadata": d.metadata} for d in documents])

    def on_retriever_error(self, error, *, run_id, **kw):
        self._close(run_id, error=error)


def _chain_io(value: Any) -> Any:
    """Graph state usually holds a message list: record it as plain messages."""
    if isinstance(value, dict) and isinstance(value.get("messages"), list):
        return {**value, "messages": [_message(m) for m in value["messages"]]}
    return value


# -- any fiden ChatModel as a LangChain chat model ------------------------------------------------
TOOLS_PROMPT = toolcall.TOOLS_PROMPT  # kept here for code that imported it from this module


class PromptedToolChat(BaseChatModel):
    """Wraps a fiden ChatModel (any `.complete(messages) -> str`) as a LangChain chat model.
    Tool calling is done in text with `fiden.toolcall`: the tool schemas go in the system prompt and
    the reply's tool-call blocks (in the prompt's format or Claude's native markup, repaired when a
    brace is missing) become `AIMessage.tool_calls`. Unreadable blocks become `invalid_tool_calls`,
    so LangGraph answers them with an error instead of taking the markup as the final answer. The
    message carries token usage, and the llm span is named by the wrapped model (`claude-code:haiku`)
    with the reply's protocol trouble as `tool_protocol`.

    Use it to run a LangChain/LangGraph agent on a model that has no native tool-calling endpoint
    here, such as `ClaudeCodeChat` (the local Claude Code CLI on a signed-in plan), or on a
    `ScriptedChat` in tests."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    chat: Any
    reprompts: int = 1  # times to ask again when tool-call markup can't be read
    max_tokens: int | None = None

    @property
    def _llm_type(self) -> str:
        return "fiden-prompted-tools"

    def _get_ls_params(self, stop=None, **kwargs):
        params = super()._get_ls_params(stop=stop, **kwargs)
        params["ls_model_name"] = toolcall.model_label(self.chat)
        return params

    def bind_tools(self, tools, *, tool_choice=None, **kwargs):
        return self.bind(tools=[convert_to_openai_tool(t) for t in tools], **kwargs)

    def _generate(self, messages: list[BaseMessage], stop=None, run_manager=None, **kwargs) -> ChatResult:
        tools = kwargs.get("tools") or []
        names = [toolcall.tool_spec(t)["name"] for t in tools]
        turn = toolcall.complete_tools(
            self.chat,
            to_plain(messages, tools),
            names,
            reprompts=self.reprompts,
            max_tokens=self.max_tokens,
            stop=[*toolcall.STOP, *(stop or [])],
        )
        content, calls, invalid = _langchain_calls(turn.reply)
        i, o, _ = turn.usage
        msg = AIMessage(
            content=content,
            tool_calls=calls,
            invalid_tool_calls=invalid,
            usage_metadata={"input_tokens": i, "output_tokens": o, "total_tokens": i + o},
            response_metadata=turn.attrs(),
        )
        return ChatResult(generations=[ChatGeneration(message=msg)])


def to_plain(messages: list[BaseMessage], tools: list[dict] | None = None) -> list[dict]:
    """LangChain messages as role/content dicts, tool traffic written as text blocks, consecutive
    same-role turns merged (some APIs require roles to alternate)."""
    out: list[dict] = []

    def add(role: str, text: str) -> None:
        if out and out[-1]["role"] == role:
            out[-1]["content"] += "\n\n" + text
        else:
            out.append({"role": role, "content": text})

    system = [m for m in messages if m.type == "system"]
    sys_text = toolcall.system_prompt("\n\n".join(str(m.content) for m in system), tools or [])
    if sys_text:
        out.append({"role": "system", "content": sys_text})
    for m in messages:
        if m.type == "system":
            continue
        if m.type == "ai":
            blocks = "".join(
                "\n" + toolcall.call_block(c["name"], c["args"]) for c in getattr(m, "tool_calls", None) or []
            )
            add("assistant", (str(m.content) + blocks).strip() or "(no text)")
        elif m.type == "tool":
            add("user", toolcall.result_block(m.name, m.content))
        else:
            add("user", str(m.content))
    return out


def _langchain_calls(reply: toolcall.Reply) -> tuple[str, list[dict], list[dict]]:
    calls, invalid = [], []
    for c in reply.calls:
        if c.valid:
            calls.append({"name": c.name, "args": c.arguments, "id": c.id, "type": "tool_call"})
        else:  # names a tool, arguments unreadable: LangGraph tells the model they are invalid
            invalid.append({"name": c.name, "args": c.arguments, "id": c.id, "error": "arguments are not valid JSON",
                            "type": "invalid_tool_call"})  # fmt: skip
    for bad in reply.invalid:
        invalid.append({"name": bad["name"], "args": bad["raw"], "id": f"call_{uuid.uuid4().hex[:12]}",
                        "error": bad["error"], "type": "invalid_tool_call"})  # fmt: skip
    return reply.content, calls, invalid


def parse_tool_calls(text: str, tool_names=()) -> tuple[str, list[dict], list[dict]]:
    """(text before the first block, valid tool calls, malformed ones), in LangChain's shapes."""
    return _langchain_calls(toolcall.parse(text, tool_names))
