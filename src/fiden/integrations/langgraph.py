"""LangGraph: every node a component, tool I/O on tape, and per-node tests from a checkpoint.

    from fiden.integrations import langgraph as fl

    graph = fl.instrument(compiled_graph, checkpointer=fl.checkpointer(".fiden/checkpoints.sqlite"))
    with fd.trace("run", inputs, case_id=case.id):
        graph.invoke({"messages": [("user", question)]})

`instrument` returns a copy of the compiled graph (the same class, so every LangGraph API still works)
that records into the active fiden trace:

- the graph run as one span, and each node call as a component span named by the node (`prefix`
  added), with the step it ran in and the checkpoint it started from. Node spans are fiden's own, so
  a held node is replayed from a cassette and a blamed node's output can be swapped. Channel writes a
  node makes directly (`CONFIG_KEY_SEND`) are recorded under it and made again on replay;
- each call a `ToolNode` makes, keyed by tool name and the arguments the model wrote. These are
  replayable, so tool I/O is on tape from the first run. A tool that reads the graph state, the
  store or the runtime (`InjectedState`, `ToolRuntime`, ...) is recorded but runs live unless named
  in `replay_tools`, since its result depends on more than its arguments. A replayed result gets the
  current call's `tool_call_id`;
- each model call (messages, tool calls, tokens), as an observed span under its node.

**Per-node tests from a checkpoint.** `Cassette.upstream(trace, "agent", call=k)` (what `fiden
optimize/gate/blame --component agent` builds per case) names the recorded node call a test starts
at. When this graph made that call and its checkpointer still holds the checkpoint the call started
from, the run is forked there (LangGraph time travel: `invoke(None, {thread_id, checkpoint_id})`)
instead of starting over: nothing upstream runs, not even replayed, and the node gets its exact
recorded state. The upstream spans are copied into the new trace (marked replayed), so judges and
scorers read the same run. The node runs live, and so does everything after it, its tool calls
answered from the cassette where they match (`downstream=False` stops after the node's step). With
no checkpointer, or a checkpoint that is gone (an in-memory saver from another process), the test
falls back to fiden's upstream replay: the graph runs from the start with the held nodes replayed
by name and exact input state. The graph span says which happened (`fork`).

Checkpoints must outlive the process that recorded the run for `fiden optimize` to fork from them:
use a persistent saver (`checkpointer(path)` is SQLite, from `langgraph-checkpoint-sqlite`; Postgres
works the same). `MemorySaver` works for tests in one process. A subgraph is one opaque node: its
own nodes get no spans, and a test forks at the parent's checkpoint before it. A subgraph compiled
with its own checkpointer (`checkpointer=True`) keeps checkpoints of its own steps, so its inner
nodes get spans (`node/inner`) and a test of one forks inside the subgraph (the enclosing node runs
again and its subgraph resumes from its checkpoint). A graph invoked from inside a node or tool
(a deepagents sub-agent behind its `task` tool) is part of that node or tool call.

`knobs(graph)` finds the prompts and models a graph's nodes use (closure variables and module
globals named like a prompt, chat models), and `configure(graph, config)` returns a copy that uses
other values for them: the params `fiden init --from-langgraph` writes. Apply `configure` before
`instrument` (an instrumented graph's nodes are fiden's wrappers)."""

from __future__ import annotations

import contextlib
import copy as _copy
import importlib
import inspect
import re
import sys
import threading
import types
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

try:
    from langchain_core.callbacks import BaseCallbackHandler
    from langchain_core.language_models import BaseChatModel
    from langchain_core.messages import BaseMessage, SystemMessage, ToolMessage
    from langchain_core.runnables.config import var_child_runnable_config
    from langgraph.checkpoint.memory import InMemorySaver
    from langgraph.prebuilt.tool_node import ToolNode
    from langgraph.pregel import Pregel
    from langgraph.types import Command
except ImportError as exc:  # pragma: no cover - exercised only without langgraph installed
    raise ImportError("fiden.integrations.langgraph needs langgraph: pip install langgraph") from exc

try:  # the runnable LangGraph wraps node functions in; it adds no callback run of its own
    from langgraph._internal._runnable import RunnableCallable
except ImportError:  # pragma: no cover - a LangGraph that moved it
    RunnableCallable = None

from fiden.integrations.langchain import _message, _tool_output
from fiden.tracing import recorder as _rec
from fiden.tracing.codec import OpaqueValue, decode, plain
from fiden.tracing.span import Span, Trace

SOURCE = "langgraph"


# -- state as recorded ------------------------------------------------------------------------------
def state_view(value: Any) -> Any:
    """Graph state as plain data, for span inputs and replay keys: messages as role, text and tool
    calls, without the random ids LangGraph gives them, so the same state recorded twice is equal."""
    if isinstance(value, BaseMessage):
        return _message(value)
    if isinstance(value, dict):
        return {k: state_view(v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [state_view(v) for v in value]
    fields = getattr(type(value), "model_fields", None)
    if isinstance(fields, dict) and not isinstance(value, type):  # a pydantic state schema
        return {k: state_view(getattr(value, k, None)) for k in fields}
    if hasattr(value, "__dataclass_fields__") and not isinstance(value, type):
        return {k: state_view(getattr(value, k)) for k in value.__dataclass_fields__}
    return value


def _attr(span: Span, key: str) -> Any:
    return plain((span.attrs or {}).get(key))


# -- tools: recorded, and replayable when the arguments say it all ------------------------------------
def _stateful(node: ToolNode, name: str) -> bool:
    injected = getattr(node, "_injected_args", {}).get(name)
    if injected is None:
        return False
    return bool(getattr(injected, "state", None) or getattr(injected, "store", None)
                or getattr(injected, "runtime", None))  # fmt: skip


def _with_call_id(value: Any, call_id: str) -> Any:
    """A recorded tool result answering this call: its ToolMessages take this call's id (a replayed
    result arrives under a model that wrote new ids)."""
    if isinstance(value, ToolMessage):
        return value.model_copy(update={"tool_call_id": call_id}) if value.tool_call_id != call_id else value
    if isinstance(value, Command) and isinstance(value.update, dict) and "messages" in value.update:
        msgs = [_with_call_id(m, call_id) for m in value.update["messages"]]
        return Command(graph=value.graph, update={**value.update, "messages": msgs}, resume=value.resume,
                       goto=value.goto)  # fmt: skip
    if isinstance(value, list):
        return [_with_call_id(v, call_id) for v in value]
    return value


def _tool_fn(name: str, args: dict, run: Callable, is_async: bool) -> tuple[Callable, dict]:
    """A function whose recorded inputs are exactly the tool call's arguments, and the keyword
    arguments to call it with (`{"args": ...}` when they are not all identifiers)."""
    if is_async:

        async def call(**kw):
            return await run()

    else:

        def call(**kw):
            return run()

    call.__name__ = call.__qualname__ = re.sub(r"\W", "_", name) or "tool"
    if all(isinstance(k, str) and k.isidentifier() for k in args):
        call.__signature__ = inspect.Signature(
            [inspect.Parameter(k, inspect.Parameter.KEYWORD_ONLY) for k in args]
        )
        return call, args
    call.__signature__ = inspect.Signature([inspect.Parameter("args", inspect.Parameter.KEYWORD_ONLY)])
    return call, {"args": args}


class _ToolRecorder:
    def __init__(self, node: ToolNode, replay: set[str] | None, live: set[str]):
        self.node, self.replay, self.live = node, replay, live

    def replayable(self, name: str) -> bool:
        if name in self.live:
            return False
        if self.replay is not None and name in self.replay:
            return True
        return not _stateful(self.node, name)

    def _component(self, request, run: Callable, is_async: bool) -> tuple[Callable, dict]:
        call = request.tool_call
        name = call["name"]
        fn, kwargs = _tool_fn(name, dict(call.get("args") or {}), run, is_async)
        rep = self.replayable(name)
        attrs = {"source": SOURCE, "tool_call_id": call.get("id")}
        if not rep:
            attrs["live"] = (
                "reads graph state, the store or the runtime: runs live (replay_tools to replay it)"
            )
        return _rec.component(fn, kind="tool", name=name, replayable=rep, attrs=attrs), kwargs

    def sync(self, inner: Callable | None) -> Callable:
        def wrap(request, execute):
            def recorded(req):
                wrapped, kwargs = self._component(req, lambda: execute(req), False)
                return _with_call_id(wrapped(**kwargs), req.tool_call.get("id"))

            return inner(request, recorded) if inner is not None else recorded(request)

        return wrap

    def async_(self, inner: Callable | None) -> Callable:
        async def wrap(request, execute):
            async def recorded(req):
                wrapped, kwargs = self._component(req, lambda: execute(req), True)
                return _with_call_id(await wrapped(**kwargs), req.tool_call.get("id"))

            return await inner(request, recorded) if inner is not None else await recorded(request)

        return wrap


def _record_tools(node: ToolNode, replay: set[str] | None, live: set[str]) -> ToolNode:
    out = _copy.copy(node)
    for attr in ("func", "afunc"):  # ToolNode runs its own bound methods: bind them to the copy
        fn = getattr(out, attr, None)
        if isinstance(fn, types.MethodType) and fn.__self__ is node:
            setattr(out, attr, types.MethodType(fn.__func__, out))
    rec = _ToolRecorder(out, replay, live)
    sync_inner, async_inner = node._wrap_tool_call, node._awrap_tool_call
    out._wrap_tool_call = rec.sync(sync_inner)
    if async_inner is not None or sync_inner is None:
        out._awrap_tool_call = rec.async_(async_inner)
    # else: LangGraph runs the sync wrapper (which records) for async calls too
    return out


# -- nodes ---------------------------------------------------------------------------------------------
def _resume_point(config: dict) -> dict:
    """Where a node call started: the thread, the checkpoint namespace of its graph and the checkpoint
    its step started from, and the step."""
    conf = (config or {}).get("configurable") or {}
    meta = (config or {}).get("metadata") or {}
    task_ns = conf.get("checkpoint_ns") or ""
    graph_ns = task_ns.rpartition("|")[0] if "|" in task_ns else ""
    cmap = dict(conf.get("checkpoint_map") or {})
    return {
        "thread_id": conf.get("thread_id"),
        "checkpoint_ns": graph_ns,
        "checkpoint_id": cmap.get(graph_ns),
        "checkpoint_map": cmap,  # the checkpoint of each enclosing graph: a subgraph's fork needs them
        "step": meta.get("langgraph_step"),
    }


def _attempt(conf: dict) -> int:
    """Which try of its node this call is, from 0: LangGraph counts a node's runs under a retry
    policy in its runtime's `execution_info.node_attempt` (1 on the first run)."""
    info = getattr(conf.get(_RUNTIME), "execution_info", None)
    n = getattr(info, "node_attempt", None)
    return n - 1 if isinstance(n, int) and not isinstance(n, bool) and n >= 1 else 0


_RUNTIME = "__pregel_runtime"  # langgraph._internal._constants.CONFIG_KEY_RUNTIME
_SEND = "__pregel_send"  # langgraph._internal._constants.CONFIG_KEY_SEND: a task's channel writes
_TASK = "__pregel_task_id"
WRITES = "langgraph.writes"  # the span holding the channel writes a node made itself


class _Call:
    """One node call: the config its function runs with, and the channel writes it makes directly
    (`CONFIG_KEY_SEND`, as deepagents' state backend writes files) besides the update it returns.
    Those are part of what the node did: recorded under its span, and made again when a replay or a
    swap answers the call (they come with its recorded sub-steps)."""

    def __init__(self, name: str, node_name: str, graph: str, config: dict):
        conf = dict((config or {}).get("configurable") or {})
        self.name, self.task, self.send = name, conf.get(_TASK), conf.get(_SEND)
        self.writes: list = []
        if self.send is not None:
            conf[_SEND] = self._capture
        self.config = {**(config or {}), "configurable": conf}
        point = _resume_point(config)
        self.attrs = {"source": SOURCE, "graph": graph, "node": node_name, "step": point["step"],
                      "resume": point, "task": self.task, "component": name,
                      "attempt": _attempt(conf)}  # fmt: skip

    def _capture(self, writes) -> None:
        writes = list(writes)
        self.writes.extend(writes)
        self.send(writes)

    def recorded(self) -> None:
        """Inside the node's span, after it ran: keep its direct writes."""
        if self.writes:
            _rec.record("state", WRITES, output=[list(w) for w in self.writes], attrs={"source": SOURCE})

    def answered(self) -> None:
        """After the call: if it was replayed or swapped, make the writes it made when recorded."""
        s = _rec._session.get()
        if s is None or self.send is None:
            return
        span = next((x for x in reversed(s.trace.spans) if x.name == self.name and _attr(x, "task") == self.task
                     and not x.attrs.get("observed")), None)  # fmt: skip
        if span is None or span.replay not in ("hit", "swap"):
            return
        for x in s.trace.spans:
            if x.parent_id == span.span_id and x.name == WRITES:
                try:
                    self.send([tuple(w) for w in decode(x.output)])
                except OpaqueValue:
                    span.attrs["writes"] = "a recorded channel write can't be rebuilt: not made again"


def _node_runnable(bound, name: str, node_name: str, graph: str):
    def call(state, config):
        c = _Call(name, node_name, graph, config)

        def node(state):  # recorded inputs: the state, as `state_view` writes it
            _copy_pending(name)
            token = var_child_runnable_config.set(c.config)  # what get_config() returns in the node
            try:
                out = bound.invoke(real, c.config)
            finally:
                var_child_runnable_config.reset(token)
            c.recorded()
            return out

        real = state
        out = _rec.component(node, name=name, attrs=c.attrs)(state_view(state))
        c.answered()
        return out

    async def acall(state, config):
        c = _Call(name, node_name, graph, config)

        async def node(state):
            _copy_pending(name)
            token = var_child_runnable_config.set(c.config)
            try:
                out = await bound.ainvoke(real, c.config)
            finally:
                var_child_runnable_config.reset(token)
            c.recorded()
            return out

        real = state
        out = await _rec.component(node, name=name, attrs=c.attrs)(state_view(state))
        c.answered()
        return out

    if RunnableCallable is not None:
        return RunnableCallable(call, acall, name=name, trace=False, recurse=False)
    from langchain_core.runnables import RunnableLambda  # pragma: no cover

    return RunnableLambda(call, acall, name=name)  # pragma: no cover


def _own_checkpointer(sub: Pregel) -> bool:
    return sub.checkpointer is True or (
        sub.checkpointer not in (None, False) and not isinstance(sub.checkpointer, bool)
    )


def _instrument_nodes(graph: Pregel, prefix: str, gname: str, replay, live) -> dict:
    nodes = {}
    for name, node in graph.nodes.items():
        if name.startswith("__"):  # __start__ and friends: plumbing
            nodes[name] = node
            continue
        bound = node.bound
        if isinstance(bound, ToolNode):
            bound = _record_tools(bound, replay, live)
        elif isinstance(bound, Pregel) and _own_checkpointer(bound):
            inner = _instrument_nodes(bound, f"{prefix}{name}/", gname, replay, live)
            bound = bound.copy({"nodes": inner})
        nodes[name] = node.copy({"bound": _node_runnable(bound, f"{prefix}{name}", name, gname)})
    return nodes


# -- model calls ---------------------------------------------------------------------------------------
class _ModelSpans(BaseCallbackHandler):
    """Model calls (and tool calls no ToolNode of this graph recorded, such as a sub-agent's inside a
    tool) as observed spans under the fiden span active when they start."""

    raise_error = True
    run_inline = True

    def __init__(self, trace: Trace):
        self.trace = trace
        self._spans: dict[Any, Span] = {}
        self._lock = threading.Lock()

    def _open(self, run_id, name: str, kind: str, inputs: Any) -> None:
        span = _rec.start_span(kind, name, inputs, trace=self.trace, attrs={"source": SOURCE})
        with self._lock:
            self._spans[run_id] = span

    def _close(self, run_id, output: Any = None, error: BaseException | None = None, **attrs) -> None:
        with self._lock:
            span = self._spans.pop(run_id, None)
        if span is None:
            return
        if error is not None:
            _rec.end_span(span, error=error, **attrs)
        else:
            _rec.end_span(span, output, **attrs)

    def on_chat_model_start(self, serialized, messages, *, run_id, **kw):
        params = kw.get("invocation_params") or {}
        meta = kw.get("metadata") or {}
        name = (
            meta.get("ls_model_name")
            or params.get("model")
            or kw.get("name")
            or (serialized or {}).get("name")
        )
        inputs = {"messages": [_message(m) for m in messages[0]],
                  "tools": [t.get("function", t).get("name") for t in params.get("tools") or []]}  # fmt: skip
        self._open(run_id, name or "chat_model", "llm", inputs)

    def on_llm_start(self, serialized, prompts, *, run_id, **kw):
        self._open(
            run_id, kw.get("name") or (serialized or {}).get("name") or "llm", "llm", {"prompts": prompts}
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

    def on_tool_start(self, serialized, input_str, *, run_id, inputs=None, **kw):
        name = kw.get("name") or (serialized or {}).get("name") or "tool"
        s = _rec._session.get()
        here = s.spans.get(_rec.current_span_id()) if s is not None else None
        if here is not None and here.kind == "tool" and here.name == name:
            return  # the ToolNode wrapper recorded this call itself (replayably)
        self._open(run_id, name, "tool", inputs if inputs is not None else input_str)

    def on_tool_end(self, output, *, run_id, **kw):
        self._close(run_id, _tool_output(output))

    def on_tool_error(self, error, *, run_id, **kw):
        self._close(run_id, error=error)

    def on_retriever_start(self, serialized, query, *, run_id, **kw):
        name = kw.get("name") or (serialized or {}).get("name") or "retriever"
        self._open(run_id, name, "retriever", {"query": query})

    def on_retriever_end(self, documents, *, run_id, **kw):
        self._close(run_id, [{"page_content": d.page_content, "metadata": d.metadata} for d in documents])

    def on_retriever_error(self, error, *, run_id, **kw):
        self._close(run_id, error=error)


def _add_handler(config: dict, handler) -> dict:
    callbacks = config.get("callbacks")
    if callbacks is None:
        callbacks = [handler]
    elif isinstance(callbacks, list):
        callbacks = [*callbacks, handler]
    else:  # a callback manager
        callbacks = callbacks.copy()
        callbacks.add_handler(handler, inherit=True)
    return {**config, "callbacks": callbacks}


# -- the instrumented graph ----------------------------------------------------------------------------
@dataclass(frozen=True)
class _Options:
    name: str
    downstream: bool
    original: Any  # the graph instrument() was given


@dataclass
class _Run:
    """One traced invocation: its span, and what was done about a fork."""

    span: Span | None
    session: Any
    config: dict
    input: Any
    kwargs: dict
    own_trace: Any = None  # a trace this run opened itself (production mode), as a context manager
    token: Any = None


def _nested(config: dict | None) -> bool:
    """Called as a subgraph (from a parent graph's node): the parent's run records it."""
    conf = (config or {}).get("configurable") or {}
    return bool(conf.get("checkpoint_ns")) or "__pregel_task_id" in conf


def _stream_output(chunk: Any, mode: Any) -> tuple[bool, Any]:
    if isinstance(chunk, dict) and chunk.get("type") == "values" and "data" in chunk:  # v2 parts
        return True, chunk["data"]
    if isinstance(chunk, tuple) and len(chunk) in (2, 3) and chunk[-2] == "values":
        return True, chunk[-1]
    if mode in (None, "values") and not isinstance(chunk, tuple):
        return True, chunk
    return False, None


class _Instrumented:
    """Mixed into a copy of the compiled graph's own class: `stream` and `astream` (which `invoke` and
    `ainvoke` call) trace the run and fork a per-node test from its checkpoint."""

    _fiden: _Options

    def __init__(self, *args, _fiden: _Options | None = None, **kwargs):
        super().__init__(*args, **kwargs)
        self._fiden = _fiden

    # -- starting a run -----------------------------------------------------------------------------
    def _fiden_begin(self, input, config, kwargs) -> _Run | None:
        if _nested(config):
            return None
        own = None
        if _rec.current_trace() is None:
            if _rec._default_store is None:
                return None
            own = _rec.trace(self._fiden.name, state_view(input), store=_rec._default_store)
            own.__enter__()
        s = _rec._session.get()
        config = dict(config or {})
        conf = dict(config.get("configurable") or {})
        conf.setdefault("thread_id", f"fiden-{uuid.uuid4().hex[:16]}")
        config["configurable"] = conf
        attrs = {"source": SOURCE, "role": "graph", "graph": self._fiden.name, "thread_id": conf["thread_id"],
                 "checkpointer": type(self.checkpointer).__name__ if self.checkpointer else None}  # fmt: skip
        fork = self._fiden_fork_plan(s)
        span = _rec.start_span("agent", self._fiden.name, state_view(input), attrs=attrs)
        run = _Run(span, s, config, input, dict(kwargs), own)
        if fork is not None:
            self._fiden_fork(run, *fork)
        run.config = _add_handler(run.config, _ModelSpans(s.trace))
        run.token = _rec._parent.set(span.span_id)
        return run

    def _fiden_fork_plan(self, s) -> tuple[Trace, Span, Span] | None:
        """(source trace, its graph span, the node call to start at) when the active cassette starts a
        component test at a call this graph made, in this invocation of it."""
        cas = s.cassette if s is not None else None
        start = getattr(cas, "start", None)
        if not start:
            return None
        trace, target = start
        if _attr(target, "source") != SOURCE or _attr(target, "graph") != self._fiden.name:
            return None
        roots = [x for x in _rec.ancestors(trace, target) if _attr(x, "role") == "graph"]
        if not roots:
            return None
        root = roots[-1]  # the outermost: the invocation this graph's stream opened
        same = [x for x in trace.spans if _attr(x, "role") == "graph" and _attr(x, "graph") == self._fiden.name
                and x.parent_id == root.parent_id]  # fmt: skip
        made = [
            x for x in s.trace.spans if _attr(x, "role") == "graph" and _attr(x, "graph") == self._fiden.name
        ]
        if same.index(root) != len(made):
            return None  # another invocation of this graph in the run: it runs as usual
        return trace, root, target

    def _fiden_fork(self, run: _Run, trace: Trace, root: Span, target: Span) -> None:
        point = _attr(target, "resume") or {}
        ns = point.get("checkpoint_ns") or ""
        path = [*reversed([a for a in _rec.ancestors(trace, target) if _attr(a, "role") != "graph"
                           and trace.spans.index(a) > trace.spans.index(root)]), target]  # fmt: skip
        why = None
        if not point.get("checkpoint_id") or not point.get("thread_id"):
            why = "the recorded call has no checkpoint (the run had no checkpointer)"
        elif not self.checkpointer or isinstance(self.checkpointer, bool):
            why = "this graph has no checkpointer"
        elif ns and any(_attr(a, "source") != SOURCE or a.kind != "component" for a in path):
            why = "the node runs inside a subgraph called from inside a node: no checkpoint reaches it"
        else:
            cfg = {"configurable": {"thread_id": point["thread_id"], "checkpoint_ns": ns,
                                    "checkpoint_id": point["checkpoint_id"]}}  # fmt: skip
            if self.checkpointer.get_tuple(cfg) is None:
                why = f"checkpoint {point['checkpoint_id']} is not in this graph's {type(self.checkpointer).__name__}"
        if why is not None:
            run.span.attrs["fork"] = f"upstream replayed: {why}"
            return
        _copy_level(run.session, run.span, trace, root, path[0])
        # inside a subgraph: each enclosing node runs again (its subgraph resumes from its own
        # checkpoint), and gets the recorded spans of its own earlier steps when it starts
        run.session.__dict__.setdefault("_fiden_langgraph_pending", {}).update(
            {a.name: (trace, a, b) for a, b in zip(path, path[1:], strict=False)}
        )
        conf = {**run.config["configurable"], "thread_id": point["thread_id"], "checkpoint_ns": ns,
                "checkpoint_id": point["checkpoint_id"]}  # fmt: skip
        if ns:
            conf["checkpoint_map"] = point.get("checkpoint_map") or {}
        run.config = {**run.config, "configurable": conf}
        run.input = None
        if not self._fiden.downstream:  # the outermost node: a subgraph's own steps can't be cut short
            run.kwargs["interrupt_after"] = [_attr(path[0], "node")]
        run.span.attrs.update(
            fork="checkpoint", thread_id=point["thread_id"], checkpoint_id=point["checkpoint_id"],
            forked_at=f"{target.name} (step {point.get('step')}{f' of {ns}' if ns else ''})",
        )  # fmt: skip

    def _fiden_end(self, run: _Run, output: Any, error: BaseException | None) -> None:
        with contextlib.suppress(ValueError):  # closed from another context (an abandoned stream)
            _rec._parent.reset(run.token)
        if error is not None:
            _rec.end_span(run.span, error=error)
        else:
            _rec.end_span(run.span, state_view(output) if output is not None else None)
        if run.own_trace is not None:
            if output is not None and error is None:
                _rec.set_output(run.session.trace, state_view(output))
            run.own_trace.__exit__(type(error) if error else None, error, None)

    # -- the entry points ---------------------------------------------------------------------------
    def _fiden_thread(self, config):
        """An untraced top-level run on a graph fiden gave a checkpointer: a thread of its own."""
        if (
            _nested(config)
            or not self.checkpointer
            or ((config or {}).get("configurable") or {}).get("thread_id")
        ):
            return config
        conf = {**((config or {}).get("configurable") or {}), "thread_id": f"fiden-{uuid.uuid4().hex[:16]}"}
        return {**(config or {}), "configurable": conf}

    def stream(self, input, config=None, **kwargs):
        run = self._fiden_begin(input, config, kwargs)
        if run is None:
            yield from super().stream(input, self._fiden_thread(config), **kwargs)
            return
        mode = run.kwargs.get("stream_mode", self.stream_mode)
        last, error = None, None
        try:
            for chunk in super().stream(run.input, run.config, **run.kwargs):
                ok, value = _stream_output(chunk, mode)
                if ok:
                    last = value
                yield chunk
        except BaseException as exc:
            error = exc
            raise
        finally:
            self._fiden_end(run, last, error)

    async def astream(self, input, config=None, **kwargs):
        run = self._fiden_begin(input, config, kwargs)
        if run is None:
            async for chunk in super().astream(input, self._fiden_thread(config), **kwargs):
                yield chunk
            return
        mode = run.kwargs.get("stream_mode", self.stream_mode)
        last, error = None, None
        try:
            async for chunk in super().astream(run.input, run.config, **run.kwargs):
                ok, value = _stream_output(chunk, mode)
                if ok:
                    last = value
                yield chunk
        except BaseException as exc:
            error = exc
            raise
        finally:
            self._fiden_end(run, last, error)


def _copy_level(session, under: Span, trace: Trace, parent: Span, target: Span) -> None:
    """The recorded spans under `parent` from the steps before `target`'s, into the forked run under
    `under` (marked replayed: they did not run), each top-level one counted as a call, so the
    cassette knows the target call starts what is downstream."""
    step = _attr(target, "step")
    children: dict[str | None, list[Span]] = {}
    for x in trace.spans:
        children.setdefault(x.parent_id, []).append(x)
    ids: dict[str, str] = {parent.span_id: under.span_id}
    for top in children.get(parent.span_id, []):
        if top is target or top.start >= target.start:
            break
        s_step = _attr(top, "step")
        if step is not None and s_step is not None and s_step >= step:
            continue  # the target's own step runs again from the checkpoint
        stack = [top]
        while stack:
            x = stack.pop(0)
            copy = Span.from_dict(x.to_dict())
            ids[x.span_id] = copy.span_id = _rec.new_id()
            copy.parent_id = ids.get(x.parent_id, under.span_id)
            copy.attrs = {**(copy.attrs or {}), "replayed": True}
            if x is top:
                copy.replay = "hit"
                copy.attrs["forked"] = True
            else:
                copy.replay = None
            session.trace.spans.append(copy)
            stack[:0] = children.get(x.span_id, [])
        if not top.attrs.get("observed"):
            session.started(top.name)


def _copy_pending(name: str) -> None:
    """A node enclosing a forked subgraph call starts: copy in its own recorded earlier steps."""
    s = _rec._session.get()
    pending = getattr(s, "_fiden_langgraph_pending", None) if s is not None else None
    if not pending or name not in pending:
        return
    trace, src, target = pending.pop(name)
    here = s.spans.get(_rec.current_span_id())
    if here is not None:
        _copy_level(s, here, trace, src, target)


_CLASSES: dict[type, type] = {}


def _instrumented_class(cls: type) -> type:
    if issubclass(cls, _Instrumented):
        return cls
    if cls not in _CLASSES:
        _CLASSES[cls] = type(f"Fiden{cls.__name__}", (_Instrumented, cls), {})
    return _CLASSES[cls]


def instrument(
    graph: Pregel,
    *,
    checkpointer: Any = None,
    name: str | None = None,
    prefix: str = "",
    replay_tools: set[str] | None = None,
    live_tools: set[str] | None = None,
    downstream: bool = True,
) -> Pregel:
    """A copy of the compiled `graph` that records into the active fiden trace (see the module
    docstring). `checkpointer` replaces the graph's own; with neither, an in-memory saver is used, so
    per-node tests fork only within this process. `name` names the graph's span (default the graph's
    name); `prefix` goes in front of every node's span name (two graphs with a "model" node in one
    run). `replay_tools` replays tools that read state anyway; `live_tools` never replays these.
    `downstream=False`: a test forked at a node stops after that node's step."""
    if not isinstance(graph, Pregel):
        raise TypeError(
            f"instrument needs a compiled LangGraph graph (graph.compile()), not {type(graph).__name__}"
        )
    saver = checkpointer if checkpointer is not None else graph.checkpointer
    if isinstance(graph, _Instrumented):  # instrument the original again, with these options
        graph = graph._fiden.original
    gname = name or graph.name or "LangGraph"
    if saver in (None, False, True):
        saver = InMemorySaver()
    nodes = _instrument_nodes(graph, prefix, gname, set(replay_tools) if replay_tools is not None else None,
                              set(live_tools or ()))  # fmt: skip
    attrs = {k: v for k, v in graph.__dict__.items() if k not in ("__orig_class__", "_fiden")}
    attrs.update(nodes=nodes, checkpointer=saver, _fiden=_Options(gname, downstream, graph))
    return _instrumented_class(type(graph))(**attrs)


# -- checkpointers -------------------------------------------------------------------------------------
def sqlite_checkpointer(path: str | Path):
    """A SQLite checkpointer at `path` (created if needed), shared by the threads LangGraph runs on.
    Needs `langgraph-checkpoint-sqlite`."""
    try:
        from langgraph.checkpoint.sqlite import SqliteSaver
    except ImportError as exc:
        raise ImportError("a SQLite checkpointer needs langgraph-checkpoint-sqlite: "
                          "pip install langgraph-checkpoint-sqlite") from exc  # fmt: skip
    import sqlite3

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    return SqliteSaver(sqlite3.connect(str(path), check_same_thread=False))


_SAVERS: dict[str, Any] = {}
_SAVERS_LOCK = threading.Lock()


def checkpointer(path: str | Path):
    """The checkpointer for per-node tests: SQLite at `path` (one per path per process, so every
    build of a project shares it), or, without langgraph-checkpoint-sqlite, an in-memory saver with
    a warning (forks then work only within one process)."""
    key = str(Path(path).resolve())
    with _SAVERS_LOCK:
        if key not in _SAVERS:
            try:
                _SAVERS[key] = sqlite_checkpointer(path)
            except ImportError:
                print("[fiden] langgraph-checkpoint-sqlite is not installed: checkpoints are kept in memory, so "
                      "per-node tests fork only within one process (pip install langgraph-checkpoint-sqlite)",
                      file=sys.stderr)  # fmt: skip
                _SAVERS[key] = InMemorySaver()
        return _SAVERS[key]


# -- prompts and models as params ----------------------------------------------------------------------
_PROMPT = re.compile(r"prompt|instruction|system", re.IGNORECASE)


@dataclass
class Knob:
    """A prompt or model one node uses, found in its function: a closure variable or module global."""

    param: str  # the config key
    node: str
    kind: str  # "prompt" | "model"
    where: str  # "closure" | "global"
    var: str
    base: str  # the prompt's text, or the model's provider:model label

    def describe(self) -> str:
        what = "system prompt" if self.kind == "prompt" else "chat model, as provider:model"
        return f"the {self.node!r} node's {what} (its {self.where} variable {self.var})"


def model_label(model: Any) -> str:
    """provider:model for a LangChain chat model (or a binding of one), as far as it says."""
    model = getattr(model, "bound", model)
    try:
        params = model._get_ls_params()
    except Exception:  # noqa: BLE001 - a model that can't say
        params = {}
    name = params.get("ls_model_name") or getattr(model, "model", None) or getattr(model, "model_name", None)
    provider = params.get("ls_provider")
    if name and ":" in str(name):
        return str(name)
    if name and provider:
        return f"{provider}:{name}"
    return str(name or type(model).__name__)


def _is_model(value: Any) -> bool:
    return isinstance(value, BaseChatModel) or isinstance(getattr(value, "bound", None), BaseChatModel)


def _prompt_text(value: Any) -> str | None:
    if isinstance(value, SystemMessage) and isinstance(value.content, str):
        return value.content
    if isinstance(value, str) and value.strip():
        return value
    return None


def _functions(bound) -> list[types.FunctionType]:
    out = []
    for attr in ("func", "afunc"):
        fn = getattr(bound, attr, None)
        if isinstance(fn, types.FunctionType):
            out.append(fn)
    return out


def _variables(fn: types.FunctionType):
    """(where, name, value) for each closure variable and module global the function's code uses."""
    for var, cell in zip(fn.__code__.co_freevars, fn.__closure__ or (), strict=False):
        try:
            yield "closure", var, cell.cell_contents
        except ValueError:  # an empty cell
            continue
    for var in fn.__code__.co_names:
        if var in fn.__globals__:
            yield "global", var, fn.__globals__[var]


def knobs(graph: Pregel) -> list[Knob]:
    """The prompts and chat models the graph's nodes use, as params (`configure` applies them)."""
    found: list[Knob] = []
    for node, spec in graph.nodes.items():
        if node.startswith("__"):
            continue
        seen = set()
        for fn in _functions(spec.bound):
            for where, var, value in _variables(fn):
                if (where, var) in seen:
                    continue
                if _is_model(value):
                    kind, base = "model", model_label(value)
                elif _PROMPT.search(var) and (text := _prompt_text(value)) is not None:
                    kind, base = "prompt", text
                else:
                    continue
                seen.add((where, var))
                found.append(Knob("", node, kind, where, var, base))
    for k in found:  # node_prompt / node_model, or node_var when a node has two of a kind
        clash = sum(1 for o in found if o.node == k.node and o.kind == k.kind) > 1
        k.param = re.sub(r"\W+", "_", f"{k.node}_{k.var if clash else k.kind}").strip("_")
    return found


def make_model(spec: str):
    """A LangChain chat model for a provider:model spec: fiden's own adapters (claude-code:haiku, ...)
    through `PromptedToolChat`, anything else through LangChain's `init_chat_model`."""
    from fiden import llm as fl
    from fiden.plugins import MODELS

    provider = spec.partition(":")[0]
    if provider in MODELS:
        from fiden.integrations.langchain import PromptedToolChat

        return PromptedToolChat(chat=fl.make_llm(spec))
    from langchain.chat_models import init_chat_model

    return init_chat_model(spec)


def _new_value(knob: Knob, old: Any, value: Any, models: Callable[[str], Any]) -> Any:
    if knob.kind == "prompt":
        return old.model_copy(update={"content": value}) if isinstance(old, SystemMessage) else value
    model = models(value) if isinstance(value, str) else value
    if isinstance(getattr(old, "bound", None), BaseChatModel):  # a binding (bind_tools): keep its kwargs
        return old.model_copy(update={"bound": model})
    return model


def _rebuild(fn: types.FunctionType, closure: dict[str, Any], globals_: dict[str, Any]) -> types.FunctionType:
    cells = fn.__closure__
    if closure and cells:
        cells = tuple(
            types.CellType(closure[var]) if var in closure else cell
            for var, cell in zip(fn.__code__.co_freevars, cells, strict=True)
        )
    glob = {**fn.__globals__, **globals_} if globals_ else fn.__globals__
    out = types.FunctionType(fn.__code__, glob, fn.__name__, fn.__defaults__, cells)
    out.__kwdefaults__, out.__qualname__ = fn.__kwdefaults__, fn.__qualname__
    out.__dict__.update(fn.__dict__)
    return out


def configure(graph: Pregel, config: dict, models: Callable[[str], Any] = make_model) -> Pregel:
    """A copy of `graph` whose nodes use the prompts and models `config` gives for its `knobs` (a key
    left out, or equal to the base, keeps what the graph has). `models` builds a chat model from a
    spec string (default `make_model`)."""
    changes: dict[str, list[tuple[Knob, Any]]] = {}
    for k in knobs(graph):
        if k.param in config and config[k.param] != k.base:
            changes.setdefault(k.node, []).append((k, config[k.param]))
    if not changes:
        return graph
    nodes = dict(graph.nodes)
    for node, todo in changes.items():
        bound = _copy.copy(graph.nodes[node].bound)
        built: dict[tuple[str, str], Any] = {}
        for attr in ("func", "afunc"):
            fn = getattr(bound, attr, None)
            if not isinstance(fn, types.FunctionType):
                continue
            values = {(w, v): val for w, v, val in _variables(fn)}
            closure, glob = {}, {}
            for k, value in todo:
                if (k.where, k.var) not in values:
                    continue
                key = (k.where, k.var)
                if key not in built:
                    built[key] = _new_value(k, values[key], value, models)
                (closure if k.where == "closure" else glob)[k.var] = built[key]
            setattr(bound, attr, _rebuild(fn, closure, glob))
        nodes[node] = graph.nodes[node].copy({"bound": bound})
    return graph.copy({"nodes": nodes})


# -- reading a graph -----------------------------------------------------------------------------------
def load_graph(spec: str) -> Pregel:
    """The compiled graph `module:attr` names (a function is called with no arguments to make one).
    The current directory is importable."""
    module, _, attr = spec.partition(":")
    if not module or not attr:
        raise ValueError(f"{spec!r}: give module:graph, e.g. my_agent.graph:graph")
    if str(Path.cwd()) not in sys.path:
        sys.path.insert(0, str(Path.cwd()))
    obj: Any = importlib.import_module(module)
    for part in attr.split("."):
        obj = getattr(obj, part)
    if not isinstance(obj, Pregel) and callable(obj):
        obj = obj()
    if not isinstance(obj, Pregel):
        raise TypeError(f"{spec} is a {type(obj).__name__}, not a compiled LangGraph graph (call .compile())")
    return obj


def final_text(state: Any) -> Any:
    """The text of the last message in a graph's output state (the state itself if it has none)."""
    msgs = state.get("messages") if isinstance(state, dict) else None
    if msgs:
        content = getattr(msgs[-1], "content", msgs[-1])
        if isinstance(content, list):  # content blocks
            return "".join(b.get("text", "") if isinstance(b, dict) else str(b) for b in content)
        return content
    return state


def _tools(graph: Pregel) -> list[tuple[str, str]]:
    out = []
    for spec in graph.nodes.values():
        if isinstance(spec.bound, ToolNode):
            for name, t in spec.bound.tools_by_name.items():
                out.append((name, (t.description or "").strip().splitlines()[0] if t.description else ""))
    return out


def _input_keys(graph: Pregel) -> list[str]:
    try:
        return list((graph.get_input_jsonschema().get("properties") or {}).keys())
    except Exception:  # noqa: BLE001 - a schema LangGraph can't render
        return []


# -- fiden init --from-langgraph -----------------------------------------------------------------------
_BODY = """from fiden.integrations import langgraph as fl

# Your graph, as it is: fiden wraps a copy. Every node becomes a component (fiden blame/optimize
# --component NODE), every ToolNode call is recorded and replayable from the first run, and per-node
# tests fork from the checkpoint before the node (kept in CHECKPOINTS, so later runs of fiden can fork
# from runs recorded earlier).
GRAPH = fl.load_graph($spec)
CHECKPOINTS = HERE / ".fiden" / "checkpoints.sqlite"


def build(config: dict):
    # configure() swaps in the prompts and models the config gives (the params below); instrument()
    # traces the run into fiden.
    graph = fl.instrument(fl.configure(GRAPH, config), checkpointer=fl.checkpointer(CHECKPOINTS))

$run
    return run


# What a fix may change: the prompts and models fiden found in the nodes. To let fiden try another
# model, add it to that model param's choices.
SPACE = fd.SearchSpace(
    [
$params
    ]
)
"""

_RUN_MESSAGES = """    def run(question: str):
        out = graph.invoke({"messages": [{"role": "user", "content": question}]})
        return fl.final_text(out)
"""

_RUN_STATE = """    def run(**inputs):  # TODO: the graph's input keys ($keys); cases' inputs are passed as is
        return graph.invoke(inputs)
"""


def _param_line(k: Knob) -> str:
    import json

    q = json.dumps  # double-quoted, as ruff format writes them
    if k.kind == "prompt":
        head = f"fd.Param({q(k.param)}, text=True, component={q(k.node)},"
    else:
        head = f"fd.Param({q(k.param)}, [BASE[{q(k.param)}]], model=True, component={q(k.node)},"
    return f"        {head}\n                 describe={q(k.describe())}),"


def _behavior_stub(graph: Pregel, spec: str, name: str, found: list[Knob]) -> str:
    nodes = [n for n in graph.nodes if not n.startswith("__")]
    tools = _tools(graph)
    lines = [
        f"# What {name} should do",
        "",
        "Written by the agent's owners, read by fiden's judge, labeler, test drafter and proposers.",
        "Replace each TODO with what is true for your agent; keep it to a page.",
        "",
        "## Scope",
        "- TODO: who uses it and for what; what it must decline.",
        "",
        "## Rules",
        "- TODO: what it must always do (cite the tool result it relied on, ask when the request is ambiguous).",
        "- TODO: what it must never do (promise a refund, invent an order number).",
        "",
        "## A good answer",
        "- TODO: form, length and tone.",
        "",
        f"## How it works (from {spec}, for reference)",
        f"- Nodes: {', '.join(nodes) or '(none)'}.",
    ]
    if tools:
        lines.append("- Tools: " + "; ".join(f"{n}: {d.rstrip('.')}" if d else n for n, d in tools) + ".")
    for k in found:
        if k.kind == "model":
            lines.append(f"- The {k.node} node runs on {k.base}.")
    return "\n".join(lines) + "\n"


def init_files(spec: str, name: str) -> dict[str, str]:
    """What `fiden init --from-langgraph SPEC` writes: fiden_project.py (the graph wrapped, its
    prompts and models as params), agent_config.json (their values today) and a BEHAVIOR.md stub."""
    import json
    from importlib.resources import files
    from string import Template

    graph = load_graph(spec)
    found = knobs(graph)
    keys = _input_keys(graph)
    run = (
        _RUN_MESSAGES
        if "messages" in keys or not keys
        else Template(_RUN_STATE).substitute(keys=", ".join(keys))
    )
    params = "\n".join(_param_line(k) for k in found) or (
        "        # TODO: no prompt or model found in the nodes: add Params for what a fix may change, and\n"
        "        # read them in build(config).\n"
        '        fd.Param("unused", [None], describe="placeholder: replace with a real param"),'
    )
    body = Template(_BODY).substitute(spec=json.dumps(spec), run=run, params=params).rstrip("\n")
    pkg = files("fiden.templates")
    head = pkg.joinpath("_common_head.py.tmpl").read_text()
    head = head.replace("($template template)", f"(written by `fiden init --from-langgraph {spec}`)")
    tail = pkg.joinpath("_common_tail.py.tmpl").read_text()
    project = Template("\n".join([head, body, tail])).safe_substitute(name=name)
    config = {k.param: k.base for k in found} or {"unused": None}
    return {
        "fiden_project.py": project,
        "agent_config.json": json.dumps(config, indent=2) + "\n",
        "BEHAVIOR.md": _behavior_stub(graph, spec, name, found),
    }
