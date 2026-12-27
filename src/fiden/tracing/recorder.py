"""Recording and replaying component calls.

Mark the boundaries of an agent with decorators (or wrap existing objects with `instrument`, no code
changes needed). Inside a `trace(...)` block every marked call becomes a span with its exact inputs
and outputs. Given a cassette built from an earlier trace, replayable calls (tools and retrievers by
default) are answered from the recording instead of running, so a changed agent can be re-run against
yesterday's production traffic without touching real systems.

A call the recording can't answer (the fix made the agent do something new) is a replay miss. Under
the default "live" policy the call runs for real and the span is marked, so a verifier can tell a
fully replayed run from a partly live one. Under "strict" it raises ReplayMiss."""

from __future__ import annotations

import contextvars
import functools
import inspect
import json
import time
import uuid
from collections import defaultdict, deque
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from fiden.tracing import state as _state
from fiden.tracing.codec import OpaqueValue, decode, encode
from fiden.tracing.span import Span, Trace
from fiden.tracing.store import TraceStore

REPLAYABLE_BY_DEFAULT = {"tool", "retriever"}


class ReplayMiss(RuntimeError):
    """A strict replay needed a call that was never recorded."""


class ReplayedError(RuntimeError):
    """The recorded call raised; replay raises the same message again."""


def new_id() -> str:
    return uuid.uuid4().hex[:16]


def _key(name: str, encoded_inputs: Any) -> str:
    return name + "|" + json.dumps(encoded_inputs, sort_keys=True, default=str)


class Cassette:
    """Recorded outputs of replayable calls, matched by component name + exact inputs. Repeated
    identical calls are answered in the order they were recorded. A cassette can also carry the
    starting state of tracked environments (see `track_state`), restored when the replay starts."""

    def __init__(self, entries: dict[str, deque] | None = None, states: dict[str, Any] | None = None):
        self._entries: dict[str, deque] = entries or defaultdict(deque)
        self.states: dict[str, Any] = dict(states or {})

    @classmethod
    def from_trace(
        cls,
        trace: Trace,
        include: set[str] | None = None,
        snapshots: str | Path | _state.SnapshotStore | None = None,
    ) -> Cassette:
        """Recordings of the trace's replayable calls, plus any component named in `include` (e.g. an
        upstream LLM call, to hold it fixed while testing a downstream component). With `snapshots`,
        also the starting state of each environment the run tracked."""
        entries: dict[str, deque] = defaultdict(deque)
        for s in trace.spans:
            if s.attrs.get("replayable") or (include and s.name in include):
                entries[_key(s.name, s.inputs)].append((s.output, s.error))
        states: dict[str, Any] = {}
        store = _snapshot_store(snapshots)
        for name, info in (trace.meta.get("state") or {}).items():
            key = (info.get("before") or {}).get("snapshot")
            if store is not None and key and key in store:
                states[name] = store.get(key)
        return cls(entries, states)

    def copy(self) -> Cassette:
        """An independent copy: each run consumes its own recordings."""
        return Cassette({k: q.copy() for k, q in self._entries.items()}, self.states)

    def take(self, name: str, encoded_inputs: Any):
        q = self._entries.get(_key(name, encoded_inputs))
        return q.popleft() if q else None

    def __len__(self) -> int:
        return sum(len(q) for q in self._entries.values())


@dataclass
class _Session:
    trace: Trace
    cassette: Cassette | None = None
    policy: str = "live"  # "live" | "strict"
    replay_names: set[str] | None = None  # also replay these (e.g. an LLM call, to test one component)
    live_names: set[str] = field(default_factory=set)  # never replay these, even if replayable
    snapshots: _state.SnapshotStore | None = None
    tracked: list = field(default_factory=list)  # (adapter, starting snapshot, restored?)

    def should_replay(self, name: str, replayable: bool) -> bool:
        if self.cassette is None or name in self.live_names:
            return False
        return replayable or (self.replay_names is not None and name in self.replay_names)


_session: contextvars.ContextVar[_Session | None] = contextvars.ContextVar("fiden_session", default=None)
_parent: contextvars.ContextVar[str | None] = contextvars.ContextVar("fiden_parent", default=None)
_default_store: TraceStore | None = None
_default_snapshots: _state.SnapshotStore | None = None


def _snapshot_store(value) -> _state.SnapshotStore | None:
    if value is None or isinstance(value, _state.SnapshotStore):
        return value
    return _state.SnapshotStore(value)


def configure(
    store: str | TraceStore | None = None, snapshots: str | Path | _state.SnapshotStore | None = None
) -> None:
    """Production mode: `agent`-kind calls made outside a trace block start their own trace and are
    appended to `store`. `snapshots` is where `track_state` keeps starting states (needed to replay
    runs of agents whose tools change things); without it only their hashes and diffs are recorded."""
    global _default_store, _default_snapshots
    _default_store = TraceStore(store) if isinstance(store, str) else store
    _default_snapshots = _snapshot_store(snapshots)


def track_state(adapter):
    """Track the state an agent acts on for the current traced run (see `fiden.tracing.state`).
    When replaying a run whose cassette carries this state's starting snapshot, the state is first
    restored to it. Returns the adapter. Outside a trace it does nothing."""
    s = _session.get()
    if s is None:
        return adapter
    if any(a.name == adapter.name for a, _, _ in s.tracked):
        raise ValueError(f"state {adapter.name!r} is already tracked in this run")
    restored = s.cassette is not None and adapter.name in s.cassette.states
    if restored:
        adapter.restore(s.cassette.states[adapter.name])
    s.tracked.append((adapter, adapter.snapshot(), restored))
    return adapter


def _finish_states(s: _Session) -> None:
    out = {}
    for adapter, before, restored in s.tracked:
        try:
            after = adapter.snapshot()
            changes = _state.changes(adapter, before, after)
            out[adapter.name] = {
                "before": _ref(before, s.snapshots),
                "after": _ref(after, s.snapshots),
                "changes": changes[: _state.MAX_CHANGES],
                "n_changes": len(changes),
                "restored": restored,
            }
        except Exception as exc:  # a broken adapter must not lose the run's trace
            out[adapter.name] = {"error": f"{type(exc).__name__}: {exc}", "restored": restored}
    if out:
        s.trace.meta["state"] = out


def _ref(snapshot: Any, store: _state.SnapshotStore | None) -> dict:
    if store is None:
        return {"sha": _state.snapshot_hash(snapshot)}
    key = store.put(snapshot)
    return {"sha": key, "snapshot": key}


def current_trace() -> Trace | None:
    s = _session.get()
    return s.trace if s else None


def current_span_id() -> str | None:
    """The id of the innermost active span (None at the root of a trace, or outside one)."""
    return _parent.get()


new_span_id = new_id
_CURRENT = object()
_NOTHING = object()


def start_span(
    kind: str,
    name: str,
    inputs: Any = None,
    *,
    parent: Any = _CURRENT,
    trace: Trace | None = None,
    attrs: dict | None = None,
    start: float | None = None,
) -> Span | None:
    """Open a span that `end_span` closes later, for framework integrations whose callbacks see a
    step start and end separately (often on other threads). It nests under `parent` (a span id;
    default the active span, None for the trace's root) in `trace` (default the active one). The
    span is observed, never replayed. Returns None when there is no trace to record into."""
    t = trace if trace is not None else current_trace()
    if t is None:
        return None
    pid = _parent.get() if parent is _CURRENT else parent
    span = Span(new_id(), pid, name, kind, encode(inputs), start=start or time.time())
    span.attrs = {"replayable": False, "observed": True, **{k: encode(v) for k, v in (attrs or {}).items()}}
    t.spans.append(span)
    return span


def end_span(
    span: Span | None, output: Any = _NOTHING, error: BaseException | str | None = None, **attrs: Any
) -> None:
    """Close a span opened with `start_span`: its output (or error) and any further attributes."""
    if span is None:
        return
    span.end = time.time()
    if error is not None:
        span.error = error if isinstance(error, str) else f"{type(error).__name__}: {error}"
    if output is not _NOTHING:
        span.output = encode(output)
    span.attrs.update({k: encode(v) for k, v in attrs.items() if v is not None})


def set_attrs(**attrs: Any) -> None:
    """Annotate the innermost active span (e.g. model name and temperature inside an LLM wrapper)."""
    s, parent = _session.get(), _parent.get()
    if s is None or parent is None:
        return
    for span in reversed(s.trace.spans):
        if span.span_id == parent:
            span.attrs.update({k: encode(v) for k, v in attrs.items()})
            return


def record(
    kind: str,
    name: str,
    inputs: Any = None,
    output: Any = None,
    error: str | None = None,
    start: float | None = None,
    end: float | None = None,
    attrs: dict | None = None,
) -> Span | None:
    """Add a step you observed rather than called, to the current trace: a tool call read from an agent
    SDK's messages, a step an HTTP agent reports back. Observed steps are never replayed (nothing
    here can answer them). Outside a trace it does nothing."""
    s = _session.get()
    if s is None:
        return None
    now = time.time()
    span = Span(new_id(), _parent.get(), name, kind, encode(inputs), start=start or now)
    span.output, span.error, span.end = encode(output), error, end or now
    span.attrs = {"replayable": False, "observed": True, **{k: encode(v) for k, v in (attrs or {}).items()}}
    s.trace.spans.append(span)
    return span


@contextmanager
def trace(
    name: str = "run",
    inputs: Any = None,
    case_id: str | None = None,
    meta: dict | None = None,
    store: TraceStore | None = None,
    cassette: Cassette | None = None,
    policy: str = "live",
    replay_names: set[str] | None = None,
    live_names: set[str] | None = None,
    snapshots: str | Path | _state.SnapshotStore | None = None,
) -> Iterator[Trace]:
    t = Trace(new_id(), name, encode(inputs), case_id=case_id, meta=dict(meta or {}), start=time.time())
    session = _Session(
        t,
        cassette,
        policy,
        replay_names,
        set(live_names or ()),
        _snapshot_store(snapshots) or _default_snapshots,
    )
    tok_s, tok_p = _session.set(session), _parent.set(None)
    try:
        yield t
    except BaseException as exc:
        t.error = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        _session.reset(tok_s)
        _parent.reset(tok_p)
        _finish_states(session)
        t.end = time.time()
        t.meta["replay"] = {
            "hits": sum(s.replay == "hit" for s in t.spans),
            "misses": sum(s.replay in ("live", "miss") for s in t.spans),
        }
        if store is not None:
            store.save(t)


def set_output(t: Trace, value: Any) -> None:
    t.output = encode(value)


def _capture(fn: Callable, args: tuple, kwargs: dict, skip_first: bool) -> Any:
    try:
        sig = inspect.signature(fn)
        bound = sig.bind_partial(*args, **kwargs)
        items = dict(bound.arguments)
        if skip_first and items:
            items.pop(next(iter(items)))
        return encode(items)
    except (TypeError, ValueError):
        return encode({"args": list(args[1:] if skip_first else args), "kwargs": kwargs})


def _wrap(
    fn: Callable, kind: str, name: str, replayable: bool, attrs: dict | None, skip_first: bool
) -> Callable:
    def start(args, kwargs):
        s = _session.get()
        if s is None:
            return None
        span = Span(
            new_id(), _parent.get(), name, kind, _capture(fn, args, kwargs, skip_first), start=time.time()
        )
        span.attrs = {"replayable": replayable, **{k: encode(v) for k, v in (attrs or {}).items()}}
        s.trace.spans.append(span)
        return s, span

    def try_replay(s: _Session, span: Span):
        """Returns (True, value) when the call is answered from the cassette."""
        if not s.should_replay(name, replayable):
            return False, None
        hit = s.cassette.take(name, span.inputs)
        if hit is None:
            if s.policy == "strict":
                span.replay, span.error, span.end = (
                    "miss",
                    "ReplayMiss: no recording for these inputs",
                    time.time(),
                )
                raise ReplayMiss(f"{name}: no recorded call with these inputs")
            span.replay = "live"
            return False, None
        output, error = hit
        span.replay, span.output, span.end = "hit", output, time.time()
        if error:
            span.error = error
            raise ReplayedError(error)
        try:
            return True, decode(output)
        except OpaqueValue:
            span.replay = "live"  # can't rebuild the recorded value: run it for real instead
            return False, None

    def finish(span: Span, value: Any = None, exc: BaseException | None = None):
        span.end = time.time()
        if exc is not None:
            span.error = f"{type(exc).__name__}: {exc}"
        else:
            span.output = encode(value)

    if inspect.iscoroutinefunction(fn):

        @functools.wraps(fn)
        async def awrapper(*args, **kwargs):
            started = start(args, kwargs)
            if started is None:
                return await _auto_root(fn, kind, args, kwargs, coro=True)
            s, span = started
            ok, value = try_replay(s, span)
            if ok:
                return value
            token = _parent.set(span.span_id)
            try:
                value = await fn(*args, **kwargs)
            except BaseException as exc:
                finish(span, exc=exc)
                raise
            finally:
                _parent.reset(token)
            finish(span, value)
            return value

        return awrapper

    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        started = start(args, kwargs)
        if started is None:
            return _auto_root(fn, kind, args, kwargs)
        s, span = started
        ok, value = try_replay(s, span)
        if ok:
            return value
        token = _parent.set(span.span_id)
        try:
            value = fn(*args, **kwargs)
        except BaseException as exc:
            finish(span, exc=exc)
            raise
        finally:
            _parent.reset(token)
        finish(span, value)
        return value

    wrapper.__fiden__ = {"kind": kind, "name": name, "replayable": replayable}
    return wrapper


def _auto_root(fn, kind, args, kwargs, coro: bool = False):
    """Outside a trace: plain call, unless this is an agent entry point and production tracing is on."""
    if kind != "agent" or _default_store is None:
        return fn(*args, **kwargs)
    if coro:

        async def run():
            with trace(fn.__qualname__, {"args": list(args), "kwargs": kwargs}, store=_default_store) as t:
                value = await _wrap(fn, kind, fn.__qualname__, False, None, False)(*args, **kwargs)
                set_output(t, value)
                return value

        return run()
    with trace(fn.__qualname__, {"args": list(args), "kwargs": kwargs}, store=_default_store) as t:
        value = _wrap(fn, kind, fn.__qualname__, False, None, False)(*args, **kwargs)
        set_output(t, value)
        return value


def component(
    fn: Callable | None = None,
    *,
    kind: str = "component",
    name: str | None = None,
    replayable: bool | None = None,
    attrs: dict | None = None,
):
    """Mark a function or method as a component boundary. Methods' `self` is not recorded."""

    def deco(f: Callable) -> Callable:
        params = list(inspect.signature(f).parameters)
        skip_first = bool(params) and params[0] in ("self", "cls")
        rep = kind in REPLAYABLE_BY_DEFAULT if replayable is None else replayable
        return _wrap(f, kind, name or f.__qualname__, rep, attrs, skip_first)

    return deco(fn) if fn is not None else deco


def agent(fn=None, **kw):
    return component(fn, kind="agent", **kw)


def tool(fn=None, **kw):
    return component(fn, kind="tool", **kw)


def retriever(fn=None, **kw):
    return component(fn, kind="retriever", **kw)


def llm(fn=None, **kw):
    return component(fn, kind="llm", **kw)


def instrument(
    target: Any,
    method: str,
    *,
    kind: str = "component",
    name: str | None = None,
    replayable: bool | None = None,
    attrs: dict | None = None,
) -> Callable[[], None]:
    """Wrap a method of an existing object or class in place, without editing its source.
    Returns a function that undoes the wrapping."""
    original = getattr(target, method)
    is_class = inspect.isclass(target)
    fn = target.__dict__[method] if is_class else original
    rep = kind in REPLAYABLE_BY_DEFAULT if replayable is None else replayable
    label = name or f"{(target if is_class else type(target)).__name__}.{method}"
    wrapped = _wrap(fn, kind, label, rep, attrs, skip_first=is_class)
    setattr(target, method, wrapped)

    def undo() -> None:
        if is_class:
            setattr(target, method, fn)
        else:
            try:
                delattr(target, method)
            except AttributeError:
                setattr(target, method, original)

    return undo
