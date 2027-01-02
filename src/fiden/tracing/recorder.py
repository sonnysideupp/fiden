"""Recording and replaying component calls.

Mark the boundaries of an agent with decorators (or wrap existing objects with `instrument`, no code
changes needed). Inside a `trace(...)` block every marked call becomes a span with its exact inputs
and outputs. Given a cassette built from an earlier trace, replayable calls (tools and retrievers by
default) are answered from the recording instead of running, so a changed agent can be re-run against
yesterday's production traffic without touching real systems.

A call the recording can't answer (the fix made the agent do something new) is a replay miss. Under
the default "live" policy the call runs for real and the span is marked, so a verifier can tell a
fully replayed run from a partly live one. Under "strict" it raises ReplayMiss.

Testing one component of a larger system: `Cassette.upstream(trace, "qa")` holds everything the run
did before its call to `qa` fixed (replayed by name and exact inputs) and lets `qa`, and everything
after it, run live. `Swap` replaces a component's outputs with known-good ones (from a passing run or
a fixture), for counterfactual runs (`fiden.blame`)."""

from __future__ import annotations

import contextvars
import functools
import inspect
import json
import math
import re
import time
import uuid
from collections import defaultdict, deque
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from fiden.tracing import capture as _capture_policy
from fiden.tracing import live as _live
from fiden.tracing import production as _production
from fiden.tracing import state as _state
from fiden.tracing.codec import MAX_STR, OpaqueValue, decode, encode
from fiden.tracing.span import Span, Trace, error_type
from fiden.tracing.store import TraceStore
from fiden.tracing.tree import assign

REPLAYABLE_BY_DEFAULT = {"tool", "retriever"}


class ReplayMiss(RuntimeError):
    """A strict replay needed a call that was never recorded."""


class ReplayedError(RuntimeError):
    """The recorded call raised; replay raises the same message again."""


def new_id() -> str:
    return uuid.uuid4().hex[:16]


_UNSET = object()


@dataclass
class Served:
    """How a per-case environment (`fiden.sandbox.Environment`, a cassette with a `serve` method)
    answered one call. `replay` is the span's replay mark: "hit" (a recorded response), "real" (real
    state: a per-run copy, or a read the environment declares safe to make live), "simulated" (a
    model wrote it), "miss" (nothing can answer it: the call raises `ReplayMiss`) or "live"
    (unmatched, and the environment lets it run live). `backend` and `detail` go in the span's
    attributes. Exactly one of: `output` (encoded), `value` (a Python value), `error` (the call
    fails with it), `run` (run the function itself)."""

    replay: str
    backend: str
    output: Any = None
    value: Any = _UNSET
    error: str | BaseException | None = None
    run: bool = False
    detail: dict = field(default_factory=dict)


def _key(name: str, encoded_inputs: Any) -> str:
    return name + "|" + json.dumps(encoded_inputs, sort_keys=True, default=str)


class Swap:
    """Outputs that stand in for one component's own in a counterfactual run: the component is not
    run, and each call returns a known-good output instead (`fiden.blame`).

    Calls are matched to outputs by order, per caller: the k-th call made from inside a given parent
    component (or from the top of the run) gets the k-th output recorded under that same parent. A
    pipeline that calls a sub-agent once, a manager that calls it in the same order, and a repeated
    call from one place all line up; a call with no counterpart runs live and is marked. With
    match="key" a call gets the output recorded for exactly its inputs instead (for known-good runs
    that saw the same inputs). Outputs given without a parent (`Swap.of`) match calls from anywhere,
    in order. Outputs taken from a run bring that call's recorded sub-steps (its tool results) into
    the new trace, as a replayed call does."""

    def __init__(
        self,
        outputs: list[tuple[str | None, Any, Any, list]],
        match: str = "order",
        wildcard: bool = False,
    ):
        if match not in ("order", "key"):
            raise ValueError(f"match must be 'order' or 'key', not {match!r}")
        # (parent component name, encoded inputs, encoded output, recorded sub-steps as span dicts)
        self.outputs = list(outputs)
        self.match, self.wildcard = match, wildcard
        self._used: set[int] = set()

    @classmethod
    def from_trace(cls, trace: Trace, component: str, match: str = "order") -> Swap:
        """The outputs `component` returned in `trace` (a passing run), with where each call came from."""
        by_id = {s.span_id: s for s in trace.spans}
        children: dict[str | None, list[Span]] = defaultdict(list)
        for s in trace.spans:
            children[s.parent_id].append(s)
        out = []
        for s in component_spans(trace, component):
            if not s.error:
                parent = by_id.get(s.parent_id) if s.parent_id else None
                out.append((parent.name if parent else None, s.inputs, s.output, _descendants(s, children)))
        return cls(out, match)

    @classmethod
    def of(cls, outputs: list, match: str = "order") -> Swap:
        """Plain values (a fixture), used in order for calls from anywhere."""
        return cls([(None, None, encode(o), []) for o in outputs], match, wildcard=True)

    def take(self, parent: str | None, encoded_inputs: Any) -> tuple[bool, Any, list]:
        """(True, encoded output, recorded sub-steps) for this call, or (False, None, []) when none
        is left for it."""
        for i, (p, inputs, output, recorded) in enumerate(self.outputs):
            if i in self._used:
                continue
            if self.match == "key":
                ok = _key("", inputs) == _key("", encoded_inputs)
            else:
                ok = self.wildcard or p == parent
            if ok:
                self._used.add(i)
                return True, output, recorded
        return False, None, []

    def copy(self) -> Swap:
        return Swap(self.outputs, self.match, self.wildcard)

    def __len__(self) -> int:
        return len(self.outputs)


class Cassette:
    """Recorded outputs of replayable calls, matched by component name + exact inputs. Repeated
    identical calls are answered in the order they were recorded. A cassette can also carry the
    starting state of tracked environments (see `track_state`), restored when the replay starts.

    For component tests and counterfactual runs it can also say which non-replayable components it
    holds fixed (`replay`, as a trace's `replay_names` would), when holding stops (`until`: name ->
    k, so from the (k+1)-th call to that component on, the run is downstream of it: held components
    run live and are not replay misses), and which components' outputs are swapped (`swaps`).

    `start` is the recorded call a component test starts at (set by `upstream`: the source trace and
    that call's span). An integration that can restart a run just before that call (LangGraph, from
    the checkpoint the span names) starts there instead of re-running the upstream at all."""

    def __init__(
        self,
        entries: dict[str, deque] | None = None,
        states: dict[str, Any] | None = None,
        replay: set[str] | frozenset[str] | None = None,
        until: dict[str, int] | None = None,
        swaps: dict[str, Swap] | None = None,
        start: tuple[Trace, Span] | None = None,
    ):
        self._entries: dict[str, deque] = entries or defaultdict(deque)
        self.states: dict[str, Any] = dict(states or {})
        self.replay: frozenset[str] = frozenset(replay or ())
        self.until: dict[str, int] = dict(until or {})
        self.swaps: dict[str, Swap] = dict(swaps or {})
        self.start = start

    @classmethod
    def from_trace(
        cls,
        trace: Trace,
        include: set[str] | None = None,
        snapshots: str | Path | _state.SnapshotStore | None = None,
    ) -> Cassette:
        """Recordings of the trace's replayable calls, plus any component named in `include` (e.g. an
        upstream LLM call, to hold it fixed while testing a downstream component). With `snapshots`,
        also the starting state of each environment the run tracked.

        An included component's recorded sub-steps (its own model and tool calls) come with it: a
        replayed call puts copies of them in the new trace, marked `replayed`, so a scorer that
        reads the tool results a run saw (an LLM judge checking claims) sees the upstream's too."""
        entries: dict[str, deque] = defaultdict(deque)
        children: dict[str | None, list[Span]] = defaultdict(list)
        for s in trace.spans:
            children[s.parent_id].append(s)
        for s in trace.spans:
            if s.attrs.get("replayable") or (include and s.name in include):
                below = [] if s.attrs.get("replayable") else _descendants(s, children)
                entries[_key(s.name, s.inputs)].append((s.output, s.error, below))
        states: dict[str, Any] = {}
        store = _snapshot_store(snapshots)
        for name, info in (trace.meta.get("state") or {}).items():
            key = (info.get("before") or {}).get("snapshot")
            if store is not None and key and key in store:
                states[name] = store.get(key)
        return cls(entries, states)

    @classmethod
    def upstream(
        cls,
        trace: Trace,
        component: str,
        call: int = 0,
        snapshots: str | Path | _state.SnapshotStore | None = None,
    ) -> Cassette:
        """Everything `trace` did before its `call`-th call to `component` (from 0), held fixed: those
        components are replayed by name and exact inputs, so a re-run reaches `component` with the
        recorded inputs. `component` itself runs live, and so does everything from then on: its own
        sub-calls, the components after it and the callers it runs inside (a manager, a reviewer
        that delegated to it). See `upstream_names`."""
        held = upstream_names(trace, component, call)
        cas = cls.from_trace(trace, include=held, snapshots=snapshots)
        cas.replay = frozenset(held)
        cas.until = {component: call}
        cas.start = (trace, component_spans(trace, component)[call])
        return cas

    def with_swap(self, component: str, swap: Swap) -> Cassette:
        """A copy whose calls to `component` return `swap`'s outputs instead of running."""
        out = self.copy()
        out.swaps[component] = swap
        return out

    def copy(self) -> Cassette:
        """An independent copy: each run consumes its own recordings."""
        return Cassette(
            {k: q.copy() for k, q in self._entries.items()},
            self.states,
            self.replay,
            self.until,
            {k: v.copy() for k, v in self.swaps.items()},
            self.start,
        )

    def take(self, name: str, encoded_inputs: Any):
        q = self._entries.get(_key(name, encoded_inputs))
        return q.popleft() if q else None

    def __len__(self) -> int:
        return sum(len(q) for q in self._entries.values())


def _descendants(span: Span, children: dict[str | None, list[Span]]) -> list[dict]:
    out, stack = [], list(reversed(children.get(span.span_id, [])))
    while stack:
        s = stack.pop()
        out.append(s.to_dict())
        stack.extend(reversed(children.get(s.span_id, [])))
    return out


def _copy_recorded(trace: Trace, under: Span, recorded: list[dict]) -> None:
    """Copies of a replayed call's recorded sub-steps, under its new span: new ids, same tree."""
    ids: dict[str, str] = {}
    for d in recorded:
        old = d.get("span_id")
        ids[old] = new_id()
        s = Span.from_dict(d)
        s.span_id, s.replay = ids[old], None
        s.parent_id = ids.get(s.parent_id, under.span_id)
        s.attrs = {**(s.attrs or {}), "replayed": True}
        trace.spans.append(s)


def component_spans(trace: Trace, component: str) -> list[Span]:
    """The calls to `component` in `trace` that fiden recorded itself (observed spans are left out:
    nothing can replay or swap them), in the order they started."""
    return [s for s in trace.spans if s.name == component and not s.attrs.get("observed")]


def ancestors(trace: Trace, span: Span) -> list[Span]:
    by_id = {s.span_id: s for s in trace.spans}
    out, pid = [], span.parent_id
    while pid is not None and pid in by_id:
        out.append(by_id[pid])
        pid = by_id[pid].parent_id
    return out


def upstream_names(trace: Trace, component: str, call: int = 0) -> set[str]:
    """Names of the components a run called before its `call`-th call to `component` started: what to
    hold fixed so a re-run reaches that call with its recorded inputs. Left out: the components that
    call is nested in (replaying a caller whole would skip the call), observed spans, and tools and
    retrievers (replayed anyway). The component's own earlier calls are included."""
    calls = component_spans(trace, component)
    if len(calls) <= call:
        raise ValueError(f"trace {trace.trace_id} has {len(calls)} call(s) to {component!r}, not {call + 1}")
    target = calls[call]
    before = trace.spans[: trace.spans.index(target)]
    callers = {s.name for s in ancestors(trace, target)}
    return {
        s.name
        for s in before
        if not s.attrs.get("observed") and not s.attrs.get("replayable") and s.name not in callers
    }


@dataclass
class _Session:
    trace: Trace
    cassette: Cassette | None = None
    policy: str = "live"  # "live" | "strict"
    replay_names: set[str] | None = None  # also replay these (e.g. an LLM call, to test one component)
    live_names: set[str] = field(default_factory=set)  # never replay these, even if replayable
    snapshots: _state.SnapshotStore | None = None
    tracked: list = field(default_factory=list)  # (adapter, starting snapshot, restored?)
    spans: dict = field(default_factory=dict)  # span id -> span, for the spans this session wrapped
    calls: dict = field(default_factory=dict)  # name -> calls started, for the cassette's `until`
    downstream: bool = False  # the cassette's `until` call has started: held components now run live
    captured: dict = field(default_factory=dict)  # span id -> (ToolRecording, raw args): full recording

    def should_replay(self, name: str, replayable: bool) -> bool:
        if self.cassette is None or name in self.live_names:
            return False
        if replayable:
            return True
        held = name in self.cassette.replay or (self.replay_names is not None and name in self.replay_names)
        return held and not self.downstream

    def started(self, name: str) -> None:
        """Count a call; the cassette's `until` call starts what is downstream of it."""
        until = self.cassette.until if self.cassette is not None else None
        if not until or self.downstream or name not in until:
            return
        n = self.calls.get(name, 0)
        self.calls[name] = n + 1
        if n >= until[name]:
            self.downstream = True


_session: contextvars.ContextVar[_Session | None] = contextvars.ContextVar("fiden_session", default=None)
_parent: contextvars.ContextVar[str | None] = contextvars.ContextVar("fiden_parent", default=None)
_default_store: TraceStore | None = None
_default_snapshots: _state.SnapshotStore | None = None


def _snapshot_store(value) -> _state.SnapshotStore | None:
    if value is None or isinstance(value, _state.SnapshotStore):
        return value
    return _state.SnapshotStore(value)


def configure(
    store: str | TraceStore | None = None,
    snapshots: str | Path | _state.SnapshotStore | None = None,
    *,
    environment: str | None = None,
    release: str | dict | None = "auto",
    user_ids: str | None = None,
) -> None:
    """Production mode: `agent`-kind calls made outside a trace block start their own trace and are
    appended to `store`. `snapshots` is where `track_state` keeps starting states (needed to replay
    runs of agents whose tools change things); without it only their hashes and diffs are recorded.
    `environment`, `release` (`"auto"`: the commit, branch and deploy id from the environment and the
    git checkout) and `user_ids` (`hash`, `keep` or `drop`) are the production context every stored
    run gets (`fiden.tracing.production`)."""
    global _default_store, _default_snapshots
    _default_store = TraceStore(store) if isinstance(store, str) else store
    _default_snapshots = _snapshot_store(snapshots)
    _production.configure(environment, release if store is not None else None, user_ids)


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
    span.set({"replayable": False, "observed": True, **{k: encode(v) for k, v in (attrs or {}).items()}})
    t.spans.append(span)
    _live.span(t, span)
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
        if not isinstance(error, str):
            span.error_type = error_type(error)
    if output is not _NOTHING:
        span.output = encode(output)
    span.set({k: encode(v) for k, v in attrs.items() if v is not None})
    t = current_trace()
    if t is not None and _live.sender() is not None and any(x is span for x in t.spans):
        _live.span(t, span)


def set_attrs(**attrs: Any) -> None:
    """Annotate the innermost active span (e.g. model name and temperature inside an LLM wrapper)."""
    s, parent = _session.get(), _parent.get()
    if s is None or parent is None:
        return
    for span in reversed(s.trace.spans):
        if span.span_id == parent:
            span.set({k: encode(v) for k, v in attrs.items()})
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
    span.set({"replayable": False, "observed": True, **{k: encode(v) for k, v in (attrs or {}).items()}})
    s.trace.spans.append(span)
    _live.span(s.trace, span)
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
    user: str | None = None,
    session: str | None = None,
    flags: dict | list | None = None,
) -> Iterator[Trace]:
    """One run, recorded: every span opened inside the block lands in the `Trace` it yields, which is
    appended to `store` when the block ends. Without a `store` the run is kept only in that Trace:
    `configure`'s production store is for `@fd.agent` calls outside any trace block, never for a
    block, since fiden's own runner opens one per case run and those runs must not reach production
    traces. `cassette`, `policy`, `replay_names` and `live_names` replay recorded calls (`Cassette`);
    `snapshots` keeps the starting states `track_state` takes. `user`, `session` and `flags` are the
    run's production context (`fiden.tracing.production`: the user id is stored hashed by default)."""
    t = Trace(new_id(), name, encode(inputs), case_id=case_id, meta=dict(meta or {}), start=time.time())
    sess = _Session(
        t,
        cassette,
        policy,
        replay_names,
        set(live_names or ()),
        _snapshot_store(snapshots) or _default_snapshots,
    )
    tok_s, tok_p = _session.set(sess), _parent.set(None)
    _live.trace_started(t)
    try:
        yield t
    except BaseException as exc:
        t.error = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        _session.reset(tok_s)
        _parent.reset(tok_p)
        _finish_states(sess)
        finish_env = getattr(cassette, "finish", None)  # a per-case environment: its fidelity record
        if finish_env is not None:
            try:
                finish_env(t)
            except Exception as exc:  # noqa: BLE001 - a broken environment must not lose the run's trace
                t.meta["fidelity"] = {"error": f"{type(exc).__name__}: {exc}"}
        t.end = time.time()
        assign(t)  # each span's component and attempt (fiden.tracing.tree), stored with the run
        _production.finish(
            t, user, session, flags, production_run=store is not None and store is _default_store
        )
        t.meta["replay"] = {
            "hits": sum(s.replay == "hit" for s in t.spans),
            "misses": sum(s.replay in ("live", "miss") for s in t.spans),
        }
        swapped = sum(s.replay == "swap" for s in t.spans)
        if swapped or (cassette is not None and cassette.swaps):
            t.meta["replay"]["swaps"] = swapped
        if store is not None:
            store.save(t)
        _live.trace_ended(t)


def set_output(t: Trace, value: Any) -> None:
    t.output = encode(value)


def feedback(
    name: str, score: float | bool, *, label: str | None = None, explanation: str | None = None
) -> None:
    """A score on the current run, 0 to 1 (a boolean is 1 or 0): the user's thumbs, a business
    outcome. fiden counts failures from it (`fiden start --feedback NAME`, or on its own), as from
    `fiden.feedback.<name>` over OpenTelemetry. Outside a run it does nothing. The TypeScript SDK's
    `fd.feedback` is the same call."""
    t = current_trace()
    key = re.sub(r"[^A-Za-z0-9_-]+", "_", str(name).strip())
    if t is None or not key or isinstance(score, str):
        return
    value = float(score)
    if not math.isfinite(value):
        return
    t.outcome = {**t.outcome, "feedback": {**t.outcome.get("feedback", {}), key: value}}
    if label:
        t.outcome["feedback_labels"] = {**t.outcome.get("feedback_labels", {}), key: str(label)}
    if explanation:
        t.outcome["feedback_reasons"] = {**t.outcome.get("feedback_reasons", {}), key: str(explanation)}


def _bind(fn: Callable, args: tuple, kwargs: dict, skip_first: bool) -> dict:
    """A call's arguments by name (without `self`), as raw values."""
    try:
        sig = inspect.signature(fn)
        bound = sig.bind_partial(*args, **kwargs)
        items = dict(bound.arguments)
        if skip_first and items:
            items.pop(next(iter(items)))
        return items
    except (TypeError, ValueError):
        return {"args": list(args[1:] if skip_first else args), "kwargs": kwargs}


def _capture(fn: Callable, args: tuple, kwargs: dict, skip_first: bool) -> Any:
    return encode(_bind(fn, args, kwargs, skip_first))


def _record_output(s: _Session, span: Span, value: Any) -> None:
    """A call's output into its span: whole and redacted under full tool recording, else as usual."""
    held = s.captured.pop(span.span_id, None)
    if held is None:
        span.output = encode(value)
        return
    rec, raw = held
    span.inputs, span.output, span.attrs["io"] = rec.capture(span.name, raw, value)


def _store_args(s: _Session, span: Span) -> None:
    """Under full tool recording, a call answered without running (replayed, served by an environment)
    still stores its arguments redacted."""
    held = s.captured.pop(span.span_id, None)
    if held is not None:
        rec, raw = held
        span.inputs, _, io = rec.capture(span.name, raw, None, error=True)
        span.attrs["io"] = {**io, "args_only": True}


def _wrap(
    fn: Callable, kind: str, name: str, replayable: bool, attrs: dict | None, skip_first: bool
) -> Callable:
    def start(args, kwargs):
        s = _session.get()
        if s is None:
            return None
        rec = _capture_policy.policy()
        full = rec is not None and rec.covers(kind, name)  # full tool recording (fiden.tracing.capture)
        raw = _bind(fn, args, kwargs, skip_first)
        span = Span(
            new_id(),
            _parent.get(),
            name,
            kind,
            encode(raw, max_str=None if full else MAX_STR),
            start=time.time(),
        )
        span.set({"replayable": replayable, **{k: encode(v) for k, v in (attrs or {}).items()}})
        s.trace.spans.append(span)
        s.spans[span.span_id] = span
        s.started(name)
        _live.span(s.trace, span)
        if full:
            s.captured[span.span_id] = (rec, raw)
        return s, span

    def try_swap(s: _Session, span: Span):
        """Returns (True, value) when the call's output is swapped for a known-good one."""
        swap = s.cassette.swaps.get(name) if s.cassette is not None else None
        if swap is None:
            return False, None
        parent = s.spans.get(span.parent_id) if span.parent_id else None
        found, output, recorded = swap.take(parent.name if parent else None, span.inputs)
        if not found:
            span.attrs["swap"] = "no known-good output for this call: ran live"
            return False, None
        span.replay, span.output, span.end = "swap", output, time.time()
        if recorded:
            _copy_recorded(s.trace, span, recorded)
        try:
            return True, decode(output)
        except OpaqueValue:
            span.replay = None
            span.attrs["swap"] = "the known-good output can't be rebuilt: ran live"
            return False, None

    def try_env(s: _Session, span: Span):
        """A per-case environment's answer: (True, value), (False, None) to run the function, or None
        when the environment does not handle this call."""
        serve = getattr(s.cassette, "serve", None)
        if serve is None or name in s.live_names:
            return None
        served = serve(name, kind, span.inputs, replayable)
        if served is None:
            return None
        span.replay = served.replay
        span.attrs["backend"] = served.backend
        span.attrs.update({k: encode(v) for k, v in served.detail.items()})
        if served.run:
            return False, None
        span.end = time.time()
        if served.error is not None:
            err = served.error
            if isinstance(err, BaseException):
                span.error, span.error_type = f"{type(err).__name__}: {err}", error_type(err)
                raise err
            span.error = err
            if served.replay == "miss":
                raise ReplayMiss(f"{name}: {err}")
            raise ReplayedError(err)
        if served.value is not _UNSET:
            _record_output(s, span, served.value)
            return True, served.value
        span.output = served.output
        return True, decode(served.output)

    def try_replay(s: _Session, span: Span):
        """Returns (True, value) when the call is answered from the cassette."""
        swapped = try_swap(s, span)
        if swapped[0]:
            return swapped
        env = try_env(s, span)
        if env is not None:
            return env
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
        output, error, *recorded = hit  # (output, error[, recorded sub-steps])
        span.replay, span.output, span.end = "hit", output, time.time()
        if recorded and recorded[0]:
            _copy_recorded(s.trace, span, recorded[0])
        if error:
            span.error = error
            raise ReplayedError(error)
        try:
            return True, decode(output)
        except OpaqueValue:
            span.replay = "live"  # can't rebuild the recorded value: run it for real instead
            return False, None

    def answer(s: _Session, span: Span):
        try:
            ok, value = try_replay(s, span)
        except BaseException:
            _store_args(s, span)
            raise
        if ok:
            _store_args(s, span)
        return ok, value

    def finish(span: Span, value: Any = None, exc: BaseException | None = None):
        span.end = time.time()
        s = _session.get()
        if exc is not None:
            span.error = f"{type(exc).__name__}: {exc}"
            span.error_type = error_type(exc)
            if s is not None and (held := s.captured.pop(span.span_id, None)) is not None:
                rec, raw = held
                span.inputs, _, span.attrs["io"] = rec.capture(name, raw, None, error=True)
        elif s is not None:
            _record_output(s, span, value)
        else:
            span.output = encode(value)
        if s is not None:
            _live.span(s.trace, span)

    if inspect.iscoroutinefunction(fn):

        @functools.wraps(fn)
        async def awrapper(*args, **kwargs):
            started = start(args, kwargs)
            if started is None:
                return await _auto_root(fn, kind, args, kwargs, coro=True)
            s, span = started
            ok, value = answer(s, span)
            if ok:
                _live.span(s.trace, span)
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
        ok, value = answer(s, span)
        if ok:
            _live.span(s.trace, span)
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
