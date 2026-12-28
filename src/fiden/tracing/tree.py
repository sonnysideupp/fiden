"""Where each span sits in a multi-agent system: the component it belongs to and which attempt it is.

`Span.component` and `Span.attempt` hold what a span's source says. Most sources say it for some
spans only (a LangGraph node span names its node, the model call inside it does not; LangSmith gives
no retry index at all), and traces stored before the fields existed say nothing. The rules here fill
in the rest the same way for every source, so consumers read one answer:

- **component**: the span's own, else, for a unit (an agent span, a component fiden recorded by
  name, a node of the agent's execution graph), its own name, else its nearest ancestor's. A
  framework's plumbing (chains, steps) has no component of its own; the run's root has one only when
  it is an agent.
- **attempt**: the span's own when its source gave one, else the retry count of the call it repeats:
  a span with the same parent, kind, name and exact inputs as an earlier sibling that failed is that
  call tried again (attempt one more than it). A call repeated after a success is a new call
  (attempt 0), not a retry.

Every source builds a trace's tree the same way around its root: `pick_root` chooses the run (the
earliest span of the first non-empty candidate tier the source gives, such as "the spans its source
marks as the root, else the spans without a parent, else all"), and `detach_root` makes the run
itself, when it is an agent or a component, the trace rather than one of its spans.

`assign(trace)` writes the answers into the spans (importers and fiden's own tracing call it as a
trace is finished); `components(trace)` and `attempts(trace)` compute them without changing
anything, for traces read from anywhere."""

from __future__ import annotations

import json
from collections.abc import Callable, Iterable, Sequence
from typing import Any

from fiden.tracing.span import Span, Trace


def pick_root[T](tiers: Iterable[Sequence[T]], key: Callable[[T], Any]) -> T:
    """The run's root: the least by `key` (its start, with the source's tie-breaks) of the first
    non-empty tier of candidates, most trusted first. ValueError when every tier is empty."""
    for tier in tiers:
        if tier:
            return min(tier, key=key)
    raise ValueError("a trace with no spans has no root")


def detach_root(spans: list[Span], root: Span) -> list[Span]:
    """The trace's spans around its `root`. A root that is an agent or a component is the run itself,
    not a component of it: it is left out and its children become top-level. A bare model or tool
    call as the root stays a span (it is the only record of the call)."""
    if root.kind not in ("agent", "component"):
        return spans
    body = [s for s in spans if s is not root]
    for s in body:
        if s.parent_id == root.span_id:
            s.parent_id = None
    return body


def _graph_name(s: Span) -> str | None:
    a = s.attrs or {}
    gid = a.get("graph.node.id")
    if gid not in (None, ""):
        return str(a.get("graph.node.name") or gid)
    if a.get("source") == "langchain" and a.get("node"):
        return str(a["node"])
    return None


def own_component(s: Span) -> str | None:
    """The component a span names by itself: its field, else its graph node, else its name when it
    is a unit (an agent, or a component fiden recorded rather than observed)."""
    if s.component:
        return s.component
    if (g := _graph_name(s)) is not None:
        return g
    if s.kind == "agent" or (s.kind == "component" and not (s.attrs or {}).get("observed")):
        return s.name
    return None


def components(trace: Trace | list[Span]) -> dict[str, str | None]:
    """span id -> the component the span belongs to (see the module doc)."""
    spans = trace.spans if isinstance(trace, Trace) else trace
    by_id = {s.span_id: s for s in spans}
    out: dict[str, str | None] = {}
    for s in spans:
        chain: list[Span] = []  # this span and the ancestors it inherits from, nearest first
        seen: set[int] = set()
        x: Span | None = s
        while x is not None and x.span_id not in out and len(chain) < 10_000:
            chain.append(x)
            seen.add(id(x))
            if (c := own_component(x)) is not None:
                break
            x = by_id.get(x.parent_id) if x.parent_id else None
            if x is not None and id(x) in seen:
                x = None  # a cycle in bad data: nothing above it to inherit
        else:
            c = out.get(x.span_id) if x is not None else None
        for y in chain:
            out[y.span_id] = c
    return out


def _tries(spans: list[Span]) -> list[list[Span]]:
    """Each parent's children, in the order they started (ties: the list's order)."""
    pos = {id(s): i for i, s in enumerate(spans)}
    siblings: dict[Any, list[Span]] = {}
    for s in spans:
        siblings.setdefault(s.parent_id, []).append(s)
    return [sorted(g, key=lambda x: (x.start, pos[id(x)])) for g in siblings.values() if len(g) > 1]


def _key(s: Span) -> str:
    return json.dumps([s.kind, s.name, s.inputs], sort_keys=True, default=str)


def _failed(s: Span) -> bool:
    return bool(s.error) or s.status == "error"


def attempts(trace: Trace | list[Span]) -> dict[str, int]:
    """span id -> its attempt (see the module doc)."""
    spans = trace.spans if isinstance(trace, Trace) else trace
    out = {s.span_id: s.attempt for s in spans}
    for group in _tries(spans):
        last: dict[str, Span] = {}  # call key -> its latest try so far
        for s in group:
            k = _key(s)
            prev = last.get(k)
            if prev is not None and not s.attempt and _failed(prev):
                out[s.span_id] = out[prev.span_id] + 1
            last[k] = s
    return out


def retried(trace: Trace | list[Span]) -> dict[str, Span]:
    """span id of a try that failed -> the try after it that repeated it (a retry), for every failed
    try that was retried. A failed call missing here was the last try: its failure stood."""
    spans = trace.spans if isinstance(trace, Trace) else trace
    att = attempts(spans)
    out: dict[str, Span] = {}
    for group in _tries(spans):
        last: dict[str, Span] = {}
        for s in group:
            k = _key(s)
            prev = last.get(k)
            if prev is not None and _failed(prev) and att[s.span_id] > att[prev.span_id]:
                out[prev.span_id] = s
            last[k] = s
    return out


def recovered(trace: Trace | list[Span], span: Span, after: dict[str, Span] | None = None) -> bool:
    """`span` failed and a later retry of the same call succeeded: the failure did not stand.
    `after`: `retried(trace)`, when the caller has it already."""
    after = retried(trace) if after is None else after
    s, seen = span, 0
    while s.span_id in after and seen < 1000:
        s, seen = after[s.span_id], seen + 1
        if not _failed(s):
            return True
    return False


def assign(trace: Trace) -> Trace:
    """Write each span's component and attempt into its fields (see the module doc); returns `trace`."""
    comp, att = components(trace), attempts(trace)
    for s in trace.spans:
        if s.component is None:
            s.component = comp.get(s.span_id)
        if not s.attempt:
            s.attempt = att.get(s.span_id, 0)
    return trace


def mentions(trace: Trace, component: str) -> bool:
    """Some span of `trace` belongs to `component` (its field, or what `components` reads for it)."""
    return any(c == component for c in components(trace).values())
