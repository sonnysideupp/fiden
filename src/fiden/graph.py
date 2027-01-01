"""The system graph: an agent system's components and how they connect, derived from its traces.

Nothing is declared. Nodes are the components runs record: agents, LLM calls, tools, retrievers and
`@fd.component` spans. Edges come in two kinds:

- **call**: a component called another (span nesting, after the clean-up below);
- **data**: one component's output was consumed by a later one's input (the output, or a substantial
  part of it, appears in the later input).

The graph is the union over many runs: each node says in how many runs it appeared and how often it
was called, each edge how often it was used. Loops and repeated calls are kept (a ReAct agent calls
its model several times a run; a manager may call a sub-agent twice).

**Stable names.** A node is named by its span name with ids, counters and step numbers masked (the
same masking `fiden clusters` uses: "Step 3" -> "Step <n>", "call_a8f2c91e..." -> "<id>"), so runs
of the same system give the same nodes. Agents and components are named globally; an LLM call, tool
or retriever that fiden did not record by name is named under the agent or component it ran in
("searcher/web_search"), since frameworks give every agent's model call the same span name. A call
no agent or component span encloses is named under the component its trace gives it
(`Span.component`, read by `fiden.tracing.tree`), when there is one.

**Graph ids first.** When a trace says which node of the agent's own execution graph a span is,
that is the node's identity, before any of the heuristics here: OpenInference's `graph.node.id`
(named by `graph.node.name`, else the id; its parent is the span with the `graph.node.parent_id`,
even when framework spans nest them differently), and LangGraph's node spans (`fiden.integrations`
records them with the node's name in `attrs.node`). Such a node is a unit like an agent: the model
calls and tools inside it are named under it, and its name is kept as the graph gives it, unmasked.
A span nested in one with the same graph id is part of that node.

**Two instrumentation layers.** A framework's own spans (`observed`) often mirror the components
fiden records (`@fd.agent(name="qa")` around a CrewAI task, whose CrewAI task and agent spans start
and end with it). An observed agent or component span that starts and ends with a recorded one is
the same call: it is folded into it, and the recorded name is kept. A recorded component that is a
root of its trace takes the parent of the framework span it mirrors (the crew that ran it), or else
the tightest framework span that contains it. Framework step spans ("Step 2", a counter in the name)
are transparent: what ran inside them belongs to the step's parent.

**Data flow** is checked cheaply: an output of at least 32 characters (whitespace collapsed) that
appears whole in a later input, or, for a long output, at least 3 of 5 evenly spaced 64-character
windows of it. The work per run is bounded (`DATA_SCAN_CHARS`); a run that exceeds it keeps the
edges found so far and is counted in `data_truncated`. Of nested producers and consumers only the
outermost pair is kept (the agent handed its answer to the reviewer, not its last model call to the
reviewer's model call), except that a tool or model call never stands in for an agent or component
inside it (a code tool that runs a sub-agent: the sub-agent wrote the report).

**Per node:** runs and calls, the pass rate of the runs that touch it, error rate, latency p50/p90
of its calls, tokens and cost (its own model calls and those nested in it), replay fidelity (of its
calls in replayed runs, the share served from the recording), and, when given, its blame share with
its 95% interval (`fiden blame`), the search-space parameters that tune it, the failure types of the
failing runs through it, and the accepted changes to it.

`fingerprint()` hashes the structure only (node ids and kinds, edges): two configs or code versions
with the same topology share it, and `diff()` says what moved."""

from __future__ import annotations

import hashlib
import json
import re
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any

from fiden.cluster import span_name
from fiden.text import clip
from fiden.tracing.codec import plain
from fiden.tracing.span import Span, Trace
from fiden.tracing.tree import components

UNITS = ("agent", "component")  # what other spans are named under
MIN_DATA_CHARS = 32
PROBE_CHARS = 64
PROBES = 5
PROBES_NEEDED = 3
DATA_SCAN_CHARS = 20_000_000  # characters searched per run for data edges, at most
_TEXT_CAP = 400_000  # characters of one input or output looked at


# -- names ------------------------------------------------------------------------------------------
_HEXID = re.compile(r"\b(?=[0-9a-fA-F-]*\d)[0-9a-fA-F]{8,}(?:-[0-9a-fA-F]{4,}){0,4}\b")
_TOKID = re.compile(r"\b(?=(?:[A-Za-z_]*\d){3})[A-Za-z0-9_]{12,}\b")


def stable_name(name: str) -> str:
    """A span name with ids (hex, uuids, long tokens with digits), counters and step numbers masked."""
    return span_name(_TOKID.sub("<id>", _HEXID.sub("<id>", name)))


def _counter(s: Span) -> bool:
    """A framework step span ("Step 3", "turn 2"): transparent."""
    framework = bool(s.attrs.get("observed")) or s.attrs.get("gen_ai.operation.name") == "agent_step"
    return framework and s.kind == "component" and "<n>" in stable_name(s.name)


# -- text, for data flow ------------------------------------------------------------------------------
def _text(value: Any) -> str:
    """Every string in a value, joined, whitespace collapsed: a payload's text however it is wrapped
    (a dict of task fields, a list of chat messages)."""
    out: list[str] = []
    size = 0

    def walk(v: Any) -> None:
        nonlocal size
        if size >= _TEXT_CAP:
            return
        if isinstance(v, str):
            out.append(v)
            size += len(v)
        elif isinstance(v, dict):
            for x in v.values():
                walk(x)
        elif isinstance(v, list | tuple):
            for x in v:
                walk(x)
        elif v is not None and not isinstance(v, bool):
            out.append(str(v))
            size += len(out[-1])

    walk(plain(value))
    return " ".join(" ".join(out).split())[:_TEXT_CAP]


def _probes(text: str) -> list[str]:
    if len(text) <= 4 * PROBE_CHARS:
        return [text]
    step = (len(text) - PROBE_CHARS) / (PROBES - 1)
    return [text[round(i * step) : round(i * step) + PROBE_CHARS] for i in range(PROBES)]


# -- one run ------------------------------------------------------------------------------------------
@dataclass
class _Call:
    span: Span
    node: str
    parent: _Call | None
    owner: str | None = (
        None  # the unit it is named under (llm calls, tools and retrievers fiden did not name)
    )
    tokens: int = 0  # its own model call's tokens (llm), 0 otherwise
    cost: float | None = None
    children: list[_Call] = field(default_factory=list)
    gid: str | None = None  # its node id in the agent's own execution graph, when the trace says

    def chain(self) -> set[int]:
        out, c = set(), self
        while c is not None:
            out.add(id(c))
            c = c.parent
        return out


def graph_node(s: Span) -> tuple[str, str, str | None] | None:
    """(graph node id, its name, its parent's graph node id) when the span says where it sits in the
    agent's own execution graph: OpenInference `graph.node.*`, or a LangGraph node span."""
    a = s.attrs
    gid = a.get("graph.node.id")
    if gid not in (None, ""):
        parent = a.get("graph.node.parent_id")
        return (
            str(gid),
            str(a.get("graph.node.name") or gid),
            str(parent) if parent not in (None, "") else None,
        )
    if a.get("source") == "langchain" and a.get("node"):
        return str(a["node"]), str(a["node"]), None
    return None


def _tol(a: Span, b: Span) -> float:
    return max(0.05, 0.02 * max(a.duration_s, b.duration_s))


def _coincide(a: Span, b: Span) -> bool:
    if a.duration_s <= 0 or b.duration_s <= 0:
        return False
    t = _tol(a, b)
    return abs(a.start - b.start) <= t and abs(a.end - b.end) <= t


def _mirrors(o: Span, d: Span) -> bool:
    return o.kind == d.kind or (o.kind in UNITS and d.kind in UNITS)


def _own_tokens(s: Span) -> int:
    from fiden.evals.costs import span_tokens

    if s.kind != "llm" or s.attrs.get("replayed") or s.replay in ("hit", "swap"):
        return 0
    return sum(span_tokens(s))


def _own_cost(s: Span) -> float | None:
    v = plain((s.attrs or {}).get("cost_usd"))
    return float(v) if isinstance(v, int | float) and not isinstance(v, bool) else None


def resolve(trace: Trace) -> list[_Call]:
    """The run's component calls, each with its node id and effective parent, in the order they
    started (see the module doc for the clean-up of framework spans)."""
    spans = list(trace.spans)
    by_id = {s.span_id: s for s in spans}
    declared = [s for s in spans if not s.attrs.get("observed")]
    alias: dict[str, Span] = {}  # observed span id -> the recorded span it mirrors
    for o in spans:
        if not o.attrs.get("observed") or o.kind not in (*UNITS, "llm"):
            continue
        match = [d for d in declared if _mirrors(o, d) and _coincide(o, d)]
        if match:
            alias[o.span_id] = min(match, key=lambda d: abs(o.start - d.start) + abs(o.end - d.end))

    def inside(s: Span, root: Span) -> bool:
        seen, pid = 0, s.parent_id
        while pid is not None and seen < 1000:
            if pid == root.span_id:
                return True
            p = by_id.get(pid)
            pid, seen = (p.parent_id if p else None), seen + 1
        return False

    adopted: dict[str, str] = {}  # recorded root -> parent taken from the framework span it mirrors
    for oid, d in alias.items():
        o = by_id[oid]
        free = d.parent_id is None and o.parent_id is not None and d.span_id not in adopted
        if free and o.parent_id != d.span_id and not inside(by_id.get(o.parent_id, o), d):
            adopted[d.span_id] = o.parent_id

    def target(sid: str | None, depth: int = 0) -> str | None:
        """The kept span a parent id stands for: through aliases and transparent steps."""
        while sid is not None and depth < 1000:
            depth += 1
            if sid in alias:
                return alias[sid].span_id
            s = by_id.get(sid)
            if s is None:
                return None
            if not _counter(s):
                return sid
            sid = adopted.get(sid, s.parent_id)
        return None

    kept = [s for s in spans if s.span_id not in alias and not _counter(s)]
    kept.sort(key=lambda s: (s.start, spans.index(s)))
    parent: dict[str, str | None] = {}
    for s in kept:
        p = target(adopted.get(s.span_id, s.parent_id))
        parent[s.span_id] = p if p != s.span_id else None
    # a recorded root inside a framework span of another tree (two layers, nothing mirrored): the
    # tightest framework agent or component that contains it
    for s in kept:
        if parent[s.span_id] is None and not s.attrs.get("observed") and s.duration_s > 0:
            hosts = [
                h for h in kept
                if h is not s and h.attrs.get("observed") and h.kind in UNITS and h.duration_s > s.duration_s
                and h.start <= s.start + _tol(h, s) and h.end >= s.end - _tol(h, s)
                and not _under(h.span_id, s.span_id, parent)
            ]  # fmt: skip
            if hosts:
                parent[s.span_id] = min(hosts, key=lambda h: h.duration_s).span_id
    # a parent before its children when they start together (fast calls, or spans exported children
    # first, as OpenTelemetry batches them): each call's parent call exists when the call is made
    depth = {s.span_id: _depth(s.span_id, parent) for s in kept}
    kept.sort(key=lambda s: (s.start, depth[s.span_id], spans.index(s)))
    tokens: dict[str, int] = {s.span_id: _own_tokens(s) for s in kept}
    costs: dict[str, float | None] = {s.span_id: _own_cost(s) for s in kept}
    for oid, d in alias.items():  # a mirror may be the layer that carries the usage
        o = by_id[oid]
        if d.span_id in tokens and not tokens[d.span_id] and d.kind == "llm":
            tokens[d.span_id] = _own_tokens(Span(**{**o.to_dict(), "kind": "llm"}))
        if d.span_id in costs and costs[d.span_id] is None:
            costs[d.span_id] = _own_cost(o)
    calls: dict[str, _Call] = {}
    out: list[_Call] = []
    by_gid: dict[str, _Call] = {}  # graph node id -> its latest call
    comp = components(trace)  # the agent or role each span belongs to (fiden.tracing.tree)
    for s in kept:
        p = calls.get(parent[s.span_id] or "")
        g = graph_node(s)
        if g is not None:
            q = p
            while q is not None and q.gid != g[0]:
                q = q.parent
            if q is not None:
                g = None  # inside its own node's span: part of that node
            elif g[2] is not None and g[2] in by_gid:
                p = by_gid[g[2]]  # the graph's own parent, over the span nesting
        name = stable_name(s.name)
        unit = p
        while unit is not None and not _unit(unit):
            unit = unit.parent
        # a call no unit span encloses, whose trace says which agent it ran for (an agent's name on
        # each model call, a flat export): named under that agent, as if its span enclosed it
        owner = unit.node if unit is not None else _named(comp.get(s.span_id), s)
        if g is not None:
            node, owner = g[1], None
        elif s.kind in UNITS or (
            not s.attrs.get("observed") and (unit.gid is None if unit else owner is None)
        ):
            node, owner = name, None
        else:  # framework call (or any call inside a graph node): named under its unit or component
            node = f"{owner}/{name}" if owner else name
        c = _Call(s, node, p, owner, tokens[s.span_id], costs[s.span_id],
                  gid=g[0] if g is not None else None)  # fmt: skip
        if c.gid is not None:
            by_gid[c.gid] = c
        if p is not None:
            p.children.append(c)
        calls[s.span_id] = c
        out.append(c)
    return out


def _named(component: str | None, s: Span) -> str | None:
    return (
        None if component is None or stable_name(component) == stable_name(s.name) else stable_name(component)
    )


def _under(sid: str, root: str, parent: dict[str, str | None]) -> bool:
    seen = 0
    while sid is not None and seen < 1000:
        if sid == root:
            return True
        sid, seen = parent.get(sid), seen + 1
    return False


def _depth(sid: str, parent: dict[str, str | None]) -> int:
    """How many ancestors a span has in `parent` (bounded, as a cycle would never end)."""
    n, p = 0, parent.get(sid)
    while p is not None and n < 1000:
        n, p = n + 1, parent.get(p)
    return n


def _unit(c: _Call) -> bool:
    return c.span.kind in UNITS or c.gid is not None


def data_edges(calls: list[_Call], budget: int = DATA_SCAN_CHARS) -> tuple[list[tuple[_Call, _Call]], bool]:
    """(producer, consumer) pairs where the producer's output appears in the consumer's later input,
    outermost pairs only; and whether the scan stopped at `budget` characters."""
    outs = {id(c): _text(c.span.output) for c in calls}
    ins: dict[int, str] = {}
    chains = {id(c): c.chain() for c in calls}
    found: list[tuple[_Call, _Call]] = []
    spent, truncated = 0, False
    # units first: an agent-to-agent hand-off is what a reader looks for
    order = sorted(calls, key=lambda c: (not _unit(c), c.span.start))
    for p in order:
        text = outs[id(p)]
        if len(text) < MIN_DATA_CHARS:
            continue
        probes = _probes(text)
        for c in calls:
            if c is p or c.node == p.node or c.span.start < p.span.end - 1e-6:
                continue
            if id(p) in chains[id(c)] or id(c) in chains[id(p)]:
                continue  # nested: a caller's input reaches its callees anyway
            if id(c) not in ins:
                ins[id(c)] = _text(c.span.inputs)
            hay = ins[id(c)]
            if len(hay) < len(probes[0]):
                continue
            spent += len(hay) * len(probes)
            if spent > budget:
                truncated = True
                break
            hits = sum(x in hay for x in probes)
            if hits >= (1 if len(probes) == 1 else PROBES_NEEDED):
                found.append((p, c))
        if truncated:
            break
    keep = []
    for p, c in found:
        wider = any(
            (p2, c2) != (p, c)
            and id(p2) in chains[id(p)]
            and id(c2) in chains[id(c)]
            and _unit(p2) >= _unit(p)  # a tool wrapping a sub-agent does not stand in for it
            and _unit(c2) >= _unit(c)
            for p2, c2 in found
        )
        if not wider:
            keep.append((p, c))
    return keep, truncated


# -- the graph ------------------------------------------------------------------------------------------
def _pct(values: list[float], q: float) -> float | None:
    from fiden.monitor import percentile

    return percentile(sorted(values), q)


@dataclass
class Node:
    id: str
    name: str
    kind: str
    owner: str | None = None
    declared: bool = (
        False  # recorded by fiden (`@fd.agent`, `@fd.component`, `@fd.llm`), not a framework span
    )
    order: float = 0.0  # when it first ran, relative to its run's start: siblings are listed in this order
    runs: int = 0
    calls: int = 0
    errors: int = 0
    scored: int = 0  # scored runs that touch it
    passed: int = 0
    entry: int = 0  # calls with no caller: an entry point
    tokens: int = 0
    cost_usd: float | None = None
    replay_hits: int = 0
    replay_misses: int = 0
    latency_p50: float | None = None
    latency_p90: float | None = None
    blame: dict | None = None  # {"rate", "ci", "fixed", "tried", "chance"?}
    params: list[str] | None = None  # search-space parameters that tune it (None: no project given)
    clusters: list[dict] = field(default_factory=list)
    changes: list[dict] = field(default_factory=list)
    _durations: list[float] = field(default_factory=list, repr=False)
    _trace_ids: set[str] = field(default_factory=set, repr=False)

    @property
    def pass_rate(self) -> float | None:
        return self.passed / self.scored if self.scored else None

    @property
    def error_rate(self) -> float | None:
        return self.errors / self.calls if self.calls else None

    @property
    def calls_per_run(self) -> float | None:
        return self.calls / self.runs if self.runs else None

    @property
    def fidelity(self) -> float | None:
        n = self.replay_hits + self.replay_misses
        return self.replay_hits / n if n else None

    @property
    def fixable(self) -> bool | None:
        return None if self.params is None else bool(self.params)

    def to_dict(self) -> dict:
        r = lambda x, k=4: None if x is None else round(x, k)  # noqa: E731
        return {
            "id": self.id, "name": self.name, "kind": self.kind, "owner": self.owner, "declared": self.declared,
            "runs": self.runs, "calls": self.calls, "calls_per_run": r(self.calls_per_run, 3),
            "errors": self.errors, "error_rate": r(self.error_rate), "scored": self.scored, "passed": self.passed,
            "pass_rate": r(self.pass_rate), "entry": self.entry,
            "latency_p50_s": r(self.latency_p50, 3), "latency_p90_s": r(self.latency_p90, 3),
            "tokens": self.tokens, "tokens_per_run": r(self.tokens / self.runs if self.runs else None, 1),
            "cost_usd": r(self.cost_usd, 6),
            "replay": {"hits": self.replay_hits, "misses": self.replay_misses, "fidelity": r(self.fidelity)},
            "blame": self.blame, "params": self.params, "fixable": self.fixable,
            "clusters": self.clusters, "changes": self.changes, "order": r(self.order, 3),
        }  # fmt: skip

    @classmethod
    def from_dict(cls, d: dict) -> Node:
        n = cls(d["id"], d.get("name", d["id"]), d.get("kind", "component"), d.get("owner"),
                bool(d.get("declared")), float(d.get("order") or 0))  # fmt: skip
        for k in ("runs", "calls", "errors", "scored", "passed", "entry", "tokens"):
            setattr(n, k, int(d.get(k) or 0))
        n.cost_usd = d.get("cost_usd")
        rep = d.get("replay") or {}
        n.replay_hits, n.replay_misses = int(rep.get("hits") or 0), int(rep.get("misses") or 0)
        n.latency_p50, n.latency_p90 = d.get("latency_p50_s"), d.get("latency_p90_s")
        n.blame, n.params = d.get("blame"), d.get("params")
        n.clusters, n.changes = list(d.get("clusters") or []), list(d.get("changes") or [])
        return n


@dataclass
class Edge:
    src: str
    dst: str
    kind: str  # call | data
    count: int = 0  # calls (or hand-offs) over all runs
    runs: int = 0  # runs that used it
    _trace_ids: set[str] = field(default_factory=set, repr=False)

    def to_dict(self) -> dict:
        return {"src": self.src, "dst": self.dst, "kind": self.kind, "count": self.count, "runs": self.runs}


@dataclass
class SystemGraph:
    nodes: dict[str, Node] = field(default_factory=dict)
    edges: dict[tuple[str, str, str], Edge] = field(default_factory=dict)
    runs: int = 0
    scored: int = 0
    passed: int = 0
    data_truncated: int = 0  # runs whose data-flow scan stopped at its bound
    attached: dict = field(default_factory=dict)  # what was joined in: blame, project, clusters, changes
    # no run has a verdict (traces with only crashes known): a run passes unless it crashed, as
    # `fiden start` counts them, rather than every crash against no successes
    crash_only: bool = False

    # -- building ------------------------------------------------------------------------------
    @classmethod
    def from_traces(cls, traces: list[Trace], data_budget: int = DATA_SCAN_CHARS) -> SystemGraph:
        g = cls()
        live = [t for t in traces if not t.outcome.get("unavailable")]
        g.crash_only = any(t.error for t in live) and not any(
            t.passed is not None and not t.error for t in live
        )
        for t in traces:
            g.add(t, data_budget)
        g.finish()
        return g

    def add(self, t: Trace, data_budget: int = DATA_SCAN_CHARS) -> None:
        if t.outcome.get("unavailable"):
            return  # never ran: says nothing about the system
        calls = resolve(t)
        self.runs += 1
        scored = self.crash_only or t.error is not None or t.passed is not None
        ok = t.error is None and (self.crash_only or t.passed is True)
        self.scored += scored
        self.passed += ok and scored
        t0 = min((c.span.start for c in calls), default=0.0)
        inclusive: dict[int, int] = {}
        for c in reversed(calls):  # children start after their parents: reverse order is post-order
            inclusive[id(c)] = c.tokens + sum(inclusive.get(id(x), 0) for x in c.children)
        touched: set[str] = set()
        for c in calls:
            s = c.span
            n = self.nodes.get(c.node)
            if n is None:
                n = self.nodes[c.node] = Node(
                    c.node, stable_name(s.name), s.kind, c.owner, not s.attrs.get("observed"), s.start - t0
                )
            n.calls += 1
            n.errors += bool(s.error)
            n.entry += c.parent is None
            n._durations.append(s.duration_s)
            n.tokens += inclusive[id(c)]
            if c.cost is not None:
                n.cost_usd = (n.cost_usd or 0.0) + c.cost
            if s.replay in ("hit", "swap"):
                n.replay_hits += 1
            elif s.replay == "live":
                n.replay_misses += 1
            if c.node not in touched:
                touched.add(c.node)
                n.runs += 1
                n._trace_ids.add(t.trace_id)
                n.scored += scored
                n.passed += ok and scored
            if c.parent is not None:
                self._edge(c.parent.node, c.node, "call", t.trace_id)
        pairs, truncated = data_edges(calls, data_budget)
        self.data_truncated += truncated
        for p, c in pairs:
            self._edge(p.node, c.node, "data", t.trace_id)

    def _edge(self, src: str, dst: str, kind: str, trace_id: str) -> None:
        e = self.edges.get((src, dst, kind))
        if e is None:
            e = self.edges[(src, dst, kind)] = Edge(src, dst, kind)
        e.count += 1
        if trace_id not in e._trace_ids:
            e._trace_ids.add(trace_id)
            e.runs += 1

    def finish(self) -> None:
        for n in self.nodes.values():
            if n._durations:
                n.latency_p50, n.latency_p90 = _pct(n._durations, 0.5), _pct(n._durations, 0.9)

    # -- joining in what else is known --------------------------------------------------------------
    def node_for(self, component: str) -> Node | None:
        """The node a component name (as blame, a Param or an optimize record names it) refers to."""
        if component in self.nodes:
            return self.nodes[component]
        name = stable_name(component)
        hits = [n for n in self.nodes.values() if n.name == name and n.declared] or [
            n for n in self.nodes.values() if n.name == name
        ]
        return hits[0] if len(hits) == 1 else None

    def attach_blame(self, blame) -> None:
        """Each blamed component's share of the failing runs its swap fixed, with its 95% interval."""
        chance = blame.rates("rerun")
        for comp, r in blame.rates().items():
            n = self.node_for(comp)
            if n is None:
                continue
            n.blame = {"rate": round(r.rate, 4), "ci": [round(r.ci_low, 4), round(r.ci_high, 4)],
                       "fixed": r.fixed, "tried": r.tried}  # fmt: skip
            if comp in chance:
                c = chance[comp]
                n.blame["chance"] = {
                    "rate": round(c.rate, 4),
                    "ci": [round(c.ci_low, 4), round(c.ci_high, 4)],
                }
        self.attached["blame"] = {"failing": len(blame.failing), "components": list(blame.components)}

    def attach_project(self, project) -> None:
        """The search-space parameters that tune each node (`Param(component=...)`): what can be fixed."""
        by: dict[str, list[str]] = defaultdict(list)
        for p in project.space.params:
            if p.component:
                by[p.component].append(p.name)
        for n in self.nodes.values():
            n.params = []
        for comp, names in by.items():
            n = self.node_for(comp)
            if n is not None:
                n.params = names
        self.attached["project"] = project.name

    def attach_clusters(self, clusters, top: int = 5) -> None:
        """The failure types among the failing runs through each node: how many of the type's runs went
        through it, and whether the type is about it (its signature names the node, or swapping the node
        fixed most of the type's runs)."""
        for n in self.nodes.values():
            rows = []
            for c in clusters:
                ids = {t.trace_id for t in c.traces}
                through = len(ids & n._trace_ids)
                if not through:
                    continue
                named = any(k.startswith(f"{n.kind}:{n.name} ") for k in (c.keys or [c.key]))
                fixed, tried = 0.0, 0
                for comp, (f, k) in (c.blame or {}).items():
                    if self.node_for(comp) is n:
                        fixed, tried = f, k
                blamed = bool(tried) and fixed / tried >= 0.5
                rows.append({
                    "key": c.key, "label": c.label, "size": c.size, "runs": through,
                    "about": "signature" if named else "blame" if blamed else None,
                    **({"blame": [fixed, tried]} if tried else {}),
                })  # fmt: skip
            rows.sort(key=lambda r: (r["about"] is None, -r["runs"], r["key"]))
            n.clusters = rows[:top]
        self.attached["clusters"] = len(clusters)

    def attach_changes(self, records: list[dict], project=None) -> None:
        """Accepted changes, oldest first, from the run history (`history.load`): `fiden optimize
        --component NODE` and `fiden improve` steps, and end-to-end searches, each listed under the
        nodes its changed parameters tune. With `project`, only that project's records count."""
        owner: dict[str, str] = {}
        if project is not None:
            owner = {p.name: p.component for p in project.space.params if p.component}
        for n in self.nodes.values():
            n.changes = []
        name = getattr(project, "name", None)
        for rec in records:
            where = str(rec.get("project") or "")
            if name is not None and where != name and not where.startswith(name + ":"):
                continue
            steps = []
            if rec.get("kind") == "optimize" and rec.get("verdict") == "ACCEPTED":
                comp = where.rpartition(":")[2] if name is not None and where != name else None
                steps.append((comp, rec))
            elif rec.get("kind") == "improve":
                steps += [(s.get("node"), {**s, "at": s.get("at", rec.get("at"))})
                          for s in rec.get("steps") or [] if s.get("verdict") == "ACCEPTED"]  # fmt: skip
            for comp, s in steps:
                params = sorted((s.get("change") or {}).keys())
                by_node: dict[str, list[str]] = defaultdict(list)
                for p in params:
                    target = comp or owner.get(p)
                    if target:
                        by_node[target].append(p)
                if comp and not params:
                    by_node[comp] = []
                for target, ps in by_node.items():
                    n = self.node_for(target)
                    if n is not None:
                        n.changes.append({"at": s.get("at"), "params": ps, "delta": s.get("delta"),
                                          "ci": s.get("ci"), "source": rec.get("kind"),
                                          "scope": "component" if comp else "end-to-end"})  # fmt: skip
        self.attached["changes"] = True

    # -- reading ---------------------------------------------------------------------------------
    def fingerprint(self) -> str:
        """The topology only: node ids and kinds, and edges. Counts and stats are left out."""
        body = json.dumps(
            [sorted((n.id, n.kind) for n in self.nodes.values()), sorted(self.edges)], separators=(",", ":")
        )
        return hashlib.sha256(body.encode()).hexdigest()[:16]

    def ordered(self) -> list[Node]:
        return sorted(self.nodes.values(), key=lambda n: (n.order, n.id))

    def children(self, node: str) -> list[Node]:
        kids = [self.nodes[e.dst] for (s, _, k), e in self.edges.items() if s == node and k == "call"]
        return sorted(kids, key=lambda n: (n.order, n.id))

    def roots(self) -> list[Node]:
        called = {d for (_, d, k) in self.edges if k == "call"}
        out = [n for n in self.ordered() if n.entry and (n.id not in called or n.entry == n.calls)]
        return out or [n for n in self.ordered() if n.id not in called]

    def to_dict(self) -> dict:
        return {
            "version": 1,
            "fingerprint": self.fingerprint(),
            "runs": self.runs, "scored": self.scored, "passed": self.passed, "crash_only": self.crash_only,
            "pass_rate": round(self.passed / self.scored, 4) if self.scored else None,
            "data_truncated": self.data_truncated,
            "attached": self.attached,
            "nodes": [n.to_dict() for n in self.ordered()],
            "edges": [e.to_dict() for e in sorted(self.edges.values(), key=lambda e: (e.kind, e.src, e.dst))],
        }  # fmt: skip

    @classmethod
    def from_dict(cls, d: dict) -> SystemGraph:
        g = cls(runs=int(d.get("runs") or 0), scored=int(d.get("scored") or 0), passed=int(d.get("passed") or 0),
                data_truncated=int(d.get("data_truncated") or 0), attached=dict(d.get("attached") or {}))  # fmt: skip
        for nd in d.get("nodes") or []:
            n = Node.from_dict(nd)
            g.nodes[n.id] = n
        for ed in d.get("edges") or []:
            e = Edge(
                ed["src"],
                ed["dst"],
                ed.get("kind", "call"),
                int(ed.get("count") or 0),
                int(ed.get("runs") or 0),
            )
            g.edges[(e.src, e.dst, e.kind)] = e
        return g

    # -- rendering -----------------------------------------------------------------------------------
    def label(self, n: Node) -> str:
        return n.name if n.owner else n.id

    def render(self) -> str:
        kinds = defaultdict(int)
        for n in self.nodes.values():
            kinds[n.kind] += 1
        what = ", ".join(
            f"{k} {kind}{'s' * (k != 1)}" for kind, k in sorted(kinds.items(), key=lambda x: -x[1])
        )
        rate = f", {self.passed}/{self.scored} passed" if self.scored else ""
        if self.crash_only:
            rate = f", {self.passed}/{self.scored} did not crash (no verdicts recorded)"
        lines = [f"system graph over {self.runs} run{'s' * (self.runs != 1)}{rate} "
                 f"(fingerprint {self.fingerprint()}): {what or 'no components'}"]  # fmt: skip
        rows: list[tuple[str, Node | None]] = []
        shown: set[str] = set()

        def walk(n: Node, prefix: str, last: bool, depth: int, path: tuple[str, ...]) -> None:
            branch = "" if depth == 0 else ("└─ " if last else "├─ ")
            if n.id in path or n.id in shown:
                rows.append((f"{prefix}{branch}{self.label(n)} (↺ above)", None))
                return
            shown.add(n.id)
            rows.append((f"{prefix}{branch}{self.label(n)}", n))
            kids = self.children(n.id)
            ext = "" if depth == 0 else ("   " if last else "│  ")
            for i, k in enumerate(kids):
                walk(k, prefix + ext, i == len(kids) - 1, depth + 1, (*path, n.id))

        for r in self.roots():
            walk(r, "", True, 0, ())
        for n in self.ordered():  # anything unreachable from a root (a cycle with no entry)
            if n.id not in shown:
                walk(n, "", True, 0, ())
        width = min(56, max((len(t) for t, _ in rows), default=10) + 2)
        head = f"  {'component':<{width}}{'kind':<10}{'runs':>6}{'calls/run':>10}{'pass':>7}{'err':>6}" \
               f"{'p50 s':>8}{'p90 s':>8}{'tok/run':>9}  blame"  # fmt: skip
        lines.append(head)
        for text, n in rows:
            if n is None:
                lines.append(f"  {text}")
                continue
            cut = clip(text, width - 1, one_line=False)
            b = n.blame
            blame = f"{b['rate']:.0%} [{b['ci'][0]:.0%}, {b['ci'][1]:.0%}] of {b['tried']}" if b else ""
            if n.params is not None and n.blame:
                blame += "" if n.params else " (no params)"
            f = lambda x, spec: "–" if x is None else format(x, spec)  # noqa: E731
            lines.append(
                f"  {cut:<{width}}{n.kind:<10}{n.runs:>6}{f(n.calls_per_run, '.2f'):>10}"
                f"{f(n.pass_rate, '.0%'):>7}{f(n.error_rate, '.0%'):>6}{f(n.latency_p50, '.1f'):>8}"
                f"{f(n.latency_p90, '.1f'):>8}{f(n.tokens / n.runs if n.runs else None, ',.0f'):>9}  {blame}".rstrip()
            )
        tunable = [n for n in self.ordered() if n.params]
        if tunable:
            lines.append("tuned by (search-space parameters):")
            for n in tunable:
                lines.append(f"  {n.id}: {', '.join(n.params)}")
        changed = [n for n in self.ordered() if n.changes]
        if changed:
            lines.append("accepted changes:")
            for n in changed:
                for c in n.changes:
                    d = f" Δ {c['delta']:+.1%}" if isinstance(c.get("delta"), int | float) else ""
                    lines.append(
                        f"  {n.id}: {', '.join(c['params']) or '(no params)'}{d} "
                        f"({c.get('scope', 'component')} {c.get('source')})"
                    )
        data = sorted(
            (e for e in self.edges.values() if e.kind == "data"), key=lambda e: (-e.runs, e.src, e.dst)
        )
        if data:
            lines.append("data flow (an output consumed by a later input):")
            for e in data:
                lines.append(f"  {self._short(e.src)} → {self._short(e.dst)}  in {e.runs} of {self.runs} runs"
                             + (f", {e.count} hand-offs" if e.count != e.runs else ""))  # fmt: skip
        loops = [e for e in self.edges.values() if e.kind == "call" and e.count > e.runs]
        if loops:
            lines.append("repeated calls (more than once a run):")
            for e in sorted(loops, key=lambda e: -e.count / max(1, e.runs))[:12]:
                lines.append(f"  {self._short(e.src)} → {self._short(e.dst)}  {e.count / e.runs:.1f}× a run")
        for n in self.ordered():
            if n.fidelity is not None and n.fidelity < 1:
                lines.append(f"  replay: {self._short(n.id)} served {n.fidelity:.0%} of its replayed calls "
                             f"from the recording ({n.replay_misses} ran live)")  # fmt: skip
        if self.data_truncated:
            lines.append(
                f"  data flow: the scan stopped at its bound in {self.data_truncated} runs (edges may be missing)"
            )
        return "\n".join(lines)

    def _short(self, nid: str) -> str:
        return nid

    def mermaid(self) -> str:
        """A Mermaid flowchart: call edges solid, data edges dotted, labelled with runs."""
        ids = {n.id: f"n{i}" for i, n in enumerate(self.ordered())}
        shape = {"agent": ('["', '"]'), "component": ('["', '"]'), "llm": ('(["', '"])'),
                 "tool": ('[/"', '"/]'), "retriever": ('[("', '")]')}  # fmt: skip
        out = ["flowchart TD"]
        for n in self.ordered():
            a, b = shape.get(n.kind, ('["', '"]'))
            text = self.label(n).replace('"', "#quot;")
            stats = f"{n.kind} · {n.runs} runs" + (
                f" · pass {n.pass_rate:.0%}" if n.pass_rate is not None else ""
            )
            if n.blame:
                stats += f" · blame {n.blame['rate']:.0%}"
            out.append(f"  {ids[n.id]}{a}{text}<br/><small>{stats}</small>{b}")
        for e in sorted(self.edges.values(), key=lambda e: (e.kind, ids[e.src], ids[e.dst])):
            arrow = "-->" if e.kind == "call" else "-.->"
            label = f"{e.count}×" if e.kind == "call" else f"data {e.runs}"
            out.append(f"  {ids[e.src]} {arrow}|{label}| {ids[e.dst]}")
        return "\n".join(out)

    def diff(self, other: SystemGraph) -> dict:
        """What changed from this graph to `other`: nodes and edges added and removed, and for nodes in
        both, the stats that moved (calls a run, pass rate, error rate, latency p50, tokens a run)."""
        a, b = set(self.nodes), set(other.nodes)
        ea, eb = set(self.edges), set(other.edges)
        moved = []
        for nid in sorted(a & b, key=lambda x: (self.nodes[x].order, x)):
            n1, n2 = self.nodes[nid], other.nodes[nid]
            row = {"id": nid}
            pairs = {
                "calls_per_run": (n1.calls_per_run, n2.calls_per_run, 0.05),
                "pass_rate": (n1.pass_rate, n2.pass_rate, 0.005),
                "error_rate": (n1.error_rate, n2.error_rate, 0.005),
                "latency_p50_s": (n1.latency_p50, n2.latency_p50, 0.05),
                "tokens_per_run": (n1.tokens / n1.runs if n1.runs else None, n2.tokens / n2.runs if n2.runs else None, 1),
            }  # fmt: skip
            for k, (x, y, eps) in pairs.items():
                if x is not None and y is not None and abs(y - x) > eps:
                    row[k] = [round(x, 4), round(y, 4)]
            if len(row) > 1:
                moved.append(row)
        return {
            "fingerprint": [self.fingerprint(), other.fingerprint()],
            "same_topology": self.fingerprint() == other.fingerprint(),
            "runs": [self.runs, other.runs],
            "pass_rate": [self.passed / self.scored if self.scored else None,
                          other.passed / other.scored if other.scored else None],  # fmt: skip
            "nodes_added": sorted(b - a), "nodes_removed": sorted(a - b),
            "edges_added": [list(k) for k in sorted(eb - ea)], "edges_removed": [list(k) for k in sorted(ea - eb)],
            "changed": moved,
        }  # fmt: skip


def render_diff(d: dict) -> str:
    fa, fb = d["fingerprint"]
    pa, pb = d["pass_rate"]
    rate = lambda x: "–" if x is None else f"{x:.0%}"  # noqa: E731
    lines = [f"graph diff: A {fa} ({d['runs'][0]} runs, pass {rate(pa)}) -> B {fb} ({d['runs'][1]} runs, pass {rate(pb)})",
             "  same topology" if d["same_topology"] else "  topology changed"]  # fmt: skip
    for nid in d["nodes_added"]:
        lines.append(f"  + node {nid}")
    for nid in d["nodes_removed"]:
        lines.append(f"  - node {nid}")
    for s, t, k in d["edges_added"]:
        lines.append(f"  + {k} edge {s} → {t}")
    for s, t, k in d["edges_removed"]:
        lines.append(f"  - {k} edge {s} → {t}")
    fmt = {"calls_per_run": ("calls/run", "{:.2f}"), "pass_rate": ("pass", "{:.0%}"), "error_rate": ("errors", "{:.0%}"),
           "latency_p50_s": ("p50", "{:.1f}s"), "tokens_per_run": ("tokens/run", "{:,.0f}")}  # fmt: skip
    for row in d["changed"]:
        parts = [
            f"{fmt[k][0]} {fmt[k][1].format(v[0])} → {fmt[k][1].format(v[1])}"
            for k, v in row.items()
            if k in fmt
        ]
        lines.append(f"  ~ {row['id']}: " + "; ".join(parts))
    if len(lines) == 2 and d["same_topology"]:
        lines.append("  no stat moved past its threshold")
    return "\n".join(lines)


def graph_of(traces: list[Trace]) -> SystemGraph:
    return SystemGraph.from_traces(traces)


def fingerprint_of(traces: list[Trace]) -> str | None:
    """The topology fingerprint of these runs' graph, None when there are no runs (for history records)."""
    try:
        g = SystemGraph.from_traces(traces)
    except Exception:  # a record is never worth failing a run for
        return None
    return g.fingerprint() if g.runs else None


def summary(g: SystemGraph, max_nodes: int = 60) -> dict:
    """The graph as a worker may send it: names, counts and rates only, never a payload."""
    d = g.to_dict()
    d["nodes"] = d["nodes"][:max_nodes]
    keep = {n["id"] for n in d["nodes"]}
    d["edges"] = [e for e in d["edges"] if e["src"] in keep and e["dst"] in keep][: 4 * max_nodes]
    for n in d["nodes"]:
        n["clusters"] = [
            {k: c.get(k) for k in ("key", "label", "size", "runs", "about")} for c in n["clusters"]
        ]
    return d
