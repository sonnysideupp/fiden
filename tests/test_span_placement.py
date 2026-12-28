"""`Span.component` and `Span.attempt`: what each importer and integration reads them from, the
rules that fill in the rest (`fiden.tracing.tree`), old records, and the consumers that read them
(the system graph, error attribution, per-component tests and blame). No model is called."""

from __future__ import annotations

import contextlib
import json
from types import SimpleNamespace as NS

import pytest

import fiden as fd
from fiden import attribution
from fiden.graph import SystemGraph
from fiden.tracing import tree
from fiden.tracing.codec import encode
from fiden.tracing.importers import from_braintrust, from_langfuse, from_langsmith, from_otlp, from_phoenix
from fiden.tracing.otel import to_otlp
from fiden.tracing.span import Span, Trace


def S(sid, parent, name, kind, start, end, inputs=None, error=None, **kw):
    return Span(sid, parent, name, kind, encode(inputs), encode("ok"), error, start, end, **kw)


# -- the fields and old records ---------------------------------------------------------------------
def test_records_without_the_fields_load_and_unset_fields_are_not_written():
    old = {"span_id": "a", "parent_id": None, "name": "search", "kind": "tool", "inputs": None, "output": None,
           "error": None, "start": 1.0, "end": 2.0, "attrs": {"source": "x"}, "replay": None}  # fmt: skip
    s = Span.from_dict(old)
    assert (s.component, s.attempt) == (None, 0)
    assert s.to_dict() == old  # nothing new in a record that says nothing new
    s.component, s.attempt = "researcher", 2
    back = Span.from_dict(json.loads(json.dumps(s.to_dict())))
    assert (back.component, back.attempt) == ("researcher", 2)
    t = Trace("t", "run", spans=[s])
    assert Trace.from_dict(json.loads(json.dumps(t.to_dict()))).spans[0].component == "researcher"


def test_writers_route_component_and_attempt_out_of_attrs():
    s = Span("a", None, "chat", "llm", attrs={"component": "planner", "attempt": "1", "model": "m"})
    assert (s.component, s.attempt, s.model, s.attrs) == ("planner", 1, "m", {})
    s.set({"component": "other", "attempt": 3})  # set once: the first source to say wins
    assert (s.component, s.attempt) == ("planner", 1)
    odd = Span("b", None, "chat", "llm", attrs={"component": {"not": "a name"}, "attempt": -1})
    assert (
        odd.component is None
        and odd.attempt == 0
        and odd.attrs == {"component": {"not": "a name"}, "attempt": -1}
    )
    assert (
        Span.from_dict(
            {"span_id": "c", "parent_id": None, "name": "x", "kind": "tool", "attempt": "x"}
        ).attempt
        == 0
    )


# -- the rules --------------------------------------------------------------------------------------
def test_a_span_belongs_to_its_nearest_unit_and_a_repeated_failed_call_is_a_retry():
    spans = [
        S("r", None, "crew", "agent", 0, 10),
        S("c", "r", "RunnableSequence", "component", 0, 9, attrs={"observed": True}),
        S("a", "c", "researcher", "agent", 1, 8),
        S("k0", "a", "search", "tool", 2, 3, {"q": "x"}, error="ConnectionError: reset"),
        S("k1", "a", "search", "tool", 3, 4, {"q": "x"}, error="ConnectionError: reset"),
        S("k2", "a", "search", "tool", 4, 5, {"q": "x"}),
        S("k3", "a", "search", "tool", 5, 6, {"q": "x"}),  # after a success: a new call, not a retry
        S("j", "a", "search", "tool", 6, 7, {"q": "y"}, error="ConnectionError: reset"),
        S("l", "a", "chat", "llm", 7, 8, component="writer"),  # its source says so
    ]
    comp, att = tree.components(spans), tree.attempts(spans)
    assert comp == {"r": "crew", "c": "crew", "a": "researcher", "k0": "researcher", "k1": "researcher",
                    "k2": "researcher", "k3": "researcher", "j": "researcher", "l": "writer"}  # fmt: skip
    assert [att[k] for k in ("k0", "k1", "k2", "k3", "j")] == [0, 1, 2, 0, 0]
    by = {s.span_id: s for s in spans}
    assert tree.recovered(spans, by["k0"]) and tree.recovered(spans, by["k1"])
    assert not tree.recovered(spans, by["j"])  # never tried again
    tree.assign(Trace("t", "run", spans=spans))
    assert by["k1"].attempt == 1 and by["k1"].component == "researcher" and by["l"].component == "writer"


def test_fidens_own_tracing_records_each_spans_component_and_attempt():
    @fd.tool(name="search")
    def search(q):
        if calls.append(q) or len(calls) == 1:
            raise ConnectionError("reset")
        return "found"

    @fd.agent(name="researcher")
    def researcher(q):
        with contextlib.suppress(ConnectionError):
            search(q)
        return search(q)

    calls: list = []
    with fd.trace("run", {"q": "x"}) as t:
        researcher("x")
    by = [(s.name, s.component, s.attempt) for s in t.spans]
    assert by == [("researcher", "researcher", 0), ("search", "researcher", 0), ("search", "researcher", 1)]
    (f,) = attribution.findings(t)
    assert f.recovered and f.retried and f.attempt == 0 and f.component == "search"  # its graph node


# -- importers --------------------------------------------------------------------------------------
def _a(key, value):
    if isinstance(value, int):
        return {"key": key, "value": {"intValue": str(value)}}
    return {"key": key, "value": {"stringValue": value if isinstance(value, str) else json.dumps(value)}}


def _otlp(*spans):
    rows = []
    for sid, parent, name, attrs, start, end, *error in spans:
        rows.append({"traceId": "T", "spanId": sid, "parentSpanId": parent or "", "name": name,
                     "startTimeUnixNano": str(int(start * 1e9)), "endTimeUnixNano": str(int(end * 1e9)),
                     "attributes": [_a(k, v) for k, v in attrs.items()],
                     "status": {"code": 2, "message": error[0]} if error else {"code": 1}})  # fmt: skip
    return {"resourceSpans": [{"resource": {}, "scopeSpans": [{"spans": rows}]}]}


def test_otlp_reads_the_agent_graph_node_langgraph_metadata_and_resend_count():
    doc = _otlp(
        ("r", None, "invoke_workflow", {"gen_ai.operation.name": "invoke_workflow"}, 0, 10),
        ("c1", "r", "chat", {"gen_ai.operation.name": "chat", "gen_ai.agent.name": "planner"}, 1, 2),
        ("c2", "r", "chat", {"openinference.span.kind": "LLM", "agent.name": "writer"}, 2, 3),
        ("n", "r", "review", {"openinference.span.kind": "CHAIN", "graph.node.id": "rv", "graph.node.name": "reviewer"}, 3, 6),
        ("t", "n", "lookup", {"openinference.span.kind": "TOOL", "tool.name": "lookup"}, 4, 5),
        ("lc", "r", "ChatOpenAI", {"openinference.span.kind": "LLM", "metadata": {"langgraph_node": "agent"}}, 6, 7),
        ("h0", "r", "POST", {"http.request.method": "POST"}, 7, 8, "503"),
        ("h1", "r", "POST", {"http.request.method": "POST", "http.request.resend_count": 1}, 8, 9),
    )  # fmt: skip
    (t,) = from_otlp(doc)
    by = {s.span_id: s for s in t.spans}
    assert {k: by[k].component for k in ("c1", "c2", "n", "t", "lc")} == {
        "c1": "planner", "c2": "writer", "n": "reviewer", "t": "reviewer", "lc": "agent"}  # fmt: skip
    assert (by["h0"].attempt, by["h1"].attempt) == (0, 1)
    # fiden's own export keeps both, and reads them back
    (again,) = from_otlp(to_otlp(t))
    assert [(s.component, s.attempt) for s in again.spans] == [(s.component, s.attempt) for s in t.spans]


def test_live_otel_spans_carry_their_agent_crewai_through_openinference():
    from fiden.integrations.otel import FidenSpanProcessor

    def span(sid, name, parent=None, attrs=None):
        return NS(name=name, context=NS(span_id=sid), parent=NS(span_id=parent) if parent else None,
                  attributes=attrs or {}, status=NS(status_code=NS(name="OK"), description=None), events=[])  # fmt: skip

    proc = FidenSpanProcessor()
    crew = span(1, "Crew.kickoff", attrs={"openinference.span.kind": "CHAIN"})
    agent = span(2, "Senior Support Representative._execute_core", 1,
                 {"openinference.span.kind": "AGENT", "graph.node.id": "a1",
                  "graph.node.name": "Senior Support Representative"})  # fmt: skip
    llm = span(3, "litellm.completion", 2, {"openinference.span.kind": "LLM", "llm.model_name": "haiku"})
    with fd.trace("run", {"q": 1}) as t:
        for s in (crew, agent, llm):
            proc.on_start(s)
        for s in (llm, agent, crew):
            proc.on_end(s)
    by = {s.name: s for s in t.spans}
    assert by["litellm.completion"].component == "Senior Support Representative"
    assert by["Senior Support Representative._execute_core"].component == "Senior Support Representative"


def test_phoenix_spans_read_the_same_attributes():
    rows = [
        {"name": "support", "context": {"trace_id": "T", "span_id": "r"}, "span_kind": "CHAIN", "parent_id": None,
         "start_time": "2026-01-01T00:00:00Z", "end_time": "2026-01-01T00:00:05Z", "status_code": "OK",
         "attributes": {}, "events": []},
        {"name": "ChatOpenAI", "context": {"trace_id": "T", "span_id": "l"}, "span_kind": "LLM", "parent_id": "r",
         "start_time": "2026-01-01T00:00:01Z", "end_time": "2026-01-01T00:00:02Z", "status_code": "OK",
         "attributes": {"metadata": json.dumps({"langgraph_node": "researcher"})}, "events": []},
    ]  # fmt: skip
    (t,) = from_phoenix(rows)
    assert [(s.name, s.component) for s in t.spans] == [("ChatOpenAI", "researcher")]


def test_langfuse_observations_read_the_node_from_their_metadata():
    trace = {"id": "F", "name": "support", "timestamp": "2026-12-01T10:00:00Z", "observations": [
        {"id": "n", "traceId": "F", "type": "CHAIN", "name": "researcher", "metadata": {"langgraph_node": "researcher"},
         "startTime": "2026-12-01T10:00:00.1Z", "endTime": "2026-12-01T10:00:03Z"},
        {"id": "g", "traceId": "F", "parentObservationId": "n", "type": "GENERATION", "name": "ChatOpenAI",
         "metadata": {"langgraph_node": "researcher", "attempt": 1},
         "startTime": "2026-12-01T10:00:01Z", "endTime": "2026-12-01T10:00:02Z"},
        {"id": "k", "traceId": "F", "parentObservationId": "n", "type": "TOOL", "name": "search",
         "startTime": "2026-12-01T10:00:02Z", "endTime": "2026-12-01T10:00:03Z"},
    ]}  # fmt: skip
    (t,) = from_langfuse([trace])
    by = {s.span_id: s for s in t.spans}
    assert (by["g"].component, by["g"].attempt) == ("researcher", 1)
    assert by["k"].component == "researcher"  # no metadata of its own: its node's


def test_langsmith_runs_read_the_node_from_their_metadata():
    runs = [
        {"id": "root", "trace_id": "T", "parent_run_id": None, "name": "LangGraph", "run_type": "chain",
         "start_time": "2026-12-01T10:00:00Z", "end_time": "2026-12-01T10:00:04Z"},
        {"id": "l1", "trace_id": "T", "parent_run_id": "root", "name": "ChatOpenAI", "run_type": "llm",
         "start_time": "2026-12-01T10:00:01Z", "end_time": "2026-12-01T10:00:02Z",
         "extra": {"metadata": {"langgraph_node": "planner", "langgraph_step": 1}}},
        {"id": "l2", "trace_id": "T", "parent_run_id": "root", "name": "ChatOpenAI", "run_type": "llm",
         "start_time": "2026-12-01T10:00:02Z", "end_time": "2026-12-01T10:00:03Z",
         "metadata": {"langgraph_node": "writer"}},
    ]  # fmt: skip
    (t,) = from_langsmith(runs)
    assert [(s.span_id, s.component) for s in t.spans] == [("l1", "planner"), ("l2", "writer")]
    # one model-call name, two agents: the graph keeps them apart
    assert set(SystemGraph.from_traces([t]).nodes) == {"planner/ChatOpenAI", "writer/ChatOpenAI"}


def test_braintrust_rows_read_the_agent_from_their_metadata():
    def row(sid, parents, name, btype, meta=None, error=None):
        return {"id": sid, "span_id": sid, "root_span_id": "r", "span_parents": parents, "_xact_id": "1",
                "log_id": "g", "project_id": "p", "span_attributes": {"name": name, "type": btype},
                "metadata": meta or {}, "metrics": {"start": 1.0, "end": 2.0}, "error": error}  # fmt: skip

    rows = [
        row("r", [], "support", "task"),
        row("l", ["r"], "chat", "llm", {"agent_name": "triage", "attempt": 2}),
    ]
    (t,) = from_braintrust(rows)
    (s,) = [s for s in t.spans if s.span_id == "l"]
    assert (s.component, s.attempt) == ("triage", 2)


def test_the_collector_keeps_them():
    from fiden.tracing.collector import Collector

    got: list[Trace] = []
    c = Collector(got.append, grace=0, idle=0, clock=lambda: 100.0)
    c.add(_otlp(("r", None, "run", {}, 0, 3), ("l", "r", "chat", {"gen_ai.agent.name": "planner"}, 1, 2)))
    assert c.flush(force=True) == 1
    assert [(s.name, s.component) for s in got[0].spans] == [("chat", "planner")]


# -- integrations -----------------------------------------------------------------------------------
def test_langgraph_node_spans_say_their_node_and_attempt_under_a_retry_policy():
    pytest.importorskip("langgraph.graph")
    from typing import TypedDict

    from langgraph.graph import END, START, StateGraph
    from langgraph.types import RetryPolicy

    from fiden.integrations import langgraph as fl

    class State(TypedDict):
        n: int

    tries: list[int] = []

    def flaky(state):
        tries.append(1)
        if len(tries) == 1:
            raise ConnectionError("reset by peer")
        return {"n": state["n"] + 1}

    g = StateGraph(State)
    g.add_node("fetch", flaky, retry_policy=RetryPolicy(max_attempts=3, initial_interval=0.0, jitter=False))
    g.add_edge(START, "fetch")
    g.add_edge("fetch", END)
    graph = fl.instrument(g.compile())
    with fd.trace("run", {"n": 1}) as t:
        assert graph.invoke({"n": 1}) == {"n": 2}
    nodes = [s for s in t.spans if s.name == "fetch"]
    assert [(s.component, s.attempt, bool(s.error)) for s in nodes] == [
        ("fetch", 0, True),
        ("fetch", 1, False),
    ]
    a = attribution.attribute(t)
    assert a.cls is None and a.findings[0].recovered and a.findings[0].retried  # retried, then it worked


def test_langchain_callbacks_name_the_node_a_model_call_ran_in():
    pytest.importorskip("langchain_core")
    import uuid

    from fiden.integrations.langchain import FidenTracer

    with fd.trace("run", {"q": 1}) as t:
        tracer = FidenTracer()
        root, node, llm = uuid.uuid4(), uuid.uuid4(), uuid.uuid4()
        tracer.on_chain_start({}, {"q": 1}, run_id=root, name="LangGraph")
        tracer.on_chain_start({}, {"q": 1}, run_id=node, parent_run_id=root, name="planner",
                              metadata={"langgraph_node": "planner"})  # fmt: skip
        tracer.on_llm_start({}, ["hi"], run_id=llm, parent_run_id=node, name="fake",
                            metadata={"langgraph_node": "planner"})  # fmt: skip
        tracer.on_llm_end(NS(generations=[[NS(text="hello")]], llm_output={}), run_id=llm)
        tracer.on_chain_end({"a": 1}, run_id=node)
        tracer.on_chain_end({"a": 1}, run_id=root)
    assert [(s.name, s.component) for s in t.spans] == [("LangGraph", "LangGraph"), ("planner", "planner"),
                                                        ("fake", "planner")]  # fmt: skip


# -- consumers --------------------------------------------------------------------------------------
def test_the_graph_names_unnested_calls_under_the_agent_their_trace_names():
    t = Trace("t", "run", spans=[S("a", None, "chat", "llm", 0, 1, component="planner"),
                                 S("b", None, "chat", "llm", 1, 2, component="writer"),
                                 S("c", None, "chat", "llm", 2, 3)])  # fmt: skip
    assert set(SystemGraph.from_traces([t]).nodes) == {"planner/chat", "writer/chat", "chat"}


def test_attribution_tells_a_retried_then_succeeded_call_from_one_that_kept_failing():
    def run(*outcomes):
        spans = [S("r", None, "agent", "agent", 0, 10)]
        for i, err in enumerate(outcomes):
            spans.append(S(f"k{i}", "r", "search", "tool", 1 + i, 2 + i, {"q": "x"}, err))
        spans.append(S("w", "r", "write", "tool", 8, 9, {"t": 1}))  # another call from the same place worked
        return Trace("t", "run", spans=spans, outcome={"passed": False})

    fine = attribution.attribute(run("ConnectionError: reset", None))
    assert [(f.attempt, f.retried, f.recovered) for f in fine.findings] == [(0, True, True)]
    assert fine.cls == "quality"  # the tool error was got past: the output is what failed
    stuck = attribution.attribute(run("ConnectionError: reset", "ConnectionError: reset"))
    first, last = stuck.findings
    assert (first.attempt, first.retried, first.recovered) == (0, True, False)  # its retry failed too
    assert last.attempt == 1 and not last.retried and "(retry 1)" in last.line()
    assert stuck.cls == "tool" and stuck.evidence.span_id == "k0"
    assert attribution.Finding.from_dict(first.to_dict()) == first
    assert "attempt" not in fine.findings[0].to_dict()  # the default is not written


def test_a_component_only_a_framework_recorded_is_named_as_such(tmp_path):
    from fiden.blame import plan
    from fiden.components import component_suite

    spans = [S("r", None, "crew", "agent", 0, 5), S("l", "r", "chat", "llm", 1, 2, component="Researcher")]
    t = Trace("t1", "run", spans=spans, case_id="c0", outcome={"passed": False, "score": 0.0})
    project = fd.Project("p", lambda cfg: lambda q: "x", {}, [fd.Case("c0", {"q": "x"})], lambda c, o, tr: False,
                         workdir=str(tmp_path / ".fiden"))  # fmt: skip
    with pytest.raises(ValueError, match="only a framework's or an import's spans show it"):
        component_suite(project, "Researcher", [t], project.scorer)
    _, _, _, skipped = plan(project, [t], components=["Researcher"])
    assert any("did not record it by name" in k for k in skipped)
