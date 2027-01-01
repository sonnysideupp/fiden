"""The system graph from traces: nodes, call and data edges, stable names, per-node stats, what is
joined in (blame, parameters, failure types, accepted changes), fingerprints, diffs, and the CLI."""

import json

import component_support as cs

import fiden as fd
from fiden.blame import Blame, SwapRun
from fiden.cli import main
from fiden.cluster import cluster_failures
from fiden.graph import SystemGraph, render_diff, stable_name
from fiden.tracing.span import Span, Trace
from fiden.tracing.store import TraceStore

LONG = "The default maximum is 25 iterations; set max_iter on the Agent to raise it for long research tasks."


def S(sid, parent, name, kind, start, end, inputs=None, output=None, observed=True, **attrs):
    error, replay = attrs.pop("error", None), attrs.pop("replay", None)
    return Span(sid, parent, name, kind, inputs, output, error, start, end,
                {"observed": True, **attrs} if observed else attrs, replay)  # fmt: skip


def T(tid, spans, passed=True, **kw):
    return Trace(tid, "run", spans=spans, outcome={"passed": passed}, case_id=kw.pop("case", tid), **kw)


# -- shapes ---------------------------------------------------------------------------------------------
def _pipeline(question: str, with_check: bool = False):
    @fd.tool(name="search")
    def search(q):
        return f"{LONG} (about {q})"

    @fd.agent(name="planner")
    def planner(q):
        return "Plan: " + search(q)

    @fd.tool(name="check")
    def check(text):
        return "ok"

    @fd.agent(name="writer")
    def writer(q, plan):
        if with_check:
            check(plan)
        return "Answer for the customer. " + plan[6:]

    @fd.agent(name="app")
    def app(q):
        return writer(q, planner(q))

    with fd.trace(inputs={"q": question}) as t:
        app(question)
    return t


def test_a_sequential_pipeline_has_call_edges_and_a_data_edge():
    g = SystemGraph.from_traces([_pipeline(f"question {i}") for i in range(3)])
    assert [n.id for n in g.ordered()] == ["app", "planner", "search", "writer"]
    calls = {(s, d) for (s, d, k) in g.edges if k == "call"}
    assert calls == {("app", "planner"), ("planner", "search"), ("app", "writer")}
    data = {(s, d) for (s, d, k) in g.edges if k == "data"}
    # the planner's output reaches the writer; its tool's output reaches it only through the planner
    assert data == {("planner", "writer")}
    assert g.edges[("planner", "writer", "data")].runs == 3
    assert all(n.runs == 3 and n.calls == 3 for n in g.nodes.values())
    assert [n.id for n in g.roots()] == ["app"]
    text = g.render()
    assert "app" in text and "├─ planner" in text and "│  └─ search" in text and "└─ writer" in text
    assert "planner → writer  in 3 of 3 runs" in text


def _smol(tid, steps_inner=3, passed=True):
    """A smolagents-like run: a manager whose code tool calls a managed search agent, step spans and
    the same model-call span name in both agents."""
    sp = [
        S("m", None, "CodeAgent.run", "agent", 0, 30, {"task": "who won"}, "Final: Ada"),
        S("m1", "m", "Step 1", "component", 0.1, 25),
        S("m1l", "m1", "Model.generate", "llm", 0.1, 2, {"messages": "who won"}, "call the searcher", usage={"input_tokens": 100, "output_tokens": 10}),
        S("m1t", "m1", "python_interpreter", "tool", 2, 25, {"code": "web_search_agent(task='who won')"}, "Report: " + LONG),
        S("s", "m1t", "web_search_agent.run", "agent", 2.1, 24.9, {"task": "who won"}, "Report: " + LONG),
    ]  # fmt: skip
    t = 2.2
    for i in range(1, steps_inner + 1):
        sp += [
            S(f"s{i}", "s", f"Step {i}", "component", t, t + 3),
            S(f"s{i}l", f"s{i}", "Model.generate", "llm", t, t + 2, {"m": "search " * i}, f"step {i}", usage={"input_tokens": 50}),
            S(f"s{i}t", f"s{i}", "web_search", "tool", t + 2, t + 2.5, {"q": f"q{i}"}, f"result {i}"),
        ]  # fmt: skip
        t += 3
    sp += [
        S("m2", "m", "Step 2", "component", 25.1, 29.9),
        S("m2l", "m2", "Model.generate", "llm", 25.1, 29, {"messages": ["who won", "Report: " + LONG]}, "Ada", usage={"input_tokens": 300, "output_tokens": 5}),
    ]  # fmt: skip
    return T(tid, sp, passed)


def test_a_manager_and_its_sub_agent_name_model_calls_and_tools_under_their_agent():
    g = SystemGraph.from_traces([_smol("a", 3), _smol("b", 2, passed=False)])
    ids = [n.id for n in g.ordered()]
    assert ids == [
        "CodeAgent.run",
        "CodeAgent.run/Model.generate",
        "CodeAgent.run/python_interpreter",
        "web_search_agent.run",
        "web_search_agent.run/Model.generate",
        "web_search_agent.run/web_search",
    ]
    assert not any("Step" in i for i in ids)  # framework steps are transparent
    calls = {(s, d) for (s, d, k) in g.edges if k == "call"}
    assert ("CodeAgent.run", "CodeAgent.run/python_interpreter") in calls
    assert ("CodeAgent.run/python_interpreter", "web_search_agent.run") in calls
    assert ("web_search_agent.run", "web_search_agent.run/web_search") in calls
    data = {(s, d) for (s, d, k) in g.edges if k == "data"}
    assert ("web_search_agent.run", "CodeAgent.run/Model.generate") in data  # the manager reads the report
    sub = g.nodes["web_search_agent.run/Model.generate"]
    assert sub.calls == 5 and sub.runs == 2 and sub.calls_per_run == 2.5
    assert g.nodes["web_search_agent.run/Model.generate"].owner == "web_search_agent.run"
    assert g.nodes["CodeAgent.run/Model.generate"].tokens == 2 * 415
    assert g.nodes["web_search_agent.run"].tokens == 250  # the nested model calls, 50 each
    assert g.nodes["CodeAgent.run"].tokens == 2 * 415 + 250


def test_repeated_calls_loops_and_recursion_are_kept():
    draft, review = "Draft: " + LONG, "Review: needs a source. " + LONG[::-1]
    sp = [
        S("a", None, "app", "agent", 0, 10, None, "done", observed=False),
        S("w1", "a", "writer", "agent", 1, 2, {"task": "x"}, draft, observed=False),
        S("c1", "a", "critic", "agent", 2, 3, {"draft": draft}, review, observed=False),
        S(
            "w2",
            "a",
            "writer",
            "agent",
            3,
            4,
            {"task": "x", "feedback": review},
            draft + " v2",
            observed=False,
        ),
        S("c2", "a", "critic", "agent", 4, 5, {"draft": draft + " v2"}, "approved", observed=False),
        S("w3", "w2", "writer", "agent", 3.1, 3.5, {"sub": 1}, "part", observed=False),  # recursion
    ]
    g = SystemGraph.from_traces([T("r", sp)])
    assert g.edges[("app", "writer", "call")].count == 2 and g.edges[("app", "writer", "call")].runs == 1
    assert ("writer", "writer", "call") in g.edges  # a writer calling itself
    data = {(s, d) for (s, d, k) in g.edges if k == "data"}
    assert {("writer", "critic"), ("critic", "writer")} <= data  # a loop
    text = g.render()
    assert "writer (↺ above)" in text and "app → writer  2.0× a run" in text


def test_stable_names_mask_ids_counters_and_steps():
    assert stable_name("Step 3") == "Step <n>"
    assert stable_name("tool call_8f2a9c1e4b7d") == "tool <id>"
    assert stable_name("run 2f1c0b9e-4a1d-4c3b-9f2e-1a2b3c4d5e6f") == "run <id>"
    assert stable_name("fetch#12") == "fetch#<n>"
    assert stable_name("gpt-4o reviewer") == "gpt-4o reviewer"
    runs = [
        T(f"t{i}", [S("a", None, "agent", "agent", 0, 2, observed=False),
                    S("b", "a", f"lookup {1000 + i}", "tool", 0.5, 1, observed=False),
                    S("c", "a", f"session {uid}", "tool", 1, 1.5, observed=False)])
        for i, uid in enumerate(["a1b2c3d4e5f6", "0f9e8d7c6b5a"])
    ]  # fmt: skip
    g = SystemGraph.from_traces(runs)
    assert set(g.nodes) == {"agent", "lookup <n>", "session <id>"}
    assert all(n.runs == 2 for n in g.nodes.values())


def _crew(tid, passed=True):
    """CrewAI with fiden components: `support` and `qa` recorded by fiden, the crew's own spans
    (crew, tasks, agents, model calls, tools) observed, starting and ending with them."""
    draft = "Hi Priya! " + LONG
    sp = [
        S("sup", None, "support", "agent", 0.02, 11.66, {"inquiry": "max iter?"}, draft, observed=False),
        S("qa", None, "qa", "agent", 11.82, 20.95, {"context": draft, "task": "review"}, "Hi Priya, " + LONG, observed=False),
        S("crew", None, "crew:crew", "agent", 0.0, 20.96),
        S("t1", "crew", "task:inquiry_resolution", "component", 0.02, 11.67),
        S("a1", "sup", "agent:Senior Support Representative", "agent", 0.023, 11.654),
        S("l1", "a1", "llm:Senior Support Representative", "llm", 0.03, 2.5, {"m": "max iter?"}, "search", usage={"input_tokens": 900, "output_tokens": 20}),
        S("x1", "a1", "tool:search_docs", "tool", 2.54, 2.55, {"q": "max_iter"}, "Docs: " + LONG),
        S("l2", "a1", "llm:Senior Support Representative", "llm", 2.55, 11.4, {"m": ["max iter?", "Docs: " + LONG]}, draft, usage={"input_tokens": 2000, "output_tokens": 300}),
        S("t2", "crew", "task:quality_assurance_review", "component", 11.82, 20.951),
        S("a2", "qa", "agent:Support QA Specialist", "agent", 11.84, 20.948),
        S("l3", "a2", "llm:Support QA Specialist", "llm", 11.87, 20.9, {"m": draft}, "Hi Priya, " + LONG, usage={"input_tokens": 1500, "output_tokens": 310}),
    ]  # fmt: skip
    return T(tid, sp, passed)


def test_framework_spans_that_mirror_recorded_components_fold_into_them():
    g = SystemGraph.from_traces([_crew("a"), _crew("b", passed=False)])
    assert [n.id for n in g.ordered()] == [
        "crew:crew", "support", "support/llm:Senior Support Representative", "support/tool:search_docs",
        "qa", "qa/llm:Support QA Specialist",
    ]  # fmt: skip
    calls = {(s, d) for (s, d, k) in g.edges if k == "call"}
    assert calls == {
        ("crew:crew", "support"), ("crew:crew", "qa"), ("support", "support/llm:Senior Support Representative"),
        ("support", "support/tool:search_docs"), ("qa", "qa/llm:Support QA Specialist"),
    }  # fmt: skip
    data = {(s, d) for (s, d, k) in g.edges if k == "data"}
    assert ("support", "qa") in data  # the draft is the QA task's context
    assert ("support/tool:search_docs", "support/llm:Senior Support Representative") in data
    assert ("support/llm:Senior Support Representative", "qa") not in data  # the outer pair only
    assert g.nodes["support"].declared and not g.nodes["crew:crew"].declared
    assert g.nodes["support"].tokens == 2 * (920 + 2300)
    assert g.nodes["support"].pass_rate == 0.5


def test_a_recorded_root_inside_a_framework_span_takes_it_as_parent():
    sp = [
        S("r", None, "router", "component", 0.5, 1.5, {"q": 1}, "ok", observed=False),
        S("w", None, "workflow", "agent", 0.0, 3.0),
        S("n", "w", "node:other", "component", 2.0, 2.9),
    ]
    g = SystemGraph.from_traces([T("x", sp)])
    assert ("workflow", "router", "call") in g.edges and [n.id for n in g.roots()] == ["workflow"]


# -- stats -----------------------------------------------------------------------------------------------
def test_node_stats_pass_rate_errors_latency_tokens_cost_and_replay_fidelity():
    runs = []
    for i in range(10):
        sp = [
            S("a", None, "agent", "agent", 0, 10 + i, observed=False),
            S("l", "a", "model", "llm", 0, 1 + i, observed=False, usage={"input_tokens": 10, "output_tokens": 5}, cost_usd=0.01),
            S("t", "a", "lookup", "tool", 1, 2, observed=False, replay="hit" if i < 8 else "live", error="boom" if i == 0 else None),
        ]  # fmt: skip
        runs.append(T(f"r{i}", sp, passed=i % 2 == 0))
    runs.append(Trace("gone", "run", outcome={"unavailable": True}))  # never ran: left out
    g = SystemGraph.from_traces(runs)
    a, m, t = g.nodes["agent"], g.nodes["model"], g.nodes["lookup"]
    assert g.runs == 10 and g.scored == 10 and g.passed == 5
    assert a.pass_rate == 0.5 and t.error_rate == 0.1 and a.error_rate == 0
    assert m.latency_p50 == 5 and m.latency_p90 == 9
    assert m.tokens == 150 and a.tokens == 150 and round(m.cost_usd, 6) == 0.1
    assert t.fidelity == 0.8 and t.replay_misses == 2 and m.fidelity is None
    d = g.to_dict()["nodes"][2]
    assert d["id"] == "lookup" and d["replay"] == {"hits": 8, "misses": 2, "fidelity": 0.8}
    assert "replay: lookup served 80% of its replayed calls from the recording (2 ran live)" in g.render()


def test_the_data_scan_is_bounded():
    g = SystemGraph.from_traces([_pipeline("q")], data_budget=10)
    assert g.data_truncated == 1 and not [k for k in g.edges if k[2] == "data"]
    assert "the scan stopped at its bound in 1 runs" in g.render()


# -- joined in -------------------------------------------------------------------------------------------
def _blame() -> Blame:
    runs = [SwapRun(f"f{i}", f"c{i}", f"g{i}", comp, "stronger", "", fixed) for i in range(6)
            for comp, fixed in (("reviewer", 1.0 if i < 4 else 0.0), ("drafter", 1.0 if i == 5 else 0.0))]  # fmt: skip
    return Blame(["drafter", "reviewer"], [f"f{i}" for i in range(6)], runs)


def test_blame_parameters_failure_types_and_changes_attach_to_nodes(tmp_path):
    p = cs.project(tmp_path / ".fiden")
    traces = cs.record(p)
    g = SystemGraph.from_traces(traces)
    g.attach_blame(_blame())
    g.attach_project(p)
    g.attach_clusters(cluster_failures(traces))
    records = [
        {"kind": "optimize", "project": "crew:reviewer", "verdict": "ACCEPTED", "change": {"reviewer_prompt": "final only"},
         "delta": 0.3, "ci": [0.1, 0.5], "at": 1},
        {"kind": "optimize", "project": "crew", "verdict": "ACCEPTED", "change": {"drafter_model": "strong", "reviewer_model": "strong"}, "at": 2},
        {"kind": "optimize", "project": "crew", "verdict": "REJECTED", "change": {"drafter_model": "strong"}, "at": 3},
        {"kind": "optimize", "project": "other", "verdict": "ACCEPTED", "change": {"drafter_model": "strong"}, "at": 4},
        {"kind": "improve", "project": "crew", "at": 5, "steps": [
            {"node": "drafter", "verdict": "ACCEPTED", "change": {"drafter_model": "strong"}, "delta": 0.2},
            {"node": "reviewer", "verdict": "REJECTED", "change": {}}]},
    ]  # fmt: skip
    g.attach_changes(records, p)
    r, d = g.nodes["reviewer"], g.nodes["drafter"]
    assert r.blame["rate"] == round(4 / 6, 4) and r.blame["tried"] == 6 and len(r.blame["ci"]) == 2
    assert r.params == ["reviewer_model", "reviewer_prompt"] and r.fixable and d.params == ["drafter_model"]
    assert [c["params"] for c in r.changes] == [["reviewer_prompt"], ["reviewer_model"]]
    assert [c["scope"] for c in r.changes] == ["component", "end-to-end"]
    assert [(c["params"], c["source"]) for c in d.changes] == [
        (["drafter_model"], "optimize"),
        (["drafter_model"], "improve"),
    ]
    leaked = next(c for c in r.clusters if "notes leaked" in c["label"])
    assert leaked["runs"] == leaked["size"] > 0
    assert "41%" not in g.render() and "67% [" in g.render()  # the blame column
    assert "reviewer: reviewer_model, reviewer_prompt" in g.render()


def test_a_failure_type_about_a_node_is_marked():
    runs = [T(f"r{i}", [S("a", None, "agent", "agent", 0, 2, observed=False),
                        S("t", "a", "lookup", "tool", 0.5, 1, observed=False, error="KeyError: x")], passed=False)
            for i in range(3)]  # fmt: skip
    g = SystemGraph.from_traces(runs)
    g.attach_clusters(cluster_failures(runs))
    assert g.nodes["lookup"].clusters[0]["about"] == "signature"
    assert g.nodes["agent"].clusters[0]["about"] is None


# -- fingerprint, diff, exports ----------------------------------------------------------------------------
def test_fingerprint_is_the_topology_and_diff_says_what_moved():
    a = SystemGraph.from_traces([_pipeline(f"q{i}") for i in range(3)])
    a2 = SystemGraph.from_traces([_pipeline("other")])
    b = SystemGraph.from_traces([_pipeline(f"q{i}", with_check=True) for i in range(3)])
    assert a.fingerprint() == a2.fingerprint() != b.fingerprint()
    d = a.diff(b)
    assert d["nodes_added"] == ["check"] and d["nodes_removed"] == [] and not d["same_topology"]
    assert ["writer", "check", "call"] in d["edges_added"]
    text = render_diff(d)
    assert "+ node check" in text and "+ call edge writer → check" in text


def test_json_round_trip_and_mermaid():
    g = SystemGraph.from_traces([_crew("a"), _crew("b", passed=False)])
    g.attach_blame(Blame(["qa"], ["b"], [SwapRun("b", "b", "b", "qa", "stronger", "", 1.0)]))
    d = g.to_dict()
    back = SystemGraph.from_dict(json.loads(json.dumps(d)))
    assert back.fingerprint() == g.fingerprint() == d["fingerprint"]
    assert back.nodes["qa"].blame == g.nodes["qa"].blame and back.nodes["qa"].pass_rate == 0.5
    m = g.mermaid()
    assert m.startswith("flowchart TD")
    assert '["qa<br/><small>agent · 2 runs · pass 50% · blame 100%</small>"]' in m
    assert "-.->|data 2|" in m and "-->|2×|" in m


# -- the CLI ----------------------------------------------------------------------------------------------
def test_graph_cli_text_json_mermaid_and_diff(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    TraceStore(tmp_path / "a.jsonl").save_all([_pipeline(f"q{i}") for i in range(2)])
    TraceStore(tmp_path / "b.jsonl").save_all([_pipeline(f"q{i}", with_check=True) for i in range(2)])
    assert main(["graph", "a.jsonl"]) == 0
    out = capsys.readouterr().out
    assert "system graph over 2 runs" in out and "planner → writer" in out
    assert main(["graph", "a.jsonl", "--format", "json", "--out", "g.json"]) == 0
    saved = json.loads((tmp_path / "g.json").read_text())
    assert saved["fingerprint"] in capsys.readouterr().out
    assert main(["graph", "a.jsonl", "--format", "mermaid"]) == 0
    assert capsys.readouterr().out.startswith("flowchart TD")
    assert main(["graph", "--diff", "g.json", "b.jsonl"]) == 0  # a saved graph against a traces file
    out = capsys.readouterr().out
    assert "topology changed" in out and "+ node check" in out
    assert main(["graph", "--diff", "a.jsonl", "a.jsonl", "--format", "json"]) == 0
    assert json.loads(capsys.readouterr().out)["same_topology"] is True


def test_graph_cli_with_a_project_and_blame(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "proj.py").write_text(
        "import component_support as cs\nfrom pathlib import Path\nproject = cs.project(Path(__file__).parent / '.fiden')\n"
    )
    from fiden.blame import blame

    p = cs.project(tmp_path / ".fiden")
    traces = cs.record(p)
    TraceStore(tmp_path / "runs.jsonl").save_all(traces)
    train = {c.id for c in p.splits().train}
    stronger = {"drafter": {"drafter_model": "strong"}, "reviewer": {"reviewer_model": "strong"}}
    blame(p, [t for t in traces if t.case_id in train], stronger=stronger).save(tmp_path / "blame.json")
    assert (
        main(["graph", "runs.jsonl", "--project", "proj.py:project", "--blame", "blame.json", "--clusters"])
        == 0
    )
    out = capsys.readouterr().out
    assert "reviewer: reviewer_model, reviewer_prompt" in out
    assert "failure types about one component" in out
    assert "  reviewer: " in out and "labelled: notes leaked  [blame]" in out
    assert "drafter: " in out and "labelled: wrong answer  [blame]" in out


# -- the agent's own graph ids ----------------------------------------------------------------------
def test_openinference_graph_node_ids_name_the_nodes_and_their_parents():
    oi = lambda gid, parent=None, name=None: {  # noqa: E731
        "graph.node.id": gid, **({"graph.node.parent_id": parent} if parent else {}),
        **({"graph.node.name": name} if name else {}),
    }  # fmt: skip
    runs = [
        T(f"r{i}", [
            S("root", None, "LangGraph", "component", 0, 10),
            S("a", "root", "agent", "component", 1, 4, **oi("n1", name="research_2024")),
            S("a1", "a", "ChatOpenAI", "llm", 1.1, 2, **oi("n1")),  # nested in its own node: part of it
            S("a2", "a", "search", "tool", 2.1, 3),
            S("w", "root", "agent", "component", 5, 9, **oi("n2", parent="n1", name="writer")),
            S("w1", "w", "ChatOpenAI", "llm", 5.1, 8),
        ]) for i in range(3)
    ]  # fmt: skip
    g = SystemGraph.from_traces(runs)
    assert set(g.nodes) == {"LangGraph", "research_2024", "research_2024/ChatOpenAI", "research_2024/search",
                            "writer", "writer/ChatOpenAI"}  # fmt: skip
    calls = {(e.src, e.dst) for e in g.edges.values() if e.kind == "call"}
    # the writer hangs under the researcher, as the graph says, not under the LangGraph span
    assert ("research_2024", "writer") in calls and ("LangGraph", "writer") not in calls
    assert ("LangGraph", "research_2024") in calls
    assert g.nodes["research_2024/ChatOpenAI"].runs == 3 and g.nodes["writer/ChatOpenAI"].owner == "writer"


def test_langgraph_node_spans_are_units_their_model_calls_named_under_them():
    lg = {"source": "langchain"}
    runs = [
        T(f"r{i}", [
            S("g", None, "LangGraph", "agent", 0, 10, observed=False, **lg),
            S("n1", "g", "retrieve", "component", 1, 4, observed=False, node="retrieve", **lg),
            S("m1", "n1", "ChatAnthropic", "llm", 1.5, 3, observed=False, **lg),
            S("n2", "g", "generate", "component", 5, 9, observed=False, node="generate", **lg),
            S("m2", "n2", "ChatAnthropic", "llm", 5.5, 8, observed=False, **lg),
        ]) for i in range(2)
    ]  # fmt: skip
    g = SystemGraph.from_traces(runs)
    # without the node ids both model calls would be one global "ChatAnthropic" node
    assert set(g.nodes) == {
        "LangGraph",
        "retrieve",
        "retrieve/ChatAnthropic",
        "generate",
        "generate/ChatAnthropic",
    }
    assert g.nodes["retrieve/ChatAnthropic"].calls == 2 and g.nodes["generate"].owner is None


def test_spans_exported_children_first_at_the_same_instant_keep_their_nesting():
    """OpenTelemetry batches spans as they end, children first, and a fast call's spans share a start
    time: the graph still puts each call under its parent, the same way in every run. A GenAI
    `agent_step` span ("step 1") is a framework step: transparent."""

    def run(tid: str, order: list[int]) -> Trace:
        step = Span(f"{tid}-s", None, "step 1", "component", start=1.0, end=2.0,
                    attrs={"gen_ai.operation.name": "agent_step"})  # fmt: skip
        sub = Span(f"{tid}-a", f"{tid}-s", "planner", "agent", start=1.0, end=2.0)
        llm = Span(f"{tid}-l", f"{tid}-a", "chat gpt-5", "llm", start=1.0, end=1.5)
        tool = Span(f"{tid}-t", f"{tid}-a", "lookup", "tool", start=1.0, end=1.2)
        spans = [step, sub, llm, tool]
        return Trace(tid, "support", spans=[spans[i] for i in order], start=1.0, end=2.0)

    g = SystemGraph.from_traces([run("a", [0, 1, 2, 3]), run("b", [3, 2, 1, 0]), run("c", [2, 0, 3, 1])])
    assert [n.id for n in g.roots()] == ["planner"]  # not the step, and no orphaned top-level calls
    assert all(n.runs == 3 for n in g.nodes.values())
    calls = {(s, d) for (s, d, k) in g.edges if k == "call"}
    assert {d for (s, d) in calls if s == "planner"} == {n for n in g.nodes if n != "planner"}


def test_with_only_crashes_known_a_run_passes_unless_it_crashed(capsys):
    """Traces with no verdict but some crashes (an @fd.agent that raised): the graph's pass rates
    count the runs that did not crash as passing, as fiden start does, not 0% of the crashes."""
    import fiden as fd
    from fiden.graph import graph_of
    from fiden.tracing import recorder

    @fd.tool
    def lookup(n: int) -> int:
        if n % 2:
            raise KeyError(f"order {n} not found")
        return n

    traces = []
    for n in range(4):
        with recorder.trace("answer", {"n": n}) as t:
            try:
                lookup(n)
            except KeyError as exc:
                t.error = f"KeyError: {exc}"
        traces.append(t)
    g = graph_of(traces)
    assert g.crash_only and (g.passed, g.scored) == (2, 4)
    assert "2/4 did not crash (no verdicts recorded)" in g.render()
    assert all(n.pass_rate == 0.5 for n in g.nodes.values())
    traces[0].outcome["passed"] = True  # one verdict: the usual counting
    assert not graph_of(traces).crash_only
