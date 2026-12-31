"""The LangGraph integration: node spans, recorded tool I/O, per-node tests forked from a checkpoint
(and the upstream-replay fallback), the --component machinery on top, and `fiden init
--from-langgraph`. A scripted model and a counted tool; no real model calls."""

from __future__ import annotations

import asyncio
import itertools
import json
import operator
from pathlib import Path
from typing import Annotated, TypedDict

import pytest

pytest.importorskip("langgraph.prebuilt")

import langgraph_support as lgs
from langchain_core.messages import AIMessage
from langchain_core.tools import tool
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.config import get_config
from langgraph.graph import END, START, StateGraph
from langgraph.prebuilt import InjectedState

import fiden as fd
from fiden.integrations import langgraph as fl
from fiden.tracing.codec import decode, plain
from fiden.tracing.recorder import Cassette, Swap, component_spans


@pytest.fixture(autouse=True)
def _counts():
    lgs.reset()
    yield
    lgs.reset()


def _record(graph, question="add 2 and 3, then 10"):
    with fd.trace("run", {"question": question}, case_id="c1") as t:
        out = graph.invoke(lgs.ask(question))
        fd.tracing.set_output(t, fl.final_text(out))
    return t, out


def _nodes(t):
    return [s for s in t.spans if s.attrs.get("source") == "langgraph" and s.kind == "component"]


def _output_messages(span):
    return [m.content for m in decode(span.output)["messages"]]


def _sqlite_saver_class():
    """SqliteSaver from langgraph-checkpoint-sqlite, when it is installed (fiden's dev environment does
    not pin it: it pulls in sqlite-vec). The durable checkpointer below covers the same path always."""
    try:
        from langgraph.checkpoint.sqlite import SqliteSaver
    except ImportError:
        pytest.skip("langgraph-checkpoint-sqlite is not installed (the file checkpointer case covers this)")
    return SqliteSaver


def _file_saver(directory: Path) -> InMemorySaver:
    """A checkpointer that keeps its checkpoints in files, from langgraph-checkpoint itself: the
    in-memory saver over its `PersistentDict`s, read back when they exist. Written out when closed,
    so a saver made later (another process) forks from what this one saved."""
    from langgraph.checkpoint.memory import PersistentDict

    directory.mkdir(parents=True, exist_ok=True)
    n = itertools.count()

    def factory(*args):
        d = PersistentDict(*args, filename=str(directory / f"part-{next(n)}.pickle"))
        if Path(d.filename).exists():
            d.load()
        return d

    return InMemorySaver(factory=factory)


# -- instrumentation ---------------------------------------------------------------------------------
def test_each_node_is_a_component_span_with_its_tools_and_model_calls_under_it():
    g = fl.instrument(lgs.graph)
    t, out = _record(g)
    assert out["messages"][-1].content == "Summary: 15"
    root = next(s for s in t.spans if plain(s.attrs.get("role")) == "graph")
    assert root.kind == "agent" and root.name == "LangGraph" and root.parent_id is None
    assert plain(root.output)["messages"][-1]["content"] == "Summary: 15"
    nodes = _nodes(t)
    assert [s.name for s in nodes] == ["agent", "tools", "agent", "tools", "agent", "summarize"]
    assert all(s.parent_id == root.span_id for s in nodes)
    assert [plain(s.attrs["step"]) for s in nodes] == [1, 2, 3, 4, 5, 6]
    resume = plain(nodes[2].attrs["resume"])
    assert resume["thread_id"] == plain(root.attrs["thread_id"]) and resume["checkpoint_id"]
    assert resume["checkpoint_ns"] == ""
    # node inputs are the state without LangGraph's random message ids, so a replay can match them
    assert plain(nodes[0].inputs) == {
        "state": {"messages": [{"role": "human", "content": "add 2 and 3, then 10"}]}
    }
    tools = [s for s in t.spans if s.kind == "tool"]
    assert [(plain(s.inputs), plain(s.output)["content"]) for s in tools] == [
        ({"a": 2, "b": 3}, "5"),
        ({"a": 5, "b": 10}, "15"),
    ]
    assert all(s.attrs["replayable"] and not s.attrs.get("observed") for s in tools)
    assert [s.parent_id for s in tools] == [nodes[1].span_id, nodes[3].span_id]
    llms = [s for s in t.spans if s.kind == "llm"]
    assert len(llms) == 4 and all(s.name == "scripted:small" and s.attrs["observed"] for s in llms)
    assert [s.parent_id for s in llms] == [nodes[i].span_id for i in (0, 2, 4, 5)]
    assert plain(llms[0].usage)["input_tokens"] == 10
    assert component_spans(t, "agent") == [nodes[0], nodes[2], nodes[4]]


def test_outside_a_trace_the_graph_runs_untouched_and_the_original_is_not_changed():
    g = fl.instrument(lgs.graph)
    assert g.invoke(lgs.ask("q"))["messages"][-1].content == "Summary: 15"
    assert isinstance(g, type(lgs.graph)) and g.nodes["agent"].bound is not lgs.graph.nodes["agent"].bound
    with fd.trace("run") as t:
        lgs.graph.invoke(lgs.ask("q"))  # the graph instrument() copied: no spans
    assert t.spans == []


def test_production_mode_records_each_invocation_as_a_trace(tmp_path):
    store = tmp_path / "prod.jsonl"
    fd.configure(str(store))
    try:
        fl.instrument(lgs.graph).invoke(lgs.ask("q"))
    finally:
        fd.configure(None)
    (t,) = fd.TraceStore(str(store)).load()
    assert [s.name for s in _nodes(t)][-1] == "summarize" and plain(t.output)["messages"][-1][
        "content"
    ] == "Summary: 15"


# -- per-node tests forked from a checkpoint --------------------------------------------------------
def test_a_node_test_forks_from_the_checkpoint_before_the_node_and_matches_the_full_run():
    g = fl.instrument(lgs.graph, checkpointer=InMemorySaver())
    t, _ = _record(g)
    full_calls, full_tools = len(lgs.CALLS), len(lgs.TOOL_RUNS)
    assert (full_calls, full_tools) == (4, 2)
    lgs.reset()

    # the second agent call (it asks for add(5, 10)); the tool after it is answered from the cassette
    with fd.trace("run", {"question": "x"}, cassette=Cassette.upstream(t, "agent", call=1)) as again:
        out = g.invoke(lgs.ask("add 2 and 3, then 10"))
    assert out["messages"][-1].content == "Summary: 15"
    assert len(lgs.CALLS) == 3 and lgs.TOOL_RUNS == []  # agent x2 and summarize; agent #1 never ran
    root = next(s for s in again.spans if plain(s.attrs.get("role")) == "graph")
    assert plain(root.attrs["fork"]) == "checkpoint"
    nodes = _nodes(again)
    assert [(s.name, s.replay) for s in nodes] == [
        ("agent", "hit"),  # copied from the recorded run, never re-run
        ("tools", "hit"),
        ("agent", None),  # the node under test: live, from the checkpoint before it
        ("tools", None),
        ("agent", None),
        ("summarize", None),
    ]
    assert all(s.attrs.get("replayed") for s in again.spans if s.parent_id == nodes[0].span_id)
    assert _output_messages(nodes[2]) == _output_messages(_nodes(t)[2]) == [""]
    assert decode(nodes[2].output)["messages"][0].tool_calls[0]["args"] == {"a": 5, "b": 10}
    tool = next(s for s in again.spans if s.kind == "tool" and s.parent_id == nodes[3].span_id)
    assert tool.replay == "hit"  # downstream tool call matched the recording
    call_id = decode(nodes[2].output)["messages"][0].tool_calls[0]["id"]
    result = next(m for m in out["messages"] if m.type == "tool" and m.content == "15")
    assert result.tool_call_id == call_id  # the recorded result answers the new call
    assert again.meta["replay"]["misses"] == 0
    # the component judge's view: the k-th call in the new trace is the call under test
    assert component_spans(again, "agent")[1] is nodes[2]


def test_downstream_false_stops_after_the_node():
    g = fl.instrument(lgs.graph, checkpointer=InMemorySaver(), downstream=False)
    t, _ = _record(g)
    lgs.reset()
    with fd.trace("run", cassette=Cassette.upstream(t, "agent", call=2)) as again:
        g.invoke(lgs.ask("add 2 and 3, then 10"))
    assert len(lgs.CALLS) == 1
    assert [(s.name, s.replay) for s in _nodes(again)][-1] == ("agent", None)
    assert _output_messages(_nodes(again)[-1]) == _output_messages(_nodes(t)[4]) == ["The answer is 15."]


@pytest.mark.parametrize("store", ["file", "sqlite"])
def test_forks_work_across_processes_with_a_durable_checkpointer(tmp_path, store):
    import sqlite3

    if store == "sqlite":
        saver_cls = _sqlite_saver_class()
        db = tmp_path / "checkpoints.sqlite"
        saver = lambda: saver_cls(sqlite3.connect(db, check_same_thread=False))  # noqa: E731
    else:
        saver = lambda: _file_saver(tmp_path / "checkpoints")  # noqa: E731
    first = saver()
    t, _ = _record(fl.instrument(lgs.graph, checkpointer=first))
    if store == "file":
        first.__exit__(None, None, None)  # written out, and gone from memory: only the files remain
    recorded = fd.TraceStore(str(tmp_path / "runs.jsonl"))
    recorded.save(t)
    (t,) = recorded.load()  # as a later `fiden optimize` reads it
    lgs.reset()
    fresh = fl.instrument(lgs.build_graph(), checkpointer=saver())
    with fd.trace("run", cassette=Cassette.upstream(t, "summarize")) as again:
        out = fresh.invoke(lgs.ask("add 2 and 3, then 10"))
    assert out["messages"][-1].content == "Summary: 15" and len(lgs.CALLS) == 1
    assert plain(next(s for s in again.spans if s.kind == "agent").attrs["fork"]) == "checkpoint"


def test_checkpointer_helper_is_sqlite_when_available(tmp_path, capsys):
    try:
        import langgraph.checkpoint.sqlite  # noqa: F401

        sqlite = True
    except ImportError:
        sqlite = False
    saver = fl.checkpointer(tmp_path / "a" / "cp.sqlite")
    assert fl.checkpointer(tmp_path / "a" / "cp.sqlite") is saver  # one per path per process
    if sqlite:
        assert type(saver).__name__ == "SqliteSaver"
    else:  # in memory, and said so: forks then work only within one process
        assert isinstance(saver, InMemorySaver)
        assert "langgraph-checkpoint-sqlite is not installed" in capsys.readouterr().err


def test_without_the_checkpoint_the_test_falls_back_to_upstream_replay():
    t, _ = _record(fl.instrument(lgs.graph, checkpointer=InMemorySaver()))
    lgs.reset()
    other = fl.instrument(lgs.graph, checkpointer=InMemorySaver())  # another process: checkpoint gone
    with fd.trace("run", cassette=Cassette.upstream(t, "agent", call=2)) as again:
        out = other.invoke(lgs.ask("add 2 and 3, then 10"))
    assert out["messages"][-1].content == "Summary: 15"
    root = next(s for s in again.spans if plain(s.attrs.get("role")) == "graph")
    assert "upstream replayed" in plain(root.attrs["fork"]) and "not in this graph's" in plain(
        root.attrs["fork"]
    )
    assert [(s.name, s.replay) for s in _nodes(again)] == [
        ("agent", "hit"),  # replayed by name and exact input state
        ("tools", "hit"),
        ("agent", "hit"),
        ("tools", "hit"),
        ("agent", None),
        ("summarize", None),
    ]
    assert len(lgs.CALLS) == 2 and lgs.TOOL_RUNS == []
    assert _output_messages(_nodes(again)[4]) == _output_messages(_nodes(t)[4])
    assert again.meta["replay"]["misses"] == 0


def test_a_recorded_call_without_a_checkpoint_replays_upstream():
    g = fl.instrument(lgs.graph)  # no checkpointer of its own: instrument() adds an in-memory saver
    t, _ = _record(g)
    assert all(plain(s.attrs["resume"])["checkpoint_id"] for s in _nodes(t))
    for s in _nodes(t):  # as a run recorded by a graph with no checkpointer would be
        s.attrs["resume"] = {**plain(s.attrs["resume"]), "checkpoint_id": None}
    with fd.trace("run", cassette=Cassette.upstream(t, "summarize")) as again:
        g.invoke(lgs.ask("add 2 and 3, then 10"))
    root = next(s for s in again.spans if plain(s.attrs.get("role")) == "graph")
    assert "no checkpoint" in plain(root.attrs["fork"])


def test_a_swapped_node_output_comes_in_at_the_fork():
    g = fl.instrument(lgs.graph, checkpointer=InMemorySaver())
    t, _ = _record(g)
    lgs.reset()
    good = {"messages": [AIMessage("The answer is 99.")]}
    cas = Cassette.upstream(t, "agent", call=2).with_swap("agent", Swap.of([good]))
    with fd.trace("run", cassette=cas) as again:
        out = g.invoke(lgs.ask("add 2 and 3, then 10"))
    assert out["messages"][-1].content == "Summary: 99"
    assert len(lgs.CALLS) == 1  # only summarize ran
    assert [s.replay for s in _nodes(again)][-2:] == ["swap", None]


def test_async_runs_fork_too():
    g = fl.instrument(lgs.graph, checkpointer=InMemorySaver())

    async def go(cassette=None):
        with fd.trace("run", cassette=cassette) as t:
            out = await g.ainvoke(lgs.ask("add 2 and 3, then 10"))
        return t, out

    t, out = asyncio.run(go())
    assert out["messages"][-1].content == "Summary: 15"
    assert [s.name for s in _nodes(t)] == ["agent", "tools", "agent", "tools", "agent", "summarize"]
    assert len([s for s in t.spans if s.kind == "tool"]) == 2
    lgs.reset()
    again, out = asyncio.run(go(Cassette.upstream(t, "agent", call=1)))
    assert out["messages"][-1].content == "Summary: 15" and len(lgs.CALLS) == 3 and lgs.TOOL_RUNS == []
    assert plain(next(s for s in again.spans if s.kind == "agent").attrs["fork"]) == "checkpoint"


# -- tools ---------------------------------------------------------------------------------------------
def test_a_tool_that_reads_the_state_is_recorded_but_runs_live():
    @tool
    def count(n: int, state: Annotated[dict, InjectedState]) -> int:
        """Count the messages, plus n."""
        lgs.TOOL_RUNS.append((n, 0))
        return n + len(state["messages"])

    script = [AIMessage("", tool_calls=[{"name": "count", "args": {"n": 1}, "id": "k1"}]), AIMessage("done")]

    def agent(state):
        return {"messages": [script[sum(1 for m in state["messages"] if m.type == "ai")]]}

    from langgraph.prebuilt import ToolNode

    sg = StateGraph(lgs.State)
    sg.add_node("agent", agent)
    sg.add_node("tools", ToolNode([count]))
    sg.add_edge(START, "agent")
    sg.add_conditional_edges("agent", lambda s: "tools" if s["messages"][-1].tool_calls else END)
    sg.add_edge("tools", "agent")
    g = fl.instrument(sg.compile())
    t, _ = _record(g)
    (span,) = [s for s in t.spans if s.kind == "tool"]
    assert span.attrs["replayable"] is False and "runs live" in plain(span.attrs["live"])
    assert plain(span.inputs) == {"n": 1}
    lgs.reset()
    with fd.trace("run", cassette=Cassette.from_trace(t)):
        g.invoke(lgs.ask("q"))
    assert lgs.TOOL_RUNS == [(1, 0)]
    opted = fl.instrument(sg.compile(), replay_tools={"count"})  # recorded as replayable from the start
    t, _ = _record(opted)
    lgs.reset()
    with fd.trace("run", cassette=Cassette.from_trace(t)):
        opted.invoke(lgs.ask("q"))
    assert lgs.TOOL_RUNS == []


# -- subgraphs -----------------------------------------------------------------------------------------
def _parent(sub):
    g = StateGraph(lgs.State)
    g.add_node("prep", lambda s: {"messages": [AIMessage("prepped")]})
    g.add_node("inner", sub)
    g.add_edge(START, "prep")
    g.add_edge("prep", "inner")
    g.add_edge("inner", END)
    return g


def test_a_subgraph_is_one_opaque_node():
    t, out = _record(fl.instrument(_parent(lgs.build_graph()).compile()))
    assert out["messages"][-1].content == "Summary: 15"
    assert [s.name for s in _nodes(t)] == ["prep", "inner"]
    assert len([s for s in t.spans if s.kind == "llm"]) == 4  # its model calls still show, under it


def test_a_subgraph_with_its_own_checkpointer_gets_spans_and_forks_for_its_nodes():
    sub = lgs.build_graph(checkpointer=True)
    g = fl.instrument(_parent(sub).compile(), checkpointer=InMemorySaver())
    t, _ = _record(g)
    names = [s.name for s in _nodes(t)]
    assert names == ["prep", "inner", "inner/agent", "inner/tools", "inner/agent", "inner/tools", "inner/agent",
                     "inner/summarize"]  # fmt: skip
    inner = next(s for s in _nodes(t) if s.name == "inner/summarize")
    assert plain(inner.attrs["resume"])["checkpoint_ns"] == "inner"  # its own namespace in the thread
    lgs.reset()
    with fd.trace("run", cassette=Cassette.upstream(t, "inner/summarize")) as again:
        out = g.invoke(lgs.ask("add 2 and 3, then 10"))
    assert out["messages"][-1].content == "Summary: 15" and len(lgs.CALLS) == 1 and lgs.TOOL_RUNS == []
    root = next(s for s in again.spans if plain(s.attrs.get("role")) == "graph")
    assert plain(root.attrs["fork"]) == "checkpoint"
    by_id = {s.span_id: s for s in again.spans}
    assert [(s.name, s.replay, by_id[s.parent_id].name) for s in _nodes(again)] == [
        ("prep", "hit", "LangGraph"),
        ("inner", None, "LangGraph"),  # runs again: its subgraph resumes from its own checkpoint
        ("inner/agent", "hit", "inner"),
        ("inner/tools", "hit", "inner"),
        ("inner/agent", "hit", "inner"),
        ("inner/tools", "hit", "inner"),
        ("inner/agent", "hit", "inner"),
        ("inner/summarize", None, "inner"),
    ]


# -- the --component machinery -------------------------------------------------------------------------
def _project(tmp_path, cases):
    base = {k.param: k.base for k in fl.knobs(lgs.graph)}
    saver = InMemorySaver()

    def build(config):
        g = fl.instrument(fl.configure(lgs.graph, config, models=_models), checkpointer=saver)
        return lambda question: fl.final_text(g.invoke(lgs.ask(question)))

    def score(case, output, trace=None):
        ok = output == case.expected
        return fd.Score(float(ok), ok, labels={} if ok else {"failure": "wrong sum"})

    space = fd.SearchSpace(
        [
            fd.Param(
                "summarize_model", ["scripted:small", "scripted:strong"], model=True, component="summarize"
            ),
            fd.Param("agent_prompt", text=True, component="agent"),
        ]  # fmt: skip
    )
    return fd.Project("adder", build, base, cases, score, space, workdir=str(tmp_path / ".fiden"))


def _models(spec):
    return lgs.Scripted(label=spec)


def test_blame_and_component_suites_fork_automatically(tmp_path):
    cases = [fd.Case(f"c{i}", {"question": q}, "Summary: 15") for i, q in enumerate(["add", "add badly"])]
    p = _project(tmp_path, cases)
    run = fd.evaluate(p.build, p.base_config, cases, p.scorer)
    assert [t.passed for t in run.traces] == [True, False]
    lgs.reset()
    from fiden.blame import blame

    result = blame(p, run.traces, components=["summarize"], stronger={"summarize": {"summarize_model": "scripted:strong"}},
                   sources=("stronger",), cache=False)  # fmt: skip
    assert result.rates()["summarize"].rate == 1.0
    assert len(lgs.CALLS) == 1 and lgs.TOOL_RUNS == []  # one forked summarize call, nothing upstream
    from fiden.components import component_suite

    suite = component_suite(p, "agent", run.traces, p.scorer)
    lgs.reset()
    again = fd.evaluate(p.build, p.base_config, suite.cases, p.scorer, cassettes=suite.cassettes)
    forks = [
        plain(s.attrs.get("fork"))
        for t in again.traces
        for s in t.spans
        if plain(s.attrs.get("role")) == "graph"
    ]
    assert forks == ["checkpoint"] * 6  # 3 agent calls in each of 2 runs
    assert len(lgs.CALLS) == sum(4 - k for k in range(3)) * 2 and lgs.TOOL_RUNS == []


# -- prompts and models as params ----------------------------------------------------------------------
def test_knobs_find_node_prompts_and_models_and_configure_swaps_them():
    found = {k.param: k for k in fl.knobs(lgs.graph)}
    assert set(found) == {"agent_prompt", "agent_model", "summarize_prompt", "summarize_model"}
    assert found["agent_prompt"].base == lgs.AGENT_PROMPT and found["agent_prompt"].where == "global"
    assert found["summarize_model"].base == "scripted:small"
    g = fl.configure(lgs.graph, {"summarize_prompt": "Summarize the answer tersely.",
                                 "summarize_model": "scripted:strong"},
                     models=_models)  # fmt: skip
    g.invoke(lgs.ask("add badly"))
    assert lgs.CALLS[-1][0].content == "Summarize the answer tersely."
    assert g.invoke(lgs.ask("add badly"))["messages"][-1].content == "Summary: 15"  # the strong model
    assert lgs.CALLS[0][0].content == lgs.AGENT_PROMPT  # the agent node is unchanged
    assert lgs.graph.invoke(lgs.ask("add badly"))["messages"][-1].content == "Summary: 14"  # original intact
    assert fl.configure(lgs.graph, {"agent_prompt": lgs.AGENT_PROMPT}) is lgs.graph


def test_knobs_read_create_agent_closures():
    from langchain.agents import create_agent

    g = create_agent(lgs.Scripted(), [lgs.add], system_prompt="Be terse.")
    found = {k.param: k for k in fl.knobs(g)}
    assert found["model_prompt"].base == "Be terse." and found["model_prompt"].where == "closure"
    assert found["model_model"].base == "scripted:small"
    changed = fl.configure(g, {"model_prompt": "Be kind."}, models=_models)
    changed.invoke(lgs.ask("add"))
    assert lgs.CALLS[0][0].content == "Be kind."


# -- fiden init --from-langgraph -----------------------------------------------------------------------
def test_init_from_langgraph_writes_a_project_that_loads_and_records_tools(tmp_path, monkeypatch):
    from fiden.cli import main
    from fiden.project import load_project

    monkeypatch.chdir(tmp_path)
    (tmp_path / "myagent.py").write_text(
        "from langgraph_support import build_graph\n\ngraph = build_graph()\n"
    )
    assert main(["init", "--from-langgraph", "myagent:graph", "--name", "adder"]) == 0
    for name in ("fiden_project.py", "agent_config.json", "BEHAVIOR.md", "fiden.toml"):
        assert (tmp_path / name).exists(), name
    config = json.loads((tmp_path / "agent_config.json").read_text())
    assert config["agent_prompt"] == lgs.AGENT_PROMPT and config["summarize_model"] == "scripted:small"
    behavior = (tmp_path / "BEHAVIOR.md").read_text()
    assert "Nodes: agent, tools, summarize" in behavior and "add: Add two integers" in behavior
    project = load_project("fiden_project.py:project")
    params = {p.name: p for p in project.space.params}
    assert params["agent_prompt"].component == "agent" and params["summarize_model"].model
    with fd.trace("run") as t:
        assert project.build(project.base_config)("add") == "Summary: 15"
    assert [s.name for s in _nodes(t)][-1] == "summarize"
    assert all(s.attrs["replayable"] for s in t.spans if s.kind == "tool")
    with pytest.raises(SystemExit, match="already exists"):  # no overwrite without --force (exit 64)
        main(["init", "--from-langgraph", "myagent:graph"])


def test_init_from_langgraph_explains_a_bad_spec(tmp_path, monkeypatch):
    from fiden.cli import main

    monkeypatch.chdir(tmp_path)
    (tmp_path / "notagraph.py").write_text("graph = 3\n")
    with pytest.raises(SystemExit, match="not a compiled LangGraph graph"):
        main(["init", "--from-langgraph", "notagraph:graph"])


def test_instrumenting_twice_wraps_the_original_once():
    g = fl.instrument(fl.instrument(lgs.graph), name="adder")
    t, _ = _record(g)
    assert [s.name for s in _nodes(t)].count("agent") == 3
    assert next(s for s in t.spans if s.kind == "agent").name == "adder"


def test_init_from_langgraph_on_a_graph_without_messages(tmp_path, monkeypatch):
    from fiden.cli import main
    from fiden.project import load_project

    monkeypatch.chdir(tmp_path)
    (tmp_path / "counter.py").write_text(
        "from typing import TypedDict\n"
        "from langgraph.graph import END, START, StateGraph\n\n\n"
        "class S(TypedDict):\n    n: int\n\n\n"
        "g = StateGraph(S)\n"
        "g.add_node('double', lambda s: {'n': s['n'] * 2})\n"
        "g.add_edge(START, 'double')\n"
        "g.add_edge('double', END)\n"
        "graph = g.compile()\n"
    )
    assert main(["init", "--from-langgraph", "counter:graph"]) == 0
    project = load_project("fiden_project.py:project")
    assert [p.name for p in project.space.params] == ["unused"]
    with fd.trace("run") as t:
        assert project.build(project.base_config)(n=4) == {"n": 8}
    assert [s.name for s in _nodes(t)] == ["double"]


def test_a_replayed_node_makes_the_channel_writes_it_made_directly_again():
    """deepagents' state backend writes files through CONFIG_KEY_SEND, not the node's return value."""

    class S(TypedDict):
        messages: Annotated[list, lgs.add_messages]
        notes: Annotated[list, operator.add]

    runs = []

    def write(state):
        runs.append("write")
        get_config()["configurable"]["__pregel_send"]([("notes", ["written aside"])])
        return {"messages": [AIMessage("wrote")]}

    def read(state):
        return {"messages": [AIMessage(f"notes: {state['notes']}")]}

    sg = StateGraph(S)
    sg.add_node("write", write)
    sg.add_node("read", read)
    sg.add_edge(START, "write")
    sg.add_edge("write", "read")
    sg.add_edge("read", END)
    t, out = _record(fl.instrument(sg.compile()))
    assert out["notes"] == ["written aside"]
    (writes,) = [s for s in t.spans if s.name == fl.WRITES]
    assert plain(writes.output) == [["notes", ["written aside"]]]
    with fd.trace("run", cassette=Cassette.upstream(t, "read")) as again:  # a fresh saver: upstream replay
        out = fl.instrument(sg.compile()).invoke(lgs.ask("add 2 and 3, then 10"))
    assert runs == ["write"] and out["notes"] == ["written aside"]
    assert out["messages"][-1].content == "notes: ['written aside']"
    assert again.meta["replay"]["misses"] == 0
