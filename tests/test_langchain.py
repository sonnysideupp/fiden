"""The LangChain/LangGraph integration: a real LangGraph ReAct agent, traced with no edits to it."""

import pytest

pytest.importorskip("langchain.agents")

from langchain.agents import create_agent
from langchain.agents.middleware import wrap_tool_call
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import tool

import proofloop as pl
from proofloop.integrations.langchain import (
    PromptedToolChat,
    ProofloopTracer,
    parse_tool_calls,
    to_plain,
)
from proofloop.llm import ScriptedChat


@tool
def get_order(order_id: str) -> str:
    """Look up an order by id."""
    if order_id == "#missing":
        raise ValueError("no such order")
    return f"order {order_id}: 2 items, delivered"


def _agent(replies):
    chat = ScriptedChat(replies)
    return (
        create_agent(
            PromptedToolChat(chat=chat),
            [get_order],
            system_prompt="You help customers.",
            middleware=[_errors],
        ),
        chat,
    )


@wrap_tool_call
def _errors(request, handler):
    """Hand tool errors back to the model, as most production agents do."""
    try:
        return handler(request)
    except ValueError as exc:
        return ToolMessage(f"Error: {exc}", tool_call_id=request.tool_call["id"], status="error")


def test_langgraph_run_becomes_nested_spans():
    graph, chat = _agent(
        [
            'Let me check.\n<tool_call>{"name": "get_order", "arguments": {"order_id": "#W1"}}</tool_call>',
            "Your order #W1 was delivered.",
        ]
    )

    @pl.agent(name="support")
    def support(question):
        out = graph.invoke({"messages": [HumanMessage(question)]}, config={"callbacks": [ProofloopTracer()]})
        return out["messages"][-1].content

    with pl.trace("run", "where is #W1?", case_id="c1") as t:
        answer = support("where is #W1?")

    assert answer == "Your order #W1 was delivered."
    by_name = {s.name: s for s in t.spans}
    outer = by_name["support"]
    graph_span = by_name["LangGraph"]
    assert graph_span.kind == "agent" and graph_span.parent_id == outer.span_id

    llm = [s for s in t.spans if s.kind == "llm"]
    tools = [s for s in t.spans if s.kind == "tool"]
    assert len(llm) == 2 and len(tools) == 1
    nodes = {s.span_id: s.name for s in t.spans if s.kind == "component"}
    assert nodes[llm[0].parent_id] == "model" and nodes[tools[0].parent_id] == "tools"
    assert all(nodes.get(s.parent_id) or s.parent_id == graph_span.span_id for s in llm + tools)

    first = pl.tracing.decode(llm[0].inputs)
    assert first["messages"][0]["role"] == "system" and first["tools"] == ["get_order"]
    assert pl.tracing.decode(llm[0].output)["tool_calls"][0]["args"] == {"order_id": "#W1"}
    assert tools[0].name == "get_order"
    assert pl.tracing.decode(tools[0].inputs) == {"order_id": "#W1"}
    assert "delivered" in pl.tracing.decode(tools[0].output)
    assert all(
        s.end >= s.start > 0 and s.attrs["replayable"] is False for s in t.spans if s.attrs.get("source")
    )

    # the model saw the tool schema and, on the second call, the tool result
    assert '"name":"get_order"' in chat.calls[0][0]["content"]
    assert '<tool_result name="get_order">' in chat.calls[1][-1]["content"]

    # the trace survives storage round trip
    back = pl.tracing.Trace.from_dict(t.to_dict())
    assert [s.name for s in back.spans] == [s.name for s in t.spans]


def test_tool_error_is_recorded_on_the_span():
    graph, _ = _agent(
        [
            '<tool_call>{"name": "get_order", "arguments": {"order_id": "#missing"}}</tool_call>',
            "I could not find that order.",
        ]
    )
    with pl.trace("run") as t:
        graph.invoke({"messages": [HumanMessage("find #missing")]}, config={"callbacks": [ProofloopTracer()]})
    (span,) = [s for s in t.spans if s.kind == "tool"]
    assert span.error and "no such order" in span.error


def test_tracer_needs_a_trace():
    with pytest.raises(RuntimeError, match="needs a trace"):
        ProofloopTracer()


def test_parse_tool_calls():
    text, calls, bad = parse_tool_calls(
        'Checking both.\n<tool_call>{"name": "a", "arguments": {"x": 1}}</tool_call>\n'
        '<tool_call>{"name": "b"}</tool_call><tool_call>{not json}</tool_call>'
    )
    assert text == "Checking both."
    assert [(c["name"], c["args"]) for c in calls] == [("a", {"x": 1}), ("b", {})]
    assert len(bad) == 1 and bad[0]["args"] == "{not json}"
    assert parse_tool_calls("plain answer") == ("plain answer", [], [])


def test_to_plain_merges_roles_and_writes_tool_traffic():
    msgs = [
        SystemMessage("sys"),
        HumanMessage("hi"),
        AIMessage("", tool_calls=[{"name": "a", "args": {"x": 1}, "id": "1"}]),
        ToolMessage("result", tool_call_id="1", name="a"),
        HumanMessage("and?"),
    ]
    out = to_plain(msgs, [{"type": "function", "function": {"name": "a", "parameters": {}}}])
    assert [m["role"] for m in out] == ["system", "user", "assistant", "user"]
    assert "# Tools" in out[0]["content"] and '"name":"a"' in out[0]["content"]
    assert out[2]["content"] == '<tool_call>{"name": "a", "arguments": {"x": 1}}</tool_call>'
    assert out[3]["content"].startswith('<tool_result name="a">') and out[3]["content"].endswith("and?")
