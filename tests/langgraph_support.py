"""A tiny scripted LangGraph agent: agent -> tools -> agent (a loop) -> summarize, with one tool.

The model is scripted and deterministic in the messages it sees: it adds 2 + 3 with the tool, then
adds 10 to the result, then answers, and the summarize node restates the answer in one line. On a
question containing "badly", a model that is not "scripted:strong" summarizes it wrong (off by one),
so blame has a failure to find. Every model call and tool run is counted."""

from __future__ import annotations

from typing import Annotated, TypedDict

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.tools import tool
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode

CALLS: list[list] = []  # the messages of every model call that ran
TOOL_RUNS: list[tuple[int, int]] = []  # every time the add tool really ran


def reset() -> None:
    CALLS.clear()
    TOOL_RUNS.clear()


class Scripted(BaseChatModel):
    label: str = "scripted:small"

    @property
    def _llm_type(self) -> str:
        return "scripted"

    def _get_ls_params(self, stop=None, **kwargs):
        params = super()._get_ls_params(stop=stop, **kwargs)
        params["ls_model_name"] = self.label
        return params

    def bind_tools(self, tools, **kwargs):
        return self

    def _generate(self, messages, stop=None, run_manager=None, **kwargs) -> ChatResult:
        CALLS.append(messages)
        system = messages[0].content if isinstance(messages[0], SystemMessage) else ""
        question = next((m.content for m in messages if isinstance(m, HumanMessage)), "")
        results = [m for m in messages if isinstance(m, ToolMessage)]
        n = len(CALLS)
        if "Summarize" in system:
            answer = messages[-1].content.rsplit(" ", 1)[-1].rstrip(".")
            if "badly" in question and self.label != "scripted:strong":
                answer = str(int(answer) - 1)
            msg = AIMessage(f"Summary: {answer}")
        elif not results:
            msg = AIMessage("", tool_calls=[{"name": "add", "args": {"a": 2, "b": 3}, "id": f"call-{n}"}])
        elif len(results) == 1:
            args = {"a": int(results[0].content), "b": 10}
            msg = AIMessage("", tool_calls=[{"name": "add", "args": args, "id": f"call-{n}"}])
        else:
            msg = AIMessage(f"The answer is {results[-1].content}.")
        msg.usage_metadata = {"input_tokens": 10, "output_tokens": 5, "total_tokens": 15}
        return ChatResult(generations=[ChatGeneration(message=msg)])


@tool
def add(a: int, b: int) -> int:
    """Add two integers."""
    TOOL_RUNS.append((a, b))
    return a + b


class State(TypedDict):
    messages: Annotated[list, add_messages]


model = Scripted()
AGENT_PROMPT = "You add numbers with the add tool."
SUMMARY_PROMPT = "Summarize the answer in one line."


def agent(state: State):
    return {"messages": [model.invoke([SystemMessage(AGENT_PROMPT), *state["messages"]])]}


def summarize(state: State):
    msgs = state["messages"]
    return {"messages": [model.invoke([SystemMessage(SUMMARY_PROMPT), msgs[0], msgs[-1]])]}


def route(state: State) -> str:
    return "tools" if state["messages"][-1].tool_calls else "summarize"


def build_graph(checkpointer=None, tools=None):
    g = StateGraph(State)
    g.add_node("agent", agent)
    g.add_node("tools", ToolNode(tools or [add]))
    g.add_node("summarize", summarize)
    g.add_edge(START, "agent")
    g.add_conditional_edges("agent", route, ["tools", "summarize"])
    g.add_edge("tools", "agent")
    g.add_edge("summarize", END)
    return g.compile(checkpointer=checkpointer)


graph = build_graph()


def ask(question: str) -> dict:
    return {"messages": [{"role": "user", "content": question}]}
