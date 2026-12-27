"""Framework integrations: the framework-free parts always; each framework's adapter when it is
installed (the same scenarios were run against openai-agents, smolagents and pydantic-ai)."""

import asyncio
from types import SimpleNamespace as NS

import pytest

import fiden as fd
from fiden.integrations._convert import pydantic_ai_messages, responses_messages
from fiden.integrations.otel import FidenSpanProcessor
from fiden.llm import ScriptedChat
from fiden.tracing import current_span_id, end_span, plain, start_span


def test_public_span_helpers_nest_and_close():
    with fd.trace("run", {"q": 1}) as t:
        root = start_span("agent", "crew", {"task": "x"})
        child = start_span("tool", "search", {"q": "a"}, parent=root.span_id)
        end_span(child, "found", tokens=3)
        end_span(root, error=ValueError("boom"))
        assert current_span_id() is None
    assert [s.name for s in t.spans] == ["crew", "search"]
    assert t.spans[1].parent_id == t.spans[0].span_id and plain(t.spans[1].output) == "found"
    assert t.spans[0].error == "ValueError: boom" and t.spans[1].attrs["observed"]
    assert start_span("tool", "outside") is None


def test_responses_items_become_text_messages_with_tool_blocks():
    items = [
        {"role": "user", "content": "Can I bring my cat?"},
        {"type": "function_call", "call_id": "c1", "name": "faq_lookup", "arguments": '{"question": "pets"}'},
        {"type": "function_call_output", "call_id": "c1", "output": "Pets under 8kg fly in cabin."},
        {"type": "reasoning", "summary": []},
        {"role": "assistant", "content": [{"type": "output_text", "text": "Yes, under 8kg."}]},
    ]
    tools = [{"name": "faq_lookup", "description": "FAQ", "parameters": {"type": "object"}}]
    out = responses_messages("You help travelers.", items, tools)
    assert [m["role"] for m in out] == ["system", "user", "assistant", "user", "assistant"]
    assert (
        out[2]["content"]
        == '<tool_call>{"name": "faq_lookup", "arguments": {"question": "pets"}}</tool_call>'
    )
    assert out[3]["content"].startswith('<tool_result name="faq_lookup">')
    assert '"name":"faq_lookup"' in out[0]["content"]


def test_pydantic_ai_parts_and_output_tools():
    request = NS(
        kind="request",
        parts=[
            NS(part_kind="system-prompt", content="Book flights."),
            NS(part_kind="user-prompt", content="SFO to ANC"),
        ],
    )
    response = NS(
        kind="response", parts=[NS(part_kind="tool-call", tool_name="find", args={"origin": "SFO"})]
    )
    ret = NS(kind="request", parts=[NS(part_kind="tool-return", tool_name="find", content="AA1 $320")])
    tools = [NS(name="find", description="Find flights", parameters_json_schema={"type": "object"})]
    outputs = [NS(name="final_result", description="The flight", parameters_json_schema={"type": "object"})]
    out = pydantic_ai_messages([request, response, ret], "Be brief.", tools, outputs, allow_text_output=False)
    assert out[0]["content"].startswith("Be brief.\n\nBook flights.")
    assert "must be a call to one of the output tools (final_result)" in out[0]["content"]
    assert [m["role"] for m in out[1:]] == ["user", "assistant", "user"]
    assert out[2]["content"] == '<tool_call>{"name": "find", "arguments": {"origin": "SFO"}}</tool_call>'


def _otel_span(sid, name, parent=None, attrs=None, error=None):
    status = NS(status_code=NS(name="ERROR" if error else "OK"), description=error)
    return NS(
        name=name,
        context=NS(span_id=sid),
        parent=NS(span_id=parent) if parent else None,
        attributes=attrs or {},
        status=status,
        events=[],
    )


def test_live_otel_spans_join_the_active_trace_with_kinds_io_and_tokens():
    proc = FidenSpanProcessor()
    agent = _otel_span(
        1,
        "invoke_agent support",
        attrs={"gen_ai.operation.name": "invoke_agent", "gen_ai.agent.name": "support"},
    )
    plumbing = _otel_span(2, "running tools", parent=1)
    tool = _otel_span(
        3,
        "execute_tool lookup",
        parent=2,
        attrs={"gen_ai.tool.name": "lookup", "tool_arguments": '{"id": 7}', "tool_response": '"delivered"'},
    )
    llm = _otel_span(
        4,
        "chat haiku",
        parent=1,
        attrs={
            "gen_ai.request.model": "haiku",
            "gen_ai.usage.input_tokens": 120,
            "gen_ai.usage.output_tokens": 9,
        },
        error="rate limited",
    )
    with fd.trace("run", {"q": 1}) as t:
        for s in (agent, plumbing, tool, llm):
            proc.on_start(s)
        proc.annotate(4, output="the exact reply", tool_protocol={"repaired": 1})
        for s in (tool, plumbing, llm, agent):
            proc.on_end(s)
    by = {s.name: s for s in t.spans}
    assert set(by) == {"support", "lookup", "chat haiku"}  # the plumbing span is skipped
    assert by["support"].kind == "agent" and by["lookup"].kind == "tool" and by["chat haiku"].kind == "llm"
    assert by["lookup"].parent_id == by["support"].span_id  # children of skipped spans move up
    assert plain(by["lookup"].inputs) == {"id": 7} and plain(by["lookup"].output) == "delivered"
    llm_span = by["chat haiku"]
    assert plain(llm_span.attrs["usage"]) == {"input_tokens": 120, "output_tokens": 9}
    assert plain(llm_span.output) == "the exact reply" and llm_span.error == "rate limited"
    assert plain(llm_span.attrs["tool_protocol"]) == {"repaired": 1}


def test_spans_outside_a_fiden_trace_are_ignored():
    proc = FidenSpanProcessor()
    s = _otel_span(9, "chat x")
    proc.on_start(s)
    proc.on_end(s)
    assert proc._open == {} and proc._closed == {}


def test_otlp_import_keeps_token_counts():
    from fiden.tracing.importers import from_otlp

    doc = {"resourceSpans": [{"resource": {"attributes": []}, "scopeSpans": [{"spans": [
        {"traceId": "t1", "spanId": "a", "name": "agent", "startTimeUnixNano": "1", "endTimeUnixNano": "2",
         "attributes": [{"key": "openinference.span.kind", "value": {"stringValue": "AGENT"}}]},
        {"traceId": "t1", "spanId": "b", "parentSpanId": "a", "name": "llm", "startTimeUnixNano": "1",
         "endTimeUnixNano": "2", "attributes": [
             {"key": "openinference.span.kind", "value": {"stringValue": "LLM"}},
             {"key": "llm.token_count.prompt", "value": {"intValue": "50"}},
             {"key": "llm.token_count.completion", "value": {"intValue": "7"}}]},
    ]}]}]}  # fmt: skip
    (trace,) = from_otlp(doc)
    llm = trace.find(kind="llm")[0]
    assert plain(llm.attrs["usage"]) == {"input_tokens": 50, "output_tokens": 7}


# -- with the frameworks installed ---------------------------------------------------------------
def test_openai_agents_handoff_and_tool_on_a_text_model():
    pytest.importorskip("agents")
    from agents import Agent, RunConfig, Runner, function_tool

    from fiden.integrations.openai_agents import FidenModelProvider, use_fiden_tracing

    @function_tool
    def faq_lookup(question: str) -> str:
        """Look up an FAQ answer."""
        return "Bags up to 23kg are free."

    faq = Agent(name="FAQ Agent", instructions="Answer FAQs.", tools=[faq_lookup])
    triage = Agent(name="Triage Agent", instructions="Route.", handoffs=[faq])
    chat = ScriptedChat(
        [
            '<invoke name="transfer_to_faq_agent"></invoke>',
            '<tool_call>{"name": "faq_lookup", "arguments": {"question": "bags"}',
            "Bags up to 23kg are free.",
        ]
    )
    use_fiden_tracing()
    with fd.trace("run", {"q": "bags?"}) as t:
        result = asyncio.run(
            Runner.run(triage, "Bags?", run_config=RunConfig(model_provider=FidenModelProvider(chat)))
        )
    assert result.final_output == "Bags up to 23kg are free."
    assert plain(t.find(kind="tool")[0].output) == "Bags up to 23kg are free."
    assert any(s.name.startswith("handoff:") for s in t.spans)
    assert plain(t.find(kind="llm")[1].attrs["tool_protocol"])["repaired"] == 1


def test_smolagents_model_passes_stop_sequences():
    pytest.importorskip("smolagents")
    from smolagents import ToolCallingAgent, tool

    from fiden.integrations.smolagents import FidenModel

    @tool
    def lookup(term: str) -> str:
        """Look a term up.

        Args:
            term: what to look up.
        """
        return f"{term}: 42"

    chat = ScriptedChat(
        [
            'Action:\n{"name": "lookup", "arguments": {"term": "answer"}}\nObservation: invented',
            'Action:\n{"name": "final_answer", "arguments": {"answer": "42"}}',
        ]
    )
    agent = ToolCallingAgent(
        tools=[lookup], model=FidenModel(chat, model_id="scripted"), max_steps=3, verbosity_level=0
    )
    assert str(agent.run("What is the answer?")) == "42"
    assert "Observation:" in chat.options[0]["stop"]


def test_pydantic_ai_structured_output_ignores_an_invented_result():
    pytest.importorskip("pydantic_ai")
    from pydantic import BaseModel
    from pydantic_ai import Agent

    from fiden.integrations.pydantic_ai import prompted_model

    class Flight(BaseModel):
        flight_number: str
        price: int

    chat = ScriptedChat(
        [
            '<tool_call>{"name": "find_flights", "arguments": {"origin": "SFO"}}</tool_call>'
            '<tool_result>DL 2210</tool_result><tool_call>{"name": "final_result", "arguments": '
            '{"flight_number": "DL 2210", "price": 310}}</tool_call>',
            '<tool_call>{"name":"final_result","arguments":{"flight_number":"AA1","price":320}</tool_call>',
        ]
    )
    agent = Agent(prompted_model(chat, name="scripted"), output_type=Flight)

    @agent.tool_plain
    def find_flights(origin: str) -> str:
        """Find flights from an airport."""
        return "AA1 $320"

    assert agent.run_sync("Find me a flight").output == Flight(flight_number="AA1", price=320)
