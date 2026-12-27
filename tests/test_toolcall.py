"""The text tool-calling protocol, on replies real models wrote in runs on real agents."""

import pytest

from fiden import toolcall
from fiden.llm import ScriptedChat
from fiden.toolcall import STATS, complete_tools, parse, protocol_report, system_prompt
from fiden.tracing.span import Span, Trace


def names(reply):
    return [(c.name, c.arguments) for c in reply.calls]


def test_a_missing_closing_brace_is_repaired_and_counted():
    # Sonnet, 76 of 492 replies in the pydantic-ai flights baseline
    r = parse(
        '<tool_call>{"name":"final_result","arguments":{"response":[{"flight":"AA1","price":320}]}</tool_call>'
    )
    assert names(r) == [("final_result", {"response": [{"flight": "AA1", "price": 320}]})]
    assert r.repaired == 1 and r.malformed == 0
    r = parse('<tool_call>{"name": "search", "arguments": {"q": "cats are allowed</tool_call>')
    assert names(r) == [("search", {"q": "cats are allowed"})]
    r = parse('<tool_call>{"name": "s", "arguments": {"a": 1,},}</tool_call>')
    assert names(r) == [("s", {"a": 1})]


def test_calls_after_an_invented_tool_result_are_dropped():
    # Haiku called extract_flights, wrote three flights itself, then booked one of them
    r = parse(
        '<tool_call>{"name": "extract_flights", "arguments": {}}</tool_call>\n'
        "<tool_result>DL 2210 SFO-ANC $310</tool_result>\n"
        '<tool_call>{"name": "final_result_FlightDetails", "arguments": {"flight_number": "DL 2210"}}</tool_call>'
    )
    assert names(r) == [("extract_flights", {})] and r.fabricated
    assert parse("Done.\n<function_results>made up</function_results>").fabricated


def test_a_call_missing_its_opening_or_closing_tag():
    # Haiku in deepagents: the JSON then </tool_call>, no opening tag; the run ended on the JSON blob
    r = parse('{"name":"task","arguments":{"description":"research Corvane"}}</tool_call>')
    assert names(r) == [("task", {"description": "research Corvane"})] and r.content == ""
    r = parse('I will search.\n<tool_call>{"name": "search", "arguments": {"q": "x"}}')
    assert names(r) == [("search", {"q": "x"})] and r.content == "I will search."
    r = parse(
        '<tool_call>{"name": "a", "arguments": {}}\n<tool_call>{"name": "b", "arguments": {}}</tool_call>'
    )
    assert [c.name for c in r.calls] == ["a", "b"]


def test_claudes_native_markup_and_its_variants():
    native = (
        "Let me write it down.\n<function_calls>\n"
        '<invoke name="write_file"><parameter name="file_path">/notes.md</parameter>'
        '<parameter name="content">line one</parameter></invoke>\n'
        '<invoke name="task"><parameter name="count">3</parameter><parameter name="opts">{"deep": true}</parameter></invoke>\n'
        "</function_calls>"
    )
    r = parse(native)
    assert names(r) == [
        ("write_file", {"file_path": "/notes.md", "content": "line one"}),
        ("task", {"count": 3, "opts": {"deep": True}}),
    ]
    assert r.content == "Let me write it down." and r.syntax == "invoke" and not r.trailing
    prefixed = '<x:invoke name="search"><x:parameter name="q">wind farms</x:parameter></x:invoke>'
    assert names(parse(prefixed)) == [("search", {"q": "wind farms"})]
    colon = '<invoke:write_file><parameter name="file_path">a.md</parameter></invoke:write_file>'
    assert names(parse(colon)) == [("write_file", {"file_path": "a.md"})]
    body = '<invoke:tavily_search>{"query": "quill"}</invoke>'
    assert names(parse(body)) == [("tavily_search", {"query": "quill"})]
    by_name = '<tavily_search><parameter name="query">quill</parameter></tavily_search>'
    assert names(parse(by_name, ["tavily_search"])) == [("tavily_search", {"query": "quill"})]
    assert parse(by_name).calls == []  # an unknown tag is not a call


def test_unreadable_markup_is_never_the_answer():
    r = parse('<invoke><parameter name="q">x</parameter>')
    assert not r.calls and r.unparsed_markup and r.invalid and r.content == ""
    r = parse("Sure.<tool_call>{not json}</tool_call>")
    assert not r.calls and r.invalid[0]["raw"] == "{not json}" and r.content == "Sure."


def test_a_call_with_unreadable_arguments_keeps_its_name():
    r = parse('<tool_call>{"name": "book", "arguments": {"seat": 12 B}}</tool_call>')
    assert r.calls[0].name == "book" and not r.calls[0].valid and r.malformed == 1


def test_text_after_the_calls_is_flagged():
    r = parse(
        '<tool_call>{"name": "book", "arguments": {"flight_number": "DFW-DEN320"}}</tool_call>\n'
        "Wait, I need to correct that: the flight number I entered is wrong."
    )
    assert len(r.calls) == 1 and r.trailing.startswith("Wait")


def test_plain_answers_and_bare_json_calls():
    assert parse("The answer is 42.").content == "The answer is 42."
    assert parse('{"name": "x", "value": 1}').calls == []  # JSON output, not a call
    r = parse('{"name": "lookup", "arguments": {"id": 7}}', ["lookup"])
    assert names(r) == [("lookup", {"id": 7})] and r.syntax == "json"


def test_system_prompt_lists_tools_in_any_schema_shape():
    text = system_prompt(
        "You help.",
        [
            {
                "type": "function",
                "function": {"name": "a", "description": "A", "parameters": {"type": "object"}},
            },
            {"name": "b", "input_schema": {"type": "object"}},
        ],
        note="Your final answer must be a call to final_result.",
    )
    assert text.startswith("You help.\n\n# Tools") and '"name":"a"' in text and '"name":"b"' in text
    assert "final_result" in text and "Never write a <tool_result>" in text
    assert system_prompt("You help.", []) == "You help."


def test_one_turn_reprompts_unreadable_markup_retries_garbage_and_counts_per_model():
    STATS.reset()
    chat = ScriptedChat(
        [
            "_file_placeholder\n_file_placeholder",
            '<invoke name=search query="x">',
            '<tool_call>{"name": "search", "arguments": {"q": "x"}}</tool_call>',
        ]
    )
    turn = complete_tools(chat, [{"role": "user", "content": "q"}], ["search"], model="m1")
    assert [c.name for c in turn.reply.calls] == ["search"]
    assert turn.retried == 1 and turn.reprompted == 1 and turn.calls == 3
    assert chat.options[0]["stop"] == toolcall.STOP  # the model can't write the result
    assert toolcall.REPROMPT in chat.calls[-1][-1]["content"]
    row = STATS.snapshot()["m1"]
    assert row["replies"] == 1 and row["reprompted"] == 1 and row["retried"] == 1
    assert turn.attrs()["tool_protocol"]["reprompted"] == 1


def test_eval_reports_protocol_trouble_per_model_from_spans():
    def trace(model, counts):
        s = Span("s", None, "llm", "llm", attrs={"model": model, "tool_protocol": counts})
        return Trace("t", "run", spans=[s])

    lines = protocol_report(
        [
            trace("claude-code:sonnet", {"repaired": 1, "malformed": 0}),
            trace("claude-code:sonnet", {"repaired": 1, "fabricated": 1}),
            trace("claude-code:haiku", {"repaired": 0}),
        ]
    )
    assert lines == [
        "text tool calls, claude-code:sonnet: 2 repaired calls, 1 replies that wrote their own tool result in 2 replies"
    ]


@pytest.mark.parametrize(
    "reply",
    ["", "   ", '="', "_file_placeholder\n\n_file_placeholder", "\n".join(["ok"] * 9)],
)
def test_degenerate_replies(reply):
    assert toolcall.degenerate(reply)


def test_a_normal_reply_is_not_degenerate():
    assert not toolcall.degenerate("The fare is $320.\nShall I book it?")
