import fiden as fd
from fiden.judge.audit import audit, facts, llm_judge_view
from fiden.judge.scorer import fit, tool_steps
from fiden.llm import ScriptedChat
from fiden.tracing.span import Span, Trace


def _trace(result, passed=False, detail="", output="Booked seat 14C at -125 on W2421430."):
    spans = [Span("s1", None, "tool.get_board", "tool", inputs={"q": 1}, output=result)]
    return Trace("t1", "run", inputs={"q": "book it"}, output=output, spans=spans,
                 outcome={"passed": passed, "detail": detail})  # fmt: skip


def test_facts_are_numbers_and_ids_normalized():
    assert facts("id 59f3c089-7642-4792-99a2-97795c3d7648") == {"59f3c089-7642-4792-99a2-97795c3d7648"}
    assert facts("price -125.0, +250, 1,200 and id W2421430; 7 is too short") == {
        "-125",
        "250",
        "1200",
        "W2421430",
    }


def test_a_view_that_cuts_the_tool_result_is_caught_with_the_verdicts_it_could_not_check():
    result = {"rows": [{"pad": "x" * 900}], "price": -125, "order": "W2421430"}
    t = _trace(result, detail="The price -125 is not in any tool result.")
    cut = audit([t], lambda tr: f"get_board -> {str(tr.spans[0].output)[:300]}")
    row = cut.traces[0]
    assert row.evidence_share == 0 and row.blind == ["-125"] and row.says_missing
    assert cut.summary()["failed_missing_short"] == 1 and "saying support was missing: 1 of 1" in cut.render()
    assert cut.summary()["failed_blind"] == 1 and "cites -125" in cut.render()
    whole = audit([t], lambda tr: f"get_board -> {tr.spans[0].output}\nreply: {tr.output}")
    assert whole.traces[0].evidence_share == 1 and whole.traces[0].blind == []
    assert "carries the agent's evidence" in whole.render()


def test_fidens_own_judge_shows_whole_tool_results_while_they_fit():
    long = {
        "rows": [{"price": -100 - i, "pad": "y" * 80} for i in range(40)]
    }  # ~4 kB, past the old 2,000 cut
    t = _trace(long, passed=True)
    judge = fd.llm_judge(ScriptedChat([]), rubric="r")
    assert "-139" in tool_steps(t)
    assert audit([t], llm_judge_view(judge)).traces[0].evidence_share == 1


def test_past_the_budget_each_result_gets_an_equal_share():
    out = fit(["a" * 50, "b" * 5000, "c" * 5000], 1050)
    assert out[0] == "a" * 50 and out[1].startswith("b" * 500) and "more characters cut" in out[1]
    assert fit(["x", "y"], 10) == ["x", "y"]
