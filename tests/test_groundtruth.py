"""Trace to test: draft an expected outcome, confirm it, score runs against it."""

import json

import pytest

import proofloop as pl
from proofloop.groundtruth import (
    Drafter,
    Expectation,
    ExpectationStore,
    Verification,
    cases_from,
    draft_many,
    expectation_id,
    expectation_scorer,
    render_trace,
    review_stats,
    validate_expected,
)
from proofloop.llm import ScriptedChat


class Shop:
    def __init__(self):
        self.data = {"orders": {"#W1": {"status": "pending", "total": 54.04}}}

    @pl.tool(name="get_order")
    def get_order(self, order_id):
        return dict(self.data["orders"][order_id])

    @pl.tool(name="cancel_order", replayable=False)
    def cancel_order(self, order_id, reason):
        self.data["orders"][order_id]["status"] = "cancelled"
        return "ok"

    @pl.tool(name="transfer_to_human")
    def transfer(self, summary):
        return "transferred"


def run(shop, question, cancel=True, transfer=False, reason="ordered by mistake"):
    pl.track_state(pl.DictState(shop, "data", name="db"))
    order = shop.get_order("#W1")
    if cancel:
        shop.cancel_order("#W1", reason)
    if transfer:
        shop.transfer("customer wants a human")
    return f"Order #W1 is cancelled. A refund of ${order['total']} goes back in 5-7 business days."


def traced(question="Cancel order #W1 please, I ordered it by mistake.", **kw):
    with pl.trace("run", {"question": question}, case_id="c1") as t:
        pl.tracing.set_output(t, run(Shop(), question, **kw))
    t.outcome = {"passed": False, "detail": "judge said fail"}
    return t


EXPECTED = {
    "facts": ["refund of $54.04", "5-7 business days"],
    "tool_calls": [{"name": "cancel_order", "args": {"order_id": "#W1", "reason": "ordered by mistake"}}],
    "forbidden_tools": ["transfer_to_human"],
    "state": {"name": "db", "changes": [{"path": "/orders/#W1/status", "after": "cancelled"}], "exact": True},
}


def score(expected, trace):
    case = pl.Case("gt-x", {}, expected, meta={"source": "groundtruth"})
    return expectation_scorer()(case, pl.tracing.decode(trace.output), trace)


def test_a_correct_run_passes_every_check():
    s = score(EXPECTED, traced())
    assert s.passed and s.value == 1.0 and s.detail is None
    assert s.labels == {"facts": True, "tool_calls": True, "forbidden_tools": True, "state": True}


@pytest.mark.parametrize(
    "kw, reason",
    [
        ({"cancel": False}, "cancel_order"),
        ({"reason": "no longer needed"}, "called with"),
        ({"transfer": True}, "forbidden"),
    ],
)
def test_each_wrong_run_fails_with_a_reason(kw, reason):
    s = score(EXPECTED, traced(**kw))
    assert not s.passed and 0 < s.value < 1 and reason in s.detail


def test_state_checks():
    t = traced()
    assert score({"state": {"changes": [{"path": "/orders/#W1/status", "after": "refunded"}]}}, t).detail == (
        "state: /orders/#W1/status is 'cancelled', expected 'refunded'"
    )
    assert not score({"state": {"changes": [], "exact": True}}, t).passed  # an unexpected change
    assert score({"state": {"changes": [], "exact": False}}, t).passed
    assert "not changed" in score({"state": {"changes": [{"path": "/orders/#W2/status"}]}}, t).detail
    assert "no tracked state" in score({"state": {"name": "other", "changes": []}}, t).detail


def test_new_rows_satisfy_paths_inside_them():
    with pl.trace("run") as t:
        data = {"orders": {}}
        pl.track_state(pl.DictState(data, name="db"))
        data["orders"]["#W9"] = {"status": "pending", "items": ["mug"]}
    want = {"state": {"changes": [{"path": "/orders/#W9/status", "after": "pending"}], "exact": True}}
    assert score(want, t).passed


def test_answers_and_facts():
    t = traced()
    case = pl.Case(
        "gt",
        {},
        {"answer": {"value": "54.04", "match": "number", "tol": 0.001}},
        meta={"source": "groundtruth"},
    )
    sc = expectation_scorer()
    assert sc(case, {"answer": "$54.04"}, t).passed
    assert not sc(case, {"answer": "$54.40"}, t).passed
    norm = pl.Case(
        "gt",
        {},
        {"answer": {"value": "Kansas City  Chiefs", "match": "normalized"}},
        meta={"source": "groundtruth"},
    )
    assert sc(norm, "kansas city chiefs", t).passed
    facts = pl.Case("gt", {}, {"facts": ["REFUND of $54.04"]}, meta={"source": "groundtruth"})
    assert sc(facts, "A refund  of $54.04 is on its way", t).passed


def test_extra_keys_and_fallback():
    sql_check = lambda want, out, trace: out == want  # noqa: E731
    sc = expectation_scorer(extra={"sql": sql_check}, fallback=lambda c, o, t: o == c.expected)
    gt = pl.Case("gt", {}, {"sql": "SELECT 1"}, meta={"source": "groundtruth"})
    other = pl.Case("old", {}, 7)
    assert sc(gt, "SELECT 1", None).passed and not sc(gt, "SELECT 2", None).passed
    assert sc(other, 7, None).passed
    with pytest.raises(ValueError, match="no check for expected keys"):
        expectation_scorer()(pl.Case("gt", {}, {"sql": "x"}, meta={"source": "groundtruth"}), "x", None)


def test_validate_expected():
    assert validate_expected(EXPECTED) is EXPECTED
    for bad in [
        {},
        {"bogus": 1},
        {"facts": "x"},
        {"tool_calls": [{"args": {}}]},
        {"state": {"changes": [{"path": "x"}]}},
    ]:
        with pytest.raises(ValueError):
            validate_expected(bad)
    assert validate_expected({"sql": "SELECT 1"}, extra_keys=["sql"])


def test_drafter_writes_a_checked_draft_and_the_prompt_warns_against_copying():
    t = traced()
    reply = json.dumps({"expected": EXPECTED, "rationale": "get_order shows total 54.04", "confidence": 0.8})
    chat = ScriptedChat([reply])
    seen = []

    def verify(e):
        seen.append(e.id)
        return Verification(True, "replayed in sandbox", {"status": "cancelled"})

    e = Drafter(chat, brief="Retail support agent.", verify=verify, name="test-llm").draft(t)
    assert e.status == "draft" and e.expected == EXPECTED and e.confidence == 0.8
    assert (
        e.id == expectation_id({"question": "Cancel order #W1 please, I ordered it by mistake."}) == seen[0]
    )
    assert e.verify == {"ok": True, "detail": "replayed in sandbox", "preview": {"status": "cancelled"}}
    prompt = chat.calls[0][0]["content"]
    assert "may be wrong" in prompt and "Retail support agent." in prompt
    assert "TOOL cancel_order" in prompt and "STATE db CHANGES" in prompt


def test_a_failing_verify_hook_is_recorded_not_raised():
    reply = json.dumps({"expected": {"facts": ["x"]}})

    def verify(e):
        raise RuntimeError("database down")

    e = Drafter(ScriptedChat([reply]), verify=verify).draft(traced())
    assert e.verify["ok"] is False and "database down" in e.verify["detail"]


def test_draft_many_dedupes_requests_and_skips_bad_replies(tmp_path):
    store = ExpectationStore(tmp_path / "tests.jsonl")
    traces = [traced("q1"), traced("q1"), traced("q2"), traced("q3")]
    replies = {
        "q1": json.dumps({"expected": {"facts": ["a"]}}),
        "q2": "no json here",
        "q3": json.dumps({"expected": {"facts": ["c"]}}),
    }
    chat = ScriptedChat(lambda prompt: next(v for k, v in replies.items() if f'"question": "{k}"' in prompt))
    errors = []
    made = draft_many(traces, Drafter(chat), store, workers=2, on_error=lambda t, e: errors.append(t))
    assert sorted(e.expected["facts"][0] for e in made) == ["a", "c"] and len(errors) == 1
    assert (
        draft_many(traces, Drafter(chat), store) == []
    )  # q1 and q3 are in the store; q2 is retried and fails again
    assert len(store.load()) == 2


def test_review_flow_versions_and_stats(tmp_path):
    store = ExpectationStore(tmp_path / "tests.jsonl")
    a = store.add(Expectation("a", {"q": 1}, {"facts": ["x"]}))
    b = store.add(Expectation("b", {"q": 2}, {"facts": ["y"]}))
    store.add(Expectation("c", {"q": 3}, {"facts": ["z"]}))
    store.review(a.id, "confirm", by="sonny", review_s=20)
    store.review(b.id, "confirm", by="sonny", expected={"facts": ["y", "w"]}, review_s=40, note="added w")
    store.review("c", "reject", review_s=5)
    with pytest.raises(ValueError):
        store.review("a", "confirm", expected={"bogus": 1})
    cur = store.load()
    assert cur["b"].edited and cur["b"].expected == {"facts": ["y", "w"]} and not cur["a"].edited
    assert len(store.versions()) == 6
    stats = review_stats(store)
    assert stats == {
        "total": 3, "draft": 0, "confirmed": 2, "rejected": 1, "edited": 1, "edit_rate": 0.5,
        "median_review_s": 20, "total_review_min": 65 / 60,
    }  # fmt: skip
    cases = cases_from(store, pin="test")
    assert [c.id for c in cases] == ["gt-a", "gt-b"]
    assert (
        cases[0].meta["split"] == "test"
        and cases[0].meta["source"] == "groundtruth"
        and "groundtruth" in cases[0].tags
    )
    store.review("a", "reopen")
    assert [c.id for c in cases_from(store)] == ["gt-b"]


def test_render_trace_keeps_tool_evidence_and_drops_prompts():
    @pl.llm(name="writer")
    def writer(prompt):
        return "draft reply"

    with pl.trace("run", {"question": "q"}) as t:
        writer("SYSTEM PROMPT " * 500)
        Shop().get_order("#W1")
        pl.tracing.set_output(t, "final")
    text = render_trace(t)
    assert "SYSTEM PROMPT" not in text and "MODEL writer said: draft reply" in text
    assert 'TOOL get_order({"order_id": "#W1"})' in text and "54.04" in text and "FINAL OUTPUT: final" in text


def test_blind_drafting_hides_the_agents_decisions():
    t = traced()
    hide = lambda s: s.name == "cancel_order"  # noqa: E731
    text = render_trace(t, hide=hide)
    assert "cancel_order" not in text and "TOOL get_order" in text
    assert "FINAL OUTPUT" not in text and "STATE db" not in text
    chat = ScriptedChat([json.dumps({"expected": {"facts": ["x"]}})])
    Drafter(chat, hide=hide).draft(t)
    prompt = chat.calls[0][0]["content"]
    assert "hidden from you" in prompt and "cancel_order(" not in prompt


def test_sentence_facts_get_one_rewrite():
    import json as _json

    from proofloop.groundtruth import Drafter
    from proofloop.llm import ScriptedChat

    replies = iter(
        [
            _json.dumps(
                {
                    "expected": {"facts": ["#W1 cancelled and $3.10 refunded to the paypal account"]},
                    "confidence": 0.9,
                }
            ),
            _json.dumps({"expected": {"facts": ["#W1", "$3.10", "paypal"]}, "confidence": 0.9}),
        ]
    )
    chat = ScriptedChat(lambda prompt: next(replies))
    with pl.trace("run", {"q": "cancel"}) as t:
        pl.tracing.set_output(t, "done")
    e = Drafter(chat).draft(t)
    assert e.expected["facts"] == ["#W1", "$3.10", "paypal"] and len(chat.calls) == 2
    assert "word for word" in chat.calls[1][-1]["content"]


def test_malformed_reply_gets_one_retry():
    import json as _json

    from proofloop.groundtruth import Drafter
    from proofloop.llm import ScriptedChat

    replies = iter(
        ["Sure! Here is my analysis.", _json.dumps({"expected": {"facts": ["#W1"]}, "confidence": 0.7})]
    )
    chat = ScriptedChat(lambda prompt: next(replies))
    with pl.trace("run", {"q": "x"}) as t:
        pl.tracing.set_output(t, "done")
    assert Drafter(chat).draft(t).expected == {"facts": ["#W1"]} and len(chat.calls) == 2


def test_corrections_pair_each_draft_with_the_reviewers_decision(tmp_path):
    from proofloop.groundtruth import Expectation, ExpectationStore, accuracy_by_source, corrections

    store = ExpectationStore(tmp_path / "t.jsonl")
    store.add(Expectation("a", {"q": 1}, {"facts": ["x"]}, confidence=0.9, drafted_by="claude"))
    store.add(Expectation("b", {"q": 2}, {"facts": ["y"]}, confidence=0.5, drafted_by="spec:claude"))
    store.add(Expectation("c", {"q": 3}, {"facts": ["z"]}, drafted_by="claude"))
    store.add(Expectation("d", {"q": 4}, {"facts": ["w"]}, drafted_by="claude"))  # still a draft
    store.review("a", "confirm", by="sonny")
    store.review("b", "confirm", by="sonny", expected={"facts": ["y", "more"]})
    store.review("c", "reject", by="sonny", note="wrong")
    rows = {r["id"]: r for r in corrections(store)}
    assert set(rows) == {"a", "b", "c"}
    assert rows["a"]["decision"] == "confirmed" and rows["a"]["final"] == {"facts": ["x"]}
    assert (
        rows["b"]["decision"] == "edited"
        and rows["b"]["draft"] == {"facts": ["y"]}
        and rows["b"]["source"] == "spec"
    )
    assert rows["c"]["decision"] == "rejected" and rows["c"]["final"] is None and rows["c"]["note"] == "wrong"
    acc = accuracy_by_source(store)
    assert acc["trace"]["as_is_rate"] == 0.5 and acc["trace"]["confident_as_is_rate"] == 1.0
    assert acc["spec"]["edited"] == 1
