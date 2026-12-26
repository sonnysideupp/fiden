"""Spec drafting and scenario generation on a toy shop whose state is a dict."""

import copy
import json
import random

import pytest

from proofloop.groundtruth import ExpectationStore
from proofloop.groundtruth.spec import Architecture, ScenarioGenerator, SpecDrafter, ToolSpec, generate_many
from proofloop.llm import ScriptedChat

SHOP = {
    "users": {"ava": {"zip": "10001", "orders": ["o1"]}},
    "orders": {"o1": {"status": "pending", "item": "mug"}},
}


def call(world, name, args):
    if name == "find_user":
        return next((u for u, d in world["users"].items() if d["zip"] == args.get("zip")), "Error: no user")
    if name == "get_order":
        return world["orders"].get(args.get("order_id"), "Error: no order")
    if name == "cancel_order":
        o = world["orders"].get(args.get("order_id"))
        if o is None or o["status"] != "pending":
            return "Error: only pending orders can be cancelled"
        o["status"] = "cancelled"
        return o
    raise KeyError(name)


def arch(seed=None):
    return Architecture(
        policy="Cancel pending orders when asked. Never cancel delivered orders.",
        tools=[
            ToolSpec("find_user", "find a user by zip", {"properties": {"zip": {"type": "string"}}}),
            ToolSpec("get_order", "order details", {"properties": {"order_id": {"type": "string"}}}),
            ToolSpec(
                "cancel_order",
                "cancel a pending order",
                {"properties": {"order_id": {"type": "string"}}},
                writes=True,
            ),
        ],
        new_world=lambda: copy.deepcopy(SHOP),
        call=call,
        seed=seed,
    )


def scripted(*replies):
    it = iter(replies)
    return ScriptedChat(lambda prompt: next(it))


FINAL = '<final>{"tool_calls": [{"name": "cancel_order", "args": {"order_id": "o1"}}], "facts": [], "rationale": "pending", "confidence": 0.9}</final>'


def test_spec_drafter_looks_up_executes_and_records_the_end_state():
    chat = scripted(
        '<lookup>[{"name": "find_user", "args": {"zip": "10001"}}, {"name": "get_order", "args": {"order_id": "o1"}}]</lookup>',
        FINAL,
        FINAL,  # confirms after seeing the state change
    )
    r = SpecDrafter(chat, arch()).solve("You are Ava, zip 10001. Cancel your order o1.")
    e = r.expectation
    assert e.expected["tool_calls"] == [{"name": "cancel_order", "args": {"order_id": "o1"}}]
    assert e.expected["state"] == {
        "changes": [{"path": "/orders/o1/status", "after": "cancelled"}],
        "exact": True,
    }
    assert e.verify["ok"] and "1 state changes" in e.verify["detail"] and r.model_calls == 3
    assert (
        "ava" in chat.calls[1][-1]["content"] and "pending" in chat.calls[1][-1]["content"]
    )  # lookup results
    assert "/orders/o1/status" in chat.calls[2][-1]["content"]  # shown the change before confirming
    assert e.tags == ["spec"] and e.drafted_by == "spec:llm"


def test_failed_calls_come_back_as_feedback_and_lookups_cannot_write():
    bad = '<final>{"tool_calls": [{"name": "cancel_order", "args": {"order_id": "o9"}}], "confidence": 0.5}</final>'
    chat = scripted(
        '<lookup>[{"name": "cancel_order", "args": {"order_id": "o1"}}]</lookup>',
        bad,
        FINAL,
        FINAL,
    )
    r = SpecDrafter(chat, arch()).solve("Cancel o1.")
    assert "propose it in your final answer" in chat.calls[1][-1]["content"]
    assert "no order" in chat.calls[2][-1]["content"] or "only pending" in chat.calls[2][-1]["content"]
    assert r.execution.ok and r.expectation.expected["tool_calls"][0]["args"] == {"order_id": "o1"}


def test_refusal_is_a_valid_outcome_with_no_state():
    chat = scripted(
        '<final>{"tool_calls": [], "facts": ["cannot cancel"], "forbidden_tools": ["cancel_order"], "confidence": 0.8}</final>'
    )
    e = SpecDrafter(chat, arch()).solve("Cancel my delivered order.").expectation
    assert e.expected == {"facts": ["cannot cancel"], "forbidden_tools": ["cancel_order"]} and e.verify["ok"]


def test_scenarios_are_agreed_only_when_an_independent_solver_matches():
    seed = lambda rng, world: {"user": "ava", "zip": "10001", "orders": world["orders"]}  # noqa: E731
    gen_final = json.dumps(
        {
            "intent": "You are Ava (zip 10001). You ordered a mug and changed your mind: cancel it.",
            "category": "cancel",
            "tool_calls": [{"name": "cancel_order", "args": {"order_id": "o1"}}],
            "facts": [],
        }
    )

    def chat_for(solver_final):
        replies = iter([f"<final>{gen_final}</final>", solver_final, solver_final])
        return ScriptedChat(lambda prompt: next(replies))

    agreed = ScenarioGenerator(chat_for(FINAL), arch(seed)).generate(1)
    assert agreed.agreed and agreed.expectation.verify["ok"] and agreed.expectation.confidence == 0.95
    assert agreed.expectation.tags == ["scenario", "cancel"] and agreed.expectation.group == "scenario-seed-1"
    nothing = '<final>{"tool_calls": [], "confidence": 0.5}</final>'
    disagreed = ScenarioGenerator(chat_for(nothing), arch(seed)).generate(2)
    assert (
        not disagreed.agreed and "disagreed" in disagreed.detail and disagreed.expectation.confidence == 0.4
    )


def test_generate_many_stores_drafts_and_survives_errors(tmp_path):
    seed = lambda rng, world: {"orders": world["orders"]}  # noqa: E731
    gen = ScenarioGenerator(ScriptedChat(lambda p: "no blocks at all"), arch(seed), max_turns=2)
    gen.solver.max_turns = 2
    errors = []
    store = ExpectationStore(tmp_path / "t.jsonl")
    assert generate_many(gen, 2, store, on_error=lambda s, e: errors.append(s), workers=1) == []
    assert errors == [0, 1] and not store.load()


def test_generator_requires_a_seed():
    with pytest.raises(ValueError, match="seed"):
        ScenarioGenerator(ScriptedChat(lambda p: ""), arch())
    random.Random(0)
