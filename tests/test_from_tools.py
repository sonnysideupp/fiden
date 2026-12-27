"""Architectures from the tool definitions a team already has."""

import copy
import json

import pytest

from fiden.groundtruth.spec import Architecture, ScenarioGenerator, SpecDrafter, ToolSpec, tool_specs
from fiden.llm import ScriptedChat

OPENAI = {"type": "function", "function": {"name": "get_order", "description": "order details",
          "parameters": {"type": "object", "properties": {"order_id": {"type": "string"}}}}}  # fmt: skip
ANTHROPIC = {"name": "issue_refund", "description": "refund an order",
             "input_schema": {"type": "object", "properties": {"order_id": {"type": "string"}}}}  # fmt: skip
MCP_READ = {"name": "inventory", "inputSchema": {"type": "object"}, "annotations": {"readOnlyHint": True}}
MCP_WRITE = {"name": "listOrdersAndArchive", "inputSchema": {}, "annotations": {"destructiveHint": True}}


def search_orders(customer: str, limit: int = 10, include_closed: bool = False) -> list:
    """Find a customer's orders."""
    return [{"id": "o1", "customer": customer}][:limit]


def cancel_order(order_id: str) -> dict:
    """Cancel a pending order."""
    raise AssertionError("must never run without a sandbox")


def test_tool_specs_from_every_format():
    specs = {
        t.name: t for t in tool_specs([OPENAI, ANTHROPIC, MCP_READ, MCP_WRITE, search_orders, cancel_order])
    }
    assert specs["get_order"].parameters["properties"] == {"order_id": {"type": "string"}}
    assert specs["issue_refund"].description == "refund an order"
    s = specs["search_orders"]
    assert s.description == "Find a customer's orders."
    assert s.parameters == {
        "type": "object",
        "properties": {
            "customer": {"type": "string"},
            "limit": {"type": "integer"},
            "include_closed": {"type": "boolean"},
        },
        "required": ["customer"],
    }
    # reads by name, MCP hints win over names, anything unknown is assumed to write
    assert {n: t.writes for n, t in specs.items()} == {
        "get_order": False, "issue_refund": True, "inventory": False, "listOrdersAndArchive": True,
        "search_orders": False, "cancel_order": True,
    }  # fmt: skip
    assert [t.writes for t in tool_specs([OPENAI, ANTHROPIC], writes=["get_order"])] == [True, False]
    assert tool_specs([ToolSpec("x", writes=True)])[0].writes  # a ToolSpec speaks for itself


def test_langchain_tools_are_read_and_called():
    lc = pytest.importorskip("langchain_core.tools")

    @lc.tool
    def lookup_user(email: str) -> str:
        """Find a user by email."""
        return f"user for {email}"

    arch = Architecture.from_tools("Help users.", [lookup_user])
    (spec,) = arch.tools
    assert spec.name == "lookup_user" and "email" in spec.parameters["properties"] and not spec.writes
    assert (
        arch.run([{"name": "lookup_user", "args": {"email": "a@b.c"}}]).steps[0]["result"] == "user for a@b.c"
    )


def test_without_a_sandbox_writes_never_run_and_no_state_is_claimed():
    arch = Architecture.from_tools("Cancel pending orders when asked.", [search_orders, cancel_order])
    assert not arch.sandboxed
    ex = arch.run(
        [
            {"name": "search_orders", "args": {"customer": "ava"}},
            {"name": "cancel_order", "args": {"order_id": "o1"}},
        ]
    )
    assert ex.ok and ex.steps[0]["result"] == [{"id": "o1", "customer": "ava"}]
    assert "not_run" in ex.steps[1]["result"] and ex.changes == []
    final = '<final>{"tool_calls": [{"name": "cancel_order", "args": {"order_id": "o1"}}], "confidence": 0.9}</final>'
    r = SpecDrafter(ScriptedChat(lambda p: final), arch).solve("Cancel my order o1.")
    assert r.expectation.expected == {
        "tool_calls": [{"name": "cancel_order", "args": {"order_id": "o1"}}]
    }  # no state


def test_schemas_without_functions_need_a_call():
    with pytest.raises(ValueError, match="get_order"):
        Architecture.from_tools("p", [OPENAI])
    arch = Architecture.from_tools("p", [OPENAI], call=lambda w, n, a: {"id": a["order_id"]})
    assert arch.run([{"name": "get_order", "args": {"order_id": "o9"}}]).steps[0]["result"] == {"id": "o9"}


def test_with_a_sandbox_writes_run_on_a_copy():
    shop = {"orders": {"o1": {"status": "pending"}}}

    def call(world, name, args):
        if name == "cancel_order":
            world["orders"][args["order_id"]]["status"] = "cancelled"
        return world["orders"].get(args.get("order_id"))

    arch = Architecture.from_tools(
        "p", [OPENAI, cancel_order], call=call, new_world=lambda: copy.deepcopy(shop)
    )
    assert arch.sandboxed
    ex = arch.run([{"name": "cancel_order", "args": {"order_id": "o1"}}])
    assert ex.changes == [
        {"path": "/orders/o1/status", "op": "change", "before": "pending", "after": "cancelled"}
    ]
    assert shop["orders"]["o1"]["status"] == "pending"


def test_scenarios_without_a_sandbox_agree_on_actions_not_empty_states():
    arch = Architecture.from_tools(
        "Cancel pending orders.", [search_orders, cancel_order], seed=lambda rng, w: {"o": "o1"}
    )
    gen_final = {
        "intent": "Cancel o1.",
        "category": "cancel",
        "tool_calls": [{"name": "cancel_order", "args": {"order_id": "o1"}}],
    }

    def solver(order):
        return SpecDrafter(
            ScriptedChat(
                lambda p: (
                    f'<final>{{"tool_calls": [{{"name": "cancel_order", "args": {{"order_id": "{order}"}}}}]}}</final>'
                )
            ),
            arch,
        )

    same = ScenarioGenerator(
        ScriptedChat(lambda p: f"<final>{json.dumps(gen_final)}</final>"), arch, solver("o1")
    ).generate(0)
    other = ScenarioGenerator(
        ScriptedChat(lambda p: f"<final>{json.dumps(gen_final)}</final>"), arch, solver("o2")
    ).generate(0)
    assert same.agreed and "proposed the same actions" in same.detail
    assert not other.agreed and "proposed different actions" in other.detail
    assert "state" not in same.expectation.expected
