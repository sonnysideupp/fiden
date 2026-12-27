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
        not disagreed.agreed
        and "different end state" in disagreed.detail
        and disagreed.expectation.confidence == 0.4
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


def test_replay_verifier_checks_calls_and_expected_state():
    from proofloop.groundtruth import Expectation
    from proofloop.groundtruth.spec import replay_verifier

    v = replay_verifier(arch())
    good = {
        "tool_calls": [{"name": "cancel_order", "args": {"order_id": "o1"}}],
        "state": {"changes": [{"path": "/orders/o1/status", "after": "cancelled"}], "exact": True},
    }
    r = v(Expectation("a", {}, good))
    assert r.ok and r.preview == [{"op": "change", "path": "/orders/o1/status", "after": "cancelled"}]
    assert not v(
        Expectation("b", {}, {"tool_calls": [{"name": "cancel_order", "args": {"order_id": "o9"}}]})
    ).ok
    wrong = {**good, "state": {"changes": [{"path": "/orders/o1/status", "after": "refunded"}]}}
    assert "as cancelled, not refunded" in v(Expectation("c", {}, wrong)).detail
    clash = {**good, "forbidden_tools": ["cancel_order"]}
    assert "both expected and forbidden" in v(Expectation("d", {}, clash)).detail
    assert v(Expectation("e", {}, {"facts": ["x"]})).ok  # nothing to replay


def test_a_final_sent_with_lookups_waits_for_the_results():
    chat = scripted(
        '<lookup>[{"name": "get_order", "args": {"order_id": "o1"}}]</lookup> <final>{"tool_calls": []}</final>',
        FINAL,
        FINAL,
    )
    r = SpecDrafter(chat, arch()).solve("Cancel o1.")
    assert "was ignored" in chat.calls[1][-1]["content"] and r.expectation.expected["tool_calls"]


def test_replay_verifier_accepts_a_parent_path_for_field_changes():
    from proofloop.groundtruth import Expectation
    from proofloop.groundtruth.spec import replay_verifier

    whole = {
        "tool_calls": [{"name": "cancel_order", "args": {"order_id": "o1"}}],
        "state": {
            "changes": [{"path": "/orders/o1", "after": {"status": "cancelled", "item": "mug"}}],
            "exact": True,
        },
    }
    assert replay_verifier(arch())(Expectation("a", {}, whole)).ok
    wrong = {
        **whole,
        "state": {"changes": [{"path": "/orders/o1", "after": {"status": "pending", "item": "mug"}}]},
    }
    assert "not" in replay_verifier(arch())(Expectation("b", {}, wrong)).detail


def test_cli_spec_and_generate_use_the_projects_architecture(tmp_path, monkeypatch, capsys):
    from types import SimpleNamespace

    from proofloop import cli
    from proofloop.groundtruth import GroundTruthSpec

    seed = lambda rng, world: {"orders": world["orders"]}  # noqa: E731
    gt = GroundTruthSpec(architecture=arch(seed), categories=["cancel"])
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(cli, "_project", lambda a: SimpleNamespace(groundtruth=gt))
    gen_final = json.dumps(
        {
            "intent": "Ava wants o1 cancelled.",
            "category": "cancel",
            "tool_calls": [{"name": "cancel_order", "args": {"order_id": "o1"}}],
        }
    )
    replies = {"gen": f"<final>{gen_final}</final>"}
    monkeypatch.setattr(
        cli,
        "make_llm",
        lambda spec: ScriptedChat(lambda prompt: replies["gen"] if "Kind of request" in prompt else FINAL),
    )
    (tmp_path / "intents.txt").write_text("Cancel o1 for Ava.\n\n")
    tests = str(tmp_path / "t.jsonl")
    assert cli.main(["tests", "spec", "intents.txt", "--project", "x", "--tests", tests, "--llm", "x"]) == 0
    assert "derived 1 expected outcomes" in capsys.readouterr().out
    assert (
        cli.main(
            [
                "tests",
                "generate",
                "-n",
                "1",
                "--project",
                "x",
                "--tests",
                tests,
                "--llm",
                "x",
                "--workers",
                "1",
            ]
        )
        == 0
    )
    assert "1 agreed by an independent solver" in capsys.readouterr().out
    rows = ExpectationStore(tests).load().values()
    assert sorted(e.drafted_by.split(":")[0] for e in rows) == ["scenario", "spec"]
    assert all(e.verify["ok"] for e in rows)
    assert gt.verifier() is not None  # trace drafts get the replay check too


def test_a_complication_is_drawn_into_each_scenario_request():
    seed = lambda rng, world: {"orders": world["orders"]}  # noqa: E731
    gen_final = json.dumps(
        {
            "intent": "Ava cancels o1.",
            "category": "cancel",
            "tool_calls": [{"name": "cancel_order", "args": {"order_id": "o1"}}],
        }
    )
    chat = ScriptedChat(lambda p: f"<final>{gen_final}</final>" if "Kind of request" in p else FINAL)
    ScenarioGenerator(
        chat, arch(seed), categories=["cancel"], complications=["the user changes their mind"]
    ).generate(3)
    assert (
        "Make it harder with this complication: the user changes their mind" in chat.calls[0][-1]["content"]
    )


def test_scenario_facts_agree_by_the_numbers_they_state():
    seed = lambda rng, world: {"orders": world["orders"]}  # noqa: E731

    def run(gen_facts, solver_facts):
        gen_final = json.dumps(
            {
                "intent": "Ava asks the total, then cancels o1.",
                "category": "cancel",
                "tool_calls": [{"name": "cancel_order", "args": {"order_id": "o1"}}],
                "facts": gen_facts,
            }
        )
        solver = json.dumps(
            {"tool_calls": [{"name": "cancel_order", "args": {"order_id": "o1"}}], "facts": solver_facts}
        )
        chat = ScriptedChat(
            lambda p: f"<final>{gen_final}</final>" if "Kind of request" in p else f"<final>{solver}</final>"
        )
        return ScenarioGenerator(chat, arch(seed)).generate(1)

    assert run(["$1,234.50 total"], ["1234.5"]).agreed
    sc = run(["$1,234.50 total"], ["$99"])
    assert not sc.agreed and "does not state 1234.5" in sc.detail


def test_scenarios_aim_at_failure_types_in_turn():
    from proofloop.groundtruth.spec import Target

    seed = lambda rng, world: {"orders": world["orders"]}  # noqa: E731
    gen_final = json.dumps(
        {
            "intent": "Ava cancels o1.",
            "category": "cancel",
            "tool_calls": [{"name": "cancel_order", "args": {"order_id": "o1"}}],
        }
    )
    chat = ScriptedChat(lambda p: f"<final>{gen_final}</final>" if "Kind of request" in p else FINAL)
    targets = [Target("drops items", "returns only one of several items", "trace A"), Target("wrong payment")]
    sc = ScenarioGenerator(chat, arch(seed), targets=targets).generate(2)
    prompt = chat.calls[0][-1]["content"]
    assert "known failure type of this agent: drops items: returns only one" in prompt and "trace A" in prompt
    assert sc.target == "drops items" and "target:drops-items" in sc.expectation.tags
    n = len(chat.calls)
    ScenarioGenerator(chat, arch(seed), targets=targets).generate(3)  # seeds take the targets in turn
    assert "known failure type of this agent: wrong payment" in chat.calls[n][-1]["content"]


def test_targets_from_clusters_redact_the_answer_key():
    from proofloop.cluster import Cluster
    from proofloop.groundtruth.spec import targets_from_clusters
    from proofloop.tracing.span import Trace

    t = Trace(
        trace_id="t1", name="run", inputs={"q": 1}, output={"answer": "a", "expected_actions": ["SECRET"]}
    )
    (target,) = targets_from_clusters(
        [Cluster("k", "drops items", [t], "desc")], redact_keys=("expected_actions",)
    )
    assert target.label == "drops items" and "SECRET" not in target.example and "answer" in target.example


def test_cli_generate_aim_clusters_the_failing_traces(tmp_path, monkeypatch, capsys):
    from types import SimpleNamespace

    from proofloop import cli
    from proofloop.groundtruth import GroundTruthSpec
    from proofloop.tracing.span import Trace
    from proofloop.tracing.store import TraceStore

    seed = lambda rng, world: {"orders": world["orders"]}  # noqa: E731
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(
        cli, "_project", lambda a: SimpleNamespace(groundtruth=GroundTruthSpec(architecture=arch(seed)))
    )
    store = TraceStore(tmp_path / "traces.jsonl")
    store.save(
        Trace(
            "t1", "run", {"q": 1}, {"a": 1}, outcome={"passed": False, "detail": "never called cancel_order"}
        )
    )
    store.save(Trace("t2", "run", {"q": 2}, {"a": 2}, outcome={"passed": True}))
    gen_final = json.dumps(
        {
            "intent": "Ava cancels o1.",
            "category": "cancel",
            "tool_calls": [{"name": "cancel_order", "args": {"order_id": "o1"}}],
        }
    )
    chat = ScriptedChat(
        lambda p: (
            f"<final>{gen_final}</final>"
            if "Kind of request" in p
            else '[{"groups": [0], "label": "skips the cancel", "description": "d"}]'
            if "groups of failed runs" in p
            else FINAL
        )
    )
    monkeypatch.setattr(cli, "make_llm", lambda spec: chat)
    args = [
        "tests",
        "generate",
        "-n",
        "1",
        "--aim",
        "--traces",
        "traces.jsonl",
        "--project",
        "x",
        "--tests",
        "t.jsonl",
        "--llm",
        "x",
        "--workers",
        "1",
    ]
    assert cli.main(args) == 0
    assert "aiming at 1 failure types: skips the cancel (1)" in capsys.readouterr().out
    (e,) = ExpectationStore(tmp_path / "t.jsonl").load().values()
    assert "target:skips-the-cancel" in e.tags


def test_an_untagged_json_reply_counts_as_the_final_answer():
    """Models often fence the JSON instead of tagging it; a correct answer must not be lost to that."""
    gen_final = json.dumps(
        {
            "intent": "Ava cancels o1.",
            "category": "cancel",
            "tool_calls": [{"name": "cancel_order", "args": {"order_id": "o1"}}],
        }
    )
    seed = lambda rng, world: {"orders": world["orders"]}  # noqa: E731
    gen = ScenarioGenerator(
        ScriptedChat(lambda p: f"```json\n{gen_final}\n```"),  # every turn, including the confirmation
        arch(seed),
        SpecDrafter(ScriptedChat(lambda p: FINAL), arch()),
    )
    sc = gen.generate(0)
    assert sc.expectation is not None and sc.expectation.inputs["intent"] == "Ava cancels o1." and sc.agreed


def test_cli_generate_counts_only_written_scenarios(tmp_path, monkeypatch, capsys):
    from types import SimpleNamespace

    from proofloop import cli
    from proofloop.groundtruth import GroundTruthSpec

    seed = lambda rng, world: {"orders": world["orders"]}  # noqa: E731
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(
        cli, "_project", lambda a: SimpleNamespace(groundtruth=GroundTruthSpec(architecture=arch(seed)))
    )
    monkeypatch.setattr(
        cli, "make_llm", lambda spec: ScriptedChat(lambda p: '<final>{"category": "x"}</final>')
    )
    code = cli.main(["tests", "generate", "-n", "2", "--project", "x", "--tests", "t.jsonl", "--llm", "x"])
    out = capsys.readouterr().out
    assert code == 1 and "generated 0 of 2 scenarios" in out and "the generator wrote no intent" in out
    assert "review them" not in out and not ExpectationStore(tmp_path / "t.jsonl").load()
