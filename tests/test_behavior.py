"""BEHAVIOR.md: one intended-behavior file read by the judge, labeler, drafter and proposer."""

import dataclasses
import json

import pytest

import fiden as fd
from fiden import behavior
from fiden.cluster import cluster_failures
from fiden.llm import ScriptedChat
from fiden.optimize import Optimizer, ReflectiveProposer
from fiden.tracing.span import Trace

RULES = "Never promise a refund. Say you don't know when the FAQ has no answer."


def test_found_beside_fiden_toml_or_where_it_points(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    assert behavior.text() is None
    (tmp_path / "BEHAVIOR.md").write_text(RULES + "\n")
    assert behavior.text() == RULES
    (tmp_path / "docs").mkdir()
    (tmp_path / "docs" / "ethos.md").write_text("Be brief.")
    (tmp_path / "fiden.toml").write_text('behavior = "docs/ethos.md"\n')
    sub = tmp_path / "pkg"
    sub.mkdir()
    assert behavior.text(sub) == "Be brief."
    (tmp_path / "fiden.toml").write_text('behavior = "missing.md"\n')
    with pytest.raises(FileNotFoundError):
        behavior.text()


def test_the_judge_uses_it_as_its_default_policy(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    plain = fd.llm_judge(ScriptedChat(['{"passed": true}']), rubric="Helpful.")
    (tmp_path / "BEHAVIOR.md").write_text(RULES)
    chat = ScriptedChat(['{"verdict": "pass", "passed": true, "score": 1, "reason": "ok"}'])
    judge = fd.llm_judge(chat, rubric="Helpful.")
    assert judge.policy == RULES and judge.scorer_version != plain.scorer_version  # part of the fingerprint
    assert fd.llm_judge(chat, rubric="Helpful.", policy="").policy == ""  # opted out


def test_the_labeler_and_proposer_see_it(tmp_path, monkeypatch, tiny):
    traces = [Trace(f"f{i}", "run", case_id=f"c{i}", outcome={"passed": False, "detail": "promised refund"})
              for i in range(2)]  # fmt: skip
    llm = ScriptedChat(['[{"groups": [0], "label": "Promises refunds", "description": "d"}]'])
    cluster_failures(traces, llm, behavior=RULES)
    assert "## Intended behavior" in llm.calls[0][0]["content"] and RULES in llm.calls[0][0]["content"]

    seen = []

    def reply(prompt):
        seen.append(prompt)
        return json.dumps([{"changes": {"instructions": "x"}, "rationale": "r"}])

    p = dataclasses.replace(tiny, behavior=RULES)
    Optimizer(p, [ReflectiveProposer(ScriptedChat(reply))], rounds=1, verbose=False, preflight="off").run()
    assert seen and RULES in seen[0] and seen[0].index(RULES) < seen[0].index("## Parameters")


def test_the_drafting_brief_carries_it():
    assert (
        behavior.with_brief("A support agent.", RULES) == f"A support agent.\n\nIntended behavior:\n{RULES}"
    )
    assert behavior.with_brief(None, None) is None and behavior.with_brief("b", None) == "b"
