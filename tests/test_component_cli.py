"""`fiden blame`, `fiden clusters --blame`, `fiden optimize --component` and `fiden judge --component`
on the two-agent crew, with a scripted judge."""

import json
import textwrap

import component_support as cs

from fiden.cli import main
from fiden.tracing.store import TraceStore

PROJECT = """
import component_support as cs
from pathlib import Path

project = cs.project(Path(__file__).parent / ".fiden")
"""

JUDGE = """
import json
from fiden.llm import ScriptedChat

def reply(prompt):
    if "Write 3 to 7 criteria" in prompt:
        return "- Sends the reply itself, never review notes"
    ok = "NOTES" not in prompt.split("<reply>")[1]
    return json.dumps({"reasoning": "r", "verdict": "pass" if ok else "fail",
                       "problem": "" if ok else "review notes in the reply", "confidence": 0.9})

def make(spec=""):
    return ScriptedChat(reply)
"""


def _setup(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "proj.py").write_text(PROJECT)
    (tmp_path / "judge.py").write_text(textwrap.dedent(JUDGE))
    p = cs.project(tmp_path / ".fiden")
    store = TraceStore(tmp_path / "runs.jsonl")
    store.save_all(cs.record(p))
    return p, store


def test_blame_cli_plans_runs_and_annotates_clusters(tmp_path, monkeypatch, capsys):
    p, store = _setup(tmp_path, monkeypatch)
    assert main(["blame", "proj.py:project", "--traces", "runs.jsonl", "--stronger", "strong", "--plan"]) == 0
    out = capsys.readouterr().out
    assert "24 failing train runs, components drafter, reviewer: 48 swap runs planned" in out
    assert "0 in the result cache, 48 to make" in out

    args = ["blame", "proj.py:project", "--traces", "runs.jsonl", "--stronger", "strong", "--quiet"]
    assert main([*args, "--max-runs", "10"]) == 0
    out = capsys.readouterr().out
    assert "10 made" in out and "left out by --max-runs" in out
    assert main(args) == 0
    out = capsys.readouterr().out
    assert "38 made, 10 from the result cache" in out
    assert "by no single swap (shared blame): 6" in out
    data = json.loads((tmp_path / ".fiden" / "blame.json").read_text())
    assert data["rates"]["reviewer"]["tried"] == 24 and data["rates"]["reviewer"]["fixed"] == 12

    assert main(["clusters", "runs.jsonl", "--blame", ".fiden/blame.json"]) == 0
    out = capsys.readouterr().out
    assert "[caused by drafter (100%, 6 of 6)]" in out and "caused by reviewer" in out

    # test cases are left out unless asked for: blame decides what to work on
    assert main(["blame", "proj.py:project", "--traces", "runs.jsonl", "--split", "test", "--allow-test", "--plan",
                 "--stronger-config", "reviewer:reviewer_model=strong"]) == 0  # fmt: skip
    assert "16 failing test runs" in capsys.readouterr().out


def test_optimize_one_component_from_the_cli(tmp_path, monkeypatch, capsys):
    p, store = _setup(tmp_path, monkeypatch)
    out_dir = tmp_path / "out"
    args = ["optimize", "proj.py:project", "--component", "reviewer", "--component-traces", "runs.jsonl",
            "--judge", "judge.py:make", "--proposers", "sweep", "--out", str(out_dir), "--quiet", "--anyway"]  # fmt: skip
    assert main(args) == 0
    out = capsys.readouterr().out
    assert "drafted the reviewer judge's rubric" in out and "Sends the reply itself" in out
    assert "component reviewer: 30 train / 10 val / 20 test calls from 60 recorded runs" in out
    assert "only reviewer_model, reviewer_prompt may change" in out
    assert "are the 60 recorded runs" in out
    assert "test gate: ACCEPTED" in out
    run = json.loads((out_dir / "run.json").read_text())
    assert run["gate"]["guards"]["end-to-end"]["delta"] > 0
    rubric = tmp_path / ".fiden" / "components" / "reviewer" / "rubric.md"
    assert "- Sends the reply itself, never review notes" in rubric.read_text()
    # the gate on its own, same component project and the same rubric file
    cand = out_dir / "config.json"
    assert main(["gate", "proj.py:project", "--candidate", str(cand), "--component", "reviewer",
                 "--component-traces", "runs.jsonl", "--judge", "judge.py:make", "--quiet"]) == 0  # fmt: skip
    out = capsys.readouterr().out
    assert "PASS  guard: end-to-end" in out and "ACCEPTED" in out


def test_judge_commands_see_one_component(tmp_path, monkeypatch, capsys):
    from fiden.judge import Label, LabelStore
    from fiden.tracing.codec import plain
    from fiden.tracing.recorder import component_spans

    p, store = _setup(tmp_path, monkeypatch)
    traces = store.load()
    labels = LabelStore(tmp_path / "labels.jsonl")
    for t in traces[:10]:
        reply = plain(component_spans(t, "drafter")[0].output)
        labels.add(Label(t.case_id, reply, "guess" not in reply))
    assert main(["judge", "calibrate", "--traces", "runs.jsonl", "--labels", "labels.jsonl",
                 "--component", "drafter"]) == 0  # fmt: skip
    out = capsys.readouterr().out
    assert "10 labeled outputs" in out
    # without it, labels match only the runs whose reply is the draft unchanged (not the picky ones)
    assert main(["judge", "calibrate", "--traces", "runs.jsonl", "--labels", "labels.jsonl"]) == 0
    assert "4 labeled outputs" in capsys.readouterr().out


def test_a_budget_too_small_stops_before_scoring_the_recorded_runs(tmp_path, monkeypatch, capsys):
    import pytest

    _setup(tmp_path, monkeypatch)
    calls = []
    monkeypatch.setattr("fiden.components.seed_base", lambda *a, **k: calls.append(1) or 0)
    with pytest.raises(SystemExit, match="too small"):
        main(["optimize", "proj.py:project", "--component", "reviewer", "--component-traces", "runs.jsonl",
              "--judge", "judge.py:make", "--proposers", "sweep", "--max-runs", "10", "--quiet"])  # fmt: skip
    assert calls == []
