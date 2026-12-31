"""`fiden improve` on the two-agent crew: components optimized in blame order, each gated with the
end-to-end guard, blame again after an accepted change, the agent-run budget, and the refusal when
the end-to-end test set has too few looks left for the plan. Scorers are scripted."""

import json
import textwrap

import component_support as cs
import pytest

import fiden as fd
from fiden.blame import blame
from fiden.cli import main
from fiden.evals.gate import GateLedger, project_fingerprint
from fiden.improve import Improver, ImproveRefused, looks, rank, record
from fiden.optimize.proposers import SweepProposer
from fiden.tracing.codec import plain
from fiden.tracing.store import TraceStore

STRONGER = {"drafter": {"drafter_model": "strong"}, "reviewer": {"reviewer_model": "strong"}}


def drafter_score(case, output, trace=None):
    """The drafter's own output: the right answer."""
    spans = [s for s in trace.spans if s.name == "drafter" and not s.attrs.get("observed")]
    ok = bool(spans) and plain(spans[0].output) == f"answer: {case.inputs['question'].split()[-1]}"
    return fd.Score(float(ok), ok)


SCORERS = {"drafter": drafter_score, "reviewer": cs.reviewer_score}


def _improver(p, traces, **kw) -> Improver:
    kw.setdefault("blame_kw", {"stronger": STRONGER})
    return Improver(
        p, traces, SCORERS.__getitem__, lambda: [SweepProposer()], rounds=2, log=lambda m: None, **kw
    )


def test_components_are_improved_in_blame_order_and_blame_is_run_again(tmp_path):
    p = cs.project(tmp_path / ".fiden")
    traces = cs.record(p)
    before = looks(p)
    res = _improver(p, traces).run()
    # reviewer first (its swap fixes half of the failing runs, the drafter's a quarter) ...
    assert [s.node for s in res.steps] == ["reviewer", "drafter"]
    assert [s.verdict for s in res.steps] == ["ACCEPTED", "ACCEPTED"]
    first, second = res.steps
    assert [r["node"] for r in first.ranking] == ["reviewer", "drafter"]
    assert first.ranking[0]["rate"] > first.ranking[1]["rate"]
    assert first.change == {"reviewer_model": "strong"} and first.guard["delta"] > 0
    # ... then the reviewer's fix moves the ranking: blame on the new config's failures names the drafter
    assert len(res.blames) == 2 and res.blames[1]["after_step"] == 1
    assert res.blames[1]["rates"]["drafter"][0] == 1.0 and res.blames[1]["rates"]["reviewer"][0] == 0.0
    assert [r["node"] for r in second.ranking] == ["drafter"]
    assert res.config == {**cs.BASE, "drafter_model": "strong", "reviewer_model": "strong"}
    assert res.stop == "step cap reached (2 gates)"
    # each gate spent one look at the end-to-end test set
    after = looks(p)
    assert after["used"] == before["used"] + 2 == res.looks["after"]["used"]
    assert res.runs["measure"] == 40  # the new config on train and val; its test runs are the guard's
    assert res.runs["total"] == res.runs["blame"] + res.runs["measure"] + res.runs["optimize"]
    assert [g["config"] for g in res.graphs] == ["base", "after step 1"]
    assert res.graphs[0]["fingerprint"] == res.graphs[1]["fingerprint"]  # same topology


def test_a_rejected_component_is_set_aside_and_the_next_one_tried(tmp_path):
    p = cs.project(tmp_path / ".fiden")
    traces = cs.record(p)
    # the reviewer's own scorer that no change can satisfy: its search finds nothing to accept
    scorers = {**SCORERS, "reviewer": lambda case, output, trace=None: fd.Score(0.0, False)}
    imp = Improver(p, traces, scorers.__getitem__, lambda: [SweepProposer()], rounds=2, max_steps=3,
                   blame_kw={"stronger": STRONGER}, preflight="warn", log=lambda m: None)  # fmt: skip
    res = imp.run()
    # after the drafter's change, blame again names the reviewer, which is tried again at the new config
    assert [s.node for s in res.steps] == ["reviewer", "drafter", "reviewer"]
    assert [s.verdict == "ACCEPTED" for s in res.steps] == [False, True, False]
    assert len(res.blames) == 2 and res.blames[1]["rates"]["reviewer"][0] == 1.0
    # a search that found nothing to gate spends no look: only the drafter's step was gated
    assert [s.gated for s in res.steps] == [False, True, False] and res.gates == 1
    assert res.stop.startswith("no component left to improve")
    assert res.config == {**cs.BASE, "drafter_model": "strong"}


def test_a_given_blame_is_reused(tmp_path):
    p = cs.project(tmp_path / ".fiden")
    traces = cs.record(p)
    train = {c.id for c in p.splits().train}
    b = blame(p, [t for t in traces if t.case_id in train], stronger=STRONGER)
    ranked = rank(p, b)
    assert [r.node for r in ranked] == ["reviewer", "drafter"] and ranked[0].params == [
        "reviewer_model",
        "reviewer_prompt",
    ]
    res = _improver(p, traces, max_steps=1).run(b)
    assert res.runs["blame"] == 0 and [s.node for s in res.steps] == ["reviewer"]
    assert res.stop == "step cap reached (1 gates)"


def test_a_component_with_nothing_to_tune_is_not_ranked(tmp_path):
    p = cs.project(tmp_path / ".fiden")
    traces = cs.record(p)
    train = {c.id for c in p.splits().train}
    b = blame(p, [t for t in traces if t.case_id in train], stronger=STRONGER)
    space = fd.SearchSpace([x for x in p.space.params if x.component != "reviewer"])
    import dataclasses

    assert [r.node for r in rank(dataclasses.replace(p, space=space), b)] == ["drafter"]


def test_it_refuses_to_start_when_the_test_set_has_too_few_looks_for_the_plan(tmp_path):
    p = cs.project(tmp_path / ".fiden")
    traces = cs.record(p)
    ledger = GateLedger(p.workdir)
    fp = project_fingerprint(p, p.splits().test)
    for i in range(9):  # 9 of the 10 candidates this test set may judge
        ledger.record(fp, {"other": i})
    imp = _improver(p, traces, max_steps=2)
    plan = imp.plan()
    assert plan["looks"] == {"fingerprint": fp, "used": 9, "limit": 10, "left": 1}
    assert "has 1 look(s) left (9 of 10 used)" in plan["refusal"] and "--max-steps 1" in plan["refusal"]
    with pytest.raises(ImproveRefused, match="1 look"):
        imp.run()
    assert ledger.uses(fp) == 9  # nothing was gated
    res = _improver(p, traces, max_steps=1).run()  # a plan the looks can cover starts
    assert [s.node for s in res.steps] == ["reviewer"] and ledger.uses(fp) == 10
    with pytest.raises(ImproveRefused, match="no look left"):
        _improver(p, traces, max_steps=1).run()


def test_the_budget_stops_the_loop(tmp_path):
    p = cs.project(tmp_path / ".fiden")
    traces = cs.record(p)
    with pytest.raises(ImproveRefused, match="can't pay for the first step"):
        _improver(p, traces, max_runs=50).run(
            blame(p, [t for t in traces if t.case_id in {c.id for c in p.splits().train}], stronger=STRONGER)
        )
    # 150 binds: after the first step the new config needs up to train + val (40) before blame can rank again
    res = _improver(p, traces, max_runs=150).run()
    assert res.runs["total"] <= 150
    assert res.stop.startswith("budget") and len(res.steps) >= 1


def test_one_experiment_record_with_every_step(tmp_path):
    from fiden import history
    from fiden.graph import SystemGraph

    p = cs.project(tmp_path / ".fiden")
    traces = cs.record(p)
    res = _improver(p, traces).run()
    record(res, p.workdir)
    (rec,) = history.load(p.workdir, "improve")
    assert [s["node"] for s in rec["steps"]] == ["reviewer", "drafter"]
    assert rec["looks"]["after"]["used"] == 2 and rec["graphs"][0]["fingerprint"]
    md = res.markdown()
    assert md.index("## Step 1: reviewer") < md.index("## Step 2: drafter")
    assert "| 1 | reviewer | ACCEPTED |" in md and "`reviewer_model`" in md
    # the graph lists the accepted changes under their nodes
    g = SystemGraph.from_traces(traces)
    g.attach_changes(history.load(p.workdir), p)
    assert [c["params"] for c in g.nodes["reviewer"].changes] == [["reviewer_model"]]
    assert [c["params"] for c in g.nodes["drafter"].changes] == [["drafter_model"]]


JUDGE = """
import json
from fiden.llm import ScriptedChat

def reply(prompt):
    if "Write 3 to 7 criteria" in prompt:
        return "- The reply itself, with the right answer: no review notes, no guess"
    text = prompt.split("<reply>")[1]
    ok = "NOTES" not in text and "guess" not in text
    return json.dumps({"reasoning": "r", "verdict": "pass" if ok else "fail",
                       "problem": "" if ok else "notes or a guess", "confidence": 0.9})

def make(spec=""):
    return ScriptedChat(reply)
"""


def _cli_setup(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "proj.py").write_text(
        "import component_support as cs\nfrom pathlib import Path\nproject = cs.project(Path(__file__).parent / '.fiden')\n"
    )
    (tmp_path / "judge.py").write_text(textwrap.dedent(JUDGE))
    p = cs.project(tmp_path / ".fiden")
    TraceStore(tmp_path / "runs.jsonl").save_all(cs.record(p))
    return p


def test_improve_cli_plan_then_run(tmp_path, monkeypatch, capsys):
    p = _cli_setup(tmp_path, monkeypatch)
    (tmp_path / "drafter.md").write_text("- Answers with the ticket's last word, never a guess\n")
    base = ["improve", "proj.py:project", "--traces", "runs.jsonl", "--judge", "judge.py:make",
            "--proposers", "sweep", "--rounds", "2", "--stronger", "strong", "--quiet",
            "--rubric", "drafter=drafter.md"]  # fmt: skip
    assert main([*base, "--plan"]) == 0
    out = capsys.readouterr().out
    assert "has judged 0 candidate(s) of 10; 10 look(s) left; this plan spends up to 2" in out
    assert "blame first: 24 failing train runs, 48 swap runs planned" in out
    assert "plan only: nothing was run" in out
    assert GateLedger(tmp_path / ".fiden").looks() == []
    assert main([*base, "--out", "imp"]) == 0
    out = capsys.readouterr().out
    assert "1. reviewer: ACCEPTED" in out and "2. drafter: ACCEPTED" in out
    data = json.loads((tmp_path / "imp" / "improve.json").read_text())
    assert [s["node"] for s in data["steps"]] == ["reviewer", "drafter"]
    assert json.loads((tmp_path / "imp" / "config.json").read_text())["drafter_model"] == "strong"
    assert (tmp_path / "imp" / "step-1-reviewer" / "report.md").exists()
    assert "drafted the reviewer judge's rubric" in out
    # the looks are spent: a second plan of two steps is refused
    fp = project_fingerprint(p, p.splits().test)
    for i in range(7):
        GateLedger(p.workdir).record(fp, {"x": i})
    assert main([*base, "--plan"]) == 3
    assert "REFUSED: the end-to-end test set" in capsys.readouterr().out


def test_a_thin_blame_is_not_ranked_on(tmp_path):
    # the starting blame: too few failing runs to rank, so the loop refuses before any run
    p = cs.project(tmp_path / "a" / ".fiden")
    traces = cs.record(p)
    imp = _improver(p, traces, min_failing=1000)
    plan = imp.plan()
    assert plan["refusal"].startswith("the blame ranking is too thin") and "--min-failing" in plan["refusal"]
    with pytest.raises(ImproveRefused, match="too thin"):
        imp.run()
    assert imp.spent == 0
    # after an accepted change the new config fails less: a re-blame below the minimum stops the loop
    full = _improver(p, traces).run()
    left = full.blames[1]["failing"]
    assert 0 < left < full.blames[0]["failing"]
    q = cs.project(tmp_path / "b" / ".fiden")
    res = _improver(q, cs.record(q), min_failing=left + 1).run()
    assert [s.verdict for s in res.steps] == ["ACCEPTED"]
    assert res.stop.startswith(f"the blame ranking is too thin: {left} failing train run(s)")
    assert res.blames[1]["thin"] is True and res.gates == 1


def test_improve_gates_each_step_with_the_gate_design(tmp_path, monkeypatch, capsys):
    _cli_setup(tmp_path, monkeypatch)
    (tmp_path / "fiden.toml").write_text('[gate]\ndesign = "paired-v2"\ndraws = 1000\n')
    base = ["improve", "proj.py:project", "--traces", "runs.jsonl", "--judge", "judge.py:make",
            "--proposers", "sweep", "--rounds", "2", "--stronger", "strong", "--quiet", "--max-steps", "1"]  # fmt: skip
    assert main([*base, "--out", "imp"]) == 0
    gate = json.loads((tmp_path / "imp" / "step-1-reviewer" / "gate.json").read_text())
    assert gate["design"]["name"] == "paired-v2" and gate["design"]["settings"]["draws"] == 1000
    capsys.readouterr()
    assert main([*base, "--out", "imp2", "--design", "paired-v1"]) == 0  # the flag overrides fiden.toml
    step = json.loads((tmp_path / "imp2" / "step-1-reviewer" / "gate.json").read_text())
    assert step["design"]["name"] == "paired-v1"
