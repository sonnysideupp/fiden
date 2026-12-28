"""After the search, changed params that don't earn their place are reverted before the gate. Each
step is scored on validation only, and the steps the budget has no room for are skipped and logged."""

import fiden as fd
from fiden.evals import exact_match
from fiden.optimize import Candidate, Optimizer, Param, SearchSpace
from fiden.optimize.text import EXAMPLES, block, with_block
from fiden.ship import render_report


class Propose:
    """Proposes one fixed config in round 1."""

    name = "fixed"

    def __init__(self, cfg):
        self.cfg = cfg

    def propose(self, state):
        return [Candidate({**state.best.config, **self.cfg}, self.name, "fixed proposal", state.best.key)]


def _project(tmp_path, demos_fix_b=False, fractions=(0.6, 0.2, 0.2)):
    """`a` fixes cases with i % 4 == 1, `b` those with i % 4 == 3; `notes` does nothing (or, with
    `demos_fix_b`, a few-shot demo block in it does what `b` does)."""
    cases = [fd.Case(f"c{i}", {"i": i, "q": f"case {i} " + "w" * i}, expected=i) for i in range(120)]

    def build(cfg):
        def run(i, q):
            b = cfg["b"] or (demos_fix_b and "[fiden:examples]" in cfg["notes"])
            ok = i % 2 == 0 or (i % 4 == 1 and cfg["a"]) or (i % 4 == 3 and b)
            return i if ok else -1

        return run

    return fd.Project(
        "simplify",
        build,
        {"a": False, "b": False, "notes": "", "style": ""},
        cases,
        exact_match,
        SearchSpace(
            [
                Param("a", [False, True]),
                Param("b", [False, True]),
                Param("notes", text=True),
                Param("style", text=True),
            ]
        ),
        code_version="t",
        workdir=str(tmp_path),
        fractions=fractions,
    )


def test_a_change_that_does_nothing_is_reverted(tmp_path):
    proposal = {"a": True, "notes": "Always double-check the answer."}
    report = Optimizer(_project(tmp_path), [Propose(proposal)], rounds=1, verbose=False).run()
    assert report.best_config == {"a": True, "b": False, "notes": "", "style": ""}
    assert report.gate.accepted
    assert any("revert notes" in m and "not needed" in m for m in report.messages)
    assert any(e.candidate.origin == "simplify" for e in report.history)


def test_parts_that_each_help_are_all_kept(tmp_path):
    report = Optimizer(_project(tmp_path), [Propose({"a": True, "b": True})], rounds=1, verbose=False).run()
    assert report.best_config == {"a": True, "b": True, "notes": "", "style": ""}
    assert sum("kept the change" in m for m in report.messages) == 2


def test_never_reverts_to_the_base_config(tmp_path):
    report = Optimizer(_project(tmp_path), [Propose({"a": True})], rounds=1, verbose=False).run()
    assert report.best_config == {"a": True, "b": False, "notes": "", "style": ""}
    assert not any(m.startswith("simplify") for m in report.messages)


def test_can_be_turned_off(tmp_path):
    proposal = {"a": True, "notes": "Always double-check the answer."}
    opt = Optimizer(_project(tmp_path), [Propose(proposal)], rounds=1, verbose=False, simplify=False)
    assert opt.run().best_config == {"a": True, "b": False, "notes": proposal["notes"], "style": ""}


DEMOS = "Examples of correct runs:\n\nExample 1\nInput: case 3\nOutput: 3"


def test_validation_only_and_reported_as_such(tmp_path):
    proposal = {"a": True, "notes": "Always double-check the answer."}
    report = Optimizer(_project(tmp_path), [Propose(proposal)], rounds=1, verbose=False).run()
    steps = [e for e in report.history if e.candidate.origin == "simplify"]
    assert steps and all(not e.result.traces and e.val is not None for e in steps)
    assert report.cost["by_proposer"]["simplify"] == {"simplify": sum(len(e.val.traces) for e in steps)}
    text = render_report(report)
    assert "| simplify | revert notes to the base value | – |" in text  # no training runs: no train score


def test_demos_that_do_nothing_are_dropped_first(tmp_path):
    notes = with_block("Check the answer.", EXAMPLES, DEMOS)
    report = Optimizer(
        _project(tmp_path), [Propose({"a": True, "notes": notes})], rounds=1, verbose=False
    ).run()
    assert report.best_config == {"a": True, "b": False, "notes": "", "style": ""}
    assert any(
        m.startswith("simplify: drop every few-shot demo (notes) -> val Δ +0.000: not needed")
        for m in report.messages
    )


def test_demos_that_did_the_work_are_kept_and_the_instructions_dropped(tmp_path):
    """Demos alone fix the `b` cases: dropping them is clearly worse, keeping only them is not."""
    notes = with_block("Check the answer.", EXAMPLES, DEMOS)
    project = _project(tmp_path, demos_fix_b=True)
    report = Optimizer(project, [Propose({"notes": notes})], rounds=1, verbose=False).run()
    assert any(
        m.startswith("simplify: drop every few-shot demo") and "kept the change" in m for m in report.messages
    )
    assert any(m.startswith("simplify: keep only the demos") and "not needed" in m for m in report.messages)
    assert block(report.best_config["notes"], EXAMPLES) == DEMOS
    assert report.best_config["notes"] == with_block("", EXAMPLES, DEMOS)  # the instruction text is gone
    assert report.gate.accepted


def test_steps_the_budget_has_no_room_for_are_skipped_and_named(tmp_path):
    proposal = {"a": True, "notes": with_block("Check the answer.", EXAMPLES, DEMOS), "style": "Be brief."}
    project = _project(tmp_path, fractions=(0.4, 0.4, 0.2))  # a large validation split: costly steps
    opt = Optimizer(project, [Propose(proposal)], rounds=1, verbose=False)
    est = opt.estimate()
    opt.max_runs = est["base"] + 2 * est["per_candidate"] + est["gate"]  # room for the proposal, not 5 steps
    report = opt.run()
    val_runs = len(report.val_ids)
    stop = [m for m in report.messages if m.startswith("budget: simplification stopped after")]
    assert stop and "of 5 steps" in stop[0] and f"need up to {val_runs} validation runs each" in stop[0]
    assert "revert a to the base value" in stop[0]  # the last step, named
    assert report.cost["charged"] <= opt.max_runs and report.gate is not None
    assert any(m.startswith("simplify: drop every few-shot demo") for m in report.messages)  # the first ran


def test_simplification_on_its_own_for_an_earlier_candidate(tmp_path):
    """What `fiden simplify` runs: validation only, never a training or test case."""
    project = _project(tmp_path)
    opt = Optimizer(project, [], verbose=False)
    state = opt.simplify_config({"a": True, "notes": "Always double-check the answer."})
    assert state.best.config == {"a": True, "b": False, "notes": "", "style": ""}
    val = {c.id for c in project.splits().val}
    ran = {t.case_id for e in state.history for r in (e.result, e.val) if r is not None for t in r.traces}
    assert ran <= val and opt.charged == sum(len(e.val.traces) for e in state.history)


def test_cli_simplify_writes_the_simplified_config(tmp_path, monkeypatch, capsys):
    import json

    from conftest import EXAMPLE

    from fiden import cli

    monkeypatch.chdir(tmp_path)
    candidate = tmp_path / "config.json"
    candidate.write_text(json.dumps({"max_attempts": 2, "few_shot_k": 4}))
    code = cli.main(["simplify", f"{EXAMPLE / 'project.py'}:project", "--candidate", str(candidate),
                     "--out", str(tmp_path / "s"), "--quiet"])  # fmt: skip
    assert code == 0
    run = json.loads((tmp_path / "s" / "simplify.json").read_text())
    assert [s["step"] for s in run["steps"]][:1] == ["revert few_shot_k to the base value"]
    assert json.loads((tmp_path / "s" / "config.json").read_text()) == run["config"]
    assert run["cost"]["charged"] > 0
    assert "gate it: fiden gate --candidate" in capsys.readouterr().out
