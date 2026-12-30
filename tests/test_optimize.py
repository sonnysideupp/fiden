import json

import pytest

import fiden as fd
from fiden.llm import ScriptedChat
from fiden.optimize import Optimizer, Param, ReflectiveProposer, SearchSpace, SweepProposer
from fiden.ship import commit_branch, render_report, write_outputs


def test_space_rejects_out_of_space_changes():
    space = SearchSpace([Param("k", [0, 2]), Param("text", text=True, max_chars=10)])
    base = {"k": 0, "text": "a", "fixed": 1}
    space.validate({"k": 2, "text": "b", "fixed": 1}, base)
    for bad in (
        {"k": 3, "text": "a", "fixed": 1},
        {"k": 0, "text": "a", "fixed": 2},
        {"k": 0, "text": "x" * 11, "fixed": 1},
    ):
        with pytest.raises(ValueError):
            space.validate(bad, base)
    with pytest.raises(ValueError):
        SearchSpace([Param("k"), Param("k")])


def test_sweep_finds_and_gates_a_fix(tiny):
    report = Optimizer(tiny, [SweepProposer()], rounds=4, verbose=False).run()
    assert report.gate is not None and report.gate.accepted
    assert report.best_config["few_shot_k"] == 4 and report.best_config["max_attempts"] >= 2
    ids = [set(report.train_ids), set(report.val_ids), set(report.test_ids)]
    assert not (ids[0] & ids[1] or ids[0] & ids[2] or ids[1] & ids[2])
    assert all(
        e.val is not None for e in report.history if not e.pruned and e.vs_parent and e.vs_parent["delta"] > 0
    )
    assert any(e.pruned for e in report.history)  # clearly-worse candidates are abandoned early
    md = render_report(report)
    assert "Accepted" in md and "`few_shot_k`" in md and "How it was found" in md
    assert "| before |" in md and "| train | val | test |" in md


ACTIVE_RULE = "Headcount questions count only current staff: add status = 'active'."


def test_reflective_proposer_edits_text_from_failures(tiny):
    tiny.base_config = {**tiny.base_config, "few_shot_k": 0, "max_attempts": 2}
    seen = []

    def reply(prompt):
        seen.append(prompt)
        assert "Failure groups" in prompt and "held-out" not in prompt.lower().split("## failure groups")[1]
        return json.dumps(
            [
                {
                    "changes": {"instructions": "You write SQLite queries. " + ACTIVE_RULE},
                    "targets": "counts",
                    "rationale": "active only",
                },
                {"changes": {"not_a_param": 1}, "rationale": "should be dropped"},
                {"changes": {"few_shot_k": 99}, "rationale": "illegal value"},
            ]
        )

    report = Optimizer(tiny, [ReflectiveProposer(ScriptedChat(reply))], rounds=1, verbose=False).run()
    assert ACTIVE_RULE in report.best_config["instructions"]
    assert len(report.history) == 2  # base + the one legal proposal
    assert report.gate.accepted is False or report.gate.primary.delta > 0
    train_questions = {c.inputs["question"] for c in tiny.cases if c.id in report.train_ids}
    held_questions = {c.inputs["question"] for c in tiny.cases if c.id in report.val_ids + report.test_ids}
    assert any(q in seen[0] for q in train_questions)
    assert not any(q in seen[0] for q in held_questions - train_questions)


def test_results_are_cached(tiny):
    first = Optimizer(tiny, [SweepProposer()], rounds=1, verbose=False)
    first.run()
    second = Optimizer(tiny, [SweepProposer()], rounds=1, verbose=False)
    second.run()
    assert first.evaluations > 0 and second.evaluations == 0


def test_cached_runs_count_against_the_budget_like_fresh_ones(tiny):
    """Optimizers run one after another on one cache get the same budget: the base config's runs (and
    the gate's base runs) are charged to each, made or reused, so the second does not search longer."""
    est = Optimizer(tiny, [SweepProposer()], verbose=False).estimate()
    cap = est["base"] + est["gate"] + 3 * est["per_candidate"]
    first = Optimizer(tiny, [SweepProposer()], rounds=3, verbose=False, max_runs=cap)
    a = first.run()
    second = Optimizer(tiny, [SweepProposer()], rounds=3, verbose=False, max_runs=cap)
    b = second.run()
    assert a.cost["cached"] == 0 and a.cost["charged"] == a.cost["runs"] == first.evaluations
    assert b.cost["runs"] == 0 and b.cost["cached"] == b.cost["charged"] == a.cost["charged"]
    assert b.cost["by_proposer"] == a.cost["by_proposer"]  # charged runs: the same, phase by phase
    assert b.cost["cached_by_proposer"]["base"] == est["base"]
    assert [e.key for e in b.history] == [e.key for e in a.history]  # the same search, not a longer one
    assert a.cost["charged"] <= cap and b.cost["charged"] <= cap
    for r in (a, b):  # the budget, not the rounds, is what stopped both
        assert any(m.startswith("budget: stopping the search") for m in r.messages)
    # a cache entry read twice in one optimization is charged once
    third = Optimizer(tiny, [], verbose=False)
    train = tiny.splits().train
    third.run_suite(tiny.primary, tiny.base_config, train)
    third.run_suite(tiny.primary, tiny.base_config, train)
    assert third.reused == len(train) * tiny.trials and third.evaluations == 0


def test_the_report_says_what_was_made_and_what_was_reused(tiny):
    Optimizer(tiny, [SweepProposer()], rounds=1, verbose=False).run()
    text = render_report(Optimizer(tiny, [SweepProposer()], rounds=1, verbose=False, max_runs=5000).run())
    assert "runs charged (0 made now," in text and "of 5000 runs charged" in text


def test_no_improvement_means_no_proposal(tiny):
    tiny.space = SearchSpace([Param("instructions", text=True)])
    report = Optimizer(tiny, [SweepProposer()], verbose=False).run()
    assert not report.improved and report.gate is None
    assert "nothing is proposed" in render_report(report)


def test_guards_are_checked(tiny):
    guard_cases = [c for c in tiny.cases if "top" in c.tags][:6]
    tiny.guards = [fd.Suite("top earners", guard_cases, tiny.scorer)]
    report = Optimizer(tiny, [SweepProposer()], rounds=3, verbose=False).run()
    assert any(c.name == "guard: top earners" for c in report.gate.checks)


def test_outputs_and_local_branch(tiny, tmp_path):
    import subprocess

    report = Optimizer(tiny, [SweepProposer()], rounds=3, verbose=False).run()
    paths = write_outputs(report, tmp_path / "out")
    assert json.loads(paths["config"].read_text()) == report.best_config
    assert json.loads(paths["run"].read_text())["accepted"] is True

    repo = tmp_path / "repo"
    repo.mkdir()

    def git(*a):
        return subprocess.run(
            ["git", *a], cwd=repo, check=True, capture_output=True, text=True
        ).stdout.strip()

    git("init", "-q", "-b", "main")
    git("config", "user.email", "t@example.com")
    git("config", "user.name", "t")
    (repo / "a.txt").write_text("a")
    git("add", ".")
    git("commit", "-qm", "init")
    sha = commit_branch(repo, "fiden/fix", {"agent_config.json": paths["config"].read_text()}, "fiden fix")
    assert git("rev-parse", "fiden/fix") == sha and git("rev-parse", "--abbrev-ref", "HEAD") == "main"
    # uncommitted work is never swept into the commit, and the tree is left as it was
    (repo / "a.txt").write_text("dirty")
    sha2 = commit_branch(repo, "fiden/fix2", {"x": "y"}, "m")
    assert git("show", f"{sha2}:a.txt") == "a" and git("show", f"{sha2}:x") == "y"
    assert (repo / "a.txt").read_text() == "dirty" and not (repo / "x").exists()
    with pytest.raises(RuntimeError, match="already exists"):
        commit_branch(repo, "fiden/fix2", {"x": "z"}, "m")


def test_proposers_are_interleaved_under_the_cap(tiny):
    class Fixed:
        name = "fixed"

        def propose(self, state):
            from fiden.optimize import Candidate

            return [Candidate({**state.best.config, "instructions": "x " + ACTIVE_RULE}, "fixed", "rule")]

    opt = Optimizer(tiny, [SweepProposer(), Fixed()], rounds=1, max_candidates=2, verbose=False)
    report = opt.run()
    assert [e.candidate.origin for e in report.history[1:]] == ["sweep", "fixed"]


def test_reflect_logs_why_proposals_are_dropped(tiny):
    llm = ScriptedChat([json.dumps([{"rationale": "no changes"}, {"changes": {"bogus": 1}}])])
    opt = Optimizer(tiny, [ReflectiveProposer(llm)], rounds=1, verbose=False)
    report = opt.run()
    log = "\n".join(report.messages)
    assert "no changes" in log and "non-parameters ['bogus']" in log and "0 usable of 2" in log


def test_a_learning_proposer_gets_another_round_after_one_without_a_win(tiny):
    # the code proposer reads its earlier tries: one losing proposal must not end the search
    from fiden.optimize import Candidate

    class Learner:
        name = "learner"
        learns = True

        def __init__(self):
            self.calls = 0

        def propose(self, state):
            self.calls += 1
            text = "x" if self.calls == 1 else "x " + ACTIVE_RULE  # the second try is the fix
            return [Candidate({**state.best.config, "instructions": text}, "learner", f"try {self.calls}")]

    learner = Learner()
    report = Optimizer(tiny, [learner], rounds=3, verbose=False).run()
    assert learner.calls >= 2 and report.best_config["instructions"].endswith(ACTIVE_RULE)

    once = Learner()
    Optimizer(tiny, [once], rounds=3, patience=1, verbose=False).run()
    assert once.calls == 1  # --patience 1: the old rule


def test_no_gate_searches_without_running_a_test_case(tiny):
    report = Optimizer(tiny, [SweepProposer()], rounds=4, verbose=False, gate=False).run()
    assert report.gate is None and report.best_config["few_shot_k"] == 4  # found on validation, not gated
    assert report.baseline_test is None and report.best_test is None
    assert any("not run (--no-gate)" in m for m in report.messages)
    md = render_report(report)
    assert "**Not gated**" in md and "No candidate beat" not in md and "`few_shot_k` | 0 | 4" in md
    gated = Optimizer(tiny, [SweepProposer()], rounds=4, verbose=False)
    assert gated.estimate()["gate"] > 0 and Optimizer(tiny, [], gate=False).estimate()["gate"] == 0
