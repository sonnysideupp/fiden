"""One candidate, one alpha budget per test-set generation (`fiden.evals.continuation`,
`fiden.evals.identity`): re-gates after unrelated commits, with other trials, on an edited test set, a
`fiden eval` of the test split and continuations all spend from it. Scripted agents only."""

import random
from pathlib import Path

import pytest

import fiden as fd
from fiden import cli
from fiden.actions import run_eval, run_gate
from fiden.evals.continuation import gate_looks, link_testsets
from fiden.evals.gate import GateLedger, project_fingerprint
from fiden.evals.identity import Candidate


def coin(config):
    """An agent that ignores the candidate knob: every candidate is a true null."""

    def agent(q: str, i: int) -> str:
        return "right" if random.random() < 0.5 else "wrong"

    return agent


def steady(config):
    def agent(q: str, i: int) -> str:
        return "right" if i % 4 else ("right" if config.get("label") else "wrong")

    return agent


def exact(case, output, trace=None):
    return output == "right"


def project(tmp_path, n=40, code="v1", build=coin, cases=None):
    cases = cases or [
        fd.Case(f"c{i}", {"q": f"question {i} about topic {i * 7919}", "i": i}) for i in range(n)
    ]
    return fd.Project("budget", build, {"label": 0}, cases, exact, fd.SearchSpace([fd.Param("label", [0, 1, 2])]),
                      fractions=(0.0, 0.0, 1.0), workdir=str(Path(tmp_path) / ".fiden"), code_version=code,
                      case_text=None)  # fmt: skip


def test_the_candidate_is_the_change_from_the_base_config_and_code():
    a = Candidate({"label": 1}, "v1", {"label": 0}, "v1")
    assert (
        a.id == Candidate({"label": 1}, "v2", {"label": 0}, "v2").id
    )  # an unrelated commit: the same change
    assert a.id != Candidate({"label": 1}, "v2", {"label": 0}, "v1").id  # other code: another candidate
    assert Candidate({"label": 0}, "v1", {"label": 0}, "v1").is_reference
    edited = Candidate({"label": 0}, "v2", {"label": 0}, "v1")  # a prompt edited in the source
    assert not edited.is_reference and edited.code_changed and not edited.config_changed


def test_re_gates_after_commits_and_with_more_trials_spend_one_budget(tmp_path):
    random.seed(0)
    # paired-v1: its sign test spends its exact size, less than the level, and leaves the rest
    first = run_gate(project(tmp_path), {"label": 1}, early_stop="off", design="paired-v1")
    gid = first.evidence["gate"]
    assert first.evidence["level"] == pytest.approx(0.05)
    for k in range(1, 4):
        again = run_gate(
            project(tmp_path, code=f"commit-{k}"),
            {"label": 1},
            early_stop="off",
            trials=1 + k % 2,
            design="paired-v1",
        )
        assert again.evidence["gate"] == gid  # the same candidate on the same test set: the same gate
    looks = gate_looks(Path(tmp_path) / ".fiden", gid)
    assert len(looks.looks) == 4 and all(x.rule == "fixed" for x in looks.looks)
    assert looks.spent <= 0.05 + 1e-12  # each decided at what the earlier ones left
    levels = [x.level for x in looks.looks]
    assert levels == sorted(levels, reverse=True) and levels[1] < 0.05
    assert all(x.level == pytest.approx(0.05 - sum(y.alpha_spent for y in looks.looks[:i]))
               for i, x in enumerate(looks.looks))  # fmt: skip


def test_a_re_gate_answered_by_the_cache_is_the_same_look(tmp_path):
    random.seed(1)
    p = project(tmp_path)
    first = run_gate(p, {"label": 1}, early_stop="off")
    again = run_gate(p, {"label": 1}, early_stop="off")
    assert again.verdict == first.verdict and again.evidence["level"] == pytest.approx(0.05)
    looks = gate_looks(p.workdir, first.evidence["gate"]).looks
    assert len(looks) == 1  # read again, not looked again: nothing more spent


def test_editing_a_test_case_keeps_the_generation_and_its_spent_alpha(tmp_path):
    random.seed(2)
    p = project(tmp_path)
    first = run_gate(p, {"label": 1}, early_stop="off")
    cases = list(p.cases)
    cases[3] = fd.Case("c3", {"q": "question 3, reworded", "i": 3})  # one case edited: a new fingerprint
    edited = project(tmp_path, cases=cases)
    assert project_fingerprint(edited) != project_fingerprint(p)
    again = run_gate(edited, {"label": 1}, early_stop="off")
    assert (
        again.evidence["generation"] == first.evidence["generation"]
        and again.evidence["gate"] == first.evidence["gate"]
    )
    assert again.evidence["level"] < 0.05
    fresh = [fd.Case(f"n{i}", {"q": f"a new question {i} on {i * 31}", "i": i}) for i in range(40)]
    renewed = run_gate(project(tmp_path, cases=fresh), {"label": 1}, early_stop="off")
    assert (
        renewed.evidence["generation"] != first.evidence["generation"]
    )  # a mostly new test set: a fresh budget
    assert renewed.evidence["level"] == pytest.approx(0.05)


def test_the_null_false_accept_rate_over_ten_re_gates_stays_under_alpha(tmp_path):
    """The reviewer's re-gate simulation in miniature: a null candidate gated again after each of nine
    unrelated commits accepts in at most alpha of the experiments (7.5% in the review, when each
    re-gate had the full alpha; 2% over 200 experiments now). The full run is the review's n02."""
    random.seed(3)
    accepted = 0
    sims = 40
    for sim in range(sims):
        tmp = tmp_path / f"sim{sim}"  # one work dir per experiment, under pytest's tmp_path
        for k in range(10):
            if (
                run_gate(project(tmp, code=f"commit-{k}"), {"label": 1}, early_stop="off").verdict
                == "ACCEPTED"
            ):
                accepted += 1
                break
    assert accepted <= 2  # 5% of 40


def test_a_continuation_on_other_code_is_refused(tmp_path):
    cases = [fd.Case(f"c{i}", {"q": f"question {i}", "i": i}) for i in range(12)]
    p = project(tmp_path, build=steady, cases=cases)
    first = run_gate(p, {"label": 1})
    assert first.verdict == "INSUFFICIENT_EVIDENCE"
    gid = first.evidence["gate"]
    more = cases + [fd.Case(f"g{i}", {"q": f"a new one {i}", "i": 100 + i}) for i in range(12)]
    moved = project(tmp_path, code="v2", build=steady, cases=more)
    link_testsets(p.workdir, project_fingerprint(moved, more), first.fingerprint)
    cont = {"gate": gid, "looks": gate_looks(p.workdir, gid), "target_effect": None}
    r = run_gate(moved, {"label": 1}, test=more, test_version="v1", continuation=cont)
    assert r.verdict == "INCONCLUSIVE" and "the code changed" in r.headline
    assert len(gate_looks(p.workdir, gid).looks) == 1  # no look


def test_a_continuation_whose_earlier_runs_were_drawn_again_is_refused(tmp_path):
    from fiden.evals.runtime import EvalRuntime

    cases = [fd.Case(f"c{i}", {"q": f"question {i}", "i": i}) for i in range(12)]
    p = project(tmp_path, build=steady, cases=cases)
    first = run_gate(p, {"label": 1}, early_stop="off", run_anyway=True)  # 3 better: not enough
    assert first.verdict == "INSUFFICIENT_EVIDENCE" and first.candidate_run is not None
    gid = first.evidence["gate"]

    more = cases + [fd.Case(f"g{i}", {"q": f"a new one {i}", "i": 100 + i}) for i in range(12)]
    grown = project(tmp_path, build=steady, cases=more)
    link_testsets(p.workdir, project_fingerprint(grown, more), first.fingerprint)
    cont = {"gate": gid, "looks": gate_looks(p.workdir, gid), "target_effect": None}
    no_cache = EvalRuntime(
        grown, cache=False
    )  # `fiden gate --continue DIR --no-cache`: every run drawn again
    r = run_gate(grown, {"label": 1}, test=more, test_version="v1", continuation=cont, early_stop="off",
                 runtime=no_cache)  # fmt: skip
    assert r.verdict == "INCONCLUSIVE" and "drawn again" in r.headline
    assert len(gate_looks(p.workdir, gid).looks) == 1  # no look


def test_each_code_version_evaluated_on_the_test_split_is_a_look_that_spends(tmp_path):
    random.seed(5)
    run_eval(project(tmp_path, code="edit-0"), None, "test", allow_test=True)  # the reference: no look
    wd = Path(tmp_path) / ".fiden"
    p = project(tmp_path, code="edit-0")
    assert GateLedger(wd).uses(project_fingerprint(p)) == 0
    for k in range(1, 4):
        run_eval(project(tmp_path, code=f"edit-{k}"), None, "test", allow_test=True)
    assert GateLedger(wd).uses(project_fingerprint(p)) == 3  # each edit is a candidate
    # a gate of an evaluated code version reads what that look saw, at the level it reserved; new
    # runs on it get nothing (`fiden eval` spent what was left)
    gen = GateLedger(wd).generation(project_fingerprint(p))
    who = Candidate({"label": 0}, "edit-3", {"label": 0}, "edit-0")
    from fiden.evals.continuation import gate_id

    looks = gate_looks(wd, gate_id(gen, who)).looks
    assert [x.rule for x in looks] == ["eval"] and looks[0].level == pytest.approx(0.05)


def test_blame_and_checks_ci_refuse_the_test_split_without_allow_test(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "proj.py").write_text("import fiden as fd\nproject = None\n")
    for argv in (
        ["blame", "proj.py:project", "--split", "test"],
        ["checks", "ci", "proj.py:project", "--split", "all"],
    ):
        with pytest.raises(SystemExit, match="--allow-test"):
            cli.main(argv)
