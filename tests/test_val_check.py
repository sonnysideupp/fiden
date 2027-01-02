"""The gate's val check (fiden.evals.valcheck): a candidate config goes to validation, which spends no
test look, before a gate spends one on it. The sealed and MCP paths are in test_sealed.py and
test_mcp.py; this is the unsealed command line, what counts as a recorded result, and where the
check does not apply."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest
from test_sealed_attack import make_repo


@pytest.fixture
def repo(tmp_path, monkeypatch):
    """The memo project, with a base config that already works (solver "formula"), so a candidate
    can be worse than it, and two candidates: one worse, one the same."""
    root = make_repo(tmp_path / "repo")
    app = root / "app.py"
    app.write_text(app.read_text().replace('"solver": "none", "scribble"', '"solver": "formula", "scribble"'))
    (root / "worse.json").write_text(json.dumps({"solver": "none"}))
    (root / "same.json").write_text(json.dumps({"notes": "nothing => no"}))
    monkeypatch.chdir(root)
    sys.modules.pop("app", None)
    yield root
    sys.modules.pop("app", None)


def looks(root: Path) -> int:
    """The test set's looks so far, as the gate ledger counts them."""
    from fiden import actions
    from fiden import settings as settings_mod
    from fiden.evals.gate import GateLedger, project_fingerprint

    project = actions.configured_project(settings_mod.load(start=root))
    return GateLedger(project.workdir).uses(project_fingerprint(project, project.splits().test))


def test_a_gate_without_a_validation_result_is_refused_and_spends_nothing(repo, capsys):
    from fiden.cli import run

    assert run(["gate", "--candidate", "same.json", "--out", "g", "--quiet"]) == 64
    err = capsys.readouterr().err
    assert "refused, nothing was run" in err and "no recorded validation result" in err
    assert "fiden eval --split val --config same.json" in err and "--skip-val-check" in err
    assert not (repo / "g").exists() and looks(repo) == 0
    # the free check first: it scores the base config too, and says the gate may go ahead
    assert run(["eval", "--split", "val", "--config", "same.json", "--quiet"]) == 0
    out = capsys.readouterr().out
    assert "val check: passed: validation mean base 100.0%, candidate 100.0%" in out
    assert "the gate may judge it now: fiden gate --candidate same.json" in out
    # a tie passes the check; the gate then judges it (here: a base config that passes everything
    # leaves no room to be shown better, INSUFFICIENT_EVIDENCE)
    assert run(["gate", "--candidate", "same.json", "--out", "g", "--quiet"]) == 3
    gate = json.loads((repo / "g" / "gate.json").read_text())
    assert gate["val_check"]["status"] == "passed" and gate["val_check"]["skipped"] is False
    assert gate["val_check"]["delta"] == 0


def test_a_candidate_worse_on_validation_is_refused_unless_told_to_go_ahead(repo, capsys):
    from fiden.cli import run

    assert run(["eval", "--split", "val", "--config", "worse.json", "--quiet"]) == 0
    assert "val check: worse than the base config" in capsys.readouterr().out
    assert run(["gate", "--candidate", "worse.json", "--out", "g", "--quiet"]) == 64
    err = capsys.readouterr().err
    assert "worse than the base config on validation (base 100.0%, candidate 0.0%" in err
    assert "would most likely reject it" in err and looks(repo) == 0
    # the override: the gate runs, and gate.json says it went ahead unchecked
    assert run(["gate", "--candidate", "worse.json", "--out", "g", "--quiet", "--skip-val-check"]) == 1
    assert "WARN  val check: worse than the base config" in capsys.readouterr().out
    check = json.loads((repo / "g" / "gate.json").read_text())["val_check"]
    assert check["status"] == "worse" and check["skipped"] is True
    assert check["candidate"]["mean"] == 0.0 and check["base"]["mean"] == 1.0 and check["delta"] == -1.0


def test_a_result_counts_for_the_code_and_the_validation_cases_it_was_made_on(repo):
    from fiden import actions
    from fiden import settings as settings_mod
    from fiden.evals import valcheck

    def project():
        sys.modules.pop("app", None)
        return actions.configured_project(settings_mod.load(start=repo))

    p = project()
    config = actions.full_config(p, {"notes": "nothing => no"})
    assert valcheck.check(p, config).status == "missing"
    actions.run_eval(p, config, "val")
    assert valcheck.check(p, config).status == "missing_base"  # run_eval records only what it ran
    actions.run_eval(p, dict(p.base_config), "val")
    assert valcheck.check(project(), config).status == "passed"
    # an edit to the agent's code is a new version: what validation said about the old one does not count
    (repo / "app.py").write_text((repo / "app.py").read_text() + "\n# a prompt edit\n")
    assert valcheck.check(project(), config).status == "missing"
    # nor does a result on only part of the split (a validation that stopped early)
    p = project()
    half = actions.run_eval(p, config, "train").result  # not the val cases at all
    assert valcheck.record(p, config, half, "test") is None


def test_the_check_does_not_apply_without_a_validation_split(tmp_path, monkeypatch):
    import fiden as fd
    from fiden.evals import valcheck
    from fiden.onboard.doctor import Doctor

    cases = [fd.Case(f"c{i}", {"q": i}, i, meta={"split": "train" if i % 2 else "test"}) for i in range(20)]
    project = fd.Project(name="noval", build=lambda config: (lambda q: q), base_config={"k": 1}, cases=cases,
                         scorer=lambda out, case: out == case.expected, workdir=str(tmp_path / ".fiden"))  # fmt: skip
    assert not project.splits().val
    vc = valcheck.require(project, {"k": 2})  # nothing to check: no refusal, and gate.json says why
    assert vc.status == "no_val_split" and vc.ok and "no validation split" in vc.line()
    monkeypatch.setitem(sys.modules, "noval_project", type(sys)("noval_project"))
    sys.modules["noval_project"].project = project
    doctor = Doctor(project="noval_project:project", environ={}).run()
    check = next(c for c in doctor.checks if c.name == "val check")
    assert check.status == "WARN" and "does not apply" in check.detail


def test_optimize_records_what_it_validated_so_its_candidate_can_be_gated(example, tmp_path, monkeypatch):
    from fiden.cli import run
    from fiden.evals import valcheck

    monkeypatch.chdir(tmp_path)
    assert (
        run(["optimize", example.spec, "--rounds", "1", "--proposers", "sweep", "--out", "opt", "--quiet"])
        == 0
    )
    best = json.loads((tmp_path / "opt" / "config.json").read_text())
    rec = [json.loads(line) for line in (tmp_path / ".fiden" / valcheck.LEDGER).read_text().splitlines()]
    assert {r["source"] for r in rec} == {"optimize"} and len(rec) == 2  # the base config and the best
    assert best != example.project.base_config  # a candidate that changes something ...
    assert (
        run(["gate", example.spec, "--candidate", "opt/config.json", "--quiet"]) != 64
    )  # ... gated, not refused


def test_a_re_gate_of_a_candidate_that_had_a_look_is_not_asked_again(repo, capsys):
    """A look at this test set already spent for the candidate: a re-gate opens no fresh one (it carries,
    re-reads or spends the alpha left), so a val result made stale by a commit does not block it."""
    from fiden.cli import run

    assert run(["gate", "--candidate", "worse.json", "--out", "g", "--quiet", "--skip-val-check"]) == 1
    assert looks(repo) == 1
    (repo / "app.py").write_text((repo / "app.py").read_text() + "\n# a prompt edit\n")
    sys.modules.pop("app", None)
    capsys.readouterr()
    assert run(["gate", "--candidate", "worse.json", "--out", "g2", "--quiet"]) != 64
    check = json.loads((repo / "g2" / "gate.json").read_text())["val_check"]
    assert check["status"] == "not_applicable" and "had a look at this test set already" in check["why"]
    # a candidate that never had one still is
    assert run(["gate", "--candidate", "same.json", "--quiet"]) == 64
