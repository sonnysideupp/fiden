"""The code version a gate's runs and looks are keyed on (`fiden.provenance.code_digest`) is the
project's code, not fiden's output: `fiden gate --out DIR` written inside the project, unversioned or
an untracked directory of a repository, must not make the next gate on the same code see new code,
re-run everything, and spend another look of the test set's alpha."""

from __future__ import annotations

import json
import subprocess

import pytest

from fiden import cli, exit_codes
from fiden.project import load_project
from fiden.provenance import OUTPUT_MARKER, code_digest, output_dir

PROJECT = """
import fiden as fd
cases = [fd.Case(f"c{i:02d}", {"q": i}) for i in range(40)]
def build(cfg):
    return lambda q: "yes" if cfg["mode"] == "good" or q % 3 == 0 else "no"
project = fd.Project("dig", build, {"mode": "bad"}, cases, lambda c, o, t: o == "yes",
                     fd.SearchSpace([fd.Param("mode", choices=["bad", "good"])]), workdir=".fiden")
"""


def _digest() -> str:
    return code_digest(load_project("proj.py:project", fresh=True))


@pytest.mark.parametrize("git", [False, True], ids=["unversioned", "untracked-in-a-repo"])
def test_a_gate_written_inside_the_project_does_not_change_its_code(tmp_path, monkeypatch, capsys, git):
    monkeypatch.chdir(tmp_path)
    if git:
        subprocess.run(["git", "init", "-q"], check=True)
    (tmp_path / "proj.py").write_text(PROJECT)
    (tmp_path / "c.json").write_text(json.dumps({"mode": "good"}))
    before = _digest()
    # the val check's run: its record (.fiden/val_evals.jsonl) is in the work dir, not the code
    assert cli.run(["eval", "proj.py:project", "--split", "val", "--config", "c.json", "--quiet"]) == 0
    assert (tmp_path / ".fiden" / "val_evals.jsonl").is_file() and _digest() == before
    argv = ["gate", "proj.py:project", "--candidate", "c.json", "--out", "out"]
    assert cli.run(argv) == exit_codes.ACCEPTED
    assert (tmp_path / "out" / "gate.json").exists() and (tmp_path / "out" / OUTPUT_MARKER).exists()
    assert _digest() == before
    capsys.readouterr()
    assert cli.run(argv) == exit_codes.ACCEPTED  # was INSUFFICIENT_EVIDENCE: a "new" look, alpha spent
    captured = capsys.readouterr()
    assert "(0 made, 14 reused)" in captured.out + captured.err


def test_only_marked_directories_are_left_out(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "proj.py").write_text(PROJECT)
    base = _digest()
    (tmp_path / "data").mkdir()
    (tmp_path / "data" / "rows.csv").write_text("a,b\n")
    with_data = _digest()
    assert with_data != base  # a data file next to the code is part of it
    (output_dir(tmp_path / "results") / "report.md").write_text("# a report\n")
    assert _digest() == with_data
