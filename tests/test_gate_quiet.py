"""`fiden gate --quiet`: the verdict, its summary and what did not pass; no progress, case table, DESIGN,
STOP or TIME lines. Everything else stays in gate.json."""

from __future__ import annotations

import json

from fiden import cli

PROJECT = """
import fiden as fd

def build(config):
    return lambda i: "ok" if config["good"] or i % 4 == 0 else "bad"

project = fd.Project("quiet", build, {"good": False}, [fd.Case(f"c{i}", {"i": i}) for i in range(24)],
                     lambda case, out, trace=None: out == "ok", fd.SearchSpace([fd.Param("good", [False, True])]),
                     fractions=(0.0, 0.0, 1.0), case_text=None)
"""


def _gate(tmp_path, monkeypatch, capsys, *flags):
    monkeypatch.chdir(tmp_path)
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.setenv("NO_COLOR", "1")
    (tmp_path / "quiet_proj.py").write_text(PROJECT)
    (tmp_path / "cand.json").write_text('{"good": true}')
    code = cli.main(["gate", "quiet_proj.py:project", "--candidate", "cand.json", *flags])
    out, err = capsys.readouterr()
    return code, out, err


def test_quiet_keeps_the_verdict_and_drops_the_diagnostics(tmp_path, monkeypatch, capsys):
    code, out, err = _gate(tmp_path, monkeypatch, capsys, "--quiet", "--out", "g")
    assert code == 0, out
    lines = out.splitlines()
    assert "ACCEPTED" in lines and any(line.startswith("report: g/report.html") for line in lines)
    assert any(line.startswith("✓ ACCEPTED") for line in lines) and "test pass rate" in out  # the card
    assert not [line for line in lines if line.startswith(("PASS ", "DESIGN ", "STOP ", "TIME "))]
    assert "CASE " not in out and "c1 " not in out  # no case table
    assert err == ""  # no progress
    saved = json.loads((tmp_path / "g" / "gate.json").read_text())
    assert saved["verdict"] == "ACCEPTED" and saved["checks"] and saved["design"]  # all of it kept


def test_without_quiet_every_check_and_the_diagnostics_print(tmp_path, monkeypatch, capsys):
    code, out, _ = _gate(tmp_path, monkeypatch, capsys)
    assert code == 0, out
    assert "PASS  test improvement" in out and "DESIGN " in out and "TIME  total" in out and "CASE " in out
