"""A fiden.toml value of the wrong type is a usage error (exit 64) that names the key, never a crash."""

from __future__ import annotations

import re

import pytest

from fiden import cli, settings


@pytest.mark.parametrize(
    ("toml", "says"),
    [
        ("project = 5", "project must be a string, file.py:attr or module:attr, not the number 5"),
        ("[project]\nx = 1", "project must be a string, file.py:attr or module:attr, not a table"),
        ("traces = 5", "traces must be a string, a path relative to fiden.toml, not the number 5"),
        ('workdir = ["a"]', "workdir must be a string, a path relative to fiden.toml, not an array"),
        ("draft = 3", "[draft] must be a table, not the number 3"),
        ("gate = true", "[gate] must be a table, not true/false"),
        ('[review]\nport = "x"', "review.port must be a whole number, not 'x'"),
        ("[draft]\nllm = 4", "draft.llm must be a string, not the number 4"),
    ],
)
def test_a_wrong_typed_key_is_a_usage_error_naming_it(tmp_path, monkeypatch, capsys, toml, says):
    (tmp_path / "fiden.toml").write_text(toml + "\n")
    with pytest.raises(ValueError, match="fiden.toml: .*" + re.escape(says)):
        settings.load(tmp_path)
    monkeypatch.chdir(tmp_path)
    assert cli.run(["eval"]) == 64  # the installed command's exit: a usage error, not a crash (70)
    assert says in capsys.readouterr().err


def test_every_mistake_is_reported_at_once(tmp_path):
    (tmp_path / "fiden.toml").write_text('project = 5\ntraces = 1\nunknwn = "x"\n')
    with pytest.raises(ValueError) as exc:
        settings.load(tmp_path)
    assert "project must be" in str(exc.value) and "traces must be" in str(exc.value)
    assert "unknown key 'unknwn'" in str(exc.value)


def test_well_typed_values_load(tmp_path):
    (tmp_path / "fiden.toml").write_text(
        'project = "p.py:project"\n[review]\nport = 9000\n[draft]\nllm = "x:y"\n'
    )
    s = settings.load(tmp_path)
    assert s.project.endswith("p.py:project") and s.review_port == 9000 and s.draft_llm == "x:y"
