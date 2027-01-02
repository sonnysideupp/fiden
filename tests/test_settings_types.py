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


@pytest.mark.parametrize(
    ("toml", "says"),
    [
        (
            "[sandbox]\nmax_shift = 0",
            "sandbox.max_shift must be a share above 0 and at most 1, not the number 0",
        ),
        (
            '[sandbox]\nmax_shift = "10%"',
            "sandbox.max_shift must be a share above 0 and at most 1, not '10%'",
        ),
        (
            "[sandbox]\nmin_fidelity = 80",
            "sandbox.min_fidelity must be a share from 0 to 1, not the number 80",
        ),
        (
            "[sandbox]\nmax_simulated_rate = true",
            "sandbox.max_simulated_rate must be a share from 0 to 1, not true/false",
        ),
        ("[sandbox]\nmax_shfit = 0.1", "unknown key 'max_shfit' in [sandbox] (did you mean 'max_shift'?)"),
    ],
)
def test_sandbox_limits_are_shares(tmp_path, toml, says):
    (tmp_path / "fiden.toml").write_text(toml + "\n")
    with pytest.raises(ValueError, match="fiden.toml: .*" + re.escape(says)):
        settings.load(tmp_path)


def test_sandbox_limits_reach_the_gate_policy(tmp_path):
    from fiden.evals.gate import GatePolicy

    (tmp_path / "fiden.toml").write_text("[sandbox]\nmax_shift = 0.1\nmin_fidelity = 0.9\n")
    s = settings.load(tmp_path)
    assert s.sandbox == {"max_shift": 0.1, "min_fidelity": 0.9}
    p = GatePolicy.from_settings(s)
    assert (p.max_shift, p.min_fidelity, p.max_simulated_rate) == (0.1, 0.9, GatePolicy().max_simulated_rate)
    assert (
        GatePolicy.from_settings(None) == GatePolicy()
        and GatePolicy.from_settings(s, max_shift=0.3).max_shift == 0.3
    )
