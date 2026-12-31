"""Common mistakes exit 64 (`fiden.exit_codes.USAGE`) with a message naming what is wrong, never 70
with a traceback; the user's own module failing on import is reported as theirs, not fiden's."""

from __future__ import annotations

import pytest

from fiden import cli, exit_codes

PROJECT = (
    "import fiden as fd\n"
    "cases = [fd.Case(f'c{i}', {'q': f'question {i}'}) for i in range(4)]\n"
    "project = fd.Project('p', lambda cfg: lambda q: 'ok', {}, cases, lambda c, o, t: True, workdir='.fiden')\n"
)


@pytest.fixture
def here(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    return tmp_path


def _run(capsys, *argv: str) -> tuple[int, str]:
    code = cli.run(list(argv))
    return code, capsys.readouterr().err


@pytest.mark.parametrize(
    "argv, named",
    [
        (["gate", "proj.py:project", "--candidate", "nope.json"], "nope.json"),
        (["simplify", "proj.py:project", "--candidate", "nope.json"], "nope.json"),
        (["eval", "proj.py:project", "--config", "nope.json"], "nope.json"),
        (["comment", "nope.md"], "nope.md"),
        (["show", "nope.jsonl"], "nope.jsonl"),
        (["gate", "proj.py:project", "--continue", "nope-dir"], "nope-dir"),
    ],
)
def test_a_missing_input_file_exits_64_and_names_it(here, capsys, argv, named):
    (here / "proj.py").write_text(PROJECT)
    code, err = _run(capsys, *argv)
    assert code == exit_codes.USAGE
    assert named in err and "Traceback" not in err and "internal error" not in err


def test_a_candidate_that_is_not_json_exits_64(here, capsys):
    (here / "proj.py").write_text(PROJECT)
    (here / "bad.json").write_text("{not json")
    code, err = _run(capsys, "gate", "proj.py:project", "--candidate", "bad.json")
    assert code == exit_codes.USAGE and "bad.json" in err and "not valid JSON" in err


def test_a_file_read_late_that_the_user_named_is_still_a_usage_error(capsys):
    from fiden.cli import _named_missing

    exc = FileNotFoundError(2, "No such file or directory", "later.jsonl")
    assert _named_missing(exc, ["eval", "--traces=later.jsonl"]) == "later.jsonl"
    assert _named_missing(exc, ["eval"]) is None  # a file fiden itself looked for: a crash


@pytest.mark.parametrize("named_in", ["toml", "cli"])
def test_a_project_file_that_is_not_there_exits_64_from_fiden_toml_as_from_the_command_line(
    here, capsys, named_in
):
    (here / "fiden.toml").write_text('project = "x.py:project"\n')
    code, err = _run(capsys, "eval", *(["x.py:project"] if named_in == "cli" else []))
    assert code == exit_codes.USAGE
    assert "no project at x.py: no such file" in err and "Traceback" not in err
    if named_in == "toml":
        assert "fiden.toml" in err  # where it was named


def test_a_module_that_is_not_there_exits_64(here, capsys):
    code, err = _run(capsys, "eval", "no_such_module:project")
    assert code == exit_codes.USAGE and "no module named 'no_such_module'" in err


def test_a_project_file_without_the_attribute_exits_64(here, capsys):
    (here / "fiden.toml").write_text('project = "x.py:project"\n')
    (here / "x.py").write_text("y = 1\n")
    code, err = _run(capsys, "eval")
    assert code == exit_codes.USAGE
    assert "x.py has no 'project'" in err and "AttributeError" not in err


def test_an_attribute_that_is_not_a_project_exits_64(here, capsys):
    (here / "x.py").write_text("project = 3\n")
    code, err = _run(capsys, "eval", "x.py:project")
    assert code == exit_codes.USAGE and "not a fiden Project" in err


@pytest.mark.parametrize(
    "source, shown",
    [
        ("raise RuntimeError('boom at import')\n", "RuntimeError: boom at import"),
        (
            "import a_dependency_the_user_forgot\n",
            "ModuleNotFoundError: No module named 'a_dependency_the_user_forgot'",
        ),
    ],
)
def test_the_users_module_failing_on_import_is_theirs_with_its_traceback(here, capsys, source, shown):
    (here / "fiden.toml").write_text('project = "x.py:project"\n')
    (here / "x.py").write_text(source)
    code, err = _run(capsys, "eval")
    assert code == exit_codes.INTERNAL  # their code crashed: never a verdict, never a usage error
    assert "Traceback" in err and 'x.py", line 1' in err  # their traceback, pointing at their line
    assert f"fiden: error importing your project x.py: {shown}" in err.splitlines()[-1]
    assert "internal error" not in err


def test_setup_errors_exit_64_never_a_verdicts_code(here, capsys, monkeypatch):
    for var in ("GITHUB_REPOSITORY", "GITHUB_EVENT_PATH"):
        monkeypatch.delenv(var, raising=False)
    (here / "gate.md").write_text("verdict\n")
    code, err = _run(capsys, "comment", "gate.md")  # outside a pull-request run: was 1, REJECTED's code
    assert code == exit_codes.USAGE and "not a pull-request run" in err
    assert _run(capsys, "comment", "gate.md", "--optional")[0] == 0
    (here / "traces.jsonl").write_text("")
    code, err = _run(capsys, "judge", "audit", "--traces", "traces.jsonl")  # was 2, INCONCLUSIVE's code
    assert code == exit_codes.USAGE and "no judge view" in err
    assert _run(capsys, "init")[0] == 0
    code, err = _run(capsys, "init")  # was 1
    assert code == exit_codes.USAGE and "already exists" in err


def test_a_candidate_changing_an_undeclared_key_says_how_to_declare_it(here, capsys):
    (here / "proj.py").write_text(
        PROJECT.replace("lambda q: 'ok', {}", "lambda q: 'ok', {'instructions': 'x'}")
    )
    (here / "c.json").write_text('{"instructions": "y"}')
    code, err = _run(capsys, "gate", "proj.py:project", "--candidate", "c.json")
    assert code == exit_codes.USAGE
    assert "'instructions' is not an optimizable parameter (the project's space declares none)" in err
    assert "fd.Param('instructions', text=True)" in err


def test_eval_on_a_project_with_no_cases_says_so_and_how_to_get_some(here, capsys):
    (here / "proj.py").write_text(PROJECT.replace("for i in range(4)", "for i in range(0)"))
    code, err = _run(capsys, "eval", "proj.py:project")
    assert code == exit_codes.USAGE
    assert "has no cases yet" in err and "fiden tests generate" in err and "fiden tests draft" in err
    assert "--spend-test-look" not in err  # the test split is empty too: it was suggested anyway


@pytest.mark.parametrize(
    "content, said",
    [
        (None, "no such file: export.json"),  # before it complains about --out
        ("", "unrecognized trace format"),
        ("{", "not valid JSON or JSON Lines (line 1, column 2)"),
        ('{"resourceSpans": []}', "no traces in it (otlp)"),
    ],
)
def test_import_names_what_is_wrong_with_the_export(here, capsys, content, said):
    if content is not None:
        (here / "export.json").write_text(content)
    code, err = _run(capsys, "import", "export.json")  # no --out and no fiden.toml either
    assert code == exit_codes.USAGE and said in err and "Traceback" not in err
    if content is not None:
        code, err = _run(capsys, "import", "export.json", "--out", "t.jsonl")
        assert code == exit_codes.USAGE and said in err and "Traceback" not in err
        assert not (here / "t.jsonl").exists()


def test_fiden_refusing_while_the_project_imports_is_fidens_message_not_the_users_error(here, capsys):
    """A damaged work-dir store found while the project module runs (cache_verdicts binds at import)
    is fiden's refusal, exit 64 with its message, not "error importing your project" and exit 70."""
    (here / ".fiden").mkdir()
    (here / ".fiden" / "verdicts.sqlite").write_bytes(b"not a database" * 100)
    (here / "proj.py").write_text(
        "import fiden as fd\nfrom fiden.evals.verdicts import cache_verdicts\n"
        "cases = [fd.Case(f'n{i}', {'q': i}) for i in range(4)]\n"
        "project = fd.Project('p', lambda cfg: lambda q: 'ok', {}, cases, cache_verdicts(lambda c, o, t: True),"
        " workdir='.fiden')\n"
    )
    code, err = _run(capsys, "eval", "proj.py:project", "--no-cache")
    assert code == exit_codes.USAGE and "verdicts.sqlite is damaged" in err
    assert "error importing your project" not in err and "Traceback" not in err
