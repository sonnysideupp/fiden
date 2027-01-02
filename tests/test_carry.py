"""An ACCEPTED verdict carried across a commit the agent's runs never read (`fiden.evals.carry`), and
stray files left out of the code version (`fiden.provenance.junk`).

Under paired-v2 one look spends a candidate's whole alpha, and the code version is the whole
repository, so before this a README fix after an ACCEPTED gate made the next gate (the next push, in
the CI template) INSUFFICIENT_EVIDENCE, exit 3."""

import json
import subprocess
import sys
import textwrap

import pytest

from fiden import cli, footprint
from fiden.evals import carry
from fiden.evals.timing import lines
from fiden.provenance import code_digest, junk, tree_digest

AGENT = """
from pathlib import Path

import fiden as fd

PROMPT = (Path(__file__).parent / "prompt.md").read_text().strip()


@fd.agent
def answer(question: str, instructions: str = "You are a support agent.") -> str:
    {spawn}
    order_id = "".join(ch for ch in question if ch.isdigit())
    text = f"Order {{order_id}} is on its way."
    return text if "brief" in instructions.lower() else f"{{PROMPT}} {{text}}"
"""

PROJECT = """
import fiden as fd
from {module} import answer


def score(case, output, trace) -> bool:
    return case.expected in output and len(output) <= 40


cases = [fd.Case(id=f"order-{{n}}", inputs={{"question": f"Where is order {{n}}?"}}, expected="on its way")
         for n in range(1, 61)]
project = fd.Project(
    name="support",
    build=lambda config: lambda question: answer(question, **config),
    base_config={{"instructions": "You are a support agent."}},
    cases=cases,
    scorer=score,
    space=fd.SearchSpace([fd.Param("instructions", text=True)]),
)
"""


def _git(repo, *args):
    subprocess.run(["git", *args], cwd=repo, check=True, capture_output=True)


@pytest.fixture
def repo(tmp_path, monkeypatch, request):
    """A git repository with a support agent (its module named after the test: a module of the same
    name another test imported would be read from sys.modules, not opened) and a committed change."""
    module = "carry_agent_" + "".join(c if c.isalnum() else "_" for c in request.node.name[-50:])
    spawn = 'import subprocess; subprocess.run(["true"])' if "subprocess" in request.node.name else "pass"
    (tmp_path / f"{module}.py").write_text(textwrap.dedent(AGENT.format(spawn=spawn)))
    (tmp_path / "fiden_project.py").write_text(textwrap.dedent(PROJECT.format(module=module)))
    (tmp_path / "prompt.md").write_text("Thanks for asking!\n")
    (tmp_path / "README.md").write_text("support agent\n")
    (tmp_path / "my_change.json").write_text(
        json.dumps({"instructions": "You are a support agent. Be brief."})
    )
    (tmp_path / ".gitignore").write_text(".fiden/\n__pycache__/\n")
    _git(tmp_path, "init", "-q")
    _git(tmp_path, "-c", "user.name=t", "-c", "user.email=t@t", "add", "-A")
    _git(tmp_path, "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "init")
    monkeypatch.chdir(tmp_path)
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.delitem(sys.modules, "fiden_project", raising=False)  # another test's project of that name
    # the change on validation first, as the gate's val check asks; a re-gate after a commit is not
    # asked again (it opens no fresh look), which every test below relies on
    assert cli.main(["eval", "fiden_project.py:project", "--split", "val", "--config", "my_change.json",
                     "--quiet"]) == 0  # fmt: skip
    for name in ("fiden_project", module):  # the gate imports them afresh, as a new process would, so
        sys.modules.pop(name, None)  # its runs are seen reading what the modules read on import
    footprint._reset_for_tests()  # what earlier tests in this process did is not this gate's
    return tmp_path


def _commit(repo, msg="change"):
    _git(repo, "-c", "user.name=t", "-c", "user.email=t@t", "add", "-A")
    _git(repo, "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", msg)


def _gate(repo, out="g"):
    code = cli.main(["gate", "fiden_project.py:project", "--candidate", "my_change.json", "--quiet",
                     "--out", str(repo / ".fiden" / out), "--comment", str(repo / ".fiden" / out / "c.md")])  # fmt: skip
    return code, json.loads((repo / ".fiden" / out / "gate.json").read_text())


def test_a_docs_commit_after_an_accepted_gate_keeps_it_accepted_without_a_run(repo, capsys):
    assert _gate(repo, "g1")[0] == 0
    (repo / "README.md").write_text("support agent, fixed typo\n")
    (repo / "docs").mkdir()
    (repo / "docs" / "usage.md").write_text("how to\n")
    (repo / "CONTRIBUTING.md").write_text("be kind\n")
    _commit(repo, "docs")
    capsys.readouterr()
    code, gate = _gate(repo, "g2")
    out = capsys.readouterr().out
    assert code == 0 and gate["verdict"] == "ACCEPTED" and gate["accepted"] is True, out
    assert "carried from this candidate's ACCEPTED look" in out and "nothing was run" in out
    assert "README.md changed" in out and "docs/usage.md added" in out and "CONTRIBUTING.md added" in out
    assert gate["carried"]["carried"] is True and gate["carried"]["read"] == []
    looks = gate["evidence"]["looks"]
    assert looks["looks"][-1]["rule"] == "carried" and looks["looks"][-1]["alpha_spent"] == 0
    assert "Carried from this candidate's ACCEPTED look" in (repo / ".fiden" / "g2" / "c.md").read_text()
    # and again, on the same code: the carried verdict is read again, nothing spent
    assert _gate(repo, "g3")[0] == 0


@pytest.mark.parametrize("edit", ["agent", "prompt"])
def test_an_edit_to_what_the_runs_read_is_not_carried_and_says_what_to_do(repo, capsys, edit):
    """The agent's code, or a prompt file its module reads when imported: the runs read both."""
    assert _gate(repo, "g1")[0] == 0
    if edit == "agent":
        path = next(repo.glob("carry_agent_*.py"))
        path.write_text(path.read_text().replace("on its way", "on its way!"))
    else:
        path = repo / "prompt.md"
        path.write_text("Hi!\n")
    _commit(repo)
    capsys.readouterr()
    code, gate = _gate(repo, "g2")
    out = capsys.readouterr().out
    assert code == 3 and gate["verdict"] == "INSUFFICIENT_EVIDENCE"
    assert f"since then files the agent's or scorer's runs read changed ({path.name})" in out
    assert "take them out of it and gate again" in out and "a new test set" in out
    assert gate["inconclusive"]["kind"] == "alpha" and path.name in gate["inconclusive"]["why"]
    comment = (repo / ".fiden" / "g2" / "c.md").read_text()  # the pull request's comment says the same
    assert "spent its alpha" in comment and "too few test cases" not in comment
    assert gate["carried"]["carried"] is False and gate["carried"]["read"] == [path.name]


def test_runs_that_start_a_subprocess_carry_nothing(repo, capsys):
    """What a subprocess reads is not seen (the claude CLI reads CLAUDE.md): a README edit is then not
    known to be harmless."""
    assert _gate(repo, "g1")[0] == 0
    (repo / "README.md").write_text("changed\n")
    _commit(repo)
    capsys.readouterr()
    code, gate = _gate(repo, "g2")
    out = capsys.readouterr().out
    assert code == 3 and "a subprocess (true)" in out, out
    assert gate["carried"]["carried"] is False


def test_a_file_watcher_that_fails_breaks_nothing_and_carries_nothing(repo, capsys, monkeypatch):
    """The audit hook runs inside every open() of the user's process: if recording raises, the call
    goes on, the gate still decides, and the look it records carries nothing."""
    calls = []

    def broken(value):
        calls.append(value)
        raise RuntimeError("boom")

    path = footprint._path
    monkeypatch.setattr(footprint, "_path", broken)
    assert _gate(repo, "g1")[0] == 0  # every open, import and listdir of a whole gate went through
    assert calls and (repo / "README.md").read_text() == "support agent\n"
    assert any("the file watcher failed" in x for x in footprint.observed().opaque)
    monkeypatch.setattr(footprint, "_path", path)
    (repo / "README.md").write_text("changed\n")
    _commit(repo)
    capsys.readouterr()
    code, gate = _gate(repo, "g2")
    assert code == 3 and gate["carried"]["carried"] is False
    assert "the file watcher failed" in capsys.readouterr().out


def test_the_file_watcher_records_every_thread_while_it_is_read(tmp_path):
    """Runs open files on worker threads while the gate copies the record: nothing lost, no
    "set changed size during iteration"."""
    import threading
    import time

    footprint.start()
    footprint._reset_for_tests()
    paths = [tmp_path / f"f{i}.txt" for i in range(400)]
    for p in paths:
        p.write_text("x")
    stop = threading.Event()
    errors = []

    def reader():
        while not stop.is_set():
            try:
                footprint.observed()
            except Exception as exc:  # noqa: BLE001 - the assertion below names it
                errors.append(exc)
            time.sleep(0.001)

    def opener(chunk):
        sorted(tmp_path.iterdir())
        for p in chunk:
            p.read_text()

    watcher = threading.Thread(target=reader)
    watcher.start()
    workers = [threading.Thread(target=opener, args=(paths[i::8],)) for i in range(8)]
    for w in workers:
        w.start()
    for w in workers:
        w.join()
    stop.set()
    watcher.join()
    assert errors == []
    seen = footprint.observed()
    assert {str(p.resolve()) for p in paths} <= seen.opened and str(tmp_path.resolve()) in seen.listed


def test_a_look_whose_runs_came_from_the_cache_did_not_watch_them(repo):
    from fiden.project import load_project

    project = load_project("fiden_project.py:project")
    seen = carry.footprint_of(project, footprint.observed(), runs_reused=3)
    assert any("read from the result cache" in x for x in seen["opaque"])
    assert carry.footprint_of(project, None, 0)["opaque"]  # not watched from the start: nothing carried


def test_an_added_file_matters_where_something_listed_its_directory_or_could_import_it():
    old = {"agent.py": "a", "docs/a.md": "b", "prompts/a.md": "p"}
    seen = {"read": ["agent.py"], "listed": ["prompts"], "import_listed": [""]}
    imported = {"agent", "json"}

    def touched(path):
        return carry._touches([path], old, {**old, path: "c"}, seen, imported)

    assert touched("docs/b.md") == [] and touched("NOTES.md") == []  # nothing listed or imports them
    assert touched("json.py") == ["json.py"]  # would shadow a module the agent imports
    assert touched("prompts/new.md") == ["prompts/new.md"]  # the agent lists prompts/
    assert carry._touches(["agent.py"], old, {**old, "agent.py": "z"}, seen, imported) == ["agent.py"]


def test_stray_logs_and_os_litter_do_not_move_the_code_version_but_a_committed_log_does(repo):
    from fiden.project import load_project

    def digest():
        project = load_project("fiden_project.py:project")
        project.__dict__.pop("_code_digest", None)  # the same Project object: take a fresh snapshot
        return code_digest(project)

    before = digest()
    for name in ("gate.log", ".DS_Store", "notes.md~", ".#prompt.md"):
        (repo / name).write_text("x")
    (repo / ".idea").mkdir()
    (repo / ".idea" / "workspace.xml").write_text("x")
    assert digest() == before
    (repo / "fixture.log").write_text("a log the agent reads\n")
    _git(repo, "add", "-f", "fixture.log")  # tracked: part of what the agent runs on
    assert digest() != before


def test_outside_a_repository_litter_is_left_out_by_name(tmp_path):
    (tmp_path / "agent.py").write_text("x = 1\n")
    before = tree_digest(tmp_path)
    (tmp_path / "run.log").write_text("x")
    (tmp_path / "Thumbs.db").write_text("x")
    assert tree_digest(tmp_path) == before
    assert junk("a/b.log") and junk(".vscode/settings.json") and not junk("prompt.md") and not junk("log.py")


def test_the_file_that_moved_the_code_version_is_named_once():
    why = "code version src-a, now src-b (README.md changed)"
    timing = {"phases": [{"name": "gate: base", "runs_made": 3, "stale": {why: 3}},
                         {"name": "gate: candidate", "runs_made": 3, "stale": {why: 3}}]}  # fmt: skip
    out = lines(timing)
    assert sum("README.md changed" in line for line in out) == 1
    assert "code version src-a, now src-b" in out[1] and "code version src-a, now src-b" in out[-1]
