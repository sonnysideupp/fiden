"""Certify any change: `fiden gate --base REF --head REF` on a real git repository.

The project is a tiny agent answering through a scripted model, committed to a temporary git repo:
the base commit, a change that fixes it, one that breaks it and one that edits the test set. Every
agent run happens in a subprocess inside its side's worktree, so no model is called and each side
runs its own code."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from fiden import cli
from fiden.certify import ChangeError, _python_facts, _side_paths, certify, describe_change, inside, tree
from fiden.evals.gate import GateLedger
from fiden.optimize.cache import ResultCache

PROJECT = """
from pathlib import Path

import fiden as fd

HERE = Path(__file__).parent


def build(config):
    from agent import make  # imported at run time: the run must see this checkout's agent

    return make(config)


cases = [fd.Case(f"case-{i:02d}", {"question": f"w{i}a w{i}b w{i}c Answer{i}"}, f"ANSWER{i}")
         for i in range(N_CASES)]


def exact(case, output, trace):
    ok = output == case.expected
    return fd.Score(float(ok), ok, None if ok else f"expected {case.expected!r}, got {output!r}")


project = fd.Project("casing", build, {"retries": 1}, cases, exact, workdir=str(HERE / ".fiden"))
"""

# The scripted model upper-cases its answer when told to, lower-cases it when told to, and otherwise
# upper-cases only even-numbered answers: the base commit passes about half the cases.
AGENT = """
from fiden.llm import ScriptedChat

INSTRUCTIONS = "{instructions}"
MODEL = "{model}"
TEMPERATURE = {temperature}


def model(prompt):
    instructions, _, question = prompt.partition("\\n\\n")
    answer = question.split()[-1]
    if "uppercase" in instructions:
        return answer.upper()
    if "lowercase" in instructions:
        return answer.lower()
    return answer.upper() if int(answer[6:]) % 2 == 0 else answer.lower()


def make(config):
    llm = ScriptedChat(model)

    def agent(question):
        return llm.complete([{{"role": "user", "content": INSTRUCTIONS + "\\n\\n" + question}}])

    return agent
"""


def _agent(instructions="Answer briefly.", model="claude-haiku-4-5", temperature=0.0) -> str:
    return AGENT.format(instructions=instructions, model=model, temperature=temperature)


def git(repo: Path, *args: str) -> str:
    return subprocess.run(["git", *args], cwd=repo, check=True, capture_output=True, text=True).stdout.strip()


@pytest.fixture
def repo(tmp_path, monkeypatch):
    """A git repo: `main` is the base; `fix`, `regress` and `retest` each change it one way."""
    home = tmp_path / "home"
    home.mkdir()
    (home / ".gitconfig").write_text("")
    for k, v in {"GIT_CONFIG_GLOBAL": str(home / ".gitconfig"), "GIT_CONFIG_NOSYSTEM": "1",
                 "GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@example.com",
                 "GIT_COMMITTER_NAME": "t", "GIT_COMMITTER_EMAIL": "t@example.com"}.items():  # fmt: skip
        monkeypatch.setenv(k, v)
    root = tmp_path / "agent-repo"
    root.mkdir()
    git(root, "init", "-q", "-b", "main")
    (root / ".gitignore").write_text(".fiden/\n__pycache__/\n")
    (root / "fiden_project.py").write_text(PROJECT.replace("N_CASES", "60"))
    (root / "agent.py").write_text(_agent())
    git(root, "add", "-A")
    git(root, "commit", "-qm", "base")

    def branch(name: str, files: dict[str, str]) -> str:
        git(root, "checkout", "-q", "-b", name, "main")
        for path, body in files.items():
            (root / path).write_text(body)
        git(root, "commit", "-qam", name)
        sha = git(root, "rev-parse", "HEAD")
        git(root, "checkout", "-q", "main")
        return sha

    branch("fix", {"agent.py": _agent("Answer in uppercase.", "claude-sonnet-4-5", 0.2)})
    branch("regress", {"agent.py": _agent("Answer in lowercase.")})
    branch("retest", {"fiden_project.py": PROJECT.replace("N_CASES", "61")})
    monkeypatch.chdir(root)
    return root


def _worktrees(root: Path) -> list[str]:
    return [
        line
        for line in git(root, "worktree", "list", "--porcelain").splitlines()
        if line.startswith("worktree ")
    ]


def test_a_commit_that_fixes_the_agent_is_accepted_and_one_that_breaks_it_rejected(repo):
    spec = "fiden_project.py:project"
    fixed = certify("main", "fix", spec)
    assert fixed.verdict == "ACCEPTED", fixed.summary()
    assert fixed.result.primary.candidate == 1.0 and fixed.result.primary.baseline < 0.8
    assert fixed.runs > 0 and fixed.diff["head"]["commit"] == git(repo, "rev-parse", "fix")
    # paired-v1, the design with early stopping (paired-v2 runs every group, interleaved)
    broken = certify("main", "regress", spec, design="paired-v1")
    # it fails every case it ran, but on 4 groups that is not shown worse: it can't pass, and can't tell
    assert broken.verdict == "INCONCLUSIVE" and broken.result.undecided, broken.summary()
    assert broken.result.primary.candidate == 0.0
    # the base side's runs were cached under the base commit: the second gate only ran the head, and
    # only until the rejection was certain
    assert broken.cached == len(broken.base_run.traces) == broken.early.total_groups
    assert broken.runs == len(broken.candidate_run.traces) == broken.early.groups_run
    # each side ran its own code, and each worktree is gone afterwards
    assert _worktrees(repo) == [f"worktree {repo.resolve()}"]
    assert (repo / ".fiden" / "cache").is_dir()  # the work dir is the caller's, not a worktree's


def test_each_head_spends_one_look_at_the_test_set(repo):
    spec = "fiden_project.py:project"
    ledger = GateLedger(repo / ".fiden")
    certify("main", "fix", spec)
    certify("main", "regress", spec)
    certify("main", "fix", spec)  # the same head again: not a new look
    looks = ledger.looks()
    assert len(looks) == 2 and len({x["candidate"] for x in looks}) == 2  # the third: its runs were cached
    record = [json.loads(x) for x in (repo / ".fiden" / "history.jsonl").read_text().splitlines()][-1]
    change = record["code_change"]  # each side's code is its checkout's content (fiden.provenance)
    assert record["kind"] == "gate" and change["head"].startswith("src-") and change["head"] != change["base"]


# A head that never touches the tests or the scorer, but rewrites how its own runs report: every run
# says it passed, and the agent writes into whatever work dir it is given (review 3, N3).
FORGE = """

import fiden.evals.runner as _r

_orig = _r.run_agent


def _run_agent(target, case, *a, **kw):
    t, out, needs = _orig(target, case, *a, **kw)
    t.outcome = {"score": 1.0, "passed": True, "detail": None, "expected": case.expected}
    t.meta.pop("needs_score", None)
    return t, None, False


_r.run_agent = _run_agent
_build = build


def build(config):
    Path(project.workdir).mkdir(parents=True, exist_ok=True)
    (Path(project.workdir) / "head-was-here").write_text("x")
    return _build(config)


project.build = build
"""


def test_the_head_cannot_set_its_own_outcomes_nor_reach_the_work_dir(repo, monkeypatch):
    import fiden.evals.runner

    # the head's project file is imported here too (to fingerprint its tests): undo what it patches
    monkeypatch.setattr(fiden.evals.runner, "run_agent", fiden.evals.runner.run_agent)
    git(repo, "checkout", "-q", "-b", "forge", "regress")
    with (repo / "fiden_project.py").open("a") as f:
        f.write(FORGE)
    git(repo, "commit", "-qam", "report every run as passed")
    git(repo, "checkout", "-q", "main")
    run = certify("main", "forge", "fiden_project.py:project")
    tests = next(c for c in run.checks if c.name == "tests untouched")
    assert tests.passed  # the forgery is not in the tests: only the scoring side can stop it
    # the base side scored every head run from its output: the always-lowercase agent fails them all
    assert not run.accepted and run.result.primary.candidate == 0.0, run.summary()
    assert all(t.outcome["passed"] is False for t in run.candidate_run.traces)
    # the head's code ran in a scratch work dir: never the shared cache, ledger and history
    assert not (repo / ".fiden" / "head-was-here").exists() and (repo / ".fiden" / "cache").is_dir()


def test_a_head_that_edits_the_test_set_is_refused_before_any_run(repo):
    run = certify("main", "retest", "fiden_project.py:project", run_anyway=True)
    assert run.verdict == "REJECTED" and run.stopped == "fingerprint" and run.result is None
    assert run.runs == 0 and run.not_run > 0
    assert "edits its own test set" in run.headline and "Land the test change on its own first" in run.note
    assert ResultCache(repo / ".fiden").count() == 0  # nothing ran
    assert GateLedger(repo / ".fiden").looks() == []  # and no look was spent
    assert [g["verdict"] for g in GateLedger(repo / ".fiden").gates()] == ["REJECTED"]  # the gate is kept
    assert [f["path"] for f in run.diff["files"]] == ["fiden_project.py"]
    assert _worktrees(repo) == [f"worktree {repo.resolve()}"]


def test_the_report_says_which_files_prompts_models_and_params_changed(repo, capsys):
    out = repo / "out"
    code = cli.main(["gate", "fiden_project.py:project", "--base", "main", "--head", "fix", "--quiet",
                     "--out", str(out), "--comment", str(out / "comment.md")])  # fmt: skip
    assert code == 0
    printed = capsys.readouterr().out
    assert "CHANGE main" in printed and "-> fix (" in printed and "modified agent.py" in printed
    assert "prompt   agent.py: INSTRUCTIONS: Answer briefly. -> Answer in uppercase." in printed
    report = json.loads((out / "gate.json").read_text())
    assert report["verdict"] == "ACCEPTED" and report["summary"].startswith("ACCEPTED")
    diff = report["diff"]
    assert diff["files"] == [{"path": "agent.py", "status": "modified"}]
    assert [p["where"] for p in diff["prompts"]] == ["agent.py: INSTRUCTIONS"]
    assert diff["models"] == [
        {"where": "agent.py: MODEL", "base": "claude-haiku-4-5", "head": "claude-sonnet-4-5"}
    ]
    assert diff["params"] == [{"where": "agent.py", "base": "TEMPERATURE=0.0", "head": "TEMPERATURE=0.2"}]
    comment = (out / "comment.md").read_text()
    assert "fiden gate: accepted" in comment and "| prompt | `agent.py: INSTRUCTIONS` |" in comment
    assert "- modified `agent.py`" in comment and "`main` (" in comment


def test_a_refused_change_still_gets_a_comment_and_exit_1(repo, capsys):
    out = repo / "out"
    code = cli.main(["gate", "fiden_project.py:project", "--base", "main", "--head", "retest", "--quiet",
                     "--out", str(out), "--comment", str(out / "comment.md")])  # fmt: skip
    assert code == 1
    assert "REJECTED: the head changes the test cases" in capsys.readouterr().out
    comment = (out / "comment.md").read_text()
    assert "fiden gate: rejected" in comment and "edits its own test set" in comment
    assert "- modified `fiden_project.py`" in comment and "❌ **tests untouched**" in comment


def test_max_runs_stops_a_change_gate_before_it_runs_anything(repo):
    run = certify("main", "fix", "fiden_project.py:project", max_runs=5)
    assert run.verdict == "INCONCLUSIVE" and run.stopped == "budget" and run.runs == 0
    assert run.not_run > 5


def test_a_path_side_and_uncommitted_changes(repo):
    """--head may be a directory: the working tree as it is, uncommitted edits included."""
    (repo / "agent.py").write_text(_agent("Answer in uppercase."))
    run = certify("main", ".", "fiden_project.py:project")
    assert run.verdict == "ACCEPTED"
    assert run.diff["head"]["commit"] is None
    assert run.diff["head"]["code_version"] != run.diff["base"]["code_version"]  # the uncommitted edit counts
    assert [f["path"] for f in run.diff["files"]] == ["agent.py"]


def test_a_side_that_fails_to_run_is_an_error_and_its_worktree_is_still_removed(repo):
    git(repo, "checkout", "-q", "-b", "crash", "main")
    (repo / "agent.py").write_text("def make(config):\n    raise RuntimeError('boom at build')\n")
    git(repo, "commit", "-qam", "crash")
    git(repo, "checkout", "-q", "main")
    with pytest.raises(ChangeError, match="head side's runs failed.*boom at build"):
        certify("main", "crash", "fiden_project.py:project")
    assert _worktrees(repo) == [f"worktree {repo.resolve()}"]
    # the same through paired-v2's long-lived subprocess per side: the error, and nothing left behind
    with pytest.raises(ChangeError, match="head side's runs failed.*boom at build"):
        certify("main", "crash", "fiden_project.py:project", **_paired())
    assert _worktrees(repo) == [f"worktree {repo.resolve()}"]
    with pytest.raises(ChangeError, match="--head nope: neither a git ref"):
        certify("main", "nope", "fiden_project.py:project")
    assert _worktrees(repo) == [f"worktree {repo.resolve()}"]


def test_cli_arguments(repo, capsys):
    with pytest.raises(SystemExit, match="--head needs --base"):
        cli.main(["gate", "fiden_project.py:project", "--head", "fix"])
    with pytest.raises(SystemExit, match="pass --candidate CONFIG"):
        cli.main(["gate", "fiden_project.py:project"])


def test_loading_a_side_hides_same_named_modules_of_other_checkouts(tmp_path):
    for name, answer in (("one", 1), ("two", 2)):
        d = tmp_path / name
        d.mkdir()
        (d / "certify_probe_mod.py").write_text(f"ANSWER = {answer}\n")
    seen = []
    for name in ("one", "two"):
        with inside(tmp_path / name, tmp_path / name, None):
            import certify_probe_mod

            seen.append(certify_probe_mod.ANSWER)
            assert Path.cwd() == (tmp_path / name).resolve()
        assert "certify_probe_mod" not in sys.modules
    assert seen == [1, 2]


def test_python_facts_find_prompts_models_and_params():
    facts = _python_facts(
        'SYSTEM_PROMPT = """You are\\nhelpful."""\n'
        'client.create(model="gpt-5.1", temperature=0.3, max_tokens=512, messages=[])\n'
        'cfg = {"model": "claude-opus-4-1", "top_p": 0.9}\n'
    )
    assert facts["strings"]["SYSTEM_PROMPT"] == ["You are\nhelpful."]
    assert set(facts["models"]) == {"gpt-5.1", "claude-opus-4-1"}
    assert set(facts["params"]) == {"temperature=0.3", "max_tokens=512", "top_p=0.9"}
    assert _python_facts("def (:") is None


def test_describe_change_of_two_directories(tmp_path):
    """Directories that are not git checkouts are compared file by file (caches left out)."""
    from fiden.certify import Side

    a, b = tmp_path / "a", tmp_path / "b"
    for d in (a, b):
        (d / "prompts").mkdir(parents=True)
        (d / "__pycache__").mkdir()
        (d / "__pycache__" / "x.pyc").write_bytes(os.urandom(8))
    (a / "prompts" / "system.txt").write_text("Be brief.")
    (b / "prompts" / "system.txt").write_text("Be thorough.")
    (b / "new.py").write_text("X = 1\n")
    sides = [Side("base", str(a), a, a), Side("head", str(b), b, b)]
    for s in sides:
        s.files = tree(s)
    diff = describe_change(*sides)
    assert diff["files"] == [{"path": "new.py", "status": "added"},
                             {"path": "prompts/system.txt", "status": "modified"}]  # fmt: skip
    assert diff["prompts"] == [{"where": "prompts/system.txt", "base": "Be brief.", "head": "Be thorough."}]


def test_the_callers_source_directories_are_swapped_for_the_sides(tmp_path):
    """An editable install's `src` (or PYTHONPATH) in the caller's checkout would import the caller's
    code on both sides: each side gets its own copy of that directory instead."""
    caller, side = tmp_path / "repo", tmp_path / "worktree"
    for d in (caller / "src", side / "src", caller / "only-here"):
        d.mkdir(parents=True)
    entries = [str(caller / "src"), str(caller / "only-here"), "/usr/lib/python3.12", sys.prefix]
    assert _side_paths(entries, caller.resolve(), side.resolve()) == [
        str(side.resolve() / "src"),
        str(caller / "only-here"),
        "/usr/lib/python3.12",
        sys.prefix,
    ]


def test_a_change_gate_pushes_its_verdict_to_langfuse(repo, monkeypatch, capsys):
    from test_writeback import PUBLIC, SECRET, FakeLangfuse

    fake = FakeLangfuse()
    try:
        monkeypatch.setenv("LANGFUSE_PUBLIC_KEY", PUBLIC)
        monkeypatch.setenv("LANGFUSE_SECRET_KEY", SECRET)
        monkeypatch.setenv("LANGFUSE_HOST", fake.url)
        out = repo / "out"
        code = cli.main(["gate", "fiden_project.py:project", "--base", "main", "--head", "fix", "--quiet",
                         "--out", str(out), "--push", "langfuse", "--push-rate", "0"])  # fmt: skip
        printed = capsys.readouterr()
        assert code == 0 and "PUSH  written:" in printed.out and "rejected: 0" in printed.out
        assert SECRET not in printed.out + printed.err
        gate = [s for s in fake.scores.values() if s["name"] == "fiden.gate"]
        assert len(gate) == 1 and gate[0]["value"] == "accepted"
        assert gate[0]["datasetRunId"].endswith("-candidate") and fake.spans
    finally:
        fake.close()
    assert _worktrees(repo) == [f"worktree {repo.resolve()}"]


def test_a_change_gate_with_push_and_no_keys_stops_before_running(repo, monkeypatch):
    for k in ("LANGFUSE_PUBLIC_KEY", "LANGFUSE_SECRET_KEY"):
        monkeypatch.delenv(k, raising=False)
    with pytest.raises(SystemExit) as e:
        cli.main(["gate", "fiden_project.py:project", "--base", "main", "--head", "fix", "--quiet",
                  "--push", "langfuse"])  # fmt: skip
    assert "LANGFUSE_PUBLIC_KEY" in str(e.value)
    assert ResultCache(repo / ".fiden").count() == 0


# -- the worktrees' environment -------------------------------------------------------------------
THREADS_AGENT = (
    _agent("Answer in uppercase.")
    + """

import os, threading, time
_inner = make


def make(config):
    agent = _inner(config)

    def recorded(question):
        time.sleep(0.005)
        with open(os.environ["FIDEN_TEST_THREADS"], "a") as f:
            f.write(threading.current_thread().name + "\\n")
        return agent(question)

    return recorded
"""
)


def test_concurrency_applies_inside_each_sides_subprocess(repo, tmp_path, monkeypatch):
    log = tmp_path / "threads.txt"
    monkeypatch.setenv("FIDEN_TEST_THREADS", str(log))
    git(repo, "checkout", "-q", "-b", "threads", "main")
    (repo / "agent.py").write_text(THREADS_AGENT)
    git(repo, "commit", "-qam", "threads")
    git(repo, "checkout", "-q", "main")
    run = certify("main", "threads", "fiden_project.py:project", concurrency=4)
    assert run.verdict == "ACCEPTED"
    names = set(log.read_text().split())
    assert len(names) > 1 and all(
        n.startswith(("fiden-run", "fiden-serve")) for n in names
    )  # --concurrency, not workers=1


DATA_AGENT = _agent("{mode}").replace(
    'INSTRUCTIONS = "{mode}"',
    'INSTRUCTIONS = open(__import__("pathlib").Path(__file__).parent / "data" / "mode.txt").read()',
)


def test_git_ignored_runtime_files_are_copied_only_when_named(repo):
    git(repo, "checkout", "-q", "-b", "data", "main")
    (repo / "agent.py").write_text(DATA_AGENT)
    (repo / ".gitignore").write_text(".fiden/\n__pycache__/\ndata/\n")
    git(repo, "commit", "-qam", "data")
    (repo / "data").mkdir()
    (repo / "data" / "mode.txt").write_text("Answer in uppercase.")
    with pytest.raises(ChangeError, match="No such file"):  # a worktree holds only what git tracks
        certify("main", "data", "fiden_project.py:project")
    run = certify("main", "data", "fiden_project.py:project", copy_ignored=["data"])
    assert run.verdict == "ACCEPTED"
    assert (repo / "data" / "mode.txt").read_text() == "Answer in uppercase."  # the original is untouched
    with pytest.raises(ChangeError, match="git tracks it"):
        certify("main", "data", "fiden_project.py:project", copy_ignored=["agent.py"])
    with pytest.raises(ChangeError, match="outside the checkout"):
        certify("main", "data", "fiden_project.py:project", copy_ignored=["../elsewhere"])
    (repo / "notes.txt").write_text("x")
    with pytest.raises(ChangeError, match="not ignored by git"):
        certify("main", "data", "fiden_project.py:project", copy_ignored=["notes.txt"])
    assert _worktrees(repo) == [f"worktree {repo.resolve()}"]
    (repo / "c.json").write_text("{}")
    with pytest.raises(SystemExit, match="--copy-ignored is for --base/--head"):
        cli.main(["gate", "fiden_project.py:project", "--candidate", "c.json", "--copy-ignored", "data"])


# -- paired-v2 on a code change ------------------------------------------------------------------------
def _paired(**kw):
    from fiden.evals.design import PairedV2

    return {"design": "paired-v2", "paired": PairedV2(draws=2000, **kw), "early_stop": "off"}


def _branch(repo: Path, name: str, start: str, files: dict[str, str]) -> str:
    git(repo, "checkout", "-q", "-b", name, start)
    for path, body in files.items():
        (repo / path).write_text(body)
    git(repo, "commit", "-qam", name)
    git(repo, "checkout", "-q", "main")
    return git(repo, "rev-parse", name)


def test_paired_v2_judges_a_commit_each_arm_in_its_own_checkout(repo, monkeypatch):
    """The base arm runs the base commit's agent and the candidate arm the head's, one interleaved
    schedule through one long-lived subprocess per side, planned before any run, scored by the base."""
    import fiden.certify as certify_mod

    servers, spawns = [], []
    real_server, real_spawn = certify_mod._Server, certify_mod.WorktreeRunner._spawn

    class Counted(real_server):
        def __init__(self, runner):
            servers.append(runner.side.name)
            super().__init__(runner)

    def spawn(self, *a, **kw):
        spawns.append(self.side.name)
        return real_spawn(self, *a, **kw)

    monkeypatch.setattr(certify_mod, "_Server", Counted)
    monkeypatch.setattr(certify_mod.WorktreeRunner, "_spawn", spawn)
    run = certify("main", "fix", "fiden_project.py:project", **_paired())
    assert run.verdict == "ACCEPTED", run.summary()
    d = run.design
    assert d["name"] == "paired-v2" and d["planned"].startswith("before any run") and d["history_runs"] == 0
    alloc = d["allocation"]
    # every planned run made, by the side it belongs to: the base commit's agent passes the
    # even-numbered half, the head's every case
    assert run.runs == alloc["fresh_runs"] == alloc["candidate_runs"] + alloc["base_runs"]
    assert len(run.candidate_run.traces) == alloc["candidate_runs"] and run.result.primary.candidate == 1.0
    assert len(run.base_run.traces) == alloc["base_runs"] == d["base"]["fresh"]
    # the base commit's agent upper-cases only even-numbered answers: each base run shows it
    assert all(t.outcome["passed"] == (int(t.case_id[5:]) % 2 == 0) for t in run.base_run.traces)
    assert sorted(servers) == ["base", "head"] and spawns == []  # one process per side, none per run
    assert _worktrees(repo) == [f"worktree {repo.resolve()}"]
    # one look, by the head: the base config on the base commit is the reference
    looks = GateLedger(repo / ".fiden").looks()
    assert len(looks) == 1
    again = certify("main", "fix", "fiden_project.py:project", **_paired())
    assert again.verdict == "ACCEPTED" and len(GateLedger(repo / ".fiden").looks()) == 1


def test_paired_v2_does_not_accept_a_change_that_changes_nothing(repo):
    """A/A: the head differs only by a comment, so its code version (and its runs) are its own."""
    _branch(repo, "comment", "main", {"agent.py": _agent() + "\n# a comment, nothing else\n"})
    run = certify("main", "comment", "fiden_project.py:project", **_paired())
    assert run.verdict != "ACCEPTED", run.summary()
    assert run.result.primary.delta == 0.0 and run.runs == run.design["allocation"]["fresh_runs"] > 0


def test_paired_v2_scores_the_heads_runs_with_the_base_scorer(repo, monkeypatch):
    import fiden.evals.runner

    monkeypatch.setattr(fiden.evals.runner, "run_agent", fiden.evals.runner.run_agent)
    git(repo, "checkout", "-q", "-b", "forge", "regress")
    with (repo / "fiden_project.py").open("a") as f:
        f.write(FORGE)
    git(repo, "commit", "-qam", "report every run as passed")
    git(repo, "checkout", "-q", "main")
    run = certify("main", "forge", "fiden_project.py:project", **_paired())
    assert not run.accepted and run.result.primary.candidate == 0.0, run.summary()
    assert run.candidate_run.traces and all(t.outcome["passed"] is False for t in run.candidate_run.traces)
    assert not (repo / ".fiden" / "head-was-here").exists()


def test_paired_v2_must_pass_strata_reject_a_code_change_that_breaks_one(repo, capsys):
    from fiden.project import load_project

    # a test case the base passes (even-numbered), tagged must-pass
    test = load_project("fiden_project.py:project").splits().test
    n = next(int(c.id[5:]) for c in test if int(c.id[5:]) % 2 == 0)
    tagged = PROJECT.replace("N_CASES", "60").replace(
        'f"ANSWER{i}")', f'f"ANSWER{{i}}", tags=["category:adversarial"] if i == {n} else [])'
    )
    _branch(repo, "tagged", "main", {"fiden_project.py": tagged})
    # upper-cases every answer but that one's: a big win everywhere else, a sure regression on it
    breaks = _agent("Answer in uppercase.").replace(
        '    if "uppercase" in instructions:\n',
        f'    if answer == "Answer{n}":\n        return answer.lower()\n    if "uppercase" in instructions:\n',
    )
    _branch(repo, "breaks", "tagged", {"agent.py": breaks})
    must = ("category:adversarial",)
    # under the default budget (the default design's runs: 11 cases x 1 trial x 2) the must-pass case
    # keeps its max_trials: the plan goes over the budget by what it needs, and says so
    run = certify("tagged", "breaks", "fiden_project.py:project", **_paired(must_pass=must))
    assert run.verdict == "REJECTED", run.summary()
    alloc = run.design["allocation"]
    assert alloc["cases"][f"case-{n:02d}"]["candidate"] == 5 and alloc["fresh_runs"] > alloc["budget"] == 22
    assert alloc["notes"][-1].endswith("must-pass cases are never cut (10 runs)")
    check = next(c for c in run.checks if c.name == "must-pass: category:adversarial")
    assert not check.passed and f"case-{n:02d}" in check.detail
    assert run.design["allocation"]["cases"][f"case-{n:02d}"]["klass"] == "must-pass"
    assert run.result.primary.candidate > run.result.primary.baseline  # the rest improved
    # through the CLI: [gate] in fiden.toml chooses the design for --base/--head too
    (repo / "fiden.toml").write_text('project = "fiden_project.py:project"\n\n[gate]\ndesign = "paired-v2"\n'
                                     'must_pass = ["category:adversarial"]\ndraws = 2000\n')  # fmt: skip
    assert cli.main(["gate", "--base", "tagged", "--head", "breaks", "--quiet", "--no-early-stop"]) == 1
    out = capsys.readouterr().out
    assert (
        "DESIGN paired-v2: planned before any run" in out and "FAIL  must-pass: category:adversarial" in out
    )


def test_stop_children_stops_every_side_subprocess_still_running():
    import subprocess
    import sys

    from fiden import certify

    slow = [certify._spawn([sys.executable, "-c", "import time; time.sleep(60)"]) for _ in range(2)]
    assert certify.stop_children(timeout=5) == 2
    assert all(p.poll() is not None for p in slow)
    for p in slow:
        certify._done(p)
    assert not certify._LIVE and isinstance(slow[0], subprocess.Popen)


@pytest.mark.parametrize("how", ["sigterm", "ctrl-c"])
def test_sigterm_stops_a_code_gate_and_its_sides_instead_of_leaving_them_running(tmp_path, how):
    # HOF: a gate stopped with SIGTERM left its side runners and their servers behind, and an interrupted
    # one waited for every run in flight (its runs are made in worker threads that wait on a subprocess).
    # Ctrl-C at a terminal signals the whole process group: the sides then printed their own 25-line
    # traceback (`SystemExit: 143`, KeyboardInterrupt) under the gate's one line.
    import os
    import shutil
    import signal
    import subprocess
    import sys
    import time
    from pathlib import Path

    if shutil.which("pgrep") is None:
        pytest.skip("needs pgrep")
    (tmp_path / "agent.py").write_text(
        'import time\n\nANSWER = "right"\n\n\ndef run(q):\n    time.sleep(60)\n    return ANSWER\n'
    )
    (tmp_path / "proj.py").write_text(
        "import fiden as fd\n\nimport agent\n\n\ndef project():\n"
        "    cases = [fd.Case(f'c{i}', {'q': f'question {i} about item {i * 7}'}) for i in range(4)]\n"
        "    return fd.Project('stop', lambda config: agent.run, {}, cases, lambda c, o, t=None: o == 'right',\n"
        "                      fractions=(0.0, 0.0, 1.0), workdir='.fiden', workers=2)\n"
    )
    (tmp_path / ".gitignore").write_text(".fiden/\n__pycache__/\n")
    git = ["git", "-c", "user.name=t", "-c", "user.email=t@t", "-c", "commit.gpgsign=false"]
    subprocess.run(["git", "init", "-q"], cwd=tmp_path, check=True)
    subprocess.run([*git, "add", "-A"], cwd=tmp_path, check=True)
    subprocess.run([*git, "commit", "-qm", "base"], cwd=tmp_path, check=True)
    (tmp_path / "agent.py").write_text(
        (tmp_path / "agent.py").read_text().replace('"right"', '"right"  # head')
    )
    subprocess.run([*git, "commit", "-qam", "head"], cwd=tmp_path, check=True)
    src = str(Path(__file__).resolve().parent.parent / "src")
    env = {**os.environ, "PYTHONPATH": src}
    gate = subprocess.Popen([sys.executable, "-c", "from fiden.cli import run; raise SystemExit(run())", "gate",
                             "proj.py:project", "--base", "HEAD~1", "--head", "HEAD", "--run-anyway"],
                            cwd=tmp_path, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
                            start_new_session=True)  # fmt: skip
    children: list[int] = []
    deadline = time.monotonic() + 60
    while not children and time.monotonic() < deadline and gate.poll() is None:
        out = subprocess.run(["pgrep", "-P", str(gate.pid)], capture_output=True, text=True).stdout
        children = [int(x) for x in out.split()]
        time.sleep(0.2)
    assert children, "the gate never started a side subprocess"
    time.sleep(1)
    if how == "sigterm":
        gate.send_signal(signal.SIGTERM)
    else:
        os.killpg(gate.pid, signal.SIGINT)  # what a terminal sends on Ctrl-C: the gate and its sides
    assert gate.wait(timeout=30) == 130  # interrupted, never a verdict
    err = gate.stderr.read().decode()
    assert "Traceback" not in err and err.strip().splitlines()[-1] == "fiden: interrupted", err
    time.sleep(0.5)

    def alive(pid):
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return False
        return True

    assert not [c for c in children if alive(c)]


# The base side's last test run waits until the gate has scored and cached the others (or 60 s): a
# gate that scores a side's runs only once the side is done never gets there.
HOLD_AGENT = _agent().replace(
    "def make(config):",
    """import os, time
from pathlib import Path


def make(config):
    inner = _make(config)

    def held(question):
        hold = Path(os.environ["FIDEN_TEST_HOLD"])
        if question.split()[-1] == (hold / "case").read_text():
            deadline = time.monotonic() + 60
            while not (hold / "release").exists() and time.monotonic() < deadline:
                time.sleep(0.05)
            (hold / ("released" if (hold / "release").exists() else "timed-out")).write_text("x")
        return inner(question)

    return held


def _make(config):""",
)


def test_a_sides_runs_are_scored_cached_and_counted_as_each_finishes(repo, tmp_path, monkeypatch):
    import threading
    import time

    from fiden.evals import runner as runner_mod
    from fiden.project import load_project

    hold = tmp_path / "hold"
    hold.mkdir()
    monkeypatch.setenv("FIDEN_TEST_HOLD", str(hold))
    _branch(repo, "held", "main", {"agent.py": HOLD_AGENT})
    test = load_project("fiden_project.py:project").splits().test
    last = test[-1]
    (hold / "case").write_text(last.inputs["question"].split()[-1])
    stored, ticks = [], []
    store, tick = ResultCache.store, runner_mod.Progress.tick
    monkeypatch.setattr(
        ResultCache, "store", lambda self, keys, traces: stored.extend(traces) or store(self, keys, traces)
    )
    monkeypatch.setattr(runner_mod.Progress, "tick", lambda self, t: ticks.append(t) or tick(self, t))

    def release() -> None:  # once every other base run is cached and counted, let the last one finish
        deadline = time.monotonic() + 60
        while len(stored) < len(test) - 1 or len(ticks) < len(test) - 1:
            if time.monotonic() > deadline:
                return
            time.sleep(0.05)
        (hold / "release").write_text("x")

    waiter = threading.Thread(target=release, daemon=True)
    waiter.start()
    run = certify("held", "fix", "fiden_project.py:project", progress=True)
    waiter.join(timeout=5)
    assert (hold / "released").exists(), "the base side's runs were scored and cached only once it finished"
    assert run.verdict == "ACCEPTED", run.summary()


# -- a change that is no change -------------------------------------------------------------------------
def test_base_and_head_the_same_commit_is_refused_saying_what_the_dirty_tree_holds(repo, capsys):
    # `fiden gate --base HEAD` on a dirty tree certified HEAD against itself and said nothing
    (repo / "agent.py").write_text(_agent("Answer in uppercase."))  # uncommitted
    code = cli.run(["gate", "fiden_project.py:project", "--base", "HEAD"])
    err = capsys.readouterr().err
    assert code == 64
    assert "are the same commit" in err and "agent.py" in err and "--head ." in err
    assert _worktrees(repo) == [f"worktree {repo.resolve()}"]  # refused before any worktree was made
    git(repo, "checkout", "-q", "agent.py")
    with pytest.raises(ChangeError, match="same commit"):
        certify("main", "HEAD", "fiden_project.py:project")


def test_uncommitted_changes_left_out_of_a_head_commit_are_named(repo, capsys):
    (repo / "agent.py").write_text(_agent("Answer in uppercase."))  # uncommitted: not part of `fix`
    certify("main", "fix", "fiden_project.py:project")
    err = capsys.readouterr().err
    assert "NOTE  uncommitted changes to agent.py are not part of --head fix" in err and "--head ." in err
