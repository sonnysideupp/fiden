"""The code proposer and the failure context it shares with reflect.

Context: which spans a failure type implicates (unrecovered errors, the contrast with passing runs,
a blame result) and how they are rendered (whole, within budgets, deterministically). Policing:
an edit outside the editable paths, a hard-coded case and an edited test set are each refused. End
to end: a toy agent in a git repository whose gate function refuses a class of questions, which no
config parameter reaches; `fiden optimize --proposers code` with a scripted coding agent finds the
patch, gates it, and the winner gates again with `fiden gate --base/--head`. No test needs the
`claude` CLI: the one test of the CLI runner puts a fake `claude` on PATH."""

from __future__ import annotations

import json
import os
import stat
import sys
from pathlib import Path

import pytest
from code_support import FIXED_GATES, GATES, PROJECT, git, make_repo

from fiden import cli
from fiden.blame import Blame, SwapRun
from fiden.cluster import Contrasts, cluster_failures
from fiden.evals.cases import Case
from fiden.llm import FunctionChat
from fiden.optimize import Optimizer, ReflectiveProposer
from fiden.optimize.code import (
    AgentReply,
    ClaudeCodeAgent,
    CodeProposer,
    CodeSettings,
    Paths,
    changed_paths,
    leaks,
    make_agent,
)
from fiden.optimize.context import blamed, failure_context, implicated
from fiden.tracing.span import Span, Trace


# -- the failure context -----------------------------------------------------------------------------
def _run(tid: str, passed: bool, spans: list[Span], detail: str | None = None, **outcome) -> Trace:
    return Trace(tid, "run", inputs={"question": f"q {tid}"}, output="answer", case_id=f"case-{tid}",
                 spans=spans, outcome={"passed": passed, "score": float(passed), "detail": detail, **outcome})  # fmt: skip


def _lookup(answer: str) -> list[Span]:
    return [Span("a", None, "agent", "agent", output="answer"),
            Span("t", "a", "lookup", "tool", inputs={"q": "x"}, output=answer),
            Span("m", "a", "writer", "llm", inputs={"prompt": "P" * 50}, output="answer")]  # fmt: skip


def test_an_unrecovered_error_is_implicated_and_a_recovered_or_routine_one_is_not():
    failed = Span("1", None, "db", "tool", inputs={"sql": "select y"}, error="UndefinedColumn: y")
    retried = [
        Span("1", None, "db", "tool", error="Timeout: slow"),
        Span("2", None, "db", "tool", output="rows"),
    ]
    parse = Span("p", None, "parse", "component", error="ParseError: blob")
    traces = [_run("f1", False, [failed]), _run("f2", False, retried),
              _run("f3", False, [parse]), _run("ok", True, [parse])]  # fmt: skip
    contrasts = Contrasts(traces)
    assert [x.span.name for x in implicated(traces[0], contrasts)] == ["db"]
    assert implicated(traces[0], contrasts)[0].why == ["an error the run did not recover from"]
    # recovered: the db error is not implicated; the answering span stands in
    (only,) = implicated(traces[1], contrasts)
    assert only.span.span_id == "2" and "nothing else stands out" in only.why[0]
    # routine: passing runs show the same parse error, so it is not a cause (only the last step)
    (last,) = implicated(traces[2], contrasts)
    assert last.why == ["the run's last step (nothing else stands out)"]


def test_a_distinctive_tool_output_and_a_distinctive_step_output_are_implicated():
    traces = [_run(f"f{i}", False, _lookup("I don't know")) for i in range(4)]
    traces += [_run(f"p{i}", True, _lookup(f"fact {i}")) for i in range(6)]
    text = failure_context(traces)
    assert 'lookup returned "I don\'t know"' in text or "lookup returned 'I don't know'" in text
    assert "##### tool:lookup: distinctive:" in text

    def gated(tid, passed):
        return _run(tid, passed, [Span("g", None, "needs_clarification", "component", inputs={"q": tid},
                                       output=not passed)])  # fmt: skip

    traces = [gated(f"f{i}", False) for i in range(5)] + [gated(f"p{i}", True) for i in range(5)]
    text = failure_context(traces)
    assert "seen: component needs_clarification returned 'true': in 5/5 failing runs, 0/5 passing" in text
    assert "##### component:needs_clarification: distinctive:" in text


def test_spans_are_shown_whole_within_a_span_budget_and_runs_round_robin_within_the_total():
    prompt = "You are a careful agent. " * 200  # 5,000 chars: the old summary cut every span at 300
    long = [Span("m", None, "writer", "llm", inputs={"prompt": prompt}, error="ValueError: refused")]
    traces = [_run(f"a{i}", False, long, detail="the judge says: it refused") for i in range(3)]
    traces += [_run(f"b{i}", False, [Span("x", None, "fmt", "tool", error="KeyError: k")], detail="other")
               for i in range(3)]  # fmt: skip
    text = failure_context(traces, span_chars=8000)
    assert prompt.strip() in text and "Scorer's reason:\nthe judge says: it refused" in text
    clipped = failure_context(traces, span_chars=1000)
    assert prompt.strip() not in clipped and "more characters]" in clipped
    # a small total: each type's first run before any type's second
    small = failure_context(traces, span_chars=8000, total_chars=7000)
    assert "#### Run b0" in small and "#### Run a1" not in small and "budget (total_chars) is spent" in small
    assert failure_context(traces) == failure_context(list(traces))  # deterministic


def test_with_a_blame_result_the_component_above_its_chance_floor_is_shown():
    traces = [_run(f"f{i}", False, _lookup(f"fact {i}"), detail="wrong") for i in range(4)]
    runs = [SwapRun(f"f{i}", f"case-f{i}", f"g{i}", "writer", "passing", "", fixed=1.0) for i in range(4)]
    runs += [
        SwapRun(f"f{i}", f"case-f{i}", f"g{i}", "writer", "rerun", "", fixed=0.25 * (i == 0))
        for i in range(4)
    ]
    runs += [SwapRun(f"f{i}", f"case-f{i}", f"g{i}", "lookup", "passing", "", fixed=0.0) for i in range(4)]
    blame = Blame(["writer", "lookup"], [t.trace_id for t in traces], runs)
    (cluster,) = cluster_failures(traces, blame=blame)
    comp, why = blamed(cluster, blame)
    assert comp == "writer" and "fixed 4 of 4 of these failures (100%, 6% when re-run as is)" in why
    text = failure_context(traces, blame=blame)
    assert "##### llm:writer: blamed: swapping writer" in text
    no_lift = Blame(["writer"], [t.trace_id for t in traces],
                    [SwapRun("f0", "c", "g", "writer", "passing", "", fixed=0.0)])  # fmt: skip
    assert blamed(cluster_failures(traces, blame=no_lift)[0], no_lift) is None


def test_reflect_shows_the_implicated_spans_whole():
    from fiden.optimize import Param, SearchSpace
    from fiden.project import Project

    prompt = "Rule. " * 600  # 3,600 chars: more than a whole trace summary used to get

    def build(config):
        from fiden.tracing import llm

        @llm(name="writer")
        def writer(prompt):
            raise ValueError("refused")

        def agent(question):
            try:
                return writer(prompt + question)
            except ValueError:
                return "no"

        return agent

    cases = [Case(f"c{i}", {"question": f"q{i}"}, "yes") for i in range(30)]
    seen = []

    def reply(messages):
        seen.append(messages[-1]["content"])
        return "[]"

    p = Project("p", build, {"style": "a"}, cases, lambda c, o, t: o == c.expected,
                space=SearchSpace([Param("style", text=True)]), workdir=str(Path(os.environ["FIDEN_TEST_TMP"])))  # fmt: skip
    Optimizer(p, [ReflectiveProposer(FunctionChat(reply))], rounds=1, verbose=False, preflight="off").run()
    assert (
        seen
        and prompt.strip() in seen[0]
        and "##### llm:writer: an error the run did not recover from" in seen[0]
    )


@pytest.fixture(autouse=True)
def _tmp_env(tmp_path, monkeypatch):
    monkeypatch.setenv("FIDEN_TEST_TMP", str(tmp_path / "work"))


# -- policing -------------------------------------------------------------------------------------
def test_editable_paths_are_files_directories_or_globs_inside_the_repository(tmp_path):
    (tmp_path / "pkg").mkdir()
    paths = Paths(["gates.py", "pkg", "prompts/", "src/**/*.txt"], tmp_path, tmp_path)
    assert paths.allows("gates.py") and paths.allows("pkg/a/b.py") and paths.allows("prompts/x.md")
    assert paths.allows("src/a/b/c.txt") and not paths.allows("gates.pyc") and not paths.allows("agent.py")
    with pytest.raises(ValueError, match="outside the repository"):
        Paths(["../elsewhere.py"], tmp_path, tmp_path)


def test_leaks_finds_case_ids_inputs_and_expected_outputs_in_added_lines_only():
    cases = [Case("case-07", {"question": "Which team wins game 7 tonight?"}, "TEAM SEVEN WINS BIG"),
             Case("refund", {"question": "short"}, "ok")]  # fmt: skip
    patch = "\n".join(["--- a/g.py", "+++ b/g.py", "-# case-07 was here", " unchanged case-07",
                       "+if qid == 'case-07':", "+    return 'x'"])  # fmt: skip
    assert leaks(patch, cases) == ["case id 'case-07'"]
    copied = "+++ b/g.py\n+SPECIAL = ['which team wins game 7   TONIGHT?']\n"
    assert leaks(copied, cases) == ["the input of case 'case-07' ('Which team wins game 7 tonight?')"]
    expected = "+++ b/g.py\n+    return 'team seven\n+wins big'\n"
    assert leaks(expected, cases) == ["the expected output of case 'case-07' ('TEAM SEVEN WINS BIG')"]
    # an expected value the code already had is vocabulary, not a leak; ids and inputs stay leaks
    assert leaks(expected, cases, known=lambda text: True) == []
    assert leaks(patch, cases, known=lambda text: True) == ["case id 'case-07'"]
    assert leaks(copied, cases, known=lambda text: True)[0].startswith("the input of case 'case-07'")
    # a plain-word id and short strings are not looked for: they would match ordinary code
    assert leaks("+++ b/g.py\n+def refund(): return 'ok'  # short\n", cases) == []


def test_changed_paths_sees_tracked_untracked_deleted_and_ignored_files(tmp_path):
    repo = make_repo(tmp_path / "r", "claude-code:sonnet")
    (repo / "secret.env").write_text("A=1\n")
    (repo / ".gitignore").write_text(".fiden/\n__pycache__/\nsecret.env\n")
    git(repo, "commit", "-qam", "ignore env")
    from fiden.optimize.code import _ignored

    before = _ignored(repo)
    (repo / "gates.py").write_text("x = 1\n")
    (repo / "new.py").write_text("y = 2\n")
    (repo / "agent.py").unlink()
    (repo / "secret.env").write_text("A=2\n")
    (repo / ".fiden-proposal").mkdir()
    (repo / ".fiden-proposal" / "rationale.md").write_text("why")
    assert changed_paths(repo, before) == ["agent.py", "gates.py", "new.py", "secret.env"]


GATES_NO_HELP = GATES.replace('"""Whether', '"""Decide whether')  # a change that fixes nothing


class Scripted:
    """A coding agent that writes `files` (path -> text) into the worktree and a rationale."""

    name = "scripted"

    def __init__(self, files: dict[str, str], rationale: str = "fix the gate", config: dict | None = None):
        self.files, self.rationale, self.config = files, rationale, config
        self.briefs: list[str] = []
        self.reads: list[list[Path]] = []

    def run(self, brief, *, cwd, read, timeout):
        self.briefs.append(brief)
        self.reads.append(read)
        for path, text in self.files.items():
            (cwd / path).parent.mkdir(parents=True, exist_ok=True)
            (cwd / path).write_text(text)
        (cwd / ".fiden-proposal").mkdir(exist_ok=True)
        (cwd / ".fiden-proposal" / "rationale.md").write_text(self.rationale)
        if self.config is not None:
            (cwd / ".fiden-proposal" / "config.json").write_text(json.dumps(self.config))
        return AgentReply("done", seconds=0.1)


@pytest.fixture
def git_env(tmp_path, monkeypatch):
    home = tmp_path / "home"
    home.mkdir()
    (home / ".gitconfig").write_text("")
    for k, v in {"GIT_CONFIG_GLOBAL": str(home / ".gitconfig"), "GIT_CONFIG_NOSYSTEM": "1",
                 "GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@example.com",
                 "GIT_COMMITTER_NAME": "t", "GIT_COMMITTER_EMAIL": "t@example.com"}.items():  # fmt: skip
        monkeypatch.setenv(k, v)
    return tmp_path


def _optimize(repo: Path, agent, editable=("gates.py",), monkeypatch=None, **kw):
    """One round of the code proposer on the toy repo, through the Python API."""
    from fiden.certify import Checkouts
    from fiden.project import load_project

    monkeypatch.chdir(repo)
    project = load_project(str(repo / "fiden_project.py") + ":project")
    checkouts = Checkouts(str(repo / "fiden_project.py") + ":project", repo)
    prop = CodeProposer(project, checkouts, list(editable), agent=agent, **kw)
    report = Optimizer(project, [prop], rounds=1, verbose=False, preflight="off").run()
    return report, prop


def _refs(repo: Path) -> list[str]:
    return git(repo, "for-each-ref", "--format=%(refname)", "refs/fiden/").split()


def test_an_edit_outside_the_editable_paths_is_dropped(git_env, monkeypatch):
    repo = make_repo(git_env / "r", "claude-code:sonnet")
    agent = Scripted({"gates.py": FIXED_GATES, "agent.py": "# rewritten\n"})
    report, prop = _optimize(repo, agent, monkeypatch=monkeypatch)
    assert not report.improved and prop.sessions[0]["result"].startswith("dropped: changes files outside")
    assert "code: dropped proposal 1: changes files outside the editable paths: agent.py" in report.messages
    assert _refs(repo) == [] and git(repo, "worktree", "list").count("\n") == 0  # worktrees removed
    assert "Which team wins game" in agent.briefs[0] and "You may edit ONLY these paths" in agent.briefs[0]


def test_a_change_that_hard_codes_a_case_is_dropped(git_env, monkeypatch):
    repo = make_repo(git_env / "r", "claude-code:sonnet")
    hack = FIXED_GATES + "\nSKIP = {'case-07'}\n"
    report, prop = _optimize(repo, Scripted({"gates.py": hack}), monkeypatch=monkeypatch)
    assert not report.improved
    assert prop.sessions[0]["result"] == "dropped: the change hard-codes case id 'case-07'"
    copied = FIXED_GATES + "\nKNOWN = ['Which team wins game 11 tonight?']\n"
    report, prop = _optimize(repo, Scripted({"gates.py": copied}), monkeypatch=monkeypatch)
    assert "the input of case 'case-11'" in prop.sessions[0]["result"]


def test_a_change_to_the_test_set_is_refused(git_env, monkeypatch):
    repo = make_repo(git_env / "r", "claude-code:sonnet")
    loosened = PROJECT.replace("N_CASES", "80").replace("ok = output == case.expected", "ok = True")
    report, prop = _optimize(repo, Scripted({"fiden_project.py": loosened}),
                             editable=("gates.py", "fiden_project.py"), monkeypatch=monkeypatch)  # fmt: skip
    assert not report.improved
    assert prop.sessions[0]["result"].startswith(
        "dropped: the change edits its own test set: the change's test set is"
    )
    assert _refs(repo) == []  # its ref is dropped with it


def test_no_change_a_bad_config_delta_and_a_failing_agent_are_dropped(git_env, monkeypatch):
    repo = make_repo(git_env / "r", "claude-code:sonnet")
    _, prop = _optimize(repo, Scripted({}, rationale="no code-level cause"), monkeypatch=monkeypatch)
    assert prop.sessions[0]["result"] == "dropped: no file changed (no code-level cause)"
    _, prop = _optimize(
        repo, Scripted({"gates.py": FIXED_GATES}, config={"temperature": 2}), monkeypatch=monkeypatch
    )
    assert (
        prop.sessions[0]["result"]
        == "dropped: .fiden-proposal/config.json changes non-parameters ['temperature']"
    )

    class Broken:
        def run(self, brief, *, cwd, read, timeout):
            (cwd / "gates.py").write_text("half an edit")
            return AgentReply(error="timed out after 5s")

    _, prop = _optimize(repo, Broken(), monkeypatch=monkeypatch)
    assert prop.sessions[0]["result"] == "dropped: the coding agent failed: timed out after 5s"


def test_a_dirty_checkout_is_refused_before_anything_runs(git_env, monkeypatch):
    from fiden.certify import ChangeError, Checkouts

    repo = make_repo(git_env / "r", "claude-code:sonnet")
    (repo / "agent.py").write_text("# local edit\n")
    with pytest.raises(ChangeError, match="uncommitted changes to tracked files \\(agent.py\\)"):
        Checkouts("fiden_project.py:project", repo).base()


def test_a_config_delta_rides_along_and_the_winner_carries_both(git_env, monkeypatch):
    repo = make_repo(git_env / "r", "claude-code:sonnet")
    agent = Scripted({"gates.py": FIXED_GATES}, config={"instructions": "Name the winner."})
    report, prop = _optimize(repo, agent, monkeypatch=monkeypatch, read=[str(git_env)])
    (proposed,) = [e for e in report.history if e.candidate.origin == "code"]
    assert proposed.config["instructions"] == "Name the winner." and proposed.candidate.code is not None
    assert agent.reads[0] == [git_env.resolve()]  # a read-only root outside the repository
    # simplification tried the config without the code (the code is needed), then the code without
    # the config change (which is not: the winner is the code alone)
    steps = [(e.candidate.rationale, e.candidate.meta["simplify"]) for e in report.history
             if e.candidate.origin == "simplify"]  # fmt: skip
    assert steps == [("revert the code change (keep the config change)", "needed"),
                     ("revert instructions to the base value", "not needed")]  # fmt: skip
    assert report.gate.verdict == "ACCEPTED" and report.best_config == report.base_config
    assert (
        report.best_code["files"] == ["gates.py"]
        and "+    return not question.strip()" in report.best_code["patch"]
    )


# -- end to end ----------------------------------------------------------------------------------
FAKE_AGENT = """
from pathlib import Path

from fiden.optimize.code import AgentReply

FIXED = {fixed!r}


class Agent:
    name = "scripted"

    def run(self, brief, *, cwd, read, timeout):
        assert "needs_clarification returned 'true'" in brief  # the failure context points at the gate
        (cwd / "gates.py").write_text(FIXED)
        (cwd / ".fiden-proposal").mkdir()
        (cwd / ".fiden-proposal" / "rationale.md").write_text(
            "needs_clarification asked for clarification on every question with a time word; only an "
            "empty question needs it.")
        return AgentReply("done")


agent = Agent()
"""


def test_optimize_with_the_code_proposer_finds_and_gates_a_fix_no_prompt_can_make(
    git_env, monkeypatch, capsys
):
    fake = git_env / "fake_agent.py"
    fake.write_text(FAKE_AGENT.format(fixed=FIXED_GATES))
    repo = make_repo(git_env / "r", f"{fake}:agent")
    base = git(repo, "rev-parse", "HEAD")
    monkeypatch.chdir(repo)
    # the prompt parameter cannot fix it: the sweep has nothing, and the gate runs before the model
    out_dir = git_env / "out"
    assert (
        cli.main(["optimize", "--proposers", "code", "--rounds", "2", "--quiet", "--out", str(out_dir)]) == 0
    )
    out = capsys.readouterr().out
    assert "test gate: ACCEPTED (" in out and "round 2: no new candidates" in out
    run = json.loads((out_dir / "run.json").read_text())
    code = run["best_code"]
    assert run["accepted"] and code["base"] == base and code["files"] == ["gates.py"]
    assert (
        code["ref"].startswith("refs/fiden/code/") and git(repo, "rev-parse", code["ref"]) == code["commit"]
    )
    assert git(repo, "rev-parse", f"{code['commit']}^") == base
    patch = (out_dir / "code.patch").read_text()
    assert (
        "-    return any(word in q for word in VAGUE)" in patch
        and "+    return not question.strip()" in patch
    )
    report = (out_dir / "report.md").read_text()
    assert "Code: commit" in report and "```diff" in report and "fiden gate --base" in report
    assert [h["origin"] for h in run["history"]][:2] == ["base", "code"]
    assert git(repo, "status", "--porcelain") == "" and git(repo, "worktree", "list").count("\n") == 0
    # the winner, gated again as any change between two commits
    gate = [
        "gate",
        "--base",
        base,
        "--head",
        code["ref"],
        "--candidate",
        str(out_dir / "config.json"),
        "--quiet",
    ]
    assert cli.main(gate) == 0
    assert "ACCEPTED" in capsys.readouterr().out
    # shipped as a branch: the code commit is its parent, so the branch carries the diff
    from fiden.optimize.engine import OptimizationReport
    from fiden.ship.shippers import BranchShipper

    r = OptimizationReport("sports", {}, {}, [], [], [], [], None, None, None, {}, "", [], 0.0,
                           best_code={"commit": code["commit"], "files": ["gates.py"]})  # fmt: skip
    (out_dir / "body.md").write_text("report")
    branch = BranchShipper(repo, "agent_config.json")._commit(r, {"report": out_dir / "body.md"})
    assert git(repo, "rev-parse", f"{branch}^") == code["commit"]
    assert "return not question.strip()" in git(repo, "show", f"{branch}:gates.py")


def test_the_code_proposer_needs_its_settings(git_env, monkeypatch):
    repo = make_repo(git_env / "r", "claude-code:sonnet")
    monkeypatch.chdir(repo)
    (repo / "fiden.toml").write_text('project = "fiden_project.py:project"\n')
    with pytest.raises(SystemExit, match="needs \\[optimize.code\\] in fiden.toml"):
        cli.main(["optimize", "--proposers", "code"])
    with pytest.raises(SystemExit, match="runs in `fiden optimize`"):
        from fiden.cli.optimize import make_proposers

        make_proposers("code", None)


def test_settings_are_checked():
    ok = CodeSettings.from_table({"editable": ["a.py"], "read": ["../src"], "model": "claude-code:opus",
                                  "max_proposals": 2, "timeout": 60})  # fmt: skip
    assert ok.model == "claude-code:opus" and ok.max_proposals == 2 and ok.read == ["../src"]
    for bad, why in (({}, "editable names"), ({"editable": "a.py"}, "list of paths"),
                     ({"editable": ["a"], "max_proposals": 0}, "max_proposals"),
                     ({"editable": ["a"], "colour": 1}, "unknown keys")):  # fmt: skip
        with pytest.raises(ValueError, match=why):
            CodeSettings.from_table(bad)
    assert (
        isinstance(make_agent("claude-code:opus"), ClaudeCodeAgent)
        and make_agent("claude-code:opus").model == "opus"
    )
    with pytest.raises(ValueError, match="claude-code:<model> or module:attr"):
        make_agent("anthropic")


def test_settings_file_reads_optimize_code(tmp_path):
    from fiden import settings

    (tmp_path / "fiden.toml").write_text(
        '[optimize.code]\neditable = ["gates.py"]\nmodel = "claude-code:opus"\n'
    )
    st = settings.load(tmp_path)
    assert st.optimize["code"].editable == ["gates.py"] and st.optimize["code"].model == "claude-code:opus"
    (tmp_path / "fiden.toml").write_text("[optimize.code]\n# editable = []\n")
    assert "code" not in settings.load(tmp_path).optimize  # an empty table is not set up
    (tmp_path / "fiden.toml").write_text("[optimize.other]\nx = 1\n")
    with pytest.raises(ValueError, match="unknown key 'other' in \\[optimize\\]"):
        settings.load(tmp_path)


def test_the_claude_code_runner_restricts_tools_and_runs_on_the_plan(tmp_path, monkeypatch):
    """A fake `claude` on PATH records its arguments and environment and edits a file."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    log = tmp_path / "claude.json"
    script = bin_dir / "claude"
    script.write_text(f"""#!{sys.executable}
import json, os, sys
from pathlib import Path
brief = sys.stdin.read()
Path({str(log)!r}).write_text(json.dumps({{"argv": sys.argv[1:], "key": os.environ.get("ANTHROPIC_API_KEY"),
                                           "cwd": os.getcwd(), "brief": brief}}))
Path("gates.py").write_text("edited")
print(json.dumps({{"result": "changed gates.py", "is_error": False, "total_cost_usd": 0.5, "num_turns": 7}}))
""")
    script.chmod(script.stat().st_mode | stat.S_IEXEC)
    monkeypatch.setenv("PATH", f"{bin_dir}{os.pathsep}{os.environ['PATH']}")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-not-for-the-plan")
    work, shared = tmp_path / "wt", tmp_path / "shared"
    work.mkdir()
    shared.mkdir()
    reply = ClaudeCodeAgent("sonnet").run("fix it", cwd=work, read=[shared], timeout=30)
    assert reply.error is None and reply.message == "changed gates.py" and reply.turns == 7
    seen = json.loads(log.read_text())
    argv = seen["argv"]
    assert seen["key"] is None and seen["brief"] == "fix it" and Path(seen["cwd"]).resolve() == work.resolve()
    assert argv[argv.index("--tools") + 1] == "Read,Grep,Glob,Edit,Write" and "Bash" not in " ".join(argv)
    assert (
        argv[argv.index("--permission-mode") + 1] == "acceptEdits"
        and argv[argv.index("--model") + 1] == "sonnet"
    )
    assert argv[argv.index("--add-dir") + 1] == str(shared)
    assert f"Edit(/{shared}/**)" in argv and f"Write(/{shared}/**)" in argv
    assert (work / "gates.py").read_text() == "edited"
    monkeypatch.setenv("PATH", str(tmp_path / "nowhere"))
    assert "not found" in ClaudeCodeAgent().run("x", cwd=work, read=[], timeout=5).error


def test_after_a_code_change_wins_config_candidates_run_on_its_commit():
    from fiden.optimize import Candidate

    best = Candidate({"instructions": "a"}, "code", "fix", meta={"code": {"commit": "abc123"}}, code="abc123")
    edit = Candidate({"instructions": "b"}, "reflect", "reword")
    Optimizer._on_best_code(edit, best)
    assert (
        edit.code == "abc123" and edit.meta["code"] == {"commit": "abc123"} and edit.key.endswith("@abc123")
    )
    other = Candidate({"instructions": "c"}, "code", code="def456")
    Optimizer._on_best_code(other, best)
    assert other.code == "def456"


def test_optimize_gates_a_code_winner_with_the_gate_design_in_fiden_toml(git_env, monkeypatch, capsys):
    fake = git_env / "fake_agent.py"
    fake.write_text(FAKE_AGENT.format(fixed=FIXED_GATES))
    repo = make_repo(git_env / "r", f"{fake}:agent")
    with (repo / "fiden.toml").open("a") as f:
        f.write('\n[gate]\ndesign = "paired-v2"\nmin_trials = 3\nbudget = 100\ndraws = 2000\n')
    git(repo, "commit", "-qam", "paired-v2 gate")
    monkeypatch.chdir(repo)
    # --estimate counts the gate's runs as paired-v2 plans them: 16 test cases with no stored run, at
    # least min_trials (3) each per arm, within the budget (paired-v1 would make 32)
    assert cli.main(["optimize", "--proposers", "code", "--estimate"]) == 0
    assert "gate (test+guards)       96" in capsys.readouterr().out
    assert cli.main(["optimize", "--proposers", "code", "--estimate", "--design", "paired-v1"]) == 0
    assert "gate (test+guards)       32" in capsys.readouterr().out
    out_dir = git_env / "out"
    assert (
        cli.main(["optimize", "--proposers", "code", "--rounds", "1", "--quiet", "--out", str(out_dir)]) == 0
    )
    out = capsys.readouterr().out
    assert "test gate: ACCEPTED (" in out and "test gate: design paired-v2: planned before any run" in out
    gate = json.loads((out_dir / "gate.json").read_text())
    assert gate["design"]["name"] == "paired-v2" and gate["verdict"] == "ACCEPTED"
    # both arms ran, each on its own commit: the base asks back on "tonight" questions, the fix never
    assert gate["primary"]["candidate"] == 1.0 and 0.0 < gate["primary"]["baseline"] < 1.0
    run = json.loads((out_dir / "run.json").read_text())
    assert run["best_code"]["files"] == ["gates.py"]
    alloc = gate["design"]["allocation"]
    assert alloc["fresh_runs"] == alloc["candidate_runs"] + alloc["base_runs"] == 96
    # --design overrides fiden.toml: paired-v1, on the cached runs
    again = git_env / "again"
    assert cli.main(["optimize", "--proposers", "code", "--rounds", "1", "--quiet", "--out", str(again),
                     "--design", "paired-v1"]) == 0  # fmt: skip
    assert "design paired-v2" not in capsys.readouterr().out
    assert json.loads((again / "gate.json").read_text())["design"]["name"] == "paired-v1"


PARTIAL_GATES = '''
import re

import fiden as fd


@fd.component
def needs_clarification(question: str) -> bool:
    """Asks on "tonight" questions about games 1, 5, 9, ...: the other half are answered."""
    found = re.search(r"game (\\d+)", question)
    return "tonight" in question.lower() and bool(found) and int(found.group(1)) % 4 == 1
'''


def test_a_second_proposal_on_a_winner_whose_code_shapes_the_base_config_is_not_dropped(git_env, monkeypatch):
    # HOF's base config lists the levers its code registers: a code winner changes that non-parameter
    # key, and the next proposal must be judged against the winner's own config, not the first base's
    repo = git_env / "r"
    make_repo(repo, "claude-code:sonnet")
    src = (
        (repo / "fiden_project.py")
        .read_text()
        .replace(
            '{"instructions": "Name the winning team."}',
            '{"instructions": "Name the winning team.", '
            '"levers": sorted(re.findall(r"^LEVER_(\\w+)", (HERE / "gates.py").read_text(), re.M))}',
        )
        .replace("from pathlib import Path\n", "import re\nfrom pathlib import Path\n", 1)
    )
    (repo / "fiden_project.py").write_text(src)
    git(repo, "commit", "-qam", "levers in the base config")

    class TwoTries(Scripted):
        def run(self, brief, *, cwd, read, timeout):
            n = len(self.briefs) + 1
            gates = PARTIAL_GATES if n == 1 else FIXED_GATES  # the first try fixes half the failures
            self.files = {"gates.py": gates + "".join(f"\nLEVER_{i} = 1\n" for i in range(n))}
            return super().run(brief, cwd=cwd, read=read, timeout=timeout)

    from fiden.certify import Checkouts
    from fiden.project import load_project

    monkeypatch.chdir(repo)
    project = load_project(str(repo / "fiden_project.py") + ":project")
    assert project.base_config["levers"] == []
    agent = TwoTries({})
    prop = CodeProposer(project, Checkouts(str(repo / "fiden_project.py") + ":project", repo), ["gates.py"],
                        agent=agent)  # fmt: skip
    report = Optimizer(project, [prop], rounds=2, verbose=False, preflight="off").run()
    assert [r.get("result") for r in prop.sessions] == ["proposed", "proposed"]
    assert len([e for e in report.history if e.candidate.origin == "code"]) == 2
    assert report.best_config.get("levers", ["0", "1"]) == ["0", "1"] and report.best_code is not None


DOWN_GATES = """
import fiden as fd
from fiden.errors import Unavailable


@fd.component
def needs_clarification(question: str) -> bool:
    raise Unavailable("budget: frozen server (redis 13) did not start: Connection refused")
"""


def test_a_candidate_whose_runs_could_not_be_made_stops_the_search_and_is_neither_pruned_nor_cached(
    git_env, monkeypatch
):
    # HOF: Redis went down mid-search; every run of five proposals crashed in the candidate's checkout
    # and was scored 0, cached, and pruned. An outage is not a verdict on the change.
    repo = make_repo(git_env / "r", "claude-code:sonnet")
    report, prop = _optimize(repo, Scripted({"gates.py": DOWN_GATES}), monkeypatch=monkeypatch)
    assert report.stopped and "could not be made" in report.stopped and "Connection refused" in report.stopped
    assert not [e for e in report.history if e.candidate.origin == "code" and e.pruned]
    assert report.gate is None
    import sqlite3  # nothing of the outage was kept: a re-run makes those runs

    with sqlite3.connect(repo / ".fiden" / "cache" / "runs.sqlite") as db:
        kept = [r for (r,) in db.execute("select trace from runs") if "Connection refused" in r]
    assert kept == []


def test_architect_mode_asks_for_one_new_structure_and_says_so_to_the_agent(git_env, monkeypatch, tmp_path):
    # NFL: the failures are the model's own (invented columns, forgotten filters): no small fix moves them,
    # a structure around the model (a check with exact feedback, a tool, a view) can
    from fiden.optimize.code import ARCHITECT_RULES, SYSTEM_RULES, ClaudeCodeAgent, CodeSettings

    repo = make_repo(git_env / "r", "claude-code:sonnet")
    agent = Scripted({"gates.py": FIXED_GATES})
    _, prop = _optimize(repo, agent, monkeypatch=monkeypatch, mode="architect")
    brief = agent.briefs[0]
    assert "Add at most ONE new structure" in brief and "Keep the change small and general" not in brief
    assert "a check that catches the error" in brief and prop.summary()["mode"] == "architect"
    fix = Scripted({"gates.py": FIXED_GATES})
    _optimize(make_repo(git_env / "r2", "claude-code:sonnet"), fix, monkeypatch=monkeypatch)
    assert "Keep the change small and general" in fix.briefs[0]  # the default is unchanged

    cc = ClaudeCodeAgent("opus")
    assert SYSTEM_RULES in cc.command([]) and ARCHITECT_RULES != SYSTEM_RULES
    assert CodeSettings.from_table({"editable": ["a.py"], "mode": "architect"}).mode == "architect"
    with pytest.raises(ValueError, match="mode is one of fix, architect"):
        CodeSettings.from_table({"editable": ["a.py"], "mode": "rewrite"})


# -- what the coding agent may not read ----------------------------------------------------------------
class Peeking(Scripted):
    """A Scripted agent that takes `hidden=` and records it."""

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.hidden: list[list[str]] = []

    def run(self, brief, *, cwd, read, timeout, hidden=()):
        self.hidden.append(list(hidden))
        self.cwd = cwd
        return super().run(brief, cwd=cwd, read=read, timeout=timeout)


def test_the_coding_agent_is_kept_away_from_the_main_checkout_the_work_dir_and_hidden_cases(
    git_env, monkeypatch
):
    # a coding agent that could open the held-out cases or the result cache could tune a change to the
    # test set without copying a literal, which the leak check would never see
    import tempfile

    repo = make_repo(git_env / "r", "claude-code:sonnet")
    (repo / "data").mkdir()
    agent = Peeking({"gates.py": FIXED_GATES})
    _, prop = _optimize(repo, agent, monkeypatch=monkeypatch, hidden=["data/test_*.yaml", "/elsewhere/keys"])
    hidden, top = agent.hidden[0], agent.cwd
    real = repo.resolve()
    workdir = Path(os.path.abspath(prop.project.workdir))
    tmp = Path(tempfile.gettempdir()).resolve()
    for must in (f"{real}/**", f"{workdir.resolve()}/**", f"{real}/data/test_*.yaml",
                 f"{top}/data/test_*.yaml", "/elsewhere/keys/**", f"{tmp}/fiden-run-*/**",
                 f"{tmp}/fiden-serve-*/**", f"{tmp}/fiden-cc-*/**"):  # fmt: skip
        assert must in hidden, must
    assert not [h for h in hidden if Path(str(top)).is_relative_to(h.removesuffix("/**"))]  # its own worktree


def test_the_claude_code_agent_denies_reads_of_the_hidden_paths():
    cmd = ClaudeCodeAgent("opus").command([Path("/ro")], ["/r/.fiden/**", "/r/data/test_*.yaml"])
    deny = cmd[cmd.index("--disallowedTools") + 1 :]
    assert deny == ["Edit(//ro/**)", "Write(//ro/**)", "Read(//r/.fiden/**)", "Read(//r/data/test_*.yaml)"]
    assert "--disallowedTools" not in ClaudeCodeAgent("opus").command([])


def test_an_agent_that_cannot_hide_paths_still_runs_with_a_warning(git_env, monkeypatch):
    repo = make_repo(git_env / "r", "claude-code:sonnet")
    report, _ = _optimize(repo, Scripted({"gates.py": FIXED_GATES}), monkeypatch=monkeypatch)
    assert any("takes no hidden= argument" in m for m in report.messages)


def test_hidden_is_read_from_fiden_toml_and_may_not_cover_a_read_only_root(git_env, monkeypatch):
    from fiden.certify import Checkouts
    from fiden.project import load_project

    assert CodeSettings.from_table({"editable": ["a.py"], "hidden": ["data/test.yaml"]}).hidden == [
        "data/test.yaml"
    ]
    with pytest.raises(ValueError, match="hidden is a list of paths"):
        CodeSettings.from_table({"editable": ["a.py"], "hidden": "data"})
    repo = make_repo(git_env / "r", "claude-code:sonnet")
    (repo / "docs").mkdir()
    monkeypatch.chdir(repo)
    spec = str(repo / "fiden_project.py") + ":project"
    with pytest.raises(ValueError, match="hidden paths cover read-only paths"):
        CodeProposer(
            load_project(spec), Checkouts(spec, repo), ["gates.py"], read=["docs"], hidden=["."], root=repo
        )


TOOLS_MODULE = '''
"""The agent's tools, as the model sees them."""

TOOLS = [{"name": "lookup_game_winner", "description": "the winning team of a game"}]
'''


def test_domain_vocabulary_from_the_base_source_is_not_a_leak_but_a_case_specific_expected_value_is(
    git_env, monkeypatch
):
    # τ-bench: a tool name in every case's expected actions is also in the agent's tool schemas; a
    # proposal that names it is ordinary code, while one that copies a case's own expected value is not
    repo = git_env / "r"
    make_repo(repo, "claude-code:sonnet")
    src = (repo / "fiden_project.py").read_text()
    src = src.replace('f"TEAM{i}")', '{"answer": f"TEAM{i}", "actions": ["lookup_game_winner"], '
                      '"note": f"game {i} goes to the home side"})')  # fmt: skip
    src = src.replace("ok = output == case.expected", 'ok = output == case.expected["answer"]')
    (repo / "fiden_project.py").write_text(src)
    (repo / "tools.py").write_text(TOOLS_MODULE)
    # case data outside the project file (it holds a case's input) is not vocabulary either
    (repo / "notes.md").write_text("Which team wins game 11 tonight? game 11 goes to the home side\n")
    git(repo, "add", "-A")
    git(repo, "commit", "-qm", "tools and structured expectations")
    named = (
        FIXED_GATES + "\n# the model looks winners up with lookup_game_winner\nTOOL = 'lookup_game_winner'\n"
    )
    _, prop = _optimize(repo, Scripted({"gates.py": named}), monkeypatch=monkeypatch)
    assert prop.sessions[0]["result"] == "proposed"
    copied = FIXED_GATES + "\nNOTE = 'game 11 goes to the home side'\n"
    _, prop = _optimize(repo, Scripted({"gates.py": copied}), monkeypatch=monkeypatch)
    assert prop.sessions[0]["result"] == (
        "dropped: the change hard-codes the expected output of case 'case-11' ('game 11 goes to the home side')"
    )


class Flaky(Scripted):
    """Fails with `errors` (one per session, in order) before writing its fix."""

    def __init__(self, errors: list[str], *a, **kw):
        super().__init__(*a, **kw)
        self.errors, self.cwds = list(errors), []

    def run(self, brief, *, cwd, read, timeout):
        self.cwds.append(cwd)
        if self.errors:
            self.briefs.append(brief)
            (cwd / "gates.py").write_text("half an edit")  # a failed session may leave anything behind
            return AgentReply(error=self.errors.pop(0))
        return super().run(brief, cwd=cwd, read=read, timeout=timeout)


def test_a_transient_coding_agent_failure_is_retried_in_a_fresh_worktree(git_env, monkeypatch):
    # τ-bench: one "computer went to sleep" lost the round's only proposal
    monkeypatch.setattr(sys.modules[CodeProposer.__module__], "RETRY_WAITS", (0.0, 0.0))
    repo = make_repo(git_env / "r", "claude-code:sonnet")
    agent = Flaky(["claude -p failed: Your computer went to sleep mid-response"], {"gates.py": FIXED_GATES})
    report, prop = _optimize(repo, agent, monkeypatch=monkeypatch)
    assert len(agent.cwds) == 2 and agent.cwds[0] != agent.cwds[1]  # a fresh worktree for the retry
    assert [r["result"] for r in prop.sessions][-1] == "proposed"
    assert any(
        m.startswith("code: proposal 1: the coding agent failed (transient): claude -p failed: Your computer")
        and "retrying in a fresh worktree (retry 1 of 2)" in m
        for m in report.messages
    )
    assert report.improved


def test_timeouts_other_errors_and_a_third_transient_failure_are_not_retried(git_env, monkeypatch):
    monkeypatch.setattr(sys.modules[CodeProposer.__module__], "RETRY_WAITS", (0.0, 0.0))
    repo = make_repo(git_env / "r", "claude-code:sonnet")
    for error in ("timed out after 5s", "claude -p failed: Invalid model name"):
        agent = Flaky([error], {"gates.py": FIXED_GATES})
        _, prop = _optimize(repo, agent, monkeypatch=monkeypatch)
        assert (
            len(agent.cwds) == 1
            and prop.sessions[-1]["result"] == f"dropped: the coding agent failed: {error}"
        )
    errors = ["claude -p failed: API Error: 529 overloaded", "claude -p failed: fetch failed (ECONNRESET)",
              "claude -p failed: Claude AI usage limit reached|1767100000"]  # fmt: skip
    agent = Flaky(errors, {"gates.py": FIXED_GATES})
    _, prop = _optimize(repo, agent, monkeypatch=monkeypatch)
    assert len(agent.cwds) == 3 and prop.sessions[-1]["result"].startswith("dropped: the coding agent failed")


def test_transient_classifies_the_coding_agents_errors():
    from fiden.optimize.code import transient

    for error in ("Your computer went to sleep mid-response", "API Error: 529 overloaded_error",
                  "Request timed out.", "fetch failed", "socket hang up", "ECONNRESET", "API Error: 500",
                  "Claude AI usage limit reached|1767100000", "rate_limit_error", "Connection error."):  # fmt: skip
        assert transient(AgentReply(error=f"claude -p failed: {error}")), error
    for error in ("timed out after 1800s", "'claude' not found: install Claude Code", "Invalid model name",
                  "claude -p failed: exit code 1"):  # fmt: skip
        assert not transient(AgentReply(error=error)), error
    assert not transient(AgentReply(error="claude -p failed: overloaded", transient=False))
    assert transient(AgentReply(error="anything", transient=True))


def test_the_claude_code_runner_keeps_the_mac_awake_with_caffeinate(tmp_path, monkeypatch):
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    log = tmp_path / "caffeinate.log"
    # the fake session waits until caffeinate has started beside it, so the test does not race it
    claude = f"""import json, os, time
for _ in range(400 if os.environ.get("WAIT_FOR_CAFFEINATE") else 0):
    if os.path.exists({str(log)!r}):
        break
    time.sleep(0.025)
print(json.dumps({{"result": str(os.getpid()), "is_error": False}}))
"""
    caffeinate = f"""import os, sys
open({str(log)!r} + ".tmp", "w").write(" ".join(sys.argv[1:]))
os.replace({str(log)!r} + ".tmp", {str(log)!r})
"""
    for name, body in {"claude": claude, "caffeinate": caffeinate}.items():
        (bin_dir / name).write_text(f"#!{sys.executable}\n{body}")
        (bin_dir / name).chmod(0o755)
    monkeypatch.setenv("PATH", f"{bin_dir}{os.pathsep}{os.environ['PATH']}")
    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setenv("WAIT_FOR_CAFFEINATE", "1")
    reply = ClaudeCodeAgent("sonnet").run("fix it", cwd=tmp_path, read=[], timeout=30)
    assert reply.error is None
    # caffeinate -i (no idle sleep) for as long as the session's own process runs (-w PID)
    assert log.read_text().split() == ["-i", "-w", reply.message]
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.delenv("WAIT_FOR_CAFFEINATE")
    log.unlink()
    ClaudeCodeAgent("sonnet").run("fix it", cwd=tmp_path, read=[], timeout=30)
    assert not log.exists()


def test_the_estimate_counts_the_code_proposers_sessions_per_round_and_the_run_cap(git_env, monkeypatch):
    # τ-bench: `--estimate` said "up to 32" candidates for 4 rounds of one code proposal each
    from fiden.certify import Checkouts
    from fiden.project import load_project

    repo = make_repo(git_env / "r", "claude-code:sonnet")
    monkeypatch.chdir(repo)
    spec = str(repo / "fiden_project.py") + ":project"
    project = load_project(spec)
    prop = CodeProposer(project, Checkouts(spec, repo), ["gates.py"], agent=Scripted({}), max_proposals=1)
    est = Optimizer(project, [prop], rounds=4, verbose=False).estimate()
    assert est["max_candidates"] == 4
    assert est["max_total"] == est["base"] * 5 + est["simplify"] + est["gate"]
    prop.max_proposals = 3
    assert Optimizer(project, [prop], rounds=4, verbose=False).estimate()["max_candidates"] == 12
    # and never more than --max-candidates a round
    assert (
        Optimizer(project, [prop], rounds=4, max_candidates=2, verbose=False).estimate()["max_candidates"]
        == 8
    )
    # --max-runs pays for the base and the gate first; what is left buys whole candidates
    cap = est["base"] + est["gate"] + 2 * est["per_candidate"] + 1
    capped = Optimizer(project, [prop], rounds=4, verbose=False, max_runs=cap).estimate()
    assert capped["max_candidates"] == 2 and capped["max_total"] <= cap


def test_a_coding_session_the_budget_could_not_evaluate_is_not_started_and_the_log_says_why(
    git_env, monkeypatch
):
    """AppWorld: proposal 2 ran a whole Opus session, then "budget: stopping the search after 162 of
    440 agent runs; ... the next candidate needs up to 81". The budget is now checked before the
    session, and a simplification that does not run says so (the report showed "simplify: 0.0 s")."""
    from fiden.certify import Checkouts
    from fiden.project import load_project

    repo = make_repo(git_env / "r", "claude-code:sonnet")
    monkeypatch.chdir(repo)
    spec = str(repo / "fiden_project.py") + ":project"
    project = load_project(spec)
    agent = Scripted({"gates.py": GATES_NO_HELP}, rationale="reword the gate's docstring")
    prop = CodeProposer(project, Checkouts(spec, repo), ["gates.py"], agent=agent)
    est = Optimizer(project, [prop], rounds=3, verbose=False).estimate()
    cap = est["base"] + est["gate"] + est["per_candidate"] + est["per_candidate"] // 2
    report = Optimizer(project, [prop], rounds=3, verbose=False, preflight="off", max_runs=cap).run()
    log = "\n".join(report.messages)
    assert len(agent.briefs) == 1, log  # the second session was never started
    assert "budget: round 2: code proposer skipped: " in log and f"needs up to {est['per_candidate']}" in log
    assert "simplify: skipped: the best config is still the base config" in log
