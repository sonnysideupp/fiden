"""The GitHub workflow template that certifies every pull request (templates/github/fiden-certify.yml):
fiden is installed from the base side, the gate step builds the right `fiden gate --base --head`
command from its inputs, and the verdict job maps the gate's exit code (checked against gate.json)
to pass, fail or neutral. The steps' own shell scripts run here, with `uv` and `fiden` replaced by
stubs that record their arguments, so what is tested is what CI runs."""

import json
import os
import shutil
import subprocess
from pathlib import Path

import pytest

yaml = pytest.importorskip("yaml")

TEMPLATE = Path(__file__).resolve().parents[1] / "templates" / "github" / "fiden-certify.yml"
BASH = shutil.which("bash")
pytestmark = pytest.mark.skipif(BASH is None, reason="needs bash")
STUB = '#!/usr/bin/env bash\nprintf "%s\\n" "$(basename "$0")" "$@" >> "$UV_LOG"\nexit "$STUB_CODE"\n'


@pytest.fixture(scope="module")
def workflow() -> dict:
    return yaml.safe_load(TEMPLATE.read_text())


def _step(workflow: dict, name: str, job: str | None = None) -> dict:
    jobs = [workflow["jobs"][job]] if job else workflow["jobs"].values()
    return next(s for j in jobs for s in j["steps"] if s.get("name") == name)


def _run(workflow, name, tmp_path, env=None, gate_code=0, gate_json=None, job=None):
    """Run a step's script in tmp_path with the workflow's env (and `env` over it); `uv` and `fiden`
    ($FIDEN) are stubs that log their name and arguments one per line and exit with `gate_code`."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir(exist_ok=True)
    for tool in ("uv", "fiden"):
        (bin_dir / tool).write_text(STUB)
        (bin_dir / tool).chmod(0o755)
    if gate_json is not None:
        (tmp_path / ".fiden" / "gate").mkdir(parents=True, exist_ok=True)
        (tmp_path / ".fiden" / "gate" / "gate.json").write_text(json.dumps(gate_json))
    full = {"PATH": f"{bin_dir}{os.pathsep}{os.environ['PATH']}", "UV_LOG": str(tmp_path / "uv.log"),
            "STUB_CODE": str(gate_code), "GITHUB_OUTPUT": str(tmp_path / "out.txt"),
            "GITHUB_ENV": str(tmp_path / "env.txt"), "GITHUB_RUN_ID": "42",
            "GITHUB_STEP_SUMMARY": str(tmp_path / "summary.md"), "FIDEN": str(bin_dir / "fiden"),
            "RUNNER_TEMP": str(tmp_path / "runner")}  # fmt: skip
    full.update({k: str(v) for k, v in workflow["env"].items()})
    full.update(env or {})
    script = _step(workflow, name, job)["run"]
    assert "${{" not in script  # expressions reach scripts through env, never pasted into the shell
    out = subprocess.run([BASH, "-e", "-c", script], cwd=tmp_path, env=full, capture_output=True, text=True)
    log = (tmp_path / "uv.log").read_text().splitlines() if (tmp_path / "uv.log").exists() else []
    return out, log


def _repo(tmp_path: Path, lock: str) -> str:
    """A git repository whose one commit holds `lock` as uv.lock; returns the commit."""

    def git(*a):
        return subprocess.run(
            ["git", *a], cwd=tmp_path, check=True, capture_output=True, text=True
        ).stdout.strip()

    git("init", "-q")
    (tmp_path / "uv.lock").write_text(lock)
    git("add", "uv.lock")
    git("-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "base")
    return git("rev-parse", "HEAD")


def test_the_workflow_runs_on_pull_requests_power_first_then_the_gate(workflow):
    assert set(workflow[True]) == {"pull_request"}  # YAML reads the key `on` as True
    certify = workflow["jobs"]["certify"]
    names = [s.get("name") or s.get("uses") or s.get("run") for s in certify["steps"]]
    assert (
        names.index("Pin fiden to the base commit's")
        < names.index("Install the head's dependencies, then that fiden over them")
        < names.index("Can the gate decide?")
    )
    assert names.index("Can the gate decide?") < names.index("Certify the change")
    assert _step(workflow, "Can the gate decide?")["run"].startswith('"$FIDEN" power')
    gate = _step(workflow, "Certify the change")
    assert gate["env"]["BASE_SHA"] == "${{ github.event.pull_request.base.sha }}"
    assert gate["env"]["HEAD_SHA"] == "${{ github.sha }}"
    # provider keys come from secrets, nothing is written into the template
    keys = {k: v for k, v in gate["env"].items() if k.endswith("_KEY")}
    assert keys and all(v == f"${{{{ secrets.{k} }}}}" for k, v in keys.items())
    assert workflow["env"]["FIDEN_MAX_WAIT"] == "30m"
    checkout = certify["steps"][0]
    assert checkout["uses"].startswith("actions/checkout@") and checkout["with"]["fetch-depth"] == 0


def test_the_head_runs_without_write_access_and_the_verdict_runs_no_head_code(workflow):
    """The trust model in the template's header: the job that runs the change's code can write
    nothing; the job that can comment checks out the base and installs the base side's fiden."""
    assert workflow["permissions"] == {"contents": "read"}
    certify, verdict = workflow["jobs"]["certify"], workflow["jobs"]["verdict"]
    assert "permissions" not in certify  # the workflow's read-only token
    assert certify["steps"][0]["with"]["persist-credentials"] is False
    assert verdict["permissions"]["pull-requests"] == "write" and verdict["needs"] == "certify"
    checkout = verdict["steps"][0]
    assert checkout["with"]["ref"] == "${{ github.event.pull_request.base.sha }}"
    assert checkout["with"]["persist-credentials"] is False
    scripts = " ".join(s.get("run", "") for s in verdict["steps"])
    assert "uv sync" not in scripts and "uv run" not in scripts  # nothing from the head is installed
    # the fiden that can comment is pinned again from the base commit, never taken from the certify
    # job (whose outputs the head's code could have written)
    assert "needs.certify.outputs.fiden" not in TEMPLATE.read_text()
    assert (
        _step(workflow, "Pin fiden to the base commit's", "verdict")["run"]
        == _step(workflow, "Pin fiden to the base commit's", "certify")["run"]
    )
    assert "Trust model" in TEMPLATE.read_text()


PIN = "Pin fiden to the base commit's"


def _pinned(tmp_path) -> str:
    out = (tmp_path / "out.txt").read_text()
    return out.split("requirement=", 1)[1].strip()


def test_fiden_comes_from_the_base_commits_lock_not_the_heads(workflow, tmp_path):
    lock = (
        '[[package]]\nname = "fiden"\nversion = "0.3.1"\nsource = { registry = "https://pypi.org/simple" }\n'
    )
    base = _repo(tmp_path, lock)
    (tmp_path / "uv.lock").write_text(lock.replace("0.3.1", "9.9.9"))  # the head bumps its own judge
    for job in ("certify", "verdict"):
        (tmp_path / "out.txt").unlink(missing_ok=True)
        out, log = _run(workflow, PIN, tmp_path, {"BASE_SHA": base}, job=job)
        assert out.returncode == 0, out.stderr
        assert _pinned(tmp_path) == "fiden==0.3.1" and log == []  # nothing installed before it is pinned
    out, log = _run(workflow, "Install the head's dependencies, then that fiden over them", tmp_path,
                    {"REQUIREMENT": "fiden==0.3.1"}, job="certify")  # fmt: skip
    assert out.returncode == 0, out.stderr
    assert log == [
        "uv",
        "sync",
        "--frozen",
        "uv",
        "pip",
        "install",
        "--reinstall-package",
        "fiden",
        "fiden==0.3.1",
    ]


def test_fiden_from_a_git_lock_or_an_explicit_version(workflow, tmp_path):
    lock = ('[[package]]\nname = "fiden"\nversion = "0.3.1"\n'
            'source = { git = "https://github.com/o/fiden?rev=main#abc123" }\n')  # fmt: skip
    base = _repo(tmp_path, lock)
    _run(workflow, PIN, tmp_path, {"BASE_SHA": base}, job="certify")
    assert _pinned(tmp_path) == "fiden @ git+https://github.com/o/fiden@abc123"
    (tmp_path / "out.txt").unlink()
    _run(workflow, PIN, tmp_path, {"BASE_SHA": base, "FIDEN_VERSION": "fiden==0.2.0"}, job="certify")
    assert _pinned(tmp_path) == "fiden==0.2.0"


def test_a_base_without_fiden_in_its_lock_stops_before_any_head_code_runs(workflow, tmp_path):
    base = _repo(tmp_path, '[[package]]\nname = "other"\nversion = "1"\n')
    out, log = _run(workflow, PIN, tmp_path, {"BASE_SHA": base}, job="certify")
    assert out.returncode != 0 and "FIDEN_VERSION" in out.stderr and log == []


def test_the_gate_command(workflow, tmp_path):
    env = {"BASE_SHA": "b" * 40, "HEAD_SHA": "h" * 40}
    out, log = _run(workflow, "Certify the change", tmp_path, env, gate_code=1)
    assert out.returncode == 0, out.stderr  # the verdict job decides; this step only records the code
    assert log == ["fiden", "gate", "--base", "b" * 40, "--head", "h" * 40, "--out", ".fiden/gate",
                   "--comment", ".fiden/gate/comment.md", "--max-wait", "30m"]  # fmt: skip
    assert (tmp_path / "out.txt").read_text() == "code=1\n"


def test_the_gate_command_with_a_project_a_run_cap_and_ignored_files(workflow, tmp_path):
    env = {"BASE_SHA": "abc", "HEAD_SHA": "def", "FIDEN_PROJECT": "app/fiden project.py:project",
           "FIDEN_MAX_RUNS": "400", "FIDEN_MAX_WAIT": "1h", "FIDEN_COPY_IGNORED": ".env data/x.db"}  # fmt: skip
    _, log = _run(workflow, "Certify the change", tmp_path, env, gate_code=0)
    assert log == ["fiden", "gate", "app/fiden project.py:project", "--base", "abc", "--head", "def",
                   "--out", ".fiden/gate", "--comment", ".fiden/gate/comment.md", "--max-wait", "1h",
                   "--max-runs", "400", "--copy-ignored", ".env", "--copy-ignored", "data/x.db"]  # fmt: skip
    out, log = _run(workflow, "Can the gate decide?", tmp_path, env, gate_code=3)
    assert out.returncode == 0 and log[-3:] == ["fiden", "power", "app/fiden project.py:project"]


VERDICTS = {"0": "ACCEPTED", "1": "REJECTED", "2": "INCONCLUSIVE", "3": "INSUFFICIENT_EVIDENCE"}


@pytest.mark.parametrize(
    ("code", "undecided", "passes", "annotation"),
    [
        ("0", "neutral", True, None),
        ("1", "neutral", False, "::error title=fiden gate: rejected::"),
        ("2", "neutral", True, "::warning title=fiden gate: neutral::"),
        ("3", "neutral", True, "::warning title=fiden gate: neutral::"),
        ("2", "fail", False, "::error title=fiden gate: undecided::"),
        ("3", "fail", False, "::error title=fiden gate: undecided::"),
        ("", "neutral", False, "::error title=fiden gate did not finish::"),  # the step never got there
        ("4", "neutral", False, "::error title=fiden gate did not finish::"),
        ("64", "neutral", False, "a usage or configuration error (exit 64)"),
        ("70", "neutral", False, "crashed (exit 70)"),
    ],
)
def test_the_verdict_maps_exit_codes_to_pass_fail_or_neutral(
    workflow, tmp_path, code, undecided, passes, annotation
):
    summary = {"0": "ACCEPTED: test mean 0.2 -> 1.0", "1": "REJECTED: test mean 0.5 -> 0.0",
               "2": "INCONCLUSIVE: the gate needs 40 agent runs and max_runs is 5; nothing was run",
               "3": "INSUFFICIENT_EVIDENCE: the base config passes every test group"}.get(code, "")  # fmt: skip
    gate = {"verdict": VERDICTS[code], "summary": summary} if summary else None
    env = {"GATE_CODE": code, "FIDEN_UNDECIDED": undecided}
    out, _ = _run(workflow, "Verdict", tmp_path, env, gate_json=gate, job="verdict")
    assert (out.returncode == 0) is passes, out.stdout + out.stderr
    if annotation:
        assert annotation in out.stdout
    if code in ("2", "3"):  # neutral is explained: the verdict's summary and what it means
        assert summary in out.stdout
        assert ("Re-run" if code == "2" else "Add test cases") in out.stdout


def test_a_change_shown_neither_better_nor_worse_fails_by_default_and_says_what_would_settle_it(
    workflow, tmp_path
):
    gate = {"verdict": "INCONCLUSIVE", "finding": "inconclusive", "summary": "INCONCLUSIVE: Δ +0.020",
            "inconclusive": {"kind": "evidence", "next_step": "add test cases (about 140 more groups)\n::error::x"}}  # fmt: skip
    out, _ = _run(workflow, "Verdict", tmp_path, {"GATE_CODE": "2"}, gate_json=gate, job="verdict")
    assert workflow["env"]["FIDEN_UNDECIDED"] == "fail"
    assert out.returncode != 0 and "::error title=fiden gate: undecided::" in out.stdout
    assert (
        "Next: add test cases (about 140 more groups) ::error::x" in out.stdout
    )  # one line, inside stop-commands
    assert not any(line.startswith("::error::") for line in out.stdout.splitlines())


@pytest.mark.parametrize(
    ("code", "gate"),
    [
        ("2", None),  # argparse's old exit 2, or any crash before gate.json: never read as INCONCLUSIVE
        ("3", None),
        ("1", None),  # a crash exiting 1 is not a REJECTED
        ("2", {"verdict": "ACCEPTED", "summary": "x"}),  # the code and the gate disagree
    ],
)
def test_a_verdict_code_without_a_gate_json_that_agrees_is_a_gate_that_did_not_finish(
    workflow, tmp_path, code, gate
):
    out, _ = _run(workflow, "Verdict", tmp_path, {"GATE_CODE": code}, gate_json=gate, job="verdict")
    assert out.returncode != 0 and "::error title=fiden gate did not finish::" in out.stdout


def test_the_summary_cannot_issue_workflow_commands(workflow, tmp_path):
    gate = {"verdict": "ACCEPTED", "summary": "ok\n::error::forged\n::add-mask::x"}
    out, _ = _run(workflow, "Verdict", tmp_path, {"GATE_CODE": "0"}, gate_json=gate, job="verdict")
    assert out.returncode == 0
    lines = out.stdout.splitlines()
    assert not any(
        line.startswith("::error::") for line in lines
    )  # joined onto one line, after stop-commands
    assert lines[0] == "::stop-commands::fiden-42" and lines[-1] == "::fiden-42::"


def test_a_multi_line_verdict_cannot_issue_workflow_commands(workflow, tmp_path):
    """The verdict is echoed before stop-commands (when it disagrees with the exit code): only one word
    of capitals reaches the log."""
    gate = {"verdict": "ACCEPTED\n::error::forged\n::add-mask::x", "summary": "ok"}
    out, _ = _run(workflow, "Verdict", tmp_path, {"GATE_CODE": "0"}, gate_json=gate, job="verdict")
    assert out.returncode != 0 and "::error title=fiden gate did not finish::" in out.stdout
    lines = out.stdout.splitlines()
    assert not any(line.startswith(("::error::", "::add-mask::")) for line in lines), out.stdout
    assert "gate.json says MALFORMED" in out.stdout


def test_actionlint_accepts_the_workflow():
    actionlint = shutil.which("actionlint")
    if actionlint is None:
        pytest.skip("actionlint is not installed")
    out = subprocess.run([actionlint, str(TEMPLATE)], capture_output=True, text=True)
    assert out.returncode == 0, out.stdout + out.stderr


def test_a_candidate_whose_alpha_is_spent_says_why_not_that_the_test_split_is_too_small(workflow, tmp_path):
    """An ACCEPTED candidate whose agent code changed since (fiden.evals.carry): the gate's own reason
    and options, not the "too few test cases the base fails" that a power stop means."""
    why = "this candidate was ACCEPTED on this test set ...; since then agent.py changed. Options: (1) ..."
    gate = {"verdict": "INSUFFICIENT_EVIDENCE", "summary": "INSUFFICIENT_EVIDENCE: not carried",
            "inconclusive": {"kind": "alpha", "why": why}}  # fmt: skip
    out, _ = _run(workflow, "Verdict", tmp_path, {"GATE_CODE": "3"}, gate_json=gate, job="verdict")
    assert out.returncode != 0 and "since then agent.py changed. Options: (1)" in out.stdout
    assert "too few test cases" not in out.stdout
