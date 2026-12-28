"""The GitHub workflow template that certifies every pull request (templates/github/fiden-certify.yml):
its gate step builds the right `fiden gate --base --head` command from its inputs, and its verdict
step maps the gate's exit code to pass, fail or neutral. The steps' own shell scripts run here, with
`uv` replaced by a stub that records its arguments, so what is tested is what CI runs."""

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


@pytest.fixture(scope="module")
def workflow() -> dict:
    return yaml.safe_load(TEMPLATE.read_text())


def _step(workflow: dict, name: str) -> dict:
    return next(s for s in workflow["jobs"]["certify"]["steps"] if s.get("name") == name)


def _run(workflow, name, tmp_path, env=None, gate_code=0, gate_json=None):
    """Run a step's script in tmp_path with the workflow's env (and `env` over it); `uv` is a stub
    that logs its arguments one per line and exits with `gate_code`."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir(exist_ok=True)
    stub = bin_dir / "uv"
    stub.write_text('#!/usr/bin/env bash\nprintf "%s\\n" "$@" >> "$UV_LOG"\nexit "$STUB_CODE"\n')
    stub.chmod(0o755)
    if gate_json is not None:
        (tmp_path / ".fiden" / "gate").mkdir(parents=True, exist_ok=True)
        (tmp_path / ".fiden" / "gate" / "gate.json").write_text(json.dumps(gate_json))
    full = {"PATH": f"{bin_dir}{os.pathsep}{os.environ['PATH']}", "UV_LOG": str(tmp_path / "uv.log"),
            "STUB_CODE": str(gate_code), "GITHUB_OUTPUT": str(tmp_path / "out.txt"),
            "GITHUB_STEP_SUMMARY": str(tmp_path / "summary.md")}  # fmt: skip
    full.update({k: str(v) for k, v in workflow["env"].items()})
    full.update(env or {})
    script = _step(workflow, name)["run"]
    assert "${{" not in script  # expressions reach scripts through env, never pasted into the shell
    out = subprocess.run([BASH, "-e", "-c", script], cwd=tmp_path, env=full, capture_output=True, text=True)
    log = (tmp_path / "uv.log").read_text().splitlines() if (tmp_path / "uv.log").exists() else []
    return out, log


def test_the_workflow_runs_on_pull_requests_power_first_then_the_gate(workflow):
    assert set(workflow[True]) == {"pull_request"}  # YAML reads the key `on` as True
    names = [s.get("name") or s.get("uses") or s.get("run") for s in workflow["jobs"]["certify"]["steps"]]
    assert names.index("Can the gate decide?") < names.index("Certify the change") < names.index("Verdict")
    assert _step(workflow, "Can the gate decide?")["run"].startswith("uv run fiden power")
    gate = _step(workflow, "Certify the change")
    assert gate["env"]["BASE_SHA"] == "${{ github.event.pull_request.base.sha }}"
    assert gate["env"]["HEAD_SHA"] == "${{ github.sha }}"
    # provider keys come from secrets, nothing is written into the template
    keys = {k: v for k, v in gate["env"].items() if k.endswith("_KEY")}
    assert keys and all(v == f"${{{{ secrets.{k} }}}}" for k, v in keys.items())
    assert workflow["env"]["FIDEN_MAX_WAIT"] == "30m"
    checkout = workflow["jobs"]["certify"]["steps"][0]
    assert checkout["uses"].startswith("actions/checkout@") and checkout["with"]["fetch-depth"] == 0


def test_the_gate_command(workflow, tmp_path):
    env = {"BASE_SHA": "b" * 40, "HEAD_SHA": "h" * 40}
    out, log = _run(workflow, "Certify the change", tmp_path, env, gate_code=1)
    assert out.returncode == 0, out.stderr  # the verdict step decides; this one only records the code
    assert log == ["run", "fiden", "gate", "--base", "b" * 40, "--head", "h" * 40, "--out", ".fiden/gate",
                   "--comment", ".fiden/gate/comment.md", "--max-wait", "30m"]  # fmt: skip
    assert (tmp_path / "out.txt").read_text() == "code=1\n"


def test_the_gate_command_with_a_project_and_a_run_cap(workflow, tmp_path):
    env = {"BASE_SHA": "abc", "HEAD_SHA": "def", "FIDEN_PROJECT": "app/fiden project.py:project",
           "FIDEN_MAX_RUNS": "400", "FIDEN_MAX_WAIT": "1h"}  # fmt: skip
    _, log = _run(workflow, "Certify the change", tmp_path, env, gate_code=0)
    assert log == ["run", "fiden", "gate", "app/fiden project.py:project", "--base", "abc", "--head", "def",
                   "--out", ".fiden/gate", "--comment", ".fiden/gate/comment.md", "--max-wait", "1h",
                   "--max-runs", "400"]  # fmt: skip
    out, log = _run(workflow, "Can the gate decide?", tmp_path, env, gate_code=3)
    assert out.returncode == 0 and log[-3:] == ["fiden", "power", "app/fiden project.py:project"]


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
    ],
)
def test_the_verdict_maps_exit_codes_to_pass_fail_or_neutral(
    workflow, tmp_path, code, undecided, passes, annotation
):
    summary = {"0": "ACCEPTED: test mean 0.2 -> 1.0", "1": "REJECTED: test mean 0.5 -> 0.0",
               "2": "INCONCLUSIVE: the gate needs 40 agent runs and max_runs is 5; nothing was run",
               "3": "INSUFFICIENT_EVIDENCE: the base config passes every test group"}.get(code, "")  # fmt: skip
    gate = {"summary": summary} if summary else None
    out, _ = _run(
        workflow, "Verdict", tmp_path, {"GATE_CODE": code, "FIDEN_UNDECIDED": undecided}, gate_json=gate
    )
    assert (out.returncode == 0) is passes, out.stdout + out.stderr
    if annotation:
        assert annotation in out.stdout
    if code in ("2", "3"):  # neutral is explained: the verdict's summary and what it means
        assert summary in out.stdout
        assert ("Re-run" if code == "2" else "Add test cases") in out.stdout


def test_actionlint_accepts_the_workflow():
    actionlint = shutil.which("actionlint")
    if actionlint is None:
        pytest.skip("actionlint is not installed")
    out = subprocess.run([actionlint, str(TEMPLATE)], capture_output=True, text=True)
    assert out.returncode == 0, out.stdout + out.stderr
