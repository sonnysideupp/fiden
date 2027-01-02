"""The other two GitHub workflow templates: fiden-gate.yml (a config change) has fiden-certify.yml's
trust model, and fiden-checks.yml runs with a read-only token. The steps the gate template shares with
the certify template (pinning fiden from the base commit, the verdict) are the same script, so
test_certify_action.py's runs of them cover both; the gate's own command runs here, with `uv` and
`fiden` replaced by stubs."""

import shutil
import subprocess
from pathlib import Path

import pytest
from test_certify_action import PIN, _pinned, _repo, _run, _step

yaml = pytest.importorskip("yaml")

TEMPLATES = Path(__file__).resolve().parents[1] / "templates" / "github"


def _load(name: str) -> dict:
    return yaml.safe_load((TEMPLATES / name).read_text())


@pytest.fixture(scope="module")
def gate() -> dict:
    return _load("fiden-gate.yml")


@pytest.fixture(scope="module")
def certify() -> dict:
    return _load("fiden-certify.yml")


def _scripts(job: dict) -> str:
    return "\n".join(s.get("run", "") for s in job["steps"])


def test_the_gate_job_runs_the_head_with_a_read_only_token_and_the_base_sides_fiden(gate):
    assert gate["permissions"] == {"contents": "read"}
    job = gate["jobs"]["gate"]
    assert "permissions" not in job  # the workflow's read-only token
    assert job["steps"][0]["uses"].startswith("actions/checkout@")
    assert job["steps"][0]["with"] == {"fetch-depth": 0, "persist-credentials": False}
    names = [s.get("name") or s.get("uses") for s in job["steps"]]
    # fiden is pinned before anything of the head's is installed or run
    assert names.index(PIN) < names.index("Fingerprint the tests on the base commit")
    assert names.index(PIN) < names.index("Install the head's dependencies, then that fiden over them")
    assert names.index("Install the head's dependencies, then that fiden over them") < names.index("Gate")
    assert "uv run" not in _scripts(job)  # every fiden call is the pinned one ($FIDEN), never the head's
    keys = {k: v for k, v in _step(gate, "Gate", "gate")["env"].items() if k.endswith("_KEY")}
    assert keys and all(v == f"${{{{ secrets.{k} }}}}" for k, v in keys.items())


def test_the_verdict_job_runs_no_head_code(gate):
    job = gate["jobs"]["verdict"]
    assert job["needs"] == "gate" and job["if"] == "always()"
    assert job["permissions"] == {"contents": "read", "pull-requests": "write"}
    assert job["steps"][0]["with"] == {
        "ref": "${{ github.event.pull_request.base.sha }}",
        "persist-credentials": False,
    }
    assert "uv sync" not in _scripts(job) and "uv run" not in _scripts(job)
    assert "needs.gate.outputs.code" in _step(gate, "Verdict", "verdict")["env"]["GATE_CODE"]


@pytest.mark.parametrize(("name", "job"), [(PIN, "gate"), (PIN, "verdict"), ("Verdict", "verdict"),
                                           ("Install fiden", "verdict"),
                                           ("Comment on the pull request", "verdict")])  # fmt: skip
def test_the_shared_steps_are_the_certify_templates(gate, certify, name, job):
    """One script, tested once (test_certify_action.py): the two templates cannot drift apart."""
    theirs = "certify" if job == "gate" else job
    assert _step(gate, name, job)["run"] == _step(certify, name, theirs)["run"]


def test_every_expression_reaches_a_script_through_env(gate):
    for job in gate["jobs"].values():
        for step in job["steps"]:
            assert "${{" not in step.get("run", ""), step.get("name")


def test_the_pin_is_the_base_commits(gate, tmp_path):
    lock = (
        '[[package]]\nname = "fiden"\nversion = "0.3.1"\nsource = { registry = "https://pypi.org/simple" }\n'
    )
    base = _repo(tmp_path, lock)
    (tmp_path / "uv.lock").write_text(lock.replace("0.3.1", "9.9.9"))  # the head bumps its own judge
    out, log = _run(gate, PIN, tmp_path, {"BASE_SHA": base}, job="gate")
    assert out.returncode == 0, out.stderr
    assert _pinned(tmp_path) == "fiden==0.3.1" and log == []


def test_the_candidate_is_checked_on_validation_before_the_gate(gate, tmp_path):
    """The gate's val check (docs/concepts/test-set-ledger.md): the step before the gate records the
    candidate's validation result; a failed validation run warns and leaves the gate to say why."""
    names = [s.get("name") for s in gate["jobs"]["gate"]["steps"]]
    assert names.index("Check on validation") == names.index("Gate") - 1
    out, log = _run(gate, "Check on validation", tmp_path, job="gate")
    assert out.returncode == 0, out.stderr
    assert log == ["fiden", "eval", "app/fiden_project.py:project", "--split", "val", "--config", "agent_config.json",
                   "--max-wait", "30m", "--quiet"]  # fmt: skip
    (tmp_path / "uv.log").unlink()
    out, _ = _run(gate, "Check on validation", tmp_path, gate_code=64, job="gate")
    assert out.returncode == 0 and "::warning title=fiden val check::" in out.stdout


def test_the_gate_command(gate, tmp_path):
    out, log = _run(gate, "Gate", tmp_path, {"FINGERPRINT": "fp123"}, gate_code=1, job="gate")
    assert out.returncode == 0, out.stderr  # the verdict job decides; this step records the code
    assert log == ["fiden", "gate", "app/fiden_project.py:project", "--candidate", "agent_config.json",
                   "--out", ".fiden/gate", "--comment", ".fiden/gate/comment.md", "--max-wait", "30m",
                   "--expect-fingerprint", "fp123"]  # fmt: skip
    assert (tmp_path / "out.txt").read_text() == "code=1\n"
    (tmp_path / "uv.log").unlink()
    _, log = _run(gate, "Gate", tmp_path, {"FINGERPRINT": "f", "FIDEN_MAX_RUNS": "300"}, job="gate")
    assert log[-2:] == ["--max-runs", "300"]


def test_the_checks_workflow_has_a_read_only_token():
    checks = _load("fiden-checks.yml")
    assert checks["permissions"] == {"contents": "read"}
    for job in checks["jobs"].values():
        assert "permissions" not in job
        assert job["steps"][0]["with"]["persist-credentials"] is False


@pytest.mark.parametrize("name", ["fiden-certify.yml", "fiden-gate.yml", "fiden-checks.yml"])
def test_actionlint_accepts_the_workflows(name):
    actionlint = shutil.which("actionlint")
    if actionlint is None:
        pytest.skip("actionlint is not installed")
    out = subprocess.run([actionlint, str(TEMPLATES / name)], capture_output=True, text=True)
    assert out.returncode == 0, out.stdout + out.stderr
