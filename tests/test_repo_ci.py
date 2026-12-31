"""fiden's own CI: every checkout drops its token, every sync is locked."""

from __future__ import annotations

from pathlib import Path

import pytest

yaml = pytest.importorskip("yaml")
WORKFLOWS = sorted((Path(__file__).parent.parent / ".github" / "workflows").glob("*.yml"))


def _steps():
    for wf in WORKFLOWS:
        for name, job in yaml.safe_load(wf.read_text())["jobs"].items():
            for step in job.get("steps", []):
                yield f"{wf.name}:{name}", step


def test_the_workflows_are_found():
    assert {w.name for w in WORKFLOWS} >= {"ci.yml", "release.yml"}


def test_no_checkout_leaves_its_token_in_git_config():
    # no job pushes with git (the GitHub release is made by gh with GH_TOKEN)
    checkouts = [
        (where, s) for where, s in _steps() if str(s.get("uses", "")).startswith("actions/checkout@")
    ]
    assert checkouts
    for where, step in checkouts:
        assert (step.get("with") or {}).get("persist-credentials") is False, where


def test_every_sync_fails_on_a_stale_lock():
    syncs = [(where, s["run"]) for where, s in _steps() if "uv sync" in str(s.get("run", ""))]
    assert syncs
    for where, run in syncs:
        assert "uv sync --locked" in run, where
