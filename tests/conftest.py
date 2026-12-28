import sys
from pathlib import Path

import pytest

pytest_plugins = ["pytester"]  # the pytest plugin's tests run pytest on generated test files

EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "tiny_sql_agent"
sys.path.insert(0, str(EXAMPLE))


@pytest.fixture
def tiny(tmp_path):
    """The example project with an isolated work dir (result cache)."""
    import dataclasses

    import project as tiny_project

    p = tiny_project.project
    return dataclasses.replace(
        p, base_config=dict(p.base_config), guards=[], workdir=str(tmp_path / ".fiden")
    )


@pytest.fixture
def app(tmp_path, monkeypatch):
    """The example agent as a git repo with agent_config.json, and settings for fiden loop."""
    from loop_support import make_app

    return make_app(tmp_path, monkeypatch)


@pytest.fixture
def proj(tmp_path, monkeypatch):
    """A project whose candidate prompt fixes half its test cases (writeback_support), in tmp_path."""
    from writeback_support import write_project

    return write_project(tmp_path, monkeypatch)
