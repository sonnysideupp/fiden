import sys
from pathlib import Path

import pytest

EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "tiny_sql_agent"
sys.path.insert(0, str(EXAMPLE))


@pytest.fixture
def tiny(tmp_path):
    """The example project with an isolated work dir (result cache)."""
    import dataclasses

    import project as tiny_project

    p = tiny_project.project
    return dataclasses.replace(
        p, base_config=dict(p.base_config), guards=[], workdir=str(tmp_path / ".proofloop")
    )
