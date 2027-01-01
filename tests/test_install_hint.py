"""Install hints name a command that works for how this fiden was installed."""

import pytest

from fiden.onboard import install


@pytest.mark.parametrize(
    ("direct", "prefix", "expected"),
    [
        (None, "/venv", "pip install 'fiden[mcp]'"),
        ({"url": "https://github.com/sonnysideupp/fiden", "vcs_info": {"vcs": "git", "commit_id": "abc"}},
         "/venv", "pip install 'fiden[mcp] @ git+https://github.com/sonnysideupp/fiden'"),
        ({"url": "https://github.com/sonnysideupp/fiden", "vcs_info": {"vcs": "git", "requested_revision": "v0.2"}},
         "/venv", "pip install 'fiden[mcp] @ git+https://github.com/sonnysideupp/fiden@v0.2'"),
        ({"url": "file:///src/fiden", "dir_info": {"editable": True}}, "/venv",
         "pip install 'fiden[mcp] @ file:///src/fiden'"),
        (None, "/home/u/.local/share/uv/tools/fiden", "uv tool install --force 'fiden[mcp,otlp]'"),
    ],
)  # fmt: skip
def test_the_hint_follows_the_installation(monkeypatch, direct, prefix, expected):
    monkeypatch.setattr(install, "_direct_url", lambda: direct)
    monkeypatch.setattr(install.sys, "prefix", prefix)
    monkeypatch.setattr(install, "installed_extras", lambda: ["otlp"])  # a tool reinstall keeps these
    assert install.install_command("mcp") == expected
