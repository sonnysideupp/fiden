"""How this fiden was installed, so a hint to add an extra is a command that works here.

fiden is installed three ways: as a uv tool (`install.sh`, or `uv tool install`), into an
environment with pip or uv from PyPI, or into one from the git repository (before the first PyPI
release, the only way). `pip install 'fiden[mcp]'` is wrong for the last: it would fetch whatever
PyPI has under that name, not this package.
"""

from __future__ import annotations

import json
import sys
from importlib import metadata
from pathlib import Path


def _direct_url() -> dict | None:
    """PEP 610's record of a URL or path install (git, a local checkout), or None for an index one."""
    try:
        text = metadata.distribution("fiden").read_text("direct_url.json")
    except metadata.PackageNotFoundError:
        return None
    try:
        return json.loads(text) if text else None
    except json.JSONDecodeError:
        return None


def source() -> str:
    """What to install fiden from again: "fiden" (PyPI), or `fiden @ <url>` for a git or path install."""
    d = _direct_url()
    if not d or not d.get("url"):
        return "fiden"
    url = str(d["url"])
    vcs = d.get("vcs_info") or {}
    if vcs.get("vcs") == "git":
        ref = vcs.get("requested_revision")
        return f"fiden @ git+{url}" + (f"@{ref}" if ref else "")
    return f"fiden @ {url}"  # a local checkout or an archive


def uv_tool() -> bool:
    """Whether this fiden runs from its own uv tool environment (`uv tool install`)."""
    parts = Path(sys.prefix).parts
    return any(a == "uv" and b == "tools" for a, b in zip(parts, parts[1:], strict=False))


def _spec(extras: list[str]) -> str:
    name, _, rest = source().partition(" @ ")
    wanted = f"{name}[{','.join(sorted(set(extras)))}]" if extras else name
    return f"{wanted} @ {rest}" if rest else wanted


def install_command(*extras: str) -> str:
    """The command that adds `extras` to this installation, quoted for a POSIX shell."""
    if uv_tool():
        # a tool environment is replaced as a whole: keep the extras it has
        keep = [e for e in installed_extras() if e not in extras]
        return f"uv tool install --force '{_spec([*keep, *extras])}'"
    return f"pip install '{_spec(list(extras))}'"


EXTRAS = {  # extra -> the module it provides
    "mcp": "mcp",
    "deepeval": "deepeval",
    "langchain": "langchain_core",
    "langgraph": "langgraph",
    "otlp": "opentelemetry.proto",
    "seal": "cryptography",
    "yaml": "yaml",
}


def installed_extras() -> list[str]:
    import importlib.util

    have = []
    for extra, mod in EXTRAS.items():
        try:
            found = importlib.util.find_spec(mod) is not None
        except (ImportError, ValueError):  # a parent package missing
            found = False
        if found:
            have.append(extra)
    return have
