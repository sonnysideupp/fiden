"""Check a built wheel before it is published: the files a user's install needs are in it, nothing that
should not be is, and its metadata is what pyproject.toml says.

    python scripts/check_wheel.py dist/fiden-0.2.0-py3-none-any.whl

Exit 1, listing every problem, when a check fails. Stdlib only, so it runs before anything is installed."""

from __future__ import annotations

import email
import re
import sys
import tomllib
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REQUIRED = [  # read at run time from the installed package
    "fiden/__init__.py",
    "fiden/py.typed",
    "fiden/cli/__init__.py",
    "fiden/onboard/demo/traces.jsonl",
    "fiden/onboard/demo/baseline.csv",
    "fiden/onboard/demo/candidate.csv",
    "fiden/templates/__init__.py",
    "fiden/compare/assets/report.css",  # fiden compare --html inlines them
    "fiden/compare/assets/report.js",
    "fiden/_skills/fiden/SKILL.md",  # fiden setup copies them into coding agents
    "fiden/_skills/fiden-instrument/SKILL.md",
    "fiden/_skills/fiden-setup/SKILL.md",
]
FORBIDDEN = re.compile(r"(__pycache__|\.pyc$|(^|/)\.fiden/|(^|/)tests/|\.env$|\.sqlite$)")


def check(wheel: Path) -> list[str]:
    problems: list[str] = []
    with zipfile.ZipFile(wheel) as z:
        names = z.namelist()
        meta_name = next((n for n in names if n.endswith(".dist-info/METADATA")), None)
        if meta_name is None:
            return [f"{wheel.name}: no METADATA"]
        meta = email.message_from_bytes(z.read(meta_name))
        entry = next((n for n in names if n.endswith(".dist-info/entry_points.txt")), None)
        entry_points = z.read(entry).decode() if entry else ""
        licenses = [n for n in names if "/licenses/" in n]
        templates = [n for n in names if n.startswith("fiden/templates/") and n.endswith(".tmpl")]
    problems += [f"missing {f}" for f in REQUIRED if f not in names]
    problems += [f"should not ship {n}" for n in names if FORBIDDEN.search(n)]
    if not templates:
        problems.append("no fiden/templates/*.tmpl (fiden init --template reads them)")
    if not licenses:
        problems.append("no license file in the .dist-info")
    project = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]
    version = re.search(r'^__version__ = "(.+)"$', (ROOT / "src/fiden/__init__.py").read_text(), re.M)
    if version is None or meta["Version"] != version.group(1):
        problems.append(f"version {meta['Version']} is not src/fiden/__init__.py's")
    if meta["Requires-Python"] != project["requires-python"]:
        problems.append(f"Requires-Python {meta['Requires-Python']} != {project['requires-python']}")
    if meta["License-Expression"] != project["license"]:
        problems.append(f"License-Expression {meta['License-Expression']} != {project['license']}")
    extras = set(meta.get_all("Provides-Extra") or [])
    if extras != set(project["optional-dependencies"]):
        problems.append(f"extras {sorted(extras)} != {sorted(project['optional-dependencies'])}")
    if meta.get_all("Requires-Dist") and any("extra ==" not in r for r in meta.get_all("Requires-Dist")):
        problems.append("the core must stay dependency-free: a Requires-Dist without an extra marker")
    if "fiden = fiden.cli:run" not in entry_points or "fiden = fiden.pytest_plugin" not in entry_points:
        problems.append("entry points: the fiden script or the pytest11 plugin is missing")
    body = re.sub(r"```.*?```|`[^`\n]*`", "", meta.get_payload() or "", flags=re.S)  # links outside code
    relative = re.findall(r"\]\((?!https?://|#|mailto:)([^)]+)\)", body)
    if relative:
        problems.append(f"the README links {len(relative)} relative paths, broken on PyPI: {relative[:3]}")
    return problems


def main(argv: list[str]) -> int:
    if not argv:
        print(__doc__)
        return 2
    failed = False
    for arg in argv:
        wheel = Path(arg)
        problems = check(wheel)
        with zipfile.ZipFile(wheel) as z:
            size = sum(i.file_size for i in z.infolist())
            count = len(z.namelist())
        print(
            f"{wheel.name}: {count} files, {size / 1e6:.1f} MB unpacked, {wheel.stat().st_size / 1e6:.1f} MB"
        )
        for p in problems:
            print(f"  FAIL {p}")
        failed |= bool(problems)
    print("ok" if not failed else "problems found")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
