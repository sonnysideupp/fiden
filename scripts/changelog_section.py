"""Print one version's section of CHANGELOG.md, without its heading: the GitHub release's notes.

    python scripts/changelog_section.py 0.2.0 > notes.md

Exits 1 when CHANGELOG.md has no `## [VERSION]` section, or an empty one. Standard library only, so
the release workflow runs it with any Python."""

from __future__ import annotations

import re
import sys
from pathlib import Path

CHANGELOG = Path(__file__).resolve().parents[1] / "CHANGELOG.md"


def section(text: str, version: str) -> str | None:
    """The body of `## [version] ...`, up to the next `## ` heading or the link references."""
    lines = text.splitlines()
    head = re.compile(rf"^## \[{re.escape(version)}\]")
    try:
        start = next(i for i, line in enumerate(lines) if head.match(line)) + 1
    except StopIteration:
        return None
    end = next(
        (
            i
            for i in range(start, len(lines))
            if lines[i].startswith("## ") or re.match(r"^\[[^\]]+\]: ", lines[i])
        ),
        len(lines),
    )
    body = "\n".join(lines[start:end]).strip()
    return body or None


def main(argv: list[str]) -> int:
    if len(argv) != 1:
        print(__doc__, file=sys.stderr)
        return 2
    body = section(CHANGELOG.read_text(), argv[0].removeprefix("v"))
    if body is None:
        print(f"CHANGELOG.md has no section for {argv[0]}", file=sys.stderr)
        return 1
    print(body)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
