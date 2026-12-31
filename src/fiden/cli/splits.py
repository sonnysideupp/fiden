"""`fiden splits`."""

from __future__ import annotations

from fiden.cli._common import _project


def cmd_splits(a) -> int:
    project = _project(a)
    s = project.splits()
    for line in s.summary():
        print(line)
    for cid, why in s.excluded[:20]:
        print(f"  dropped {cid}: {why}")
    if a.list:
        print("split\tgroup\tcases")
        for line in s.listing():
            print(line)
    return 0


def register(sub) -> None:
    p = sub.add_parser("splits", help="show how cases split into train / val / test")
    p.add_argument(
        "project",
        nargs="?",
        help="the project, as file.py:attr or module:attr (default: project in fiden.toml)",
    )
    p.add_argument("--list", action="store_true", help="every group with its split and case ids")
    p.set_defaults(fn=cmd_splits)
