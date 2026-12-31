"""`fiden reviewers`."""

from __future__ import annotations

import time

from fiden.cli._common import _settings


def cmd_reviewers(a) -> int:
    from fiden.review import Reviewers

    r = Reviewers(_settings(a).workdir / "reviewers.json")
    if a.reviewers_cmd == "add":
        try:
            key = r.add(a.name)
        except ValueError as exc:
            raise SystemExit(str(exc)) from exc
        print(
            f"access key for {a.name.strip()} (shown once; send it privately, it is not stored):\n\n  {key}\n"
        )
        print(f"stored as a hash in {r.path}; revoke with: fiden reviewers remove {a.name.strip()!r}")
        return 0
    if a.reviewers_cmd == "remove":
        if not r.remove(a.name):
            raise SystemExit(f"no reviewer named {a.name!r}")
        print(f"{a.name} can no longer sign in (signed-in pages stop working on their next request)")
        return 0
    users = r.load()
    for name, rec in sorted(users.items()):
        print(f"{name}  (added {time.strftime('%Y-%m-%d', time.localtime(rec.get('added', 0)))})")
    if not users:
        print("no reviewers yet: fiden reviewers add NAME")
    return 0


def register(sub) -> None:
    p = sub.add_parser("reviewers", help="who may sign in to a shared review server")
    rsub = p.add_subparsers(dest="reviewers_cmd", required=True)
    for name, help_ in (
        ("add", "make (or replace) a person's access key; shown once"),
        ("remove", "revoke access now"),
    ):
        q = rsub.add_parser(name, help=help_)
        q.add_argument("name", help="the reviewer's name")
        q.set_defaults(fn=cmd_reviewers)
    q = rsub.add_parser("list", help="who has a key")
    q.set_defaults(fn=cmd_reviewers)
