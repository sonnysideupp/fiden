"""`fiden seal`: keep the gate's held-out cases outside the repository (fiden.sealed)."""

from __future__ import annotations

import json
from pathlib import Path

from fiden.cli._common import _settings, existing_file


def _fail(exc: Exception) -> SystemExit:
    return SystemExit(str(exc) if str(exc).startswith("fiden") else f"fiden: {exc}")


def cmd_seal(a) -> int:
    from fiden.sealed import manage
    from fiden.sealed.store import SealedError

    st = _settings(a)
    try:
        if a.seal_cmd == "migrate":
            done = manage.migrate(
                st, encrypt=a.encrypt, margin=a.margin, budget=a.budget, audit_share=a.audit
            )
            for line in done.lines():
                print(line)
            print(
                "the gate now reads these cases only in its own process; `fiden seal status` shows the store"
            )
            return 0
        if a.seal_cmd == "add":
            n = manage.add(st, Path(a.file), move=a.move, role=a.role)
            print(f"sealed {n['gate']} cases into the gate set and {n['audit']} into the audit set"
                  + (f" ({a.file} no longer holds them)" if a.move else ""))  # fmt: skip
            if n["readable in the repository"]:
                print(f"WARN  {n['readable in the repository']} of them are also in the repository: the gate leaves "
                      "them out until they are deleted from it")  # fmt: skip
            return 0
        if a.seal_cmd == "refresh":
            n = manage.refresh(st, Path(a.file), move=a.move, budget=a.budget)
            print(f"new gate set {n['set']}: {n['gate']} cases; {n['retired']} spent cases retired to {n['retired_to']} "
                  "(validation only: they judged candidates, so they are never trained on)")  # fmt: skip
            return 0
        if a.seal_cmd == "approve":
            moved = manage.approve(st)
            print("approved: " + (", ".join(moved) if moved else "nothing had changed"))
            return 0
        if a.seal_cmd == "unseal":
            sid = manage.unseal(st)
            print(f"{st.root} is no longer registered as sealed by {sid}; remove [sealed] from fiden.toml too. "
                  "The store stays where it is.")  # fmt: skip
            return 0
        if a.seal_cmd == "report":
            rep = manage.report(st, a.run)
            if a.json:
                print(json.dumps(rep, indent=2, default=str))
                return 0
            print(f"sealed gate {rep['run']}: {rep['verdict']} ({rep['reason']}): {rep.get('message', '')}")
            if rep.get("detail"):
                print(rep["detail"])
            for part in ("tamper", "dropped", "audit", "error"):
                if rep.get(part):
                    print(f"{part}: {json.dumps(rep[part], default=str)}")
            if rep.get("text"):
                print(rep["text"])
            for c in (rep.get("gate") or {}).get("checks") or []:
                print(f"{'PASS' if c.get('passed') else 'FAIL':<5} {c['name']}: {c['detail']}")
            return 0
        for line in manage.status(st):
            print(line)
        return 0
    except SealedError as exc:
        raise _fail(exc) from None


def register(sub) -> None:
    p = sub.add_parser(
        "seal", help="keep the gate's held-out cases outside the repository, where only the gate reads them"
    )
    s = p.add_subparsers(dest="seal_cmd")
    m = s.add_parser(
        "migrate", help="move this project's test split out of the repository into a sealed store"
    )
    m.add_argument(
        "--encrypt", action="store_true", help="encrypt the store at rest (AES-256-GCM; needs fiden[seal])"
    )
    m.add_argument(
        "--margin", type=float, help="the gain over the champion a candidate must show (default 0.02)"
    )
    m.add_argument(
        "--budget", type=int, help="queries a gate set answers before it must be refreshed (default 10)"
    )
    m.add_argument("--audit", type=float,
                   help="share of the held-out groups kept as the audit set, which never decides (default 0.25)")  # fmt: skip
    a = s.add_parser("add", help="seal new held-out cases (cases or expectations, JSON Lines)")
    a.add_argument("file", type=existing_file)
    a.add_argument("--move", action="store_true", help="remove them from FILE once sealed")
    a.add_argument(
        "--role", choices=["gate", "audit"], help="all into this set (default: by the audit share)"
    )
    r = s.add_parser("refresh", help="retire the spent gate set to the dev pool and seal a new one from FILE")
    r.add_argument("file", type=existing_file)
    r.add_argument("--move", action="store_true", help="remove them from FILE once sealed")
    r.add_argument("--budget", type=int, help="queries the new gate set answers (default: the store's)")
    s.add_parser("status", help="what the store holds and the query budget left (the default)")
    rep = s.add_parser("report", help="a sealed gate's full detail (a person at a terminal only)")
    rep.add_argument("run", nargs="?", help="the gate's run id (default: the latest)")
    rep.add_argument("--json", action="store_true", help="print the whole report as JSON")
    s.add_parser("approve", help="approve the current scorer, guards, gate config, fiden and base config "
                 "(a person at a terminal only)")  # fmt: skip
    s.add_parser("unseal", help="forget that this project is sealed (a person at a terminal only)")
    p.set_defaults(fn=cmd_seal, seal_cmd="status")
