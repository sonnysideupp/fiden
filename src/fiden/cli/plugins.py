"""`fiden plugins`: what fiden can be extended with, and what is installed (`fiden.plugins`)."""

from __future__ import annotations

import json


def cmd_plugins(a) -> int:
    from fiden import plugins

    kinds = {"platform": plugins.PLATFORMS, "source": plugins.SOURCES, "sink": plugins.SINKS,
             "backend": plugins.TRAINERS, "provider": plugins.MODELS}  # fmt: skip
    regs = [kinds[a.kind]] if a.kind else list(plugins.REGISTRIES)
    rows: list[dict] = []
    for reg in regs:
        for e in reg.entries():
            row = {"kind": e.kind, "name": e.name, "source": e.source, "ref": e.ref, "group": e.group}
            if e.shadowed:
                row["status"] = "shadowed"
            elif a.check:
                try:
                    reg.find(e.name)
                    row["status"] = "ok"
                except plugins.PluginError as exc:
                    row["status"], row["error"] = "error", str(exc)
            rows.append(row)
    failed = [r for r in rows if r.get("status") == "error"]
    if a.json:
        print(json.dumps(rows, indent=1))
    else:
        _print(rows, regs)
        for r in failed:
            print(f"\n{r['error']}")
    if failed:
        from fiden.exit_codes import USAGE

        return USAGE
    return 0


def _print(rows: list[dict], regs: list) -> None:
    cols = ["kind", "name", "source", "ref"] + (["status"] if any("status" in r for r in rows) else [])
    width = {c: max([len(c), *(len(str(r.get(c, ""))) for r in rows)]) for c in cols}
    print("  ".join(c.upper().ljust(width[c]) for c in cols).rstrip())
    for r in rows:
        print("  ".join(str(r.get(c, "")).ljust(width[c]) for c in cols).rstrip())
    print("\nentry point groups: " + ", ".join(r.group for r in regs))


def register(sub) -> None:
    p = sub.add_parser(
        "plugins",
        help="list the platforms, trace sources, sinks, trainers and model providers fiden can use",
        description="Every plugin by kind: the built-ins and those installed packages add through "
        "entry points (source: the distribution's name). Imports nothing unless --check. "
        "A plugin named like a built-in is shown as shadowed: the built-in is used.",
    )
    p.add_argument(
        "--kind",
        choices=("platform", "source", "sink", "backend", "provider"),
        help="only this kind (backend: training backends; provider: model providers)",
    )
    p.add_argument(
        "--check", action="store_true", help="import every plugin and report the ones that fail (exit 64)"
    )
    p.add_argument("--json", action="store_true", help="print the list as JSON")
    p.set_defaults(fn=cmd_plugins)
