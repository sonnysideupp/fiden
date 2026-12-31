"""Carrying an ACCEPTED verdict across a commit that cannot have changed what the agent does.

The problem. A gate's identity (`fiden.evals.identity`) is the change from the base: a config change
re-gated after an unrelated commit is the same candidate and spends from the same alpha budget, or a
stream of trivial commits would buy fresh looks at the threshold. Under paired-v2 a look decides at
the whole alpha, so once a candidate is ACCEPTED every later look on fresh runs has none left. The
code version is the whole repository (`fiden.provenance`), so a README typo, a CI edit or a rebase
onto a docs commit is new code: the runs are not reused, and the shipped CI template turned an
ACCEPTED pull request red on any follow-up push.

The rule. An earlier look's ACCEPTED verdict holds for the code as it is now, without a run, when
nothing the verdict depended on can have moved:

- that look is the gate's latest decision (no later look decided otherwise), on the same test set
  (fingerprint), the same recordings and the same fiden version;
- that look watched its own runs (`fiden.footprint`): every run it compared was made in its process
  (none read from the cache, whose reads it did not see), from before the project loaded, and nothing
  it ran started a subprocess or fork, which reads files unseen;
- and every file that moved since (`fiden.provenance.manifest_changes`) is one the process did not
  read: not opened, not imported, and, for a file added or removed, not an entry of a directory it
  listed (of one the import system listed, only an entry named as a module it looked up).

Then the look is recorded as "carried" (it spends nothing: no new evidence was drawn, so the budget's
guarantee is the earlier look's) and the gate is ACCEPTED, naming the files that moved. Anything
else, such as a file the runs read, a look that could not watch, or an older fiden, carries nothing:
a fresh look is made if the budget has alpha left, and otherwise the gate says why the verdict does
not carry and what the honest options are (`blocked_note`). It never passes a change by default.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass, field
from pathlib import Path

from fiden.evals.continuation import GateLooks, Look

DECIDING = ("fixed", "paired-v2", "e-process", "carried")  # rules of a look that decided a verdict
_IMPORTABLE = (".py", ".pyc", ".pyd", ".so", ".pth", ".pyi")


@dataclass
class Carry:
    """Whether the gate's earlier ACCEPTED verdict carries to the code as it is now."""

    look: Look  # the look whose runs decided it
    ok: bool
    moved: list[str] = field(default_factory=list)  # the files that changed since: "README.md changed"
    read: list[str] = field(default_factory=list)  # of them, the ones the runs read (ok: none)
    why: str = ""  # when not ok and nothing per file decided it: what kept fiden from telling

    def to_dict(self) -> dict:
        return {"from_look_at": self.look.at, "code_then": self.look.code, "moved": self.moved,
                "read": self.read, "carried": self.ok, **({"why": self.why} if self.why else {})}  # fmt: skip


def footprint_of(project, observed, runs_reused: int) -> dict:
    """What a look records of what its runs could have read (`fiden.footprint`), by code root: the
    files the process opened or imported, the directories it listed, and why the record is not
    complete, if it is not."""
    from fiden import footprint as fp
    from fiden.provenance import code_roots, fiden_version, user_file

    opaque: list[str] = []
    if observed is None:
        opaque.append("the gate ran in a process fiden did not watch from its start (not the fiden command)")
    else:
        opaque += [f"the runs started {x}" for x in observed.opaque]
    if runs_reused:
        opaque.append(
            f"{runs_reused} of the runs compared were read from the result cache, not made and watched now"
        )
    if project.runner is not None:
        opaque.append("the project's runs are made in another process")
    obs = observed or fp.Observed(frozenset(), frozenset(), frozenset())
    loaded = {str(p) for m in list(sys.modules.values()) if (p := user_file(getattr(m, "__file__", None)))}
    roots = {}
    for root in code_roots(project):
        r = Path(root).resolve()

        def rel(paths, r=r) -> list[str]:
            out = []
            for p in paths:
                try:
                    out.append(Path(p).relative_to(r).as_posix())
                except ValueError:
                    continue
            return sorted(set(out))

        roots[str(root)] = {"read": rel(obs.opened | loaded), "listed": rel(obs.listed),
                            "import_listed": rel(obs.import_listed)}  # fmt: skip
    return {"roots": roots, "imported": sorted(obs.imported), "opaque": opaque, "fiden": fiden_version()}


def _parent(p: str) -> str:
    parent = Path(p).parent.as_posix()
    return "" if parent == "." else parent


def _touches(
    paths: list[str], old: dict[str, str], new: dict[str, str], seen: dict, imported: set[str]
) -> list[str]:
    """Of the files that moved in one root, the ones the runs could have depended on."""
    read = set(seen.get("read", []))
    listed = {"" if d == "." else d for d in seen.get("listed", [])}
    imp = {"" if d == "." else d for d in seen.get("import_listed", [])}
    out = []
    for p in paths:
        if p in read:  # opened or imported: its bytes, or its being there, are what the runs read
            out.append(p)
            continue
        if p in old and p in new:  # changed bytes of a file nothing read
            continue
        # added or removed: a directory listing sees the entry it makes or takes away at its level, and
        # the import system does when that entry is a name a module was looked up by
        parts = Path(p).parts
        other = new if p in old else old  # the side without it
        for i in range(len(parts)):
            d, entry = "/".join(parts[:i]), "/".join(parts[: i + 1])
            if any(k == entry or k.startswith(entry + "/") for k in other):
                continue  # the entry is on both sides: this level's listing did not change
            name = parts[i] if i < len(parts) - 1 else parts[i].split(".")[0]
            if d in listed or (d in imp and name in imported):
                out.append(p)
            break  # deeper levels were not there to list on the other side
    return out


def judge(looks: GateLooks, *, code: str | None, fingerprint: str, recordings: str, store) -> Carry | None:
    """Whether the gate's latest decision, ACCEPTED on other code, carries to `code` (see the module
    doc); None when there is nothing to carry (no decision yet, the latest not ACCEPTED, or the same
    code: the cache answers that)."""
    from fiden.provenance import fiden_version, manifest_changes

    decided = [x for x in looks.looks if x.rule in DECIDING]
    if not decided or decided[-1].verdict != "ACCEPTED" or code is None:
        return None
    latest = decided[-1]
    origin: Look | None = latest
    if latest.rule == "carried":
        origin = next((x for x in looks.looks if x.evidence == (latest.carried or {}).get("evidence")), None)
    if origin is None:
        return None
    if origin.code == code:
        return None
    seen = origin.footprint
    if seen is None:
        return Carry(
            origin, False, why="that look was recorded by a fiden that did not watch what its runs read"
        )
    moved_note = ""
    old = store.manifest(origin.code) if origin.code else None
    new = store.manifest(code)
    if old is not None and new is not None:
        change = manifest_changes(old, new)
        moved_note = change.line(limit=8)
    else:
        change = None
    if origin.fingerprint != fingerprint:
        return Carry(origin, False, [moved_note] if moved_note else [], why="the test set changed since")
    if (origin.recordings or recordings) != recordings:
        return Carry(
            origin, False, [moved_note] if moved_note else [], why="the recordings the runs replay changed"
        )
    if seen.get("fiden") != fiden_version():
        return Carry(origin, False, [moved_note] if moved_note else [],
                     why=f"that look ran on fiden {seen.get('fiden')}, this one on {fiden_version()}")  # fmt: skip
    if seen.get("opaque"):
        return Carry(origin, False, [moved_note] if moved_note else [],
                     why="fiden could not see everything that look's runs read: " + "; ".join(seen["opaque"]))  # fmt: skip
    if change is None or old is None or new is None:
        return Carry(origin, False, why="the files of the code that look ran on were not kept")
    if change.roots_moved or set(old) != set(seen.get("roots", {})):
        return Carry(origin, False, [moved_note], why="the code is in other directories than that look's")
    touched: list[str] = []
    several = len(new) > 1
    for root in sorted(new):
        a, b = old[root], new[root]
        paths = sorted({*(r for r in set(a) & set(b) if a[r] != b[r]), *(set(a) ^ set(b))})
        hits = _touches(paths, a, b, seen["roots"][root], set(seen.get("imported", [])))
        touched += [f"{Path(root).name}/{h}" if several else h for h in hits]
    moved = [moved_note] if moved_note else []
    return Carry(origin, not touched, moved, touched)


def carried_look(origin: Look, latest: Look, *, code: str | None, base_code: str | None, at: float) -> Look:
    """The look a carried verdict is recorded as: it saw no new runs and spends nothing."""
    import dataclasses

    return dataclasses.replace(
        origin, at=at, rule="carried", alpha_spent=0.0, verdict="ACCEPTED", code=code, base_code=base_code,
        evidence=f"carried:{origin.evidence}:{code}", ledger_look=None, runs=None,
        carried={"evidence": origin.evidence, "at": origin.at, "code": origin.code},
    )  # fmt: skip


def blocked_note(carry: Carry, alpha: float) -> str:
    """Why an ACCEPTED verdict does not carry to this code, and the honest options, for a gate whose
    budget has nothing left for a fresh look."""
    from datetime import UTC, datetime

    when = datetime.fromtimestamp(carry.look.at, UTC).strftime("%Y-%m-%d %H:%M UTC")
    head = (f"this candidate was ACCEPTED on this test set on {when} (code {carry.look.code}), and that look "
            f"decided at the whole {alpha:g} alpha, so a fresh look has none left")  # fmt: skip
    if carry.read:
        files = ", ".join(carry.read[:8]) + (
            f" and {len(carry.read) - 8} more" if len(carry.read) > 8 else ""
        )
        why = f"since then files the agent's or scorer's runs read changed ({files}), so that verdict is not about this code"
    else:
        moved = f" ({carry.moved[0]})" if carry.moved else ""
        why = f"the code changed since{moved}, and the verdict can't be carried: {carry.why}"
    return (f"{head}; {why}. Options: (1) if those edits don't belong in this change, take them out of it and "
            "gate again: the earlier verdict then carries; (2) otherwise this is the change on new code, which no "
            "look has judged: judge it on a new test set, of cases not grown from this one; (3) merging on the "
            "earlier verdict anyway is a person's call, not the gate's (in CI: FIDEN_UNDECIDED: neutral, or a "
            "reviewer overriding the required check)")  # fmt: skip
