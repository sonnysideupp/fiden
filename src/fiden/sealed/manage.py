"""Sealing a project and keeping its sealed store: `fiden seal migrate | add | refresh | approve |
status | report | unseal` (the command line is `fiden.cli.seal`).

- `migrate` moves an existing project's held-out cases out of the repository: the test split as the
  project splits it today becomes the store's gate set and its audit set (a share of its groups, by
  hash), the expectations behind them leave `fiden/tests.jsonl`, the work dir's cached runs of them
  leave `.fiden/`, and fiden.toml gets `[sealed] id`. Cases the project defines in code cannot be
  removed by fiden: it names them, and the gate leaves them out (they are readable) until they are
  deleted from the repository.
- `add` seals new held-out cases into the active sets; `refresh` starts a new gate set from new cases
  and retires the spent one to the repository's dev pool (`fiden/retired.jsonl`, validation only).
- `approve` records, for a person, the scorer, guards, gate config, fiden and base config the gate
  holds later runs to (after a deliberate change to any of them); it needs a terminal.
- `status` says what the store holds and how much of its query budget is left; `report` shows a
  sealed gate's full detail, to a person at a terminal only."""

from __future__ import annotations

import dataclasses
import json
import os
import shutil
import sqlite3
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

from fiden.evals.cases import Case, _bucket
from fiden.sealed import integrity
from fiden.sealed.gate import DEFAULT_POLICY
from fiden.sealed.store import SealedError, Store, for_settings, home, register, registered


def human() -> bool:
    """A person at a terminal: stdin and stdout are both a TTY. A coding agent's shell tool has none,
    which is what keeps `fiden seal report` and `fiden seal approve` on the human side."""
    try:
        return sys.stdin.isatty() and sys.stdout.isatty()
    except (AttributeError, ValueError):
        return False


def need_human(what: str) -> None:
    if not human():
        raise SealedError(f"fiden: {what} is for a person at a terminal: run it yourself, in a separate terminal "
                          "window. It shows or changes what the sealed gate keeps from proposing agents, so it "
                          "needs stdin and stdout to be a TTY, and no coding agent's shell is one: not even a "
                          "command you type with Claude Code's `!` prefix, which runs in the agent's shell and "
                          "puts its output in the agent's context")  # fmt: skip


@dataclass
class Sealed:
    store: Store
    gate: int = 0
    gate_groups: int = 0
    audit: int = 0
    audit_groups: int = 0
    moved_expectations: int = 0
    in_code: list[str] = field(
        default_factory=list
    )  # sealed case ids the project defines outside the tests file
    purged: dict[str, int] = field(default_factory=dict)
    swept: list[str] = field(default_factory=list)  # work-dir files moved to the store: they held answers
    looks: int = 0

    def lines(self) -> list[str]:
        out = [f"sealed store {self.store.id} at {self.store.dir}",
               f"gate set: {self.gate} cases in {self.gate_groups} groups"
               + (f" ({self.looks} looks already spent on them before sealing)" if self.looks else ""),
               f"audit set: {self.audit} cases in {self.audit_groups} groups (never decides a verdict)"]  # fmt: skip
        if self.moved_expectations:
            out.append(f"moved {self.moved_expectations} expectations out of the tests file")
        if self.purged:
            out.append(
                "removed from the work dir: " + ", ".join(f"{n} {k}" for k, n in self.purged.items() if n)
            )
        if self.swept:
            out.append(f"moved {len(self.swept)} more work-dir files that held held-out answers to the store's work dir "
                       f"(e.g. {', '.join(self.swept[:3])})")  # fmt: skip
        if self.in_code:
            out.append(f"WARN {len(self.in_code)} sealed cases are defined in the project's code, not the tests file: "
                       "a coding agent can still read them there, so the gate leaves them out until they are "
                       f"deleted from the repository (e.g. {', '.join(self.in_code[:3])})")  # fmt: skip
        return out


def _project(settings):
    from fiden.actions import WorkdirConflict, configured_project

    try:
        return configured_project(settings)
    except WorkdirConflict as exc:  # refused before anything moves: purging the wrong work dir loses nothing
        raise SealedError(str(exc)) from None


def _split_audit(cases: list[Case], share: float, salt: str) -> tuple[list[Case], list[Case]]:
    groups = sorted({c.group for c in cases})
    audit = {g for g in groups if _bucket(g, salt + ":audit") < share}
    if share > 0 and not audit and len(groups) >= 4:  # a small set still gets one audit group
        audit = {min(groups, key=lambda g: _bucket(g, salt + ":audit"))}
    return [c for c in cases if c.group not in audit], [c for c in cases if c.group in audit]


def _expectation_ids(cases: list[Case]) -> set[str]:
    return {
        str(c.meta["expectation"])
        for c in cases
        if c.meta.get("source") == "groundtruth" and c.meta.get("expectation")
    }


def _remove_expectations(path: Path, ids: set[str]) -> list[dict]:
    """Drop every version of these expectations from the tests file (atomically); return them."""
    from fiden import jsonl

    if not ids or not path.exists():
        return []
    moved: list[dict] = []
    with jsonl.locked(path):
        keep = []
        for line in jsonl.lines(path):
            try:
                rec = json.loads(line)
            except ValueError:
                keep.append(line)
                continue
            if rec.get("id") in ids:
                moved.append(rec)
            else:
                keep.append(line)
        jsonl.replace_all(path, keep)
    return moved


def _write_sealed_table(settings, store_id: str) -> None:
    path = Path(settings.path)
    text = path.read_text()
    block = ("\n[sealed]                           # the held-out cases live outside the repo: fiden seal status\n"
             f'id = "{store_id}"\n')  # fmt: skip
    path.write_text(text.rstrip("\n") + "\n" + block)


def _purge_workdir(workdir: Path, ids: set[str], store: Store) -> dict[str, int]:
    """The work dir's runs of held-out cases, its gates' base results and records, and the judge's
    verdict cache leave the repository (a copy of each goes to the store's own work dir first, so the
    gate keeps its cache and its looks). SQLite's free pages are vacuumed: a deleted row's bytes
    would otherwise still be in the file."""
    out: dict[str, int] = {}
    store.workdir.mkdir(parents=True, exist_ok=True)
    db = workdir / "cache" / "runs.sqlite"
    if db.exists():
        (store.workdir / "cache").mkdir(parents=True, exist_ok=True)
        src = sqlite3.connect(db)
        try:
            dst = sqlite3.connect(store.workdir / "cache" / "runs.sqlite")
            with dst:
                src.backup(dst)
            dst.close()
            tables = {r[0] for r in src.execute("SELECT name FROM sqlite_master WHERE type = 'table'")}
            with src:
                if "runs" in tables and ids:
                    marks = ",".join("?" * len(ids))
                    out["cached runs of held-out cases"] = src.execute(
                        f"DELETE FROM runs WHERE case_id IN ({marks})",  # noqa: S608 - placeholders only
                        sorted(ids),
                    ).rowcount
                for t, what in (("base_results", "saved base results"), ("gates", "gate records"),
                                ("gate_looks", "gate looks")):  # fmt: skip
                    if t in tables:
                        out[what] = src.execute(f"DELETE FROM {t}").rowcount  # noqa: S608 - fixed table names
            src.execute("VACUUM")
        finally:
            src.close()
    verdicts = workdir / "verdicts.sqlite"
    if verdicts.exists():
        shutil.move(str(verdicts), store.workdir / "verdicts.sqlite")
        out["judge verdict caches"] = 1
    return out


def _split_jsonl(path: Path, dest: Path, held) -> int:
    """Move the lines of `path` that `held(record)` says are held-out to `dest` (appended); atomic."""
    from fiden import jsonl

    if not path.exists():
        return 0
    keep: list[str] = []
    moved: list[str] = []
    for line in jsonl.lines(path):
        try:
            rec = json.loads(line)
        except ValueError:
            keep.append(line)
            continue
        (moved if held(rec) else keep).append(line)
    if moved:
        dest.parent.mkdir(parents=True, exist_ok=True)
        with open(dest, "a") as f:
            f.write("".join(m if m.endswith("\n") else m + "\n" for m in moved))
        jsonl.replace_all(path, keep)
    return len(moved)


def _purge_sandbox(path: Path, ids: set[str], store: Store) -> dict[str, int]:
    """A sandbox's production runs and recordings of held-out cases (`fiden.sandbox`: runs.jsonl,
    fixtures.jsonl, the manifest's index, the fidelity report's rows) move to the store's work dir."""
    out: dict[str, int] = {}
    if not (path / "manifest.json").exists() or not ids:
        return out
    dest = store.workdir / "sandbox"
    out["sandbox runs of held-out cases"] = _split_jsonl(path / "runs.jsonl", dest / "runs.jsonl",
                                                         lambda r: r.get("case_id") in ids)  # fmt: skip
    out["sandbox recordings of held-out cases"] = _split_jsonl(path / "fixtures.jsonl", dest / "fixtures.jsonl",
                                                               lambda r: r.get("case_id") in ids)  # fmt: skip
    mf = json.loads((path / "manifest.json").read_text())
    traces = mf.get("traces") or {}
    mf["traces"] = {k: v for k, v in traces.items() if (v or {}).get("case") not in ids}
    if len(mf["traces"]) != len(traces):
        mf.setdefault("stale", []).append(
            "held-out cases sealed: their runs left the sandbox (measure it again)"
        )
        (path / "manifest.json").write_text(json.dumps(mf, indent=2, sort_keys=True, default=str))
    report = path / "fidelity.json"
    if report.exists():
        dest.mkdir(parents=True, exist_ok=True)
        shutil.move(str(report), dest / "fidelity.json")
        out["sandbox fidelity reports"] = 1
    return out


def _sweep(dirs: list[Path], cases: list[Case], store: Store) -> list[str]:
    """Move every file under `dirs` (fiden's work dirs) that still holds an expected outcome of a
    held-out case to the store's work dir (`from-workdir/`, same relative path): gate reports,
    job traces, monitor files. Returns what moved."""
    from fiden.sealed import leaks

    found = leaks.needles(cases)
    moved = []
    for d in dirs:
        if not d.exists():
            continue
        for rel in leaks.scan([d], found, skip=[store.home], relative_to=d).hits:
            target = store.workdir / "from-workdir" / d.name / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(d / rel), target)
            moved.append(str(d / rel))
    return moved


def migrate(settings, *, encrypt: bool = False, margin: float | None = None, budget: int | None = None,
            audit_share: float | None = None, store_id: str | None = None) -> Sealed:  # fmt: skip
    """Seal `settings`' project: its test split moves into a new store (see the module doc)."""
    from fiden import settings as settings_mod
    from fiden.evals.gate import GateLedger, project_fingerprint

    if settings.path is None:
        raise SealedError("fiden: sealing needs a fiden.toml (fiden init writes one)")
    if for_settings(settings) is not None:
        raise SealedError("fiden: this project is sealed already (fiden seal status)")
    policy = {**DEFAULT_POLICY}
    for k, v in (("margin", margin), ("budget", budget), ("audit_share", audit_share)):
        if v is not None:
            policy[k] = v
    if (
        not 0 <= float(policy["margin"]) < 1
        or int(policy["budget"]) < 1
        or not 0 <= float(policy["audit_share"]) < 1
    ):
        raise SealedError("fiden: --margin is in [0, 1), --budget at least 1, --audit in [0, 1)")
    project = _project(settings)
    held = list(project.splits().test)
    prior = GateLedger(project.workdir).uses(project_fingerprint(project, held)) if held else 0
    store = Store.create(
        store_id, project=project.name, root=Path(settings.root), encrypted=encrypt, policy=policy
    )
    gate_cases, audit_cases = _split_audit(held, float(policy["audit_share"]), store.id)
    out = Sealed(store, looks=prior)
    moved = _remove_expectations(Path(settings.tests), _expectation_ids(held))
    out.moved_expectations = len({m["id"] for m in moved})
    by_id: dict[str, list[dict]] = {}
    for m in moved:
        by_id.setdefault(m["id"], []).append(m)

    def versions(cases):
        return [v for c in cases for v in by_id.get(str(c.meta.get("expectation")), [])]

    _write_sealed_table(settings, store.id)
    settings = settings_mod.load(path=settings.path)
    with store.editing() as body:
        g = store.write_set(body, Store.next_name(body, "gate"), "gate", gate_cases, budget=int(policy["budget"]),
                           extra={"expectations": versions(gate_cases)})  # fmt: skip
        g.looks = prior
        body["sets"][g.name] = g.to_dict()
        body["active"] = {"gate": g.name}
        if audit_cases:
            a = store.write_set(body, Store.next_name(body, "audit"), "audit", audit_cases,
                               extra={"expectations": versions(audit_cases)})  # fmt: skip
            body["active"]["audit"] = a.name
        body["approved"] = integrity.parts(project, settings, policy)
        body["champion"] = {"hash": integrity.config_hash(project.base_config), "config": project.base_config,
                            "at": time.time(), "by": "migrate"}  # fmt: skip
    register(Path(settings.root), store.id)
    out.gate, out.gate_groups = len(gate_cases), len({c.group for c in gate_cases})
    out.audit, out.audit_groups = len(audit_cases), len({c.group for c in audit_cases})
    ids = {c.id for c in held}
    with store.working(encrypt):
        workdir = Path(project.workdir)
        out.purged = _purge_workdir(workdir, ids, store)
        dirs = [workdir]
        sb = _sandbox_path(project, workdir)
        if sb is not None:
            out.purged.update(_purge_sandbox(sb, ids, store))
            if not sb.resolve().is_relative_to(workdir.resolve()):
                dirs.append(sb)
        swept = _sweep(dirs, held, store)
        if swept:
            out.purged["other files holding held-out answers"] = len(swept)
            out.swept = swept
    removed = _expectation_ids(held)
    out.in_code = sorted(c.id for c in held if str(c.meta.get("expectation")) not in removed)
    return out


def _sandbox_path(project, workdir: Path) -> Path | None:
    """The project's sandbox directory: its recordings' when they are a Sandbox, else the work dir's."""
    from fiden.sandbox.sync import sandbox_of

    sb = sandbox_of(project)
    path = Path(sb.path) if sb is not None else workdir / "sandbox"
    return path if (path / "manifest.json").exists() else None


def read_cases(path: Path) -> tuple[list[Case], set[str]]:
    """Cases from a JSON Lines file of cases (`fiden.evals.cases.save_cases`) or of expectations
    (fiden/tests.jsonl: the latest version of each, confirmed only). Returns (cases, expectation ids)."""
    from fiden.groundtruth import Expectation

    rows = [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]
    latest: dict[str, dict] = {}
    plain = []
    for r in rows:
        if "expected" in r and "status" in r:
            latest[r["id"]] = r
        else:
            plain.append(Case.from_dict(r))
    cases = list(plain)
    ids = set()
    for r in latest.values():
        e = Expectation.from_dict(r)
        if e.status != "confirmed":
            continue
        ids.add(e.id)
        cases.append(Case(f"gt-{e.id}", dict(e.inputs), e.expected, [*e.tags, "groundtruth"],
                          {"source": "groundtruth", "expectation": e.id, "trace": e.source_trace,
                           "group": e.group or f"gt-{e.id}"}))  # fmt: skip
    return cases, ids


def _merge(store: Store, body: dict, role: str, new: list[Case]) -> None:
    info = Store.active(body, role)
    if info is None:
        s = store.write_set(body, Store.next_name(body, role), role, new,
                            budget=int(body["policy"].get("budget", DEFAULT_POLICY["budget"])) if role == "gate" else None)  # fmt: skip
        body.setdefault("active", {})[role] = s.name
        return
    old, extra = store.read_set(info.name, body)
    have = {c.id for c in old}
    s = store.write_set(
        body, info.name, role, old + [c for c in new if c.id not in have], budget=info.budget, extra=extra
    )
    s.looks, s.created = info.looks, info.created
    body["sets"][info.name] = s.to_dict()


def add(settings, path: Path, *, move: bool = False, role: str | None = None) -> dict[str, int]:
    """Seal the cases in `path` into the active gate and audit sets (by the store's audit share, by
    group hash; `role` puts them all in one). `move` removes them from `path` afterwards."""
    store = _store(settings)
    cases, eids = read_cases(path)
    if not cases:
        raise SealedError(f"fiden: no cases in {path}")
    project = _project(settings)
    from fiden.sealed.gate import leaked

    _, readable = leaked(project, cases)
    with store.editing() as body:
        share = float(body["policy"].get("audit_share", 0))
        if role is None:
            gate_cases, audit_cases = _split_audit(cases, share, store.id)
        else:
            gate_cases, audit_cases = (cases, []) if role == "gate" else ([], cases)
        if gate_cases:
            _merge(store, body, "gate", gate_cases)
        if audit_cases:
            _merge(store, body, "audit", audit_cases)
    if move:
        _drop_from(Path(path), {c.id for c in cases}, eids)
    return {"gate": len(gate_cases), "audit": len(audit_cases), "readable in the repository": len(readable)}


def _drop_from(path: Path, case_ids: set[str], expectation_ids: set[str]) -> None:
    from fiden import jsonl

    with jsonl.locked(path):
        keep = [line for line in jsonl.lines(path)
                if json.loads(line).get("id") not in case_ids | expectation_ids]  # fmt: skip
        jsonl.replace_all(path, keep)


def refresh(settings, path: Path, *, move: bool = False, budget: int | None = None) -> dict:
    """A new gate set from the cases in `path`; the spent one is retired to the repository's dev pool
    (validation only: cases that judged candidates are never trained on) in `fiden/retired.jsonl`."""
    from fiden.evals.cases import save_cases
    from fiden.sealed import retired_file

    store = _store(settings)
    cases, eids = read_cases(path)
    if not cases:
        raise SealedError(f"fiden: no cases in {path}")
    retired_path = retired_file(settings)
    with store.editing() as body:
        old = Store.active(body, "gate")
        spent: list[Case] = []
        if old is not None:
            spent, _ = store.read_set(old.name, body)
            body["sets"][old.name].update(role="retired", retired=time.time())
        b = int(budget or body["policy"].get("budget", DEFAULT_POLICY["budget"]))
        s = store.write_set(body, Store.next_name(body, "gate"), "gate", cases, budget=b)
        body.setdefault("active", {})["gate"] = s.name
    if spent:
        from fiden.evals.cases import load_cases

        before = load_cases(retired_path) if retired_path.exists() else []
        have = {c.id for c in before}
        retired_from = old.name if old is not None else None
        val = [dataclasses.replace(c, meta={**c.meta, "split": "val", "retired_from": retired_from})
               for c in spent if c.id not in have]  # fmt: skip
        save_cases(before + val, retired_path)
    if move:
        _drop_from(Path(path), {c.id for c in cases}, eids)
    return {"gate": len(cases), "retired": len(spent), "retired_to": str(retired_path), "set": s.name}


def approve(settings) -> list[str]:
    """Record the current scorer, guards, gate config, fiden and base config as what the gate holds runs
    to. Returns what changed. For a person at a terminal."""
    need_human("fiden seal approve")
    store = _store(settings)
    project = _project(settings)
    with store.editing() as body:
        policy = {**DEFAULT_POLICY, **(body.get("policy") or {})}
        now = integrity.parts(project, settings, policy)
        moved = integrity.changed(body.get("approved") or {}, now)
        champion = integrity.config_hash(project.base_config)
        if (body.get("champion") or {}).get("hash") != champion:
            moved.append("base config (champion)")
        body["approved"] = now
        body["champion"] = {
            "hash": champion,
            "config": project.base_config,
            "at": time.time(),
            "by": "approve",
        }
    return moved


def unseal(settings) -> str:
    """Forget that this root is sealed (the store stays). For a person at a terminal."""
    from fiden.sealed.store import _locked, _registry_file, _write_atomic, registry

    need_human("fiden seal unseal")
    root = str(Path(settings.root).resolve())
    f = _registry_file()
    with _locked(f.with_suffix(".lock")):
        reg = registry()
        store_id = reg.pop(root, None)
        _write_atomic(f, json.dumps(reg, indent=2, sort_keys=True).encode(), 0o600)
    if store_id is None:
        raise SealedError(f"fiden: {root} is not registered as sealed")
    return store_id


def _store(settings) -> Store:
    store = for_settings(settings)
    if store is None:
        raise SealedError("fiden: this project is not sealed: fiden seal migrate seals it")
    return store


# -- reading -------------------------------------------------------------------------------------------
def audit_gap(audits: list[dict]) -> dict | None:
    """How much of the accepted changes' gains on the gate set the audit set (never used to decide)
    confirms: each accepted change's gate gain minus its audit gain, their mean and a 90% interval.
    A gap whose interval is above 0 after 3 or more changes is the Goodhart alarm: the gate set is
    being overfit, so refresh it."""
    import math
    import statistics

    rows = [a for a in audits if a.get("delta") is not None and a.get("gate_delta") is not None]
    if not rows:
        return None
    gaps = [float(a["gate_delta"]) - float(a["delta"]) for a in rows]
    mean = statistics.fmean(gaps)
    out = {"accepted": len(rows), "gate_gain": sum(float(a["gate_delta"]) for a in rows),
           "audit_gain": sum(float(a["delta"]) for a in rows), "mean_gap": mean, "low": None, "high": None,
           "alarm": False}  # fmt: skip
    if len(gaps) >= 2:
        se = statistics.stdev(gaps) / math.sqrt(len(gaps))
        t = _t_quantile(0.95, len(gaps) - 1)
        low, high = mean - t * se, mean + t * se
        out["low"], out["high"] = low, high
        out["alarm"] = len(gaps) >= 3 and low > 0
    return out


def _t_quantile(p: float, df: int) -> float:
    """Student's t quantile (p > 0.5), by bisection on its CDF through the regularized incomplete beta."""
    from fiden.evals.stats import betainc

    def cdf(t: float) -> float:
        return 1 - 0.5 * betainc(df / 2, 0.5, df / (df + t * t))

    lo, hi = 0.0, 1000.0
    for _ in range(200):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if cdf(mid) < p else (lo, mid)
    return (lo + hi) / 2


ENCRYPT = "fiden seal migrate --encrypt"


def encryption_note(body: dict) -> str:
    """Whether the store is encrypted at rest and, if not, the exact command that encrypts it."""
    from fiden.sealed.store import can_encrypt

    if body.get("encrypted"):
        return "encrypted"
    if can_encrypt():
        return f"not encrypted: encrypt it in place with `{ENCRYPT}`"
    from fiden.onboard.install import install_command

    return f"not encrypted: `{install_command('seal')}`, then `{ENCRYPT}` encrypts it in place"


def encrypt(settings) -> dict:
    """Encrypt this project's (unencrypted) sealed store in place (`Store.encrypt`): `fiden seal
    migrate --encrypt` on a project that is sealed already. {"already": True} when it was encrypted."""
    store = _store(settings)
    was = bool(store.manifest().get("encrypted"))
    done = store.encrypt()
    return {**done, "already": was, "store": store.id}


def status(settings) -> list[str]:
    """What the store holds, the query budget left, the champion, recent verdicts; the audit gap to a
    person at a terminal only."""
    store = _store(settings)
    body = store.manifest(verify=False)
    policy = {**DEFAULT_POLICY, **(body.get("policy") or {})}
    out = [f"sealed store {store.id} ({encryption_note(body)})",
           f"  where: {store.dir} (set $FIDEN_SEALED_HOME to move it); key: "
           + ("$FIDEN_SEALED_KEY" if os.environ.get("FIDEN_SEALED_KEY") else str(store.key_file)),
           f"  policy: margin {float(policy['margin']):+.3f} over the champion, {policy['budget']} queries per gate set, "
           f"audit share {float(policy['audit_share']):.0%}"]  # fmt: skip
    for name, s in sorted(body.get("sets", {}).items()):
        active = name in (body.get("active") or {}).values()
        line = f"  {s['role']:<7} {name}: {s['cases']} cases, {s['groups']} groups"
        if s["role"] == "gate":
            left = None if s.get("budget") is None else max(int(s["budget"]) - int(s.get("looks") or 0), 0)
            line += f", {s.get('looks') or 0} of {s.get('budget')} queries used" + (
                f" ({left} left)" if left is not None else ""
            )
            if left == 0 and active:
                line += ": spent, refresh it (fiden seal refresh NEW_CASES.jsonl)"
        out.append(line + ("" if active or s["role"] == "retired" else " (inactive)"))
    champ = body.get("champion") or {}
    if champ:
        out.append(
            f"  champion: config {champ.get('hash')} since {time.strftime('%Y-%m-%d %H:%M', time.localtime(champ.get('at') or 0))} ({champ.get('by')})"
        )
    gates = body.get("gates") or []
    for g in gates[-5:]:
        out.append(f"  gate {g['run']}: {g['verdict']} ({g['reason']})")
    gap = audit_gap(body.get("audits") or [])
    if gap is not None:
        if human():
            band = "" if gap["low"] is None else f", 90% interval [{gap['low']:+.3f}, {gap['high']:+.3f}]"
            out.append(f"  audit: {gap['accepted']} accepted changes gained {gap['gate_gain']:+.3f} on the gate set and "
                       f"{gap['audit_gain']:+.3f} on the audit set; mean gap {gap['mean_gap']:+.3f}{band}"
                       + ("  ALARM: the gate set is being overfit, refresh it" if gap["alarm"] else ""))  # fmt: skip
        else:
            out.append(
                f"  audit: {gap['accepted']} accepted changes measured (run this in a terminal to see the gap)"
            )
    out.append("  deny coding agents read access to what holds held-out answers:")
    for why, paths in deny_paths(settings, store).items():
        out.append(f"    {why}: {', '.join(str(p) for p in paths)}")
    rules = ", ".join(json.dumps(r) for r in deny_rules(settings, store))
    out.append(f"  Claude Code: permissions.deny [{rules}] in .claude/settings.local.json (fiden setup writes "
               "them); add sandbox.enabled so its shell commands are held to them too. Other agents: run them "
               "in a sandbox that hides these paths")  # fmt: skip
    return out


def scan_dirs(settings) -> list[Path]:
    """`[sealed] scan` in fiden.toml: other places that may hold held-out answers (an eval harness's
    own run dir), `~` expanded, relative paths beside fiden.toml."""
    root = Path(settings.root)
    return [
        (root / Path(p).expanduser()).resolve()
        for p in (getattr(settings, "sealed", None) or {}).get("scan") or []
    ]


def deny_paths(settings, store: Store) -> dict[str, list[Path]]:
    """What a coding agent working in this repository must not read, by why: the sealed home (the
    store and the gate's work dir with its runs of held-out cases), `[sealed] scan`, and every coding
    agent's transcript store (a session that once read a held-out case keeps it verbatim)."""
    from fiden.sealed import leaks

    out: dict[str, list[Path]] = {"the sealed store and the gate's runs": [store.home]}
    if extra := scan_dirs(settings):
        out["[sealed] scan"] = extra
    for place in leaks.agent_places(Path(settings.root)):
        out[f"{place.agent} transcripts"] = place.deny
    return out


def deny_rules(settings, store: Store) -> list[str]:
    """Claude Code `permissions.deny` rules for `deny_paths`."""
    from fiden.sealed import leaks

    return leaks.deny_rules(p for ps in deny_paths(settings, store).values() for p in ps)


def report(settings, run_id: str | None = None) -> dict:
    """The full report of a sealed gate (the latest without `run_id`). For a person at a terminal."""
    need_human("fiden seal report")
    store = _store(settings)
    body = store.manifest()
    gates = body.get("gates") or []
    if not gates:
        raise SealedError("fiden: no sealed gate has run yet")
    rid = run_id or gates[-1]["run"]
    return store.read_report(rid, body)


def where() -> Path:
    return home()


def is_registered(root: Path) -> bool:
    return registered(root) is not None
