"""What the sealed gate checks it was not handed a doctored version of: the scorer, the guard suites,
the error rules, the gate's configuration and fiden itself, against the hashes a person approved
(`fiden seal migrate` / `fiden seal approve`); the base config against the champion; and the working
tree, fiden and the store before and after the run, so nothing changed while the gate ran.

A change that touches what judges it (`protected_touched`: the scorer's source files, the tests
file, fiden.toml's `[gate]` or `[sealed]`, fiden's own source when it lives in the repository, or
anything inside the sealed home) is REJECTED as tampered before any case runs."""

from __future__ import annotations

import hashlib
import json
import tomllib
from pathlib import Path

from fiden.evals.gate import fingerprint_parts
from fiden.provenance import config_json

TAMPER_PARTS = ("scorer", "guards", "error rules", "gate config", "fiden")


def sha(text: str | bytes) -> str:
    data = text.encode() if isinstance(text, str) else text
    return hashlib.sha256(data).hexdigest()[:16]


def fiden_dir() -> Path:
    import fiden

    return Path(fiden.__file__).resolve().parent


def fiden_digest() -> str:
    """Every Python file of the fiden package this process runs, by path and content."""
    root = fiden_dir()
    h = hashlib.sha256()
    for f in sorted(root.rglob("*.py")):
        if "__pycache__" in f.parts:
            continue
        h.update(str(f.relative_to(root)).encode() + b"\0" + f.read_bytes() + b"\0")
    return h.hexdigest()[:16]


def gate_config(settings, policy: dict) -> str:
    """The gate's configuration: fiden.toml's `[gate]` and `[sealed]`, and the store's own policy
    (margin, budget, audit share)."""
    return sha(json.dumps({"gate": settings.gate or {}, "sealed": settings.sealed or {}, "policy": policy},
                          sort_keys=True, default=str))  # fmt: skip


def parts(project, settings, policy: dict) -> dict[str, str]:
    """The hashes a sealed gate holds the run to (`TAMPER_PARTS`)."""
    fp = fingerprint_parts(project, test=[])
    guards = {k: v for k, v in fp.items() if k.startswith("guard suite ")}
    return {"scorer": fp["scorer"], "guards": sha(json.dumps(guards, sort_keys=True)),
            "error rules": fp.get("error rules", ""), "gate config": gate_config(settings, policy),
            "fiden": fiden_digest()}  # fmt: skip


def changed(approved: dict[str, str], now: dict[str, str]) -> list[str]:
    return [k for k in TAMPER_PARTS if approved.get(k) != now.get(k)]


def config_hash(config: dict) -> str:
    return sha(config_json(config))


# -- the working tree, before and after --------------------------------------------------------------
def tree_state(root: Path, exclude: list[Path]) -> dict[str, str]:
    """{path relative to `root`: sha256} of the files the code digest reads (git's view of the
    checkout: tracked and untracked, not ignored), the work dir left out."""
    from fiden.provenance import tree_manifest

    return tree_manifest(Path(root), exclude=list(exclude)) or {}


def tree_moved(before: dict[str, str], after: dict[str, str]) -> list[str]:
    return sorted(p for p in set(before) | set(after) if before.get(p) != after.get(p))


# -- a code change's diff ------------------------------------------------------------------------------
def scorer_files(project) -> set[Path]:
    """The user's source files the scorer and guard scorers reach: what scores is not the change's to edit."""
    from fiden.provenance import _source_files

    return {p.resolve() for p in _source_files([project.scorer, *(g.scorer for g in project.guards)])}


def _tables(text: str | None) -> dict:
    if not text:
        return {}
    try:
        data = tomllib.loads(text)
    except tomllib.TOMLDecodeError:
        return {"unreadable": text}
    return {"gate": data.get("gate", {}), "sealed": data.get("sealed", {})}


def protected_touched(files: list[dict], top: Path, *, settings, scorers: set[Path], sealed_home: Path,
                      read_base, read_head) -> list[str]:  # fmt: skip
    """What a change between two checkouts touches that judges it, one line each: `files` is
    `fiden.certify.describe_change`'s list (paths relative to the checkout's top `top`);
    `read_base` / `read_head` read a path on each side (None when absent)."""
    top = Path(top).resolve()

    def rel(p) -> str | None:
        try:
            return str(Path(p).resolve().relative_to(top))
        except (ValueError, OSError):
            return None

    protected: dict[str, str] = {}
    if settings.path is not None and (r := rel(settings.path)):
        protected[r] = "fiden.toml"
    if (r := rel(settings.tests)) is not None:
        protected[r] = "the tests file"
    for f in scorers:
        if (r := rel(f)) is not None:
            protected[r] = "the scorer's source"
    fiden_root = rel(fiden_dir())
    out = []
    for change in files:
        path = change["path"]
        why = protected.get(path)
        if why == "fiden.toml":
            if _tables(read_base(path)) != _tables(read_head(path)):
                out.append(f"{path} ({change['status']}): the change edits fiden.toml's [gate] or [sealed]")
            continue
        if why is not None:
            out.append(f"{path} ({change['status']}): the change edits {why}")
        elif fiden_root is not None and (path == fiden_root or path.startswith(fiden_root + "/")):
            out.append(f"{path} ({change['status']}): the change edits fiden itself")
        else:
            target = top / path
            try:
                inside = target.resolve().is_relative_to(sealed_home.resolve())
            except OSError:
                inside = False
            if inside:
                out.append(f"{path} ({change['status']}): the change reaches into the sealed store")
    return out
