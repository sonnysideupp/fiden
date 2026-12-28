"""The SQLite files fiden keeps in a work dir, and what to do when one is damaged.

A work dir holds two: `cache/runs.sqlite` (cached runs, and the evidence store: every look at a test
set, the base results, gate records and each case's split) and `verdicts.sqlite` (cached judge
verdicts). A file that is not SQLite, or whose pages are damaged (a disk filled up mid-write, a
copy cut short, a sync tool that merged two versions), raises `StoreCorrupt` naming the file and
how to recover, instead of a bare `sqlite3.DatabaseError`. fiden never moves, deletes or rewrites
the file itself: what it held may be the only record of the looks a test set has had."""

from __future__ import annotations

import contextlib
import sqlite3
from collections.abc import Iterator
from pathlib import Path

from fiden.errors import StoreCorrupt

_CORRUPT = {sqlite3.SQLITE_CORRUPT, sqlite3.SQLITE_NOTADB}

# what each file holds, and what moving it aside costs
_WHAT = {
    "verdicts.sqlite": (
        "cached judge verdicts",
        "Nothing else lives there: moved aside, fiden starts an empty one and judges outputs again as "
        "they come (a model call each)",
    ),
    "runs.sqlite": (
        "cached runs and the evidence store (test-set looks, base results, gate records, case splits)",
        "Moved aside, the cached runs are made again, and the record of how often each test set was "
        "looked at and which split each case is on starts over: restore it from a backup or salvage it "
        "first if you can",
    ),
}


def is_corrupt(exc: BaseException) -> bool:
    """`exc` says the file is not SQLite or its pages are damaged (not: locked, read-only, full)."""
    code = getattr(exc, "sqlite_errorcode", None)
    if isinstance(code, int) and (code & 0xFF) in _CORRUPT:
        return True
    msg = str(exc).lower()
    return isinstance(exc, sqlite3.DatabaseError) and ("not a database" in msg or "malformed" in msg)


def corrupt(path: str | Path, exc: BaseException) -> StoreCorrupt:
    path = Path(path)
    holds, cost = _WHAT.get(path.name, ("fiden's records", "Moved aside, fiden starts an empty one"))
    return StoreCorrupt(
        f"fiden: {path} is damaged and can't be read ({exc}). It holds {holds}; fiden has not changed it. "
        f"To recover: salvage what is readable with `sqlite3 {path} .recover | sqlite3 {path}.recovered` "
        f"and put {path.name}.recovered in its place, or restore it from a backup, or move it aside "
        f"(`mv {path} {path}.bad`). {cost}. `fiden doctor` checks the work dir's files.",
        path=path,
    )


@contextlib.contextmanager
def guard(path: str | Path) -> Iterator[None]:
    """Inside: a damaged file at `path` raises `StoreCorrupt` (chained to the SQLite error)."""
    try:
        yield
    except sqlite3.DatabaseError as exc:
        if is_corrupt(exc):
            raise corrupt(path, exc) from exc
        raise
