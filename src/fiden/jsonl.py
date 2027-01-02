"""Append-only JSONL files that several processes can share: reviewers on one server, a drafting run
and a collector writing the same files at once.

A record is appended with one write() under an exclusive lock on the file itself (no lock files to
clean up or commit), so records never interleave. Readers ignore a last line without its newline:
it is a record still being written, or the remains of a killed process."""

from __future__ import annotations

import contextlib
import json
import os
import threading
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Any

try:
    import fcntl
except ImportError:  # Windows: one process at a time; threads are still serialized below
    fcntl = None  # type: ignore[assignment]

_THREADS: dict[str, threading.Lock] = {}
_GUARD = threading.Lock()


def _thread_lock(path: Path) -> threading.Lock:
    key = str(path.resolve())
    with _GUARD:
        return _THREADS.setdefault(key, threading.Lock())


@contextlib.contextmanager
def locked(path: str | Path) -> Iterator[int]:
    """An exclusive lock on `path` (created if missing) across threads and processes; yields an
    append-mode file descriptor. Read-check-append sequences run inside it stay consistent.

    The lock is on the file itself, so a writer that waited for it checks, once it has it, that the
    file it holds is still the one at `path`: `replace_all` swaps in a new file while others wait, and
    a record appended to the old one would be lost."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with _thread_lock(path):
        while True:
            fd = os.open(path, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o644)
            if fcntl is not None:
                fcntl.flock(fd, fcntl.LOCK_EX)
            try:
                same = os.path.samestat(os.fstat(fd), os.stat(path))
            except FileNotFoundError:
                same = False
            if same:
                break
            os.close(fd)  # replaced (or removed) while this one waited: lock the file there now
        try:
            yield fd
        finally:
            os.close(fd)  # releases the flock


def replace_all(path: str | Path, lines: Iterable[str]) -> None:
    """Rewrite `path` with `lines` (each one record, without its newline), atomically: a new file is
    written beside it and renamed over it, so a reader sees the old file or the new one, never part
    of either. Call it inside `locked(path)`, so no record is appended meanwhile."""
    path = Path(path)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    try:
        with tmp.open("w") as f:
            f.writelines(line + "\n" for line in lines)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def write(fd: int, records: Iterable[dict[str, Any]]) -> None:
    data = "".join(json.dumps(r, default=str) + "\n" for r in records).encode()
    view = memoryview(data)
    while view:
        view = view[os.write(fd, view) :]


def append(path: str | Path, *records: dict[str, Any]) -> None:
    with locked(path) as fd:
        write(fd, records)


def lines(path: str | Path) -> list[str]:
    """Complete, non-empty lines; an unterminated last line is not a record yet."""
    return [line for _, line in numbered(path)]


def numbered(path: str | Path) -> list[tuple[int, str]]:
    """`lines`, each with its line number in the file (from 1), for saying where a bad record is."""
    path = Path(path)
    if not path.exists():
        return []
    text = path.read_text()
    if text and not text.endswith("\n"):
        text = text[: text.rfind("\n") + 1]
    return [(n, line) for n, line in enumerate(text.splitlines(), 1) if line.strip()]
