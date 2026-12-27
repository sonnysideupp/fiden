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
    append-mode file descriptor. Read-check-append sequences run inside it stay consistent."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with _thread_lock(path):
        fd = os.open(path, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o644)
        try:
            if fcntl is not None:
                fcntl.flock(fd, fcntl.LOCK_EX)
            yield fd
        finally:
            os.close(fd)  # releases the flock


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
    path = Path(path)
    if not path.exists():
        return []
    text = path.read_text()
    if text and not text.endswith("\n"):
        text = text[: text.rfind("\n") + 1]
    return [line for line in text.splitlines() if line.strip()]
