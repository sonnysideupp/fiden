"""Run history: one line per eval, gate, optimize and CI-check run, kept in the project's work dir.

The dashboard reads it to show scores over time and every gate verdict. Each record says what ran,
on which code (git HEAD), when, and the numbers that matter, under an id (`fiden mcp` hands the id of
a run it started to the agent that started it, and finds the record by it). Writing never fails a
run."""

from __future__ import annotations

import json
import threading
import time
import uuid
from pathlib import Path
from typing import Any

from fiden import jsonl

_lock = threading.Lock()


def new_id() -> str:
    return uuid.uuid4().hex[:12]


def record_id(rec: dict) -> str:
    """A record's id; records written before ids existed get one from their kind and time."""
    return rec.get("id") or f"{rec.get('kind', 'run')}-{int(float(rec.get('at') or 0) * 1000)}"


def record(workdir: str | Path, kind: str, *, run_id: str | None = None, **data: Any) -> dict | None:
    """Append one record; returns it, or None if it could not be written (the run itself goes on)."""
    from fiden.project import git_head

    code = git_head()
    rec = {"id": run_id or new_id(), "kind": kind, "at": time.time(),
           "code": None if code.startswith("unversioned-") else code, **data}  # fmt: skip
    try:
        jsonl.append(Path(workdir) / "history.jsonl", rec)
        return rec
    except OSError:
        return None


def load(workdir: str | Path, kind: str | None = None) -> list[dict]:
    path = Path(workdir) / "history.jsonl"
    if not path.exists():
        return []
    out = []
    for line in jsonl.lines(path):
        try:
            rec = json.loads(line)
        except json.JSONDecodeError:
            continue  # a torn last line from a killed run
        if kind is None or rec.get("kind") == kind:
            out.append(rec)
    return out
