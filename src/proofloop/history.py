"""Run history: one line per eval, gate, optimize and CI-check run, kept in the project's work dir.

The dashboard reads it to show scores over time and every gate verdict. Each record says what ran,
on which code (git HEAD), when, and the numbers that matter. Writing never fails a run."""

from __future__ import annotations

import json
import threading
import time
from pathlib import Path
from typing import Any

_lock = threading.Lock()


def record(workdir: str | Path, kind: str, **data: Any) -> dict | None:
    """Append one record; returns it, or None if it could not be written (the run itself goes on)."""
    from proofloop.project import git_head

    code = git_head()
    rec = {"kind": kind, "at": time.time(), "code": None if code.startswith("unversioned-") else code, **data}
    try:
        path = Path(workdir) / "history.jsonl"
        path.parent.mkdir(parents=True, exist_ok=True)
        with _lock, path.open("a") as f:
            f.write(json.dumps(rec, default=str) + "\n")
        return rec
    except OSError:
        return None


def load(workdir: str | Path, kind: str | None = None) -> list[dict]:
    path = Path(workdir) / "history.jsonl"
    if not path.exists():
        return []
    out = []
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        try:
            rec = json.loads(line)
        except json.JSONDecodeError:
            continue  # a torn last line from a killed run
        if kind is None or rec.get("kind") == kind:
            out.append(rec)
    return out
