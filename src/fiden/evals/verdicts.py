"""Never pay a judge twice for the same verdict.

`cache_verdicts(scorer)` stores each verdict keyed by the scorer's version, the case and the output.
When a candidate config produces an output that has already been judged for that case (same reply,
same rows, same tool calls), the verdict is reused instead of calling the judge again. That is
common: most candidates change only some outputs, deterministic agents repeat themselves across
configs, and re-runs repeat everything.

Only wrap scorers whose verdict depends on (case, output) alone: a scorer that also reads the trace
(latency, which tools ran) must stay unwrapped or include what it reads in the output.

The version defaults to a hash of the source file that defines the scorer, so editing the scorer,
its rubric or anything else in that file invalidates its cache. Pass `version=` when the verdict
also depends on something defined elsewhere (a rubric loaded from disk, a judge model name)."""

from __future__ import annotations

import functools
import hashlib
import inspect
import json
import sqlite3
import threading
from collections.abc import Callable
from pathlib import Path
from typing import Any

from fiden.dbfile import guard
from fiden.evals.cases import Case
from fiden.evals.scoring import Score, as_score
from fiden.tracing.codec import encode


def _source_version(fn: Callable) -> str:
    fn = inspect.unwrap(fn)
    try:
        src = Path(inspect.getsourcefile(fn) or "").read_text()
    except (OSError, TypeError):
        try:
            src = inspect.getsource(fn)
        except (OSError, TypeError):
            src = repr(fn)
    return hashlib.sha256(f"{getattr(fn, '__qualname__', fn)}\n{src}".encode()).hexdigest()[:16]


class VerdictStore:
    """A small SQLite table of verdicts, safe to use from several worker threads."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        db = sqlite3.connect(self.path, check_same_thread=False)
        try:
            with guard(self.path):  # a damaged file: a clear error naming it, never a raw DatabaseError
                db.execute("PRAGMA journal_mode=WAL")
                db.execute("CREATE TABLE IF NOT EXISTS verdicts (key TEXT PRIMARY KEY, score TEXT NOT NULL)")
                db.commit()
        except BaseException:
            db.close()
            raise
        self._db = db

    def get(self, key: str) -> Score | None:
        with self._lock, guard(self.path):
            row = self._db.execute("SELECT score FROM verdicts WHERE key = ?", (key,)).fetchone()
        if row is None:
            return None
        d = json.loads(row[0])
        return Score(d["value"], d["passed"], d.get("detail"), d.get("labels") or {})

    def put(self, key: str, score: Score) -> None:
        body = json.dumps(
            {"value": score.value, "passed": score.passed, "detail": score.detail, "labels": score.labels},
            default=str,
        )
        with self._lock, guard(self.path):
            self._db.execute("INSERT OR REPLACE INTO verdicts VALUES (?, ?)", (key, body))
            self._db.commit()


def _normalize(value: Any) -> Any:
    """Whitespace never changes a verdict: collapse runs of it and trim, inside nested outputs too.
    Case and punctuation are kept: they can (a judge may care about 'Exactly!' vs 'exactly')."""
    if isinstance(value, str):
        return " ".join(value.split())
    if isinstance(value, dict):
        return {k: _normalize(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_normalize(v) for v in value]
    return value


def verdict_key(version: str, case: Case, output: Any) -> str:
    h = hashlib.sha256(version.encode())
    h.update(json.dumps([case.id, case.inputs, case.expected], sort_keys=True, default=str).encode())
    h.update(json.dumps(_normalize(encode(output)), sort_keys=True, default=str).encode())
    return h.hexdigest()


def cache_verdicts(
    scorer: Callable | None = None, *, path: str | Path | None = None, version: str | None = None
):
    """Wrap a scorer so repeated (case, output) pairs reuse the stored verdict. Without `path`, the
    store is placed in the project's work dir when the scorer is given to a Project or Suite.
    Usable as `cache_verdicts(score)` or `@cache_verdicts(version=...)`."""

    def wrap(fn: Callable) -> Callable:
        ver = version or _source_version(fn)
        state: dict[str, Any] = {"store": VerdictStore(path) if path else None, "hits": 0, "misses": 0}
        lock = threading.Lock()

        @functools.wraps(fn)
        def scored(case: Case, output: Any, trace=None) -> Score:
            store = state["store"]
            key = verdict_key(ver, case, output) if store is not None else None
            if key is not None and (hit := store.get(key)) is not None:
                with lock:
                    state["hits"] += 1
                if trace is not None:
                    trace.meta["verdict"] = "cached"
                return hit
            score = as_score(fn(case, output, trace))
            with lock:
                state["misses"] += 1
            if trace is not None:
                trace.meta["verdict"] = "judged"
            if key is not None:
                store.put(key, score)
            return score

        def bind(workdir: str | Path) -> None:
            if not path:  # an explicit path wins; otherwise follow the project that uses the scorer
                state["store"] = VerdictStore(Path(workdir) / "verdicts.sqlite")

        scored.bind_workdir = bind  # type: ignore[attr-defined]
        scored.verdict_stats = lambda: {"hits": state["hits"], "misses": state["misses"]}  # type: ignore[attr-defined]
        return scored

    return wrap(scorer) if scorer is not None else wrap
