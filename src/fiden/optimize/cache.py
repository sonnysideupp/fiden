"""The result cache: every agent run, stored once and reused by every later command that needs it.

One entry per run, keyed by what the run's outcome depends on:
- the case (its id, inputs, expected outcome, tags and meta) and the trial number;
- the config (which carries the models the agent uses: put a model in the config, or in the code
  version, never only in an environment variable the build reads);
- the project's code version (the content of the source it loads, tracked and untracked files alike,
  unless the project declares one: `Project.code()`, see `fiden.provenance`);
- the recording the run replays from (the case's cassette, hashed), so re-recording re-runs;
- the suite: "primary" for any suite that runs the project's own build with nothing replayed (so an
  end-to-end guard and the primary suite share runs), else the suite's name;
- the scorer's fingerprint (its code, the data it reads, a judge's model and rubric);
- fiden's version.

So a gate's base side is the same runs as the last gate's, whichever command or optimizer made them;
adding a test case runs only that case; a sequential gate that ran half the test groups leaves those
runs for the next gate; and runs of a crashed or interrupted command are kept as they finish. Runs
that could not be made (usage limit, outage) or could not be scored are never stored: they are made
again next time.

Entries live in `<workdir>/cache/runs.sqlite`. Earlier fiden versions kept one file per evaluated
case list (`<workdir>/cache/<key>.jsonl`); `lookup` still reads those, for the exact case list they
were made for, and copies their runs into the new store the first time."""

from __future__ import annotations

import hashlib
import json
import secrets
import sqlite3
import threading
import time
from pathlib import Path
from typing import TYPE_CHECKING

from fiden.dbfile import guard
from fiden.evals.cases import Case
from fiden.evals.gate import fingerprint
from fiden.evals.runner import RunResult
from fiden.provenance import (
    config_identity,
    config_json,
    error_rules_version,
    fiden_version,
    recording_digest,
    unseen_models,
)
from fiden.tracing.span import Trace

if TYPE_CHECKING:
    from fiden.project import Project, Suite

Job = tuple[str, int]  # (case id, trial)


def _usable(t: Trace) -> bool:
    """Worth keeping: made and scored, or spoiled by an infra error a rerun would hit again (a replay
    miss). Runs a usage limit, a scorer failure or a transient infra error left unscored are made
    again next time, and so are runs made unscored for another side to score (`needs_score`)."""
    from fiden.attribution import rerun_worthy

    return not (rerun_worthy(t) or t.meta.get("needs_score"))


class ResultCache:
    """Agent runs, one per (case, trial, config, code version, suite, scorer). Safe to use from
    several threads, and from several processes on one work dir (SQLite, write-ahead log)."""

    def __init__(self, root: str | Path):
        self.root = Path(root) / "cache"
        self._db: sqlite3.Connection | None = None
        self._lock = threading.Lock()
        self._scorer_fp: dict[int, tuple[object, str]] = {}

    # -- keys -----------------------------------------------------------------------------------
    @staticmethod
    def suite_name(suite: Suite) -> str:
        """A suite that runs the project's own build with nothing replayed gives the same runs whatever
        it is called: an end-to-end guard reuses the end-to-end evaluation of the same cases."""
        plain = suite.build is None and suite.cassettes is None and not suite.replay
        return "primary" if plain else suite.name

    def scorer_fingerprint(self, suite: Suite) -> str:
        scorer = suite.scorer
        known = self._scorer_fp.get(id(scorer))
        if known is None or known[0] is not scorer:
            known = (scorer, fingerprint([], scorer))
            self._scorer_fp[id(scorer)] = known
        return known[1]

    def prefix(self, project: Project, suite: Suite, config: dict) -> str:
        """The part of a run's key shared by every run of `config` on `suite`."""
        h = hashlib.sha256()
        h.update(config_json(config_identity(config)).encode())
        h.update(
            f"|{project.code()}|{self.suite_name(suite)}|{self.scorer_fingerprint(suite)}|{fiden_version()}".encode()
        )
        if rules := error_rules_version(project):  # failing ungrounded passes changes scores
            h.update(f"|{rules}".encode())
        if unseen_models(config):  # weights fiden can't see: every run is its own, never one before
            h.update(f"|unseen weights {secrets.token_hex(8)}".encode())
        return h.hexdigest()

    @staticmethod
    def cacheable(config: dict) -> bool:
        """False for a config whose runs may not be reused: a local model named by its server's URL,
        whose weights fiden can't see (`fiden.provenance.unseen_models`)."""
        return not unseen_models(config)

    @staticmethod
    def run_key(prefix: str, case: Case, trial: int, recording: str | None = None) -> str:
        """A case's run is keyed on everything about the case except fiden's own record of where it
        came from (`meta["fiden_testset"]`, see `fiden.evals.testsets`): the agent and scorer never
        read it, and a case added to a new test-set version runs exactly as it would anywhere else. `recording` is the digest of the recording it replays from."""
        h = hashlib.sha256(prefix.encode())
        body = case.to_dict()
        if "fiden_testset" in body["meta"]:
            body["meta"] = {k: v for k, v in body["meta"].items() if k != "fiden_testset"}
        h.update(config_json(body).encode())  # plain JSON reads as json.dumps(sort_keys=True) does
        h.update(f"|{trial}".encode())
        if recording is not None:
            h.update(f"|recording {recording}".encode())
        return h.hexdigest()[:32]

    def keys(
        self, project: Project, suite: Suite, config: dict, cases: list[Case], trials: int
    ) -> dict[Job, str]:
        prefix = self.prefix(project, suite, config)
        out = {}
        for c in cases:
            rec = recording_digest(suite, c)
            out.update({(c.id, k): self.run_key(prefix, c, k, rec) for k in range(trials)})
        return out

    # -- storage --------------------------------------------------------------------------------
    def _conn(self) -> sqlite3.Connection:
        if self._db is None:
            self.root.mkdir(parents=True, exist_ok=True)
            from fiden.evals.evidence import open_db

            db = open_db(self.root / "runs.sqlite")
            try:
                with guard(self.root / "runs.sqlite"):
                    db.execute(
                        "CREATE TABLE IF NOT EXISTS runs (key TEXT PRIMARY KEY, case_id TEXT, trial INTEGER, "
                        "trace TEXT NOT NULL, at REAL)"
                    )
                    db.commit()
            except BaseException:
                db.close()
                raise
            self._db = db
        return self._db

    def _exists(self) -> bool:
        return self._db is not None or (self.root / "runs.sqlite").exists()

    def get_many(self, keys: list[str]) -> dict[str, Trace]:
        if not keys or not self._exists():
            return {}
        out: dict[str, Trace] = {}
        with self._lock, guard(self.root / "runs.sqlite"):
            db = self._conn()
            for i in range(0, len(keys), 500):
                part = keys[i : i + 500]
                marks = ",".join("?" * len(part))
                sql = f"SELECT key, trace FROM runs WHERE key IN ({marks})"  # noqa: S608 - ? placeholders only
                rows = db.execute(sql, part).fetchall()
                out.update({k: Trace.from_dict(json.loads(body)) for k, body in rows})
        return out

    def count(self) -> int:
        """How many runs are stored."""
        if not self._exists():
            return 0
        with self._lock, guard(self.root / "runs.sqlite"):
            return self._conn().execute("SELECT COUNT(*) FROM runs").fetchone()[0]

    def has_many(self, keys: list[str]) -> set[str]:
        """Which of these runs are stored."""
        if not keys or not self._exists():
            return set()
        out: set[str] = set()
        with self._lock, guard(self.root / "runs.sqlite"):
            db = self._conn()
            for i in range(0, len(keys), 500):
                part = keys[i : i + 500]
                rows = db.execute(f"SELECT key FROM runs WHERE key IN ({','.join('?' * len(part))})", part)  # noqa: S608 - only ? placeholders and fixed SQL are interpolated
                out.update(r[0] for r in rows.fetchall())
        return out

    def put_many(self, items: list[tuple[str, Trace]]) -> int:
        """Store runs (key, trace); runs that were not made or not scored are skipped. Returns how
        many were stored."""
        rows = [
            (
                key,
                t.case_id,
                int(t.meta.get("trial", 0) or 0),
                json.dumps(t.to_dict(), default=str),
                time.time(),
            )
            for key, t in items
            if _usable(t)
        ]
        if not rows:
            return 0
        with self._lock, guard(self.root / "runs.sqlite"):
            db = self._conn()
            db.executemany("INSERT OR REPLACE INTO runs VALUES (?, ?, ?, ?, ?)", rows)
            db.commit()
        return len(rows)

    # -- what the engine calls ----------------------------------------------------------------
    def lookup(
        self, project: Project, suite: Suite, config: dict, cases: list[Case], trials: int | None = None
    ) -> tuple[dict[Job, Trace], dict[Job, str]]:
        """(the cached runs among these cases' trials, every job's key). Reads a legacy cache file for
        exactly this case list when some runs are missing, and keeps its runs in the new store."""
        trials = trials or suite.trials or project.trials
        keys = self.keys(project, suite, config, cases, trials)
        if not self.cacheable(config):  # nothing was stored for it, and nothing may be read
            return {}, keys
        found = self.get_many(list(keys.values()))
        hits = {job: found[k] for job, k in keys.items() if k in found}
        if len(hits) < len(keys):
            legacy = self.legacy(project, suite, config, cases, trials)
            if legacy is not None:
                new = []
                for t in legacy.traces:
                    job = (t.case_id or "", int(t.meta.get("trial", 0) or 0))
                    if job in keys and job not in hits and _usable(t):
                        hits[job] = t
                        new.append((keys[job], t))
                self.put_many(new)
        return hits, keys

    def store(self, keys: dict[Job, str], traces: list[Trace]) -> int:
        return self.put_many(
            [
                (keys[j], t)
                for t in traces
                if (j := (t.case_id or "", int(t.meta.get("trial", 0) or 0))) in keys
            ]
        )

    def cached_result(
        self, project: Project, suite: Suite, config: dict, cases: list[Case], trials: int | None = None
    ) -> RunResult | None:
        """Every run of `config` on `cases`, all from the cache, or None if any is missing."""
        hits, keys = self.lookup(project, suite, config, cases, trials)
        if len(hits) < len(keys):
            return None
        return RunResult(dict(config), [hits[j] for j in keys])

    def missing(
        self, project: Project, suite: Suite, config: dict, cases: list[Case], trials: int | None = None
    ) -> int:
        """How many runs of `config` on `cases` the cache cannot answer."""
        hits, keys = self.lookup(project, suite, config, cases, trials)
        return len(keys) - len(hits)

    # -- the earlier format -------------------------------------------------------------------
    def legacy_key(self, project: Project, suite: Suite, config: dict, cases: list[Case], trials: int) -> str:
        h = hashlib.sha256()
        h.update(json.dumps(config, sort_keys=True, default=str).encode())
        h.update(fingerprint(cases, suite.scorer).encode())
        h.update(f"{project.code()}|{self.suite_name(suite)}|{trials}".encode())
        return h.hexdigest()[:20]

    def legacy(
        self, project: Project, suite: Suite, config: dict, cases: list[Case], trials: int
    ) -> RunResult | None:
        """A result an earlier fiden cached for exactly this case list, if there is one."""
        if not cases or not self.root.is_dir():
            return None
        path = self.root / f"{self.legacy_key(project, suite, config, cases, trials)}.jsonl"
        if not path.exists():
            return None
        lines = path.read_text().splitlines()
        return RunResult(json.loads(lines[0]), [Trace.from_dict(json.loads(x)) for x in lines[1:] if x])

    def close(self) -> None:
        with self._lock:
            if self._db is not None:
                self._db.close()
                self._db = None
