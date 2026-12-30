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

A run that misses only because the scorer moved (a fixed judge rubric, a stricter check) is not made
again: its stored output is scored again with the new scorer and stored under the new key
(`rescorable`; a run's output does not depend on what grades it). A run that misses because anything
else moved (a new code version, a new fiden) is not reused, and says so: each stored run also records which config, case and trial it is a run of
and the environment it was made in (`run_env`), so a command that makes runs again reports how many
were made before and what changed since (`superseded`, shown on the timing line).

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


def _case_body(case: Case) -> dict:
    """The case as its runs are keyed: all of it but fiden's own record of where it came from."""
    body = case.to_dict()
    if "fiden_testset" in body["meta"]:
        body["meta"] = {k: v for k, v in body["meta"].items() if k != "fiden_testset"}
    return body


def _changed(then: dict, now: dict) -> str:
    """What moved between two run environments, for a person: "code version a, now b; scorer ..."."""
    parts = [f"{k} {then.get(k) or 'none'}, now {now.get(k) or 'none'}"
             for k in ("code version", "scorer", "suite", "error rules", "fiden") if then.get(k) != now.get(k)]  # fmt: skip
    return "; ".join(parts) or "another environment"


class ResultCache:
    """Agent runs, one per (case, trial, config, code version, suite, scorer). Safe to use from
    several threads, and from several processes on one work dir (SQLite, write-ahead log)."""

    def __init__(self, root: str | Path):
        self.root = Path(root) / "cache"
        self._db: sqlite3.Connection | None = None
        self._lock = threading.Lock()
        self._scorer_fp: dict[int, tuple[object, str]] = {}
        self._env_of: dict[str, tuple[str, str]] = {}  # run key -> (its run identity, its environment)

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

    def environment(self, project: Project, suite: Suite) -> dict[str, str]:
        """What `prefix` keys a run on besides its config: the code version, the suite, the scorer's
        fingerprint, fiden's version and the error rules. Recorded with each run, so a run made again
        only because one of these moved can say which (`superseded`)."""
        env = {"code version": project.code(), "suite": self.suite_name(suite),
               "scorer": self.scorer_fingerprint(suite), "fiden": fiden_version()}  # fmt: skip
        if rules := error_rules_version(project):
            env["error rules"] = rules
        return env

    @staticmethod
    def identity(config: dict, case: Case, trial: int, recording: str | None = None) -> str:
        """Which run this is, whatever it was made with: the config, the case and the trial (and the
        recording it replays). Two runs with one identity and different keys differ only in their
        environment (`environment`)."""
        h = hashlib.sha256(config_json(config_identity(config)).encode())
        h.update(config_json(_case_body(case)).encode())
        h.update(f"|{trial}|{recording}".encode())
        return h.hexdigest()[:32]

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
        # plain JSON reads as json.dumps(sort_keys=True) does
        h.update(config_json(_case_body(case)).encode())
        h.update(f"|{trial}".encode())
        if recording is not None:
            h.update(f"|recording {recording}".encode())
        return h.hexdigest()[:32]

    def keys(
        self, project: Project, suite: Suite, config: dict, cases: list[Case], trials: int
    ) -> dict[Job, str]:
        prefix = self.prefix(project, suite, config)
        env = json.dumps(self.environment(project, suite), sort_keys=True)
        out = {}
        for c in cases:
            rec = recording_digest(suite, c)
            for k in range(trials):
                key = out[(c.id, k)] = self.run_key(prefix, c, k, rec)
                self._env_of[key] = (self.identity(config, c, k, rec), env)
        return out

    def job_keys(
        self, project: Project, suite: Suite, config: dict, jobs: list[tuple[Case, int]]
    ) -> dict[Job, str]:
        """`keys` for exactly these (case, trial) jobs: a design that gives each case its own number of
        trials (`fiden.evals.design`) keys each run as any other."""
        prefix = self.prefix(project, suite, config)
        env = json.dumps(self.environment(project, suite), sort_keys=True)
        out = {}
        recs: dict[str, str | None] = {}
        for c, k in jobs:
            if c.id not in recs:
                recs[c.id] = recording_digest(suite, c)
            key = out[(c.id, k)] = self.run_key(prefix, c, k, recs[c.id])
            self._env_of[key] = (self.identity(config, c, k, recs[c.id]), env)
        return out

    def stored_trials(
        self, project: Project, suite: Suite, config: dict, cases: list[Case]
    ) -> dict[str, list[int]]:
        """Per case, the trial numbers of `config` the cache holds with exactly this run key (same
        code version, suite, scorer, error rules and fiden): runs of the same base under any trial
        number, which a design that pools stored runs reads as more trials of it. Never the runs of a
        config whose weights fiden can't see."""
        if not cases or not self._exists() or not self.cacheable(config):
            return {}
        with self._lock, guard(self.root / "runs.sqlite"):
            top = self._conn().execute("SELECT MAX(trial) FROM runs").fetchone()[0]
        if top is None:
            return {}
        jobs = [(c, k) for c in cases for k in range(int(top) + 1)]
        keys = self.job_keys(project, suite, config, jobs)
        have = self.has_many(sorted(keys.values()))
        out: dict[str, list[int]] = {}
        for (cid, k), key in keys.items():
            if key in have:
                out.setdefault(cid, []).append(k)
        return {cid: sorted(v) for cid, v in out.items()}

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
                    # a table of its own, not columns of `runs`: earlier fiden versions sharing this
                    # work dir insert five values into `runs`, and keep doing so
                    db.execute(
                        "CREATE TABLE IF NOT EXISTS run_env (key TEXT PRIMARY KEY, identity TEXT NOT NULL, "
                        "env TEXT NOT NULL, at REAL NOT NULL)"
                    )
                    db.execute("CREATE INDEX IF NOT EXISTS run_env_by_identity ON run_env (identity)")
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
        envs = [(r[0], *self._env_of[r[0]], r[4]) for r in rows if r[0] in self._env_of]
        with self._lock, guard(self.root / "runs.sqlite"):
            db = self._conn()
            db.executemany("INSERT OR REPLACE INTO runs VALUES (?, ?, ?, ?, ?)", rows)
            db.executemany("INSERT OR REPLACE INTO run_env VALUES (?, ?, ?, ?)", envs)
            db.commit()
        return len(rows)

    def superseded(self, keys: list[str]) -> dict[str, int]:
        """Of these runs (keys from `keys`, not in the cache), how many were made before under another
        environment, by what changed since: {"code version a, now b": n, ...}. A run made before under
        several earlier environments counts once, under the latest. Empty for runs never made."""
        mine = {self._env_of[k][0]: self._env_of[k][1] for k in keys if k in self._env_of}
        if not mine or not self._exists():
            return {}
        latest: dict[str, tuple[float, str]] = {}
        with self._lock, guard(self.root / "runs.sqlite"):
            db = self._conn()
            ids = list(mine)
            for i in range(0, len(ids), 500):
                part = ids[i : i + 500]
                sql = f"SELECT identity, env, at FROM run_env WHERE identity IN ({','.join('?' * len(part))})"  # noqa: S608 - only ? placeholders and fixed SQL are interpolated
                for ident, env, at in db.execute(sql, part).fetchall():
                    if env != mine[ident] and at >= latest.get(ident, (float("-inf"), ""))[0]:
                        latest[ident] = (at, env)
        out: dict[str, int] = {}
        for ident, (_, env) in latest.items():
            reason = _changed(json.loads(env), json.loads(mine[ident]))
            out[reason] = out.get(reason, 0) + 1
        return out

    def rescorable(self, keys: list[str]) -> dict[str, Trace]:
        """Of these runs (keys from `keys`, not in the cache), the ones stored under an environment that
        differs from theirs only in the scorer: {key: that stored run}, the latest when there are several.
        A run's output does not depend on the scorer that grades it, so these can be scored again rather
        than made again (as a code change's runs are: scored by the parent from the stored output). Only
        scored runs that did not crash: a crash or an unscored run is made again."""
        mine = {k: self._env_of[k] for k in keys if k in self._env_of}
        if not mine or not self._exists():
            return {}
        want = {ident: (k, json.loads(env)) for k, (ident, env) in mine.items()}
        best: dict[str, tuple[float, str]] = {}  # identity -> (at, stored key)
        with self._lock, guard(self.root / "runs.sqlite"):
            db = self._conn()
            ids = list(want)
            for i in range(0, len(ids), 500):
                part = ids[i : i + 500]
                sql = f"SELECT identity, key, env, at FROM run_env WHERE identity IN ({','.join('?' * len(part))})"  # noqa: S608 - only ? placeholders and fixed SQL are interpolated
                for ident, key, env, at in db.execute(sql, part).fetchall():
                    then, now = json.loads(env), want[ident][1]
                    same = {k: v for k, v in then.items() if k != "scorer"} == {
                        k: v for k, v in now.items() if k != "scorer"
                    }
                    if (
                        same
                        and then.get("scorer") != now.get("scorer")
                        and at >= best.get(ident, (float("-inf"), ""))[0]
                    ):
                        best[ident] = (at, key)
        stored = self.get_many([key for _, key in best.values()])
        out = {}
        for ident, (_, key) in best.items():
            t = stored.get(key)
            if t is not None and not t.error and (t.outcome or {}).get("passed") is not None:
                out[want[ident][0]] = t
        return out

    def repeats(
        self, project: Project, suite: Suite, config: dict, cases: list[Case]
    ) -> dict[str, list[float]]:
        """Every stored, scored run of `config` on each of these cases, whichever command made it and
        whatever its trial number or code version: {case id: [score, ...]}. What the power plan reads
        how flaky the cases are from (`fiden.evals.plan.profile`): two single-trial gates of one base
        config are two runs of each case. A run must have been scored by this suite's scorer (and error
        rules) to count. Runs stored by a fiden that did not record their environment are matched by
        case id and config; their scorer is not known, so a scorer edited since makes cases look
        flakier than they are, never steadier."""
        if not cases or not self._exists() or not self.cacheable(config):
            return {}
        from fiden.evals.exclusion import has_score
        from fiden.tracing.codec import encode

        env = self.environment(project, suite)
        same = ("suite", "scorer", "error rules")
        by_id = {c.id: c for c in cases}
        want = json.loads(json.dumps(encode(config), default=str))  # as runs store it (`Trace.meta`)
        legacy_ok = config_identity(config) == config  # a local model's weights are only in run_env
        found: dict[str, tuple[str, Trace]] = {}
        with self._lock, guard(self.root / "runs.sqlite"):
            db = self._conn()
            top = db.execute("SELECT MAX(trial) FROM runs").fetchone()[0] or 0
            ident = {self.identity(config, c, k, recording_digest(suite, c)): c.id
                     for c in cases for k in range(int(top) + 1)}  # fmt: skip
            keys: list[str] = []
            ids = list(ident)
            for i in range(0, len(ids), 500):
                part = ids[i : i + 500]
                sql = f"SELECT key, env FROM run_env WHERE identity IN ({','.join('?' * len(part))})"  # noqa: S608 - only ? placeholders and fixed SQL are interpolated
                for key, e in db.execute(sql, part).fetchall():
                    then = json.loads(e)
                    if all(then.get(k) == env.get(k) for k in same):
                        keys.append(key)
            for i in range(0, len(keys), 500):
                part = keys[i : i + 500]
                sql = f"SELECT key, case_id, trace FROM runs WHERE key IN ({','.join('?' * len(part))})"  # noqa: S608 - only ? placeholders and fixed SQL are interpolated
                for key, cid, body in db.execute(sql, part).fetchall():
                    found[key] = (cid, Trace.from_dict(json.loads(body)))
            cids = list(by_id) if legacy_ok else []
            for i in range(0, len(cids), 500):
                part = cids[i : i + 500]
                sql = (f"SELECT key, case_id, trace FROM runs WHERE case_id IN ({','.join('?' * len(part))}) "  # noqa: S608 - only ? placeholders and fixed SQL are interpolated
                       "AND key NOT IN (SELECT key FROM run_env)")  # fmt: skip
                for key, cid, body in db.execute(sql, part).fetchall():
                    t = Trace.from_dict(json.loads(body))
                    if t.meta.get("config") == want:
                        found[key] = (cid, t)
        out: dict[str, list[float]] = {}
        for cid, t in found.values():
            if has_score(t):
                out.setdefault(cid, []).append(float(t.outcome.get("score") or 0.0))
        return out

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
