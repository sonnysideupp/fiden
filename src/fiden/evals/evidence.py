"""The evidence store: every look at a test set, the base config's test results and every gate verdict,
in one SQLite file beside the runs they are about (`<workdir>/cache/runs.sqlite`).

Keeping them with the result cache means whatever carries the runs carries the trust state too: a
CI job that caches `.fiden/cache` keeps its looks, and a run cache copied to another machine brings
its ledger with it. Writes are transactions (`BEGIN IMMEDIATE`), so concurrent gates, a worker and a
developer on one work dir never lose or tear a record.

What a look is. A test set leaks a little each time a candidate's outcomes on it are seen: pick the
best of enough candidates on one test set and one passes by chance. So a look is *fresh evidence*
about a candidate on a test set: a candidate's runs on test cases that were made now, or that no
earlier look has counted (`look_runs` holds every run key a look has seen). Reading runs an earlier
look already counted is no new look (re-gating an unchanged candidate whose runs are cached); new
runs are (the same candidate after a commit, with more trials, or with its cache gone). A command
that makes test runs in several steps (a gate's batches) passes the look it opened as `look`, so its
steps count once. A gate on a test-set version is a look at the version and, for the runs on
its parent's cases, at the parent; `gate --continue` adds fresh groups, so it is a look of its own
here too, while its alpha is shared with the gate it continues (`gate_looks`, the e-process). The
base config's runs are never looks: they are the reference, not a candidate.

Tables:
- `looks(id, fingerprint, candidate, source, at, detail)`: one row per look. `candidate` is the config
  hash, `@` the code it ran on; `source` the command (gate, eval, optimize, migrated, record);
  `detail` JSON (config, code version, runs made and read).
- `look_runs(fingerprint, run_key, look)`: the run keys each look counted.
- `base_results(fingerprint, base, at, scores, code_version)`: the base config's per-case test scores
  from the latest complete gate on a test set (`fiden optimize` and `fiden power` read them).
- `gates(id, at, fingerprint, candidate, verdict, look, record)`: every gate's history record.
- `gate_looks(seq, gate, alpha, fingerprint, look, evidence, detail)`: the looks of each gate in the
  continuation rule's terms (`fiden.evals.continuation.Look` as `detail`, oldest first), one per
  distinct `evidence` digest of the runs it saw; `look` is the `looks` row the same runs opened (None
  when every run was already counted), so both views of a look are the same record.
- `lineage(child, parent)`: test-set versions, each the parent test set with cases added.
- `testsets(fingerprint, generation, ids)`: each test set seen and the generation it belongs to
  (`generation`): a test-set version inherits its parent's, and a test set that shares at least half
  of its case ids with a known one is that one's generation (a case edited, a few added), so the
  looks a candidate spent are not forgotten when the cases change. A mostly new test set is a new
  generation.
- `reference_code(generation, base, code)`: the code version the base config was last gated on, per
  generation: the reference an evaluation's code version is compared with (`fiden.evals.identity`).
- `split_cases(scheme, case_id, split, grp)`: the split each case was first assigned to
  (`fiden.evals.cases.split`), so adding cases never moves one.
- `code_manifests(code, manifest, at)`: each code version's files and their hashes
  (`fiden.provenance.code_manifest`), so a run not reused or a verdict carried across a commit can
  name the files that moved (`fiden.evals.carry`).
- `meta(key, value)`: schema version and which legacy files were migrated.

The JSON files earlier versions kept in the work dir (`test_ledger.json`, `gate_base.json`,
`gate_looks.json`) and the gate records in `history.jsonl` are imported on first use (and again if they change); the files are
left in place."""

from __future__ import annotations

import contextlib
import hashlib
import json
import sqlite3
import threading
import time
from collections.abc import Iterator
from pathlib import Path

from fiden.dbfile import guard

SCHEMA = 1

_TABLES = """
CREATE TABLE IF NOT EXISTS looks (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    fingerprint TEXT NOT NULL,
    candidate TEXT NOT NULL,
    source TEXT NOT NULL,
    at REAL NOT NULL,
    detail TEXT
);
CREATE INDEX IF NOT EXISTS looks_by_fingerprint ON looks (fingerprint);
CREATE UNIQUE INDEX IF NOT EXISTS looks_without_runs ON looks (fingerprint, candidate, source)
    WHERE source IN ('migrated', 'record');
CREATE TABLE IF NOT EXISTS look_runs (
    fingerprint TEXT NOT NULL,
    run_key TEXT NOT NULL,
    look INTEGER NOT NULL,
    PRIMARY KEY (fingerprint, run_key)
);
CREATE TABLE IF NOT EXISTS base_results (
    fingerprint TEXT NOT NULL,
    base TEXT NOT NULL,
    at REAL NOT NULL,
    scores TEXT NOT NULL,
    code_version TEXT,
    PRIMARY KEY (fingerprint, base)
);
CREATE TABLE IF NOT EXISTS gates (
    id TEXT PRIMARY KEY,
    at REAL NOT NULL,
    fingerprint TEXT,
    candidate TEXT,
    verdict TEXT,
    look INTEGER,
    record TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS gate_looks (
    seq INTEGER PRIMARY KEY AUTOINCREMENT,
    gate TEXT NOT NULL,
    alpha REAL NOT NULL,
    fingerprint TEXT,
    look INTEGER,
    evidence TEXT,
    detail TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS gate_looks_by_gate ON gate_looks (gate);
CREATE UNIQUE INDEX IF NOT EXISTS gate_looks_evidence ON gate_looks (gate, evidence) WHERE evidence IS NOT NULL;
CREATE TABLE IF NOT EXISTS lineage (child TEXT PRIMARY KEY, parent TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS testsets (
    fingerprint TEXT PRIMARY KEY,
    generation TEXT NOT NULL,
    ids TEXT NOT NULL,
    at REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS testsets_by_generation ON testsets (generation);
CREATE TABLE IF NOT EXISTS reference_code (
    generation TEXT NOT NULL,
    base TEXT NOT NULL,
    code TEXT NOT NULL,
    at REAL NOT NULL,
    PRIMARY KEY (generation, base)
);
CREATE TABLE IF NOT EXISTS split_cases (
    scheme TEXT NOT NULL,
    case_id TEXT NOT NULL,
    split TEXT NOT NULL,
    grp TEXT NOT NULL,
    at REAL NOT NULL,
    PRIMARY KEY (scheme, case_id)
);
CREATE TABLE IF NOT EXISTS code_manifests (code TEXT PRIMARY KEY, manifest TEXT NOT NULL, at REAL NOT NULL);
CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT);
"""


def open_db(path: Path, **kw) -> sqlite3.Connection:
    """A connection to the work dir's SQLite file in write-ahead-log mode, safe to open from several
    processes at once: switching a new file to WAL takes a lock the busy timeout does not wait for,
    so that step is retried."""
    db = sqlite3.connect(path, check_same_thread=False, timeout=120, **kw)
    try:
        with guard(path):
            db.execute("PRAGMA busy_timeout=120000")
            for attempt in range(200):
                try:
                    db.execute("PRAGMA journal_mode=WAL")
                    return db
                except sqlite3.OperationalError as exc:
                    if "locked" not in str(exc) or attempt == 199:
                        raise
                    time.sleep(0.05)
    except BaseException:
        db.close()
        raise
    return db


def config_hash(config: dict) -> str:
    from fiden.provenance import config_json

    return hashlib.sha256(config_json(config).encode()).hexdigest()[:16]


def candidate_id(config: dict, code: str | None = None) -> str:
    """How a look names its candidate: the config, and the code it ran on when that is part of it."""
    return config_hash(config) if code is None else f"{config_hash(config)}@{code}"


class EvidenceStore:
    """The looks, base results and gate records of one work dir (see the module doc). Safe to use from
    several threads and processes at once."""

    def __init__(self, workdir: str | Path):
        self.workdir = Path(workdir)
        self.path = self.workdir / "cache" / "runs.sqlite"
        self._db: sqlite3.Connection | None = None
        self._lock = threading.RLock()

    # -- connection -----------------------------------------------------------------------------
    def _conn(self) -> sqlite3.Connection:
        if self._db is None:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self._db = open_db(self.path, isolation_level=None)
            try:
                with guard(self.path), self._write() as tx:  # one by one: executescript commits midway
                    for stmt in filter(None, (s.strip() for s in _TABLES.split(";"))):
                        tx.execute(stmt)
                    tx.execute("INSERT OR IGNORE INTO meta VALUES ('schema', ?)", (str(SCHEMA),))
                with guard(self.path):
                    self._migrate()
            except BaseException:
                self._db.close()
                self._db = None  # not set up: the next use tries again
                raise
        return self._db

    @contextlib.contextmanager
    def _write(self) -> Iterator[sqlite3.Connection]:
        """One write transaction, taken before reading what it decides on (no lost updates)."""
        with self._lock, guard(self.path):
            db = self._db if self._db is not None else self._conn()
            db.execute("BEGIN IMMEDIATE")
            try:
                yield db
            except BaseException:
                with contextlib.suppress(sqlite3.Error):  # a damaged file may refuse the rollback too
                    db.execute("ROLLBACK")
                raise
            db.execute("COMMIT")

    def _read(self, sql: str, args: tuple = ()) -> list[tuple]:
        if self._db is None and not self.path.exists() and not self._legacy_files(ledgers_only=True):
            return []  # nothing recorded yet: don't create a store just to read it
        with self._lock, guard(self.path):
            return self._conn().execute(sql, args).fetchall()

    def close(self) -> None:
        with self._lock:
            if self._db is not None:
                self._db.close()
                self._db = None

    # -- looks ----------------------------------------------------------------------------------
    def record_look(
        self,
        fingerprint: str,
        candidate: str,
        run_keys: list[str],
        *,
        fresh: int = 0,
        source: str = "gate",
        look: int | None = None,
        detail: dict | None = None,
    ) -> int | None:
        """Record what a candidate's test runs showed. `run_keys` are its runs on this test set's cases
        (made now or read from the cache) and `fresh` how many of them were made now. Returns the
        look they count toward: `look` when given (a later step of the same look, or a continuation),
        else a new look when any run is fresh or uncounted, else None (all of it was seen before)."""
        keys = sorted(set(run_keys))
        with self._write() as db:
            known = set()
            for i in range(0, len(keys), 500):
                part = keys[i : i + 500]
                rows = db.execute(
                    f"SELECT run_key FROM look_runs WHERE fingerprint = ? AND run_key IN ({','.join('?' * len(part))})",  # noqa: S608 - only ? placeholders and fixed SQL are interpolated
                    (fingerprint, *part),
                ).fetchall()
                known.update(r[0] for r in rows)
            new = [k for k in keys if k not in known]
            if look is None:
                if not fresh and not new:
                    return None
                cur = db.execute(
                    "INSERT INTO looks (fingerprint, candidate, source, at, detail) VALUES (?, ?, ?, ?, ?)",
                    (fingerprint, candidate, source, time.time(), json.dumps(detail or {}, default=str)),
                )
                look = int(cur.lastrowid)
            db.executemany(
                "INSERT OR IGNORE INTO look_runs VALUES (?, ?, ?)", [(fingerprint, k, look) for k in new]
            )
        return look

    def record(self, test_fingerprint: str, config: dict, code: str | None = None) -> int:
        """Record a look by `config` (on `code`) without its runs: counted once per candidate. Returns
        how many looks this test set has had."""
        with self._write() as db:
            db.execute(
                "INSERT OR IGNORE INTO looks (fingerprint, candidate, source, at, detail) VALUES (?, ?, 'record', ?, '{}')",
                (test_fingerprint, candidate_id(config, code), time.time()),
            )
            return db.execute(
                "SELECT COUNT(*) FROM looks WHERE fingerprint = ?", (test_fingerprint,)
            ).fetchone()[0]

    def uses(self, test_fingerprint: str) -> int:
        """How many looks this test set has had."""
        rows = self._read("SELECT COUNT(*) FROM looks WHERE fingerprint = ?", (test_fingerprint,))
        return rows[0][0] if rows else 0

    def looks(self, test_fingerprint: str | None = None) -> list[dict]:
        """Every look (at one test set, or all), oldest first, with how many runs each counted."""
        where, args = ("WHERE l.fingerprint = ?", (test_fingerprint,)) if test_fingerprint else ("", ())
        rows = self._read(
            "SELECT l.id, l.fingerprint, l.candidate, l.source, l.at, l.detail, "  # noqa: S608 - only ? placeholders and fixed SQL are interpolated
            "(SELECT COUNT(*) FROM look_runs r WHERE r.look = l.id) "
            f"FROM looks l {where} ORDER BY l.id",
            args,
        )
        return [
            {"id": i, "fingerprint": fp, "candidate": c, "source": s, "at": at, "detail": json.loads(d or "{}"),
             "runs": n}
            for i, fp, c, s, at, d, n in rows
        ]  # fmt: skip

    # -- the base config's test results ---------------------------------------------------------
    def save_base(
        self,
        test_fingerprint: str,
        base_config: dict,
        scores: dict[str, float],
        code_version: str | None = None,
    ) -> None:
        """Keep the base config's per-case test scores (mean over trials) from a gate, keyed on the
        test set and the base config: a different base config makes them stale. Only the base
        config's outcomes are kept, never a candidate's."""
        with self._write() as db:
            db.execute(
                "INSERT OR REPLACE INTO base_results VALUES (?, ?, ?, ?, ?)",
                (test_fingerprint, config_hash(base_config), time.time(), json.dumps(dict(sorted(scores.items()))),
                 code_version),
            )  # fmt: skip

    def base_results(self, test_fingerprint: str | None = None, base_config: dict | None = None) -> dict:
        """Everything saved ({"fingerprint:base": record}), or (with both arguments) the record for
        this test set and base config, {} when there is none:
        {"at": unix time, "scores": {case id: score}, "code_version": ...}."""
        if test_fingerprint is not None and base_config is not None:
            rows = self._read(
                "SELECT fingerprint, base, at, scores, code_version FROM base_results WHERE fingerprint = ? AND base = ?",
                (test_fingerprint, config_hash(base_config)),
            )
        else:
            rows = self._read("SELECT fingerprint, base, at, scores, code_version FROM base_results")
        out = {
            f"{fp}:{b}": {"at": at, "scores": json.loads(s), "code_version": cv} for fp, b, at, s, cv in rows
        }
        if test_fingerprint is not None and base_config is not None:
            return next(iter(out.values()), {})
        return out

    # -- gate records ---------------------------------------------------------------------------
    def record_gate(self, record: dict, fingerprint: str | None = None, look: int | None = None) -> None:
        """Keep a gate's history record (by its id: writing it again replaces it)."""
        with self._write() as db:
            db.execute(
                "INSERT OR REPLACE INTO gates VALUES (?, ?, ?, ?, ?, ?, ?)",
                (str(record.get("id")), float(record.get("at") or time.time()), fingerprint,
                 record.get("candidate"), record.get("verdict"), look, json.dumps(record, default=str)),
            )  # fmt: skip

    def gates(self, test_fingerprint: str | None = None) -> list[dict]:
        where, args = ("WHERE fingerprint = ?", (test_fingerprint,)) if test_fingerprint else ("", ())
        rows = self._read(f"SELECT record FROM gates {where} ORDER BY at", args)  # noqa: S608 - only ? placeholders and fixed SQL are interpolated
        return [json.loads(r[0]) for r in rows]

    # -- code versions' files ------------------------------------------------------------------
    def save_manifest(self, code: str, manifest: dict[str, dict[str, str]]) -> None:
        """Keep code version `code`'s files (`fiden.provenance.code_manifest`), once."""
        if self.manifest(code) is not None:
            return
        with self._write() as db:
            db.execute("INSERT OR IGNORE INTO code_manifests VALUES (?, ?, ?)",
                       (code, json.dumps(manifest, sort_keys=True), time.time()))  # fmt: skip

    def manifest(self, code: str) -> dict[str, dict[str, str]] | None:
        rows = self._read("SELECT manifest FROM code_manifests WHERE code = ?", (code,))
        return json.loads(rows[0][0]) if rows else None

    # -- the looks of one gate, and test-set lineage (`fiden.evals.continuation`) ---------------
    @staticmethod
    def _insert_gate_look(db, gate: str, alpha: float, look: dict, ledger_look: int | None) -> bool:
        evidence = look.get("evidence")
        if (
            evidence is not None
            and db.execute(
                "SELECT 1 FROM gate_looks WHERE gate = ? AND evidence = ?", (gate, evidence)
            ).fetchone()
        ):
            return False  # the same runs read again: the same look
        first = db.execute(
            "SELECT alpha FROM gate_looks WHERE gate = ? ORDER BY seq LIMIT 1", (gate,)
        ).fetchone()
        db.execute(
            "INSERT INTO gate_looks (gate, alpha, fingerprint, look, evidence, detail) VALUES (?, ?, ?, ?, ?, ?)",
            (gate, first[0] if first else alpha, look.get("fingerprint"), ledger_look, evidence,
             json.dumps({**look, "ledger_look": ledger_look}, default=str)),
        )  # fmt: skip
        return True

    def record_gate_look(self, gate: str, alpha: float, look: dict, ledger_look: int | None = None) -> bool:
        """Add a look to gate `gate` (the first look fixes its alpha); False when a look with the same
        evidence digest is already recorded."""
        with self._write() as db:
            return self._insert_gate_look(db, gate, alpha, look, ledger_look)

    def gate_looks(self, gate: str) -> tuple[float | None, list[dict]]:
        """(alpha, looks oldest first) of gate `gate`; (None, []) when it has none."""
        rows = self._read("SELECT alpha, detail FROM gate_looks WHERE gate = ? ORDER BY seq", (gate,))
        return (rows[0][0] if rows else None), [json.loads(r[1]) for r in rows]

    def link_testsets(self, child: str, parent: str) -> None:
        with self._write() as db:
            db.execute("INSERT OR REPLACE INTO lineage VALUES (?, ?)", (child, parent))
            row = db.execute("SELECT generation FROM testsets WHERE fingerprint = ?", (parent,)).fetchone()
            if row:  # a version is its parent's generation
                db.execute("UPDATE testsets SET generation = ? WHERE fingerprint = ?", (row[0], child))

    def parents(self) -> dict[str, str]:
        return dict(self._read("SELECT child, parent FROM lineage"))

    # -- test-set generations ------------------------------------------------------------------
    def generation(self, fingerprint: str, ids=None, *, register: bool = True) -> str:
        """The generation of the test set `fingerprint` (see the module doc), registering it with its
        case `ids` when given and not yet known (and `register`: False only reads)."""
        known = dict(self._read("SELECT fingerprint, generation FROM testsets"))
        if fingerprint in known:
            return known[fingerprint]
        lineage = self.parents()
        gen, cur, seen = fingerprint, fingerprint, set()
        while cur in lineage and cur not in seen:  # a test-set version: its root's generation
            seen.add(cur)
            cur = lineage[cur]
            gen = known.get(cur, cur)
            if cur in known:
                break
        if gen == fingerprint and ids:
            mine, best = set(ids), 0.0
            for g, other in self._read("SELECT generation, ids FROM testsets"):
                share = len(mine & set(json.loads(other))) / len(mine)
                if share >= 0.5 and share > best:
                    gen, best = g, share
        if register and ids is not None:
            with self._write() as db:
                db.execute("INSERT OR IGNORE INTO testsets VALUES (?, ?, ?, ?)",
                           (fingerprint, gen, json.dumps(sorted(set(ids))), time.time()))  # fmt: skip
        return gen

    def generation_fingerprints(self, generation: str) -> list[str]:
        rows = self._read("SELECT fingerprint FROM testsets WHERE generation = ?", (generation,))
        return sorted({generation, *(r[0] for r in rows)})

    def uses_generation(self, generation: str) -> int:
        """How many looks the test sets of this generation have had, together."""
        fps = self.generation_fingerprints(generation)
        rows = self._read(
            f"SELECT COUNT(*) FROM looks WHERE fingerprint IN ({','.join('?' * len(fps))})",  # noqa: S608 - only ? placeholders are interpolated
            tuple(fps),
        )
        return rows[0][0] if rows else 0

    def reference(self, generation: str, base_config: dict) -> str | None:
        """The code version the base config was last gated on in this generation, or None."""
        rows = self._read("SELECT code FROM reference_code WHERE generation = ? AND base = ?",
                          (generation, config_hash(base_config)))  # fmt: skip
        return rows[0][0] if rows else None

    def set_reference(
        self, generation: str, base_config: dict, code: str, *, only_if_unset: bool = False
    ) -> None:
        verb = "INSERT OR IGNORE" if only_if_unset else "INSERT OR REPLACE"
        with self._write() as db:
            db.execute(f"{verb} INTO reference_code VALUES (?, ?, ?, ?)",  # noqa: S608 - a fixed verb
                       (generation, config_hash(base_config), code, time.time()))  # fmt: skip

    # -- the split each case was first assigned to (`fiden.evals.cases.split`) -------------------
    def split_records(self, scheme: str) -> dict[str, tuple[str, str]]:
        """case id -> (split, group) as first assigned under `scheme` (salt and fractions)."""
        rows = self._read("SELECT case_id, split, grp FROM split_cases WHERE scheme = ?", (scheme,))
        return {c: (sp, g) for c, sp, g in rows}

    def record_splits(self, scheme: str, assigned: dict[str, tuple[str, str]]) -> None:
        """Keep each case's first assignment; an assignment already kept never changes."""
        if not assigned:
            return
        now = time.time()
        with self._write() as db:
            db.executemany("INSERT OR IGNORE INTO split_cases VALUES (?, ?, ?, ?, ?)",
                           [(scheme, c, sp, g, now) for c, (sp, g) in sorted(assigned.items())])  # fmt: skip

    # -- earlier versions' files ----------------------------------------------------------------
    def _legacy_files(self, ledgers_only: bool = False) -> list[Path]:
        names = ("test_ledger.json", "gate_base.json", "gate_looks.json")
        names += () if ledgers_only else ("history.jsonl",)
        return [p for n in names if (p := self.workdir / n).exists()]

    def _migrate(self) -> None:
        """Import the JSON ledger, base results and gate records of earlier versions, once per version
        of each file (idempotent: importing twice adds nothing)."""
        for path in self._legacy_files():
            try:
                stamp = f"{path.stat().st_mtime_ns}:{path.stat().st_size}"
            except OSError:
                continue
            key = f"migrated:{path.name}"
            done = self._db.execute("SELECT value FROM meta WHERE key = ?", (key,)).fetchone()
            if done and done[0] == stamp:
                continue
            try:
                text = path.read_text()
            except (OSError, UnicodeDecodeError):
                continue
            with self._write() as db:
                if path.name == "test_ledger.json":
                    try:
                        data = json.loads(text)
                    except json.JSONDecodeError:
                        data = {}  # a torn file of an earlier version: what it held is lost either way
                    for fp, seen in data.items() if isinstance(data, dict) else ():
                        for cand in seen if isinstance(seen, list) else ():
                            db.execute(
                                "INSERT OR IGNORE INTO looks (fingerprint, candidate, source, at, detail) "
                                "VALUES (?, ?, 'migrated', ?, '{}')",
                                (fp, str(cand), time.time()),
                            )
                elif path.name == "gate_base.json":
                    try:
                        data = json.loads(text)
                    except json.JSONDecodeError:
                        data = {}
                    for k, rec in data.items() if isinstance(data, dict) else ():
                        fp, _, base = k.partition(":")
                        if base and isinstance(rec, dict):
                            db.execute(
                                "INSERT OR IGNORE INTO base_results VALUES (?, ?, ?, ?, ?)",
                                (fp, base, float(rec.get("at") or 0), json.dumps(rec.get("scores") or {}),
                                 rec.get("code_version")),
                            )  # fmt: skip
                elif path.name == "gate_looks.json":
                    try:
                        data = json.loads(text)
                    except json.JSONDecodeError:
                        data = {}
                    data = data if isinstance(data, dict) else {}
                    for gid, rec in (data.get("gates") or {}).items():
                        if not isinstance(rec, dict):
                            continue
                        for x in rec.get("looks") or []:
                            if isinstance(x, dict):
                                self._insert_gate_look(db, str(gid), float(rec.get("alpha") or 0.05), x, None)
                    for child, parent in (data.get("lineage") or {}).items():
                        db.execute("INSERT OR IGNORE INTO lineage VALUES (?, ?)", (str(child), str(parent)))
                else:  # history.jsonl: its gate records
                    for line in text.splitlines():
                        try:
                            rec = json.loads(line)
                        except json.JSONDecodeError:
                            continue
                        if isinstance(rec, dict) and rec.get("kind") == "gate" and rec.get("id"):
                            db.execute(
                                "INSERT OR IGNORE INTO gates VALUES (?, ?, ?, ?, ?, ?, ?)",
                                (str(rec["id"]), float(rec.get("at") or 0), rec.get("fingerprint"),
                                 rec.get("candidate"), rec.get("verdict"), None, json.dumps(rec, default=str)),
                            )  # fmt: skip
                db.execute("INSERT OR REPLACE INTO meta VALUES (?, ?)", (key, stamp))
