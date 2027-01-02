"""Real state per run: an adapter gives each run its own copy of a system the agent acts on.

The top rung of the fidelity ladder for owned state (a database, a file store): instead of replaying
what production's queries returned, the candidate's queries, recorded or new, run against real data,
and whatever the run writes is thrown away after it. An adapter is two methods:

    class StateAdapter(Protocol):
        name: str
        def begin(self) -> Any: ...          # a fresh copy for one run: a connection, a DSN, a path
        def end(self, handle: Any) -> None:  # discard it (and everything the run wrote)

`fiden.sandbox.Real(adapter, handler)` serves a tool from it: `handler(handle, args)` does what the
tool does, against the copy. A run opens its copy on its first call and closes it when it ends.

Adapters here (none needs a driver installed in fiden: each takes your `connect`):

- `Transaction(connect)`: one transaction per run, rolled back at the end. Any DB-API connection
  (psycopg, psycopg2, sqlite3, mysqlclient). The cheapest isolation; the data is the live database's
  as of now, so a run sees production's current rows, not the recording's.
- `PostgresTemplate(admin_connect, template, dsn)`: a new database per run, `CREATE DATABASE ...
  TEMPLATE snapshot`, dropped after. Pinned data: make `snapshot` once from production (anonymized:
  agents copy query results into prompts and traces) and nothing connects to it.
- `SQLiteCopy(path)`: a copy of a SQLite file per run (the backup API, so a live file copies safely).
- `NeonBranch(project_id)`: a copy-on-write Neon branch per run through Neon's API, deleted after.
  Databricks Lakebase and Aurora branches fit the same two methods."""

from __future__ import annotations

import json
import os
import re
import sqlite3
import tempfile
import urllib.request
import uuid
from collections.abc import Callable
from pathlib import Path
from typing import Any, Protocol, runtime_checkable


@runtime_checkable
class StateAdapter(Protocol):
    name: str

    def begin(self) -> Any: ...

    def end(self, handle: Any) -> None: ...


class Transaction:
    """One transaction per run on a DB-API connection from `connect()`, rolled back when the run ends.
    The connection is put in autocommit mode and the transaction opened explicitly (`BEGIN`), so the
    driver never commits on its own (sqlite3's implicit transactions, psycopg's).

    A handler runs each call in a savepoint of its own (`with savepoint(conn):`, or psycopg's
    `conn.transaction()`) so a failed statement does not abort the rest of the run, and never commits:
    that would end the isolation."""

    def __init__(self, connect: Callable[[], Any], name: str = "db"):
        self.connect, self.name = connect, name

    def begin(self) -> Any:
        conn = self.connect()
        if isinstance(conn, sqlite3.Connection):
            conn.isolation_level = None
        elif hasattr(conn, "autocommit"):
            conn.autocommit = True
        _run(conn, "BEGIN")
        return conn

    def end(self, handle: Any) -> None:
        try:
            _run(handle, "ROLLBACK")
        finally:
            handle.close()

    def describe(self) -> str:
        return "a transaction per run, rolled back"


def _run(conn: Any, sql: str) -> None:
    cur = conn.cursor()
    try:
        cur.execute(sql)
    finally:
        cur.close()


class savepoint:
    """`with savepoint(conn):` a statement's own savepoint inside a run's transaction: rolled back to
    on an error (which then propagates), released otherwise."""

    def __init__(self, conn: Any):
        self.conn, self.name = conn, f"fiden_{uuid.uuid4().hex[:8]}"

    def __enter__(self):
        _run(self.conn, f"SAVEPOINT {self.name}")
        return self.conn

    def __exit__(self, exc_type, exc, tb):
        if exc_type:
            _run(self.conn, f"ROLLBACK TO SAVEPOINT {self.name}")
        _run(self.conn, f"RELEASE SAVEPOINT {self.name}")
        return False


_IDENT = re.compile(r"^[A-Za-z_][A-Za-z0-9_]{0,62}$")


def _ident(name: str) -> str:
    if not _IDENT.match(name):
        raise ValueError(f"not a plain database name: {name!r}")
    return f'"{name}"'


class PostgresTemplate:
    """A new database per run, copied from `template` (`CREATE DATABASE ... TEMPLATE`), dropped after.
    `admin_connect()` is an autocommit connection allowed to create databases; `dsn(name)` the
    connection string of a database by name (what the handler gets). The template must have no other
    connections while a copy is made: use a snapshot nothing else opens."""

    def __init__(self, admin_connect: Callable[[], Any], template: str, dsn: Callable[[str], str],
                 name: str = "db", prefix: str = "fiden_sb_"):  # fmt: skip
        _ident(template)
        _ident(prefix + "x" * 16)
        self.admin_connect, self.template, self.dsn, self.name, self.prefix = (
            admin_connect,
            template,
            dsn,
            name,
            prefix,
        )

    def _admin(self, sql: str) -> None:
        conn = self.admin_connect()
        try:
            if hasattr(conn, "autocommit"):
                conn.autocommit = True
            cur = conn.cursor()
            cur.execute(sql)
            cur.close()
        finally:
            conn.close()

    def begin(self) -> str:
        db = f"{self.prefix}{uuid.uuid4().hex[:16]}"
        self._admin(f"CREATE DATABASE {_ident(db)} TEMPLATE {_ident(self.template)}")
        return self.dsn(db)

    def end(self, handle: str) -> None:
        db = _database_of(handle)
        if db and db.startswith(self.prefix):
            self._admin(f"DROP DATABASE IF EXISTS {_ident(db)} WITH (FORCE)")

    def describe(self) -> str:
        return f"a copy of database {self.template} per run, dropped after"


def _database_of(dsn: str) -> str | None:
    m = re.search(r"(?:dbname=)([A-Za-z0-9_]+)", dsn) or re.search(r"/([A-Za-z0-9_]+)(?:\?|$)", dsn)
    return m.group(1) if m else None


class SQLiteCopy:
    """A copy of the SQLite file at `path` per run (made with the backup API), deleted after. The
    handler gets the copy's path."""

    def __init__(self, path: str | Path, name: str = "db"):
        self.path, self.name = Path(path), name

    def begin(self) -> str:
        fd, copy = tempfile.mkstemp(prefix="fiden_sb_", suffix=".sqlite")
        os.close(fd)
        src = sqlite3.connect(self.path)
        dst = sqlite3.connect(copy)
        try:
            src.backup(dst)
        finally:
            src.close()
            dst.close()
        return copy

    def end(self, handle: str) -> None:
        Path(handle).unlink(missing_ok=True)

    def describe(self) -> str:
        return f"a copy of {self.path.name} per run, deleted after"


class NeonBranch:
    """A copy-on-write Neon branch per run, with a read-write endpoint; deleted after. The handler gets
    the branch's connection string. `api_key` defaults to $NEON_API_KEY; `parent` is the branch to
    copy (default: the project's default branch). `request(method, url, body) -> dict` is the HTTP
    call (replaceable in tests)."""

    API = "https://console.neon.tech/api/v2"

    def __init__(self, project_id: str, *, parent: str | None = None, api_key: str | None = None,
                 database: str | None = None, role: str | None = None, name: str = "db",
                 request: Callable[[str, str, dict | None], dict] | None = None):  # fmt: skip
        self.project_id, self.parent, self.name = project_id, parent, name
        self.database, self.role = database, role
        self._key = api_key
        self._request = request or self._http

    def _http(self, method: str, url: str, body: dict | None) -> dict:
        key = self._key or os.environ.get("NEON_API_KEY")
        if not key:
            raise RuntimeError("NeonBranch needs an API key: pass api_key= or set NEON_API_KEY")
        data = json.dumps(body).encode() if body is not None else None
        req = urllib.request.Request(url, data=data, method=method, headers={  # noqa: S310 - the Neon API's https URL
            "Authorization": f"Bearer {key}", "Accept": "application/json", "Content-Type": "application/json"})  # fmt: skip
        with urllib.request.urlopen(req, timeout=60) as resp:  # noqa: S310 - the Neon API's https URL
            raw = resp.read()
        return json.loads(raw) if raw else {}

    def begin(self) -> dict:
        body: dict[str, Any] = {"branch": {"name": f"fiden-sb-{uuid.uuid4().hex[:12]}"},
                                "endpoints": [{"type": "read_write"}]}  # fmt: skip
        if self.parent:
            body["branch"]["parent_id"] = self.parent
        out = self._request("POST", f"{self.API}/projects/{self.project_id}/branches", body)
        branch = (out.get("branch") or {}).get("id")
        uris = [u.get("connection_uri") for u in out.get("connection_uris") or [] if u.get("connection_uri")]
        if not branch or not uris:
            raise RuntimeError("Neon did not return a branch with a connection string")
        return {"branch": branch, "dsn": uris[0]}

    def end(self, handle: dict) -> None:
        self._request("DELETE", f"{self.API}/projects/{self.project_id}/branches/{handle['branch']}", None)

    def describe(self) -> str:
        return "a Neon branch per run, deleted after"


def describe(adapter: Any) -> str:
    fn = getattr(adapter, "describe", None)
    return fn() if callable(fn) else type(adapter).__name__


__all__ = [
    "NeonBranch",
    "PostgresTemplate",
    "SQLiteCopy",
    "StateAdapter",
    "Transaction",
    "describe",
    "savepoint",
]
