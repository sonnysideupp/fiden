"""Environment state: snapshot it when a run starts, diff it when the run ends, restore it on replay.

Tools that change things (cancel an order, write a row, send a message) can't be replayed from a
recording of their return values: the recording says what the tool returned, not what it did. So
for an agent with such tools, replay works differently:

1. When a traced run starts, `fd.track_state(adapter)` snapshots the state the agent acts on (an
   in-memory dict, a SQLite database, or anything with snapshot/restore hooks). The snapshot goes to a
   content-addressed `SnapshotStore`; the trace keeps its hash.
2. When the run ends, the state is snapshotted again and the *diff* (what the agent changed) is stored
   in the trace, where a scorer can check it against the expected end state.
3. On replay, a cassette built from the trace carries the starting snapshot. `track_state` restores
   it instead of taking a new one, and the side-effecting tools run live against that restored state.
   Their effects are then real (and checkable), not replayed guesses, while LLM calls and read-only
   external calls can still come from the recording.

Adapters: `DictState` (an in-memory mapping, e.g. a mock database), `SQLiteState` (a sqlite3
connection, restored in place so every connection sees it), or any object with `name`, `snapshot()`
and `restore(snapshot)` (and optionally `diff(before, after)`). Snapshots must be JSON-serializable."""

from __future__ import annotations

import base64
import copy
import gzip
import hashlib
import json
import sqlite3
from pathlib import Path
from typing import Any, Protocol

MAX_CHANGES = 500  # changes stored per run; the count is always exact


class StateAdapter(Protocol):
    name: str

    def snapshot(self) -> Any: ...

    def restore(self, snapshot: Any) -> None: ...


def snapshot_hash(snapshot: Any) -> str:
    body = json.dumps(snapshot, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(body.encode()).hexdigest()[:24]


class SnapshotStore:
    """Content-addressed snapshot files (gzipped JSON), so a 3 MB starting state shared by a thousand
    runs is stored once."""

    def __init__(self, root: str | Path):
        self.root = Path(root)

    def _path(self, key: str) -> Path:
        return self.root / f"{key}.json.gz"

    def put(self, snapshot: Any) -> str:
        key = snapshot_hash(snapshot)
        path = self._path(key)
        if not path.exists():
            self.root.mkdir(parents=True, exist_ok=True)
            tmp = path.with_suffix(".tmp")
            tmp.write_bytes(gzip.compress(json.dumps(snapshot, default=str).encode(), mtime=0))
            tmp.replace(path)
        return key

    def get(self, key: str) -> Any:
        return json.loads(gzip.decompress(self._path(key).read_bytes()))

    def __contains__(self, key: str) -> bool:
        return self._path(key).exists()


# -- diffs -------------------------------------------------------------------------------------------
def _esc(key: Any) -> str:
    return str(key).replace("~", "~0").replace("/", "~1")  # JSON Pointer escaping


def diff(before: Any, after: Any, path: str = "") -> list[dict]:
    """What changed between two JSON-like values, as JSON-Pointer paths:
    `{"op": "add" | "remove" | "change", "path": "/orders/#W1/status", "before": ..., "after": ...}`.
    Dicts are compared key by key and lists index by index; anything else by value."""
    if isinstance(before, dict) and isinstance(after, dict):
        out: list[dict] = []
        for k in before:
            p = f"{path}/{_esc(k)}"
            if k not in after:
                out.append({"op": "remove", "path": p, "before": before[k]})
            else:
                out.extend(diff(before[k], after[k], p))
        out.extend(
            {"op": "add", "path": f"{path}/{_esc(k)}", "after": after[k]} for k in after if k not in before
        )
        return out
    if isinstance(before, list) and isinstance(after, list):
        out = []
        for i in range(max(len(before), len(after))):
            p = f"{path}/{i}"
            if i >= len(after):
                out.append({"op": "remove", "path": p, "before": before[i]})
            elif i >= len(before):
                out.append({"op": "add", "path": p, "after": after[i]})
            else:
                out.extend(diff(before[i], after[i], p))
        return out
    if before == after and type(before) is type(after):
        return []
    return [{"op": "change", "path": path or "/", "before": before, "after": after}]


def pointer_get(value: Any, path: str) -> Any:
    """The value at a JSON Pointer path; KeyError if absent."""
    if path in ("", "/"):
        return value
    for raw in path.lstrip("/").split("/"):
        part = raw.replace("~1", "/").replace("~0", "~")
        if isinstance(value, list):
            value = value[int(part)]
        elif isinstance(value, dict):
            value = value[part]
        else:
            raise KeyError(path)
    return value


# -- adapters ----------------------------------------------------------------------------------------
class DictState:
    """An in-memory JSON-like state: `obj.attr` (replaced on restore) or a mutable mapping `obj`
    (updated in place on restore, so existing references see the restored contents)."""

    def __init__(self, obj: Any, attr: str | None = None, name: str = "state"):
        self.obj, self.attr, self.name = obj, attr, name

    def _get(self) -> Any:
        return getattr(self.obj, self.attr) if self.attr else self.obj

    def snapshot(self) -> Any:
        return json.loads(json.dumps(self._get(), default=str))

    def restore(self, snapshot: Any) -> None:
        value = copy.deepcopy(snapshot)
        if self.attr:
            setattr(self.obj, self.attr, value)
        else:
            self.obj.clear()
            self.obj.update(value)


class SQLiteState:
    """A sqlite3 database. Restore writes the snapshot back through the backup API, so it lands in
    the database itself (file or memory) and every connection to it sees the restored rows. Diffs
    are per row, keyed by primary key (or the whole row when a table has none)."""

    def __init__(self, conn: sqlite3.Connection, name: str = "db"):
        self.conn, self.name = conn, name

    def snapshot(self) -> str:
        return base64.b64encode(self.conn.serialize()).decode()

    def restore(self, snapshot: str) -> None:
        src = _open(snapshot)
        try:
            src.backup(self.conn)
        finally:
            src.close()

    def diff(self, before: str, after: str) -> list[dict]:
        a, b = _open(before), _open(after)
        try:
            ra, rb = _rows(a), _rows(b)
        finally:
            a.close()
            b.close()
        out: list[dict] = []
        for table in sorted(set(ra) | set(rb)):
            old, new = ra.get(table, {}), rb.get(table, {})
            for key in old:
                p = f"/{_esc(table)}/{_esc(key)}"
                if key not in new:
                    out.append({"op": "remove", "path": p, "before": old[key]})
                elif old[key] != new[key]:
                    out.extend(diff(old[key], new[key], p))
            out.extend(
                {"op": "add", "path": f"/{_esc(table)}/{_esc(k)}", "after": new[k]}
                for k in new
                if k not in old
            )
        return out


def _open(snapshot: str) -> sqlite3.Connection:
    conn = sqlite3.connect(":memory:")
    conn.deserialize(base64.b64decode(snapshot))
    return conn


def _rows(conn: sqlite3.Connection) -> dict[str, dict[str, dict]]:
    tables = [
        r[0]
        for r in conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'"
        )
    ]
    out: dict[str, dict[str, dict]] = {}
    for t in tables:
        info = conn.execute(f'PRAGMA table_info("{t}")').fetchall()
        cols = [c[1] for c in info]
        pk = [c[1] for c in sorted(info, key=lambda c: c[5]) if c[5]]
        rows: dict[str, dict] = {}
        for r in conn.execute(f'SELECT * FROM "{t.replace(chr(34), chr(34) * 2)}"'):  # noqa: S608 - a table name from sqlite_master, quoted as an identifier
            row = dict(zip(cols, r, strict=True))
            row = {k: (base64.b64encode(v).decode() if isinstance(v, bytes) else v) for k, v in row.items()}
            key = ",".join(str(row[c]) for c in pk) if pk else json.dumps(row, sort_keys=True, default=str)
            while key in rows:  # duplicate rows in a table without a primary key
                key += "+"
            rows[key] = row
        out[t] = rows
    return out


def changes(adapter: Any, before: Any, after: Any) -> list[dict]:
    fn = getattr(adapter, "diff", None)
    return fn(before, after) if fn is not None else diff(before, after)
