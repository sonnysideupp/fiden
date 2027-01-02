"""Where a coding agent could read held-out answers: the repository, fiden's work dirs, and the
agents' own transcripts.

Sealing moves the held-out cases out of the repository, but copies of their expected outcomes turn
up elsewhere: a gate's report, a cached run, the sandbox's production runs, and, most easily
forgotten, the transcripts coding agents keep of every session (a session that once read
`fiden/tests.jsonl` holds its lines verbatim, and the agent can read its own history). This module
finds them and says what to deny.

- `needles(cases)`: what to look for: every string of 6 characters or more in a case's `expected`,
  as written and as JSON (escaped once and twice: a tool result inside a transcript line) and HTML
  (a report) would store it.
- `scan(roots, needles)`: every file under the roots, streamed in chunks (no size limit), SQLite
  files row by row (a long value is split across pages on disk) and gzip files decompressed. It
  reports what it read (files, bytes) and what it could not, never skipping silently.
- `agent_places(root)`: the transcript stores of Claude Code (`~/.claude/projects/<root>*`), Codex
  (`~/.codex/sessions`, the sessions whose cwd is in the repository, and `~/.codex/history.jsonl`),
  Cursor (its workspace storage for this folder and its global chat store) and OpenCode
  (`~/.local/share/opencode`) that exist on this machine.
- `deny_rules(paths)`: Claude Code `permissions.deny` rules for them (`Read(//abs/**)`,
  `Read(~/x/**)`: a single leading slash anchors at the project, not the filesystem root)."""

from __future__ import annotations

import gzip
import json
import os
import re
import sqlite3
import sys
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass, field
from pathlib import Path

from fiden.text import html_text

MIN_NEEDLE = 6
CHUNK = 8 << 20
SKIP_DIRS = {".git", ".venv", "venv", "node_modules", "__pycache__", ".mypy_cache", ".ruff_cache",
             ".pytest_cache"}  # fmt: skip
_SQLITE = b"SQLite format 3\x00"
_GZIP = b"\x1f\x8b"


def needles(cases) -> list[bytes]:
    """The byte strings whose presence in a file means it holds an expected outcome of `cases`."""
    found: set[str] = set()

    def walk(v) -> None:
        if isinstance(v, str) and len(v.strip()) >= MIN_NEEDLE:
            found.add(v.strip())
        elif isinstance(v, dict):
            for x in v.values():
                walk(x)
        elif isinstance(v, list | tuple):
            for x in v:
                walk(x)

    for c in cases:
        walk(c.expected)
    out: set[bytes] = set()
    for s in found:
        once = json.dumps(s)[1:-1]
        for form in (
            s,
            once,
            json.dumps(s, ensure_ascii=False)[1:-1],
            json.dumps(once)[1:-1],
            html_text(s),
        ):
            out.add(form.encode())
    return sorted(out, key=len)


def _chunks(path: Path) -> Iterator[bytes]:
    """The file's content, in chunks: SQLite files as the text and blobs of every row, gzip files
    decompressed, anything else as bytes."""
    with open(path, "rb") as f:
        head = f.read(16)
    if head == _SQLITE:
        try:
            yield from _sqlite_values(path)
            return
        except sqlite3.Error:
            pass  # not readable as a database (locked, damaged): its raw bytes below
    opener = gzip.open if head[:2] == _GZIP else open
    try:
        with opener(path, "rb") as f:
            while block := f.read(CHUNK):
                yield block
    except (OSError, EOFError):
        if opener is open:
            raise
        with open(path, "rb") as f:  # not really gzip: the raw bytes
            while block := f.read(CHUNK):
                yield block


def _sqlite_values(path: Path) -> Iterator[bytes]:
    con = sqlite3.connect(f"file:{path}?mode=ro&immutable=1", uri=True, timeout=5)
    try:
        tables = [r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type = 'table'")]
        for t in tables:
            quoted = '"' + t.replace('"', '""') + '"'
            for row in con.execute(f"SELECT * FROM {quoted}"):  # noqa: S608 - a quoted table name
                for v in row:
                    if isinstance(v, str):
                        yield v.encode()
                    elif isinstance(v, bytes):
                        yield v
    finally:
        con.close()


def holds(path: Path, needles: Sequence[bytes]) -> tuple[bool, int]:
    """(whether the file holds any needle, bytes read). Chunks overlap by the longest needle, so a
    needle split across two chunks is still found. Raises OSError when it cannot be read."""
    keep = max((len(n) for n in needles), default=1) - 1
    tail, read = b"", 0
    for block in _chunks(path):
        read += len(block)
        data = tail + block
        if any(n in data for n in needles):
            return True, read
        tail = data[-keep:] if keep else b""
    return False, read


@dataclass
class Scan:
    roots: list[str] = field(default_factory=list)
    files: int = 0
    bytes: int = 0
    hits: list[str] = field(default_factory=list)
    unreadable: list[str] = field(default_factory=list)

    def summary(self) -> str:
        out = f"read {self.files:,} files ({self.bytes / 1e6:,.1f} MB)"
        if self.unreadable:
            out += f"; {len(self.unreadable)} could not be read ({', '.join(self.unreadable[:3])})"
        return out

    def add(self, other: Scan) -> None:
        self.roots += other.roots
        self.files += other.files
        self.bytes += other.bytes
        self.hits += other.hits
        self.unreadable += other.unreadable


def _files(root: Path, skip: set[Path]) -> Iterator[Path]:
    if root.is_file():
        yield root
        return
    for dirpath, dirnames, filenames in os.walk(root):
        here = Path(dirpath)
        dirnames[:] = sorted(d for d in dirnames if d not in SKIP_DIRS and (here / d).resolve() not in skip)
        for name in sorted(filenames):
            yield here / name


def scan(roots: Iterable[Path], needles: Sequence[bytes], skip: Iterable[Path] = (),
         relative_to: Path | None = None) -> Scan:  # fmt: skip
    """Every file under `roots` (files or directories; symlinks not followed, `skip` left out) that
    holds a needle. Paths under `relative_to` are reported relative to it."""
    out = Scan()
    skipped = {Path(p).resolve() for p in skip}
    if not needles:
        return out
    for root in roots:
        root = Path(root)
        if not root.exists() or root.resolve() in skipped:
            continue
        out.roots.append(str(root))
        for f in _files(root, skipped):
            if f.is_symlink() or not f.is_file():
                continue
            shown = (
                str(f.relative_to(relative_to))
                if relative_to is not None and f.is_relative_to(relative_to)
                else str(f)
            )
            try:
                hit, n = holds(f, needles)
            except OSError:
                out.unreadable.append(shown)
                continue
            out.files += 1
            out.bytes += n
            if hit:
                out.hits.append(shown)
    out.hits.sort()
    return out


# -- coding agents' transcripts ---------------------------------------------------------------------
@dataclass
class Place:
    agent: str  # Claude Code, Codex, Cursor, OpenCode
    deny: list[Path]  # what to deny the agent reading
    scan: list[Path]  # what holds this repository's sessions (a subset of `deny`, or all of it)


def claude_code_key(root: Path) -> str:
    """The directory name Claude Code keeps a project's transcripts under: its path, every character
    that is not a letter or digit replaced by '-'."""
    return re.sub(r"[^A-Za-z0-9]", "-", str(root))


def _codex_sessions(sessions: Path, root: Path) -> list[Path]:
    out = []
    for f in sorted(sessions.rglob("*.jsonl")):
        try:
            with open(f, "rb") as fh:
                first = json.loads(fh.readline() or b"{}")
        except (OSError, ValueError):
            out.append(f)  # unreadable header: scan it rather than assume it is another repo's
            continue
        cwd = ((first.get("payload") or {}) if isinstance(first, dict) else {}).get("cwd")
        if not cwd or Path(cwd).resolve().is_relative_to(root):
            out.append(f)
    return out


def _cursor_user() -> Path:
    if sys.platform == "darwin":
        return Path.home() / "Library" / "Application Support" / "Cursor" / "User"
    if sys.platform.startswith("win"):
        return Path(os.environ.get("APPDATA", Path.home() / "AppData" / "Roaming")) / "Cursor" / "User"
    return Path(os.environ.get("XDG_CONFIG_HOME", Path.home() / ".config")) / "Cursor" / "User"


def _cursor_workspaces(storage: Path, root: Path) -> list[Path]:
    out = []
    for ws in sorted(storage.glob("*/workspace.json")):
        try:
            folder = json.loads(ws.read_text()).get("folder") or ""
        except (OSError, ValueError):
            continue
        path = Path(re.sub(r"^file://", "", folder).replace("%20", " "))
        if folder and path.resolve().is_relative_to(root):
            out.append(ws.parent)
    return out


def agent_places(root: Path) -> list[Place]:
    """The coding agents' transcript stores on this machine, and which of their files are this
    repository's sessions (see the module doc)."""
    root = Path(root).resolve()
    home = Path.home()
    out: list[Place] = []
    projects = home / ".claude" / "projects"
    if projects.is_dir():
        key = claude_code_key(root)
        mine = [d for d in sorted(projects.iterdir()) if d.is_dir() and d.name.startswith(key)]
        out.append(Place("Claude Code", [projects], mine))
    codex = home / ".codex"
    if codex.is_dir():
        sessions, hist = codex / "sessions", codex / "history.jsonl"
        mine = (_codex_sessions(sessions, root) if sessions.is_dir() else []) + (
            [hist] if hist.exists() else []
        )
        out.append(Place("Codex", [p for p in (sessions, hist) if p.exists()], mine))
    user = _cursor_user()
    if user.is_dir():
        ws, glob_ = user / "workspaceStorage", user / "globalStorage"
        mine = (_cursor_workspaces(ws, root) if ws.is_dir() else []) + ([glob_] if glob_.is_dir() else [])
        out.append(Place("Cursor", [p for p in (ws, glob_) if p.exists()], mine))
    opencode = Path(os.environ.get("XDG_DATA_HOME", home / ".local" / "share")) / "opencode"
    if opencode.is_dir():
        out.append(Place("OpenCode", [opencode], [opencode]))
    return out


def deny_rule(path: Path) -> str:
    """A Claude Code `permissions.deny` rule for reading `path` (a directory: everything under it).
    `~/` under the home directory (portable across machines), else `//` (absolute): a single leading
    slash would anchor at the project directory and match nothing."""
    path = Path(path)
    home = Path.home()
    glob_ = "/**" if path.is_dir() or not path.suffix else ""
    if path.is_relative_to(home):
        return f"Read(~/{path.relative_to(home).as_posix()}{glob_})"
    return f"Read(/{path.as_posix()}{glob_})"


def deny_rules(paths: Iterable[Path]) -> list[str]:
    return list(dict.fromkeys(deny_rule(p) for p in paths))


__all__ = [
    "Place",
    "Scan",
    "agent_places",
    "claude_code_key",
    "deny_rule",
    "deny_rules",
    "holds",
    "needles",
    "scan",
]
