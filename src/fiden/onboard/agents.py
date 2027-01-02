"""`fiden setup`: fiden's skills and MCP server for the coding agents a developer uses.

Claude Code, Codex, Cursor and OpenCode each read Agent Skills (a folder with a SKILL.md) and MCP
servers from their own files. This module writes fiden's into them, for this project (the default:
files a team can commit) or for every project (`--global`), and takes them out again (`--uninstall`).

What it holds to:

- **Merge, never clobber.** A config file is parsed, fiden's one entry is added or updated, and
  everything else is written back as it was (JSON keeps its key order; TOML is edited as text, one
  table, and the result must parse to the same document plus fiden's entry). A file fiden cannot
  edit safely (JSONC with comments, a TOML layout it does not recognise, a file that does not parse)
  is left alone, and the snippet to add by hand is printed instead.
- **Only fiden's own.** An MCP entry is fiden's when it runs `fiden mcp`; a skill folder is fiden's
  when it carries the marker file fiden writes. Anything else named `fiden` is reported, not
  replaced (`--force` replaces it). A skill the user edited is kept too.
- **Backed up, atomic, idempotent.** A file is backed up under `.fiden/backups/` (or
  `~/.fiden/backups/` for `--global`) before its first change in a run, written through a temporary
  file, and not touched at all when nothing changes. Running setup again reports "unchanged".

Each target's paths and formats follow its documentation (as of January 2027):
- Claude Code: https://code.claude.com/docs/en/mcp, https://code.claude.com/docs/en/skills
- Codex: https://learn.chatgpt.com/docs/extend/mcp, https://learn.chatgpt.com/docs/build-skills
- Cursor: https://cursor.com/docs (MCP; Agent Skills)
- OpenCode: https://opencode.ai/docs/mcp-servers/, /docs/skills/, /docs/commands/
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import tomllib
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from importlib.resources import files
from pathlib import Path
from typing import Any

from fiden import __version__

SERVER = "fiden"  # the MCP server's name in every config
SKILLS = ("fiden-instrument", "fiden-setup", "fiden")  # in the order a new user meets them
MARKER = ".fiden-skill"  # in each skill folder fiden wrote: its version and the files' hash
COMMAND_MARK = "<!-- written by fiden setup -->"  # in each OpenCode command file fiden wrote


# -- where fiden's skills are -------------------------------------------------------------------------


def skills_source() -> Path:
    """The skills shipped with this fiden: in the wheel (`fiden/_skills`), else the repository's
    `skills/` (a source checkout or an editable install)."""
    packaged = files("fiden").joinpath("_skills")
    if packaged.is_dir():
        return Path(str(packaged))
    repo = Path(__file__).resolve().parents[3] / "skills"
    if repo.is_dir():
        return repo
    raise FileNotFoundError("fiden's skills are missing from this installation: reinstall fiden")


def skill_files(name: str) -> dict[str, bytes]:
    root = skills_source() / name
    return {
        str(p.relative_to(root)): p.read_bytes()
        for p in sorted(root.rglob("*"))
        if p.is_file() and "__pycache__" not in p.parts
    }


def _digest(contents: Mapping[str, bytes]) -> str:
    h = hashlib.sha256()
    for rel in sorted(contents):
        h.update(rel.encode() + b"\0" + contents[rel] + b"\0")
    return h.hexdigest()


# -- results ------------------------------------------------------------------------------------------


@dataclass
class Change:
    agent: str
    what: str  # "skill", "mcp", "command", "deny"
    path: Path
    status: str  # added, updated, unchanged, removed, absent, kept, manual, failed
    note: str = ""
    snippet: str = ""  # for "manual": what to add by hand


@dataclass
class Env:
    """Where setup looks and writes: the project, the home directory, the environment, PATH."""

    root: Path
    home: Path
    environ: Mapping[str, str] = field(default_factory=lambda: dict(os.environ))
    which: Callable[[str], str | None] = shutil.which
    run: Callable[..., subprocess.CompletedProcess] = subprocess.run
    stamp: str = field(default_factory=lambda: time.strftime("%Y%m%d-%H%M%S"))

    @property
    def config_home(self) -> Path:
        xdg = self.environ.get("XDG_CONFIG_HOME")
        return Path(xdg) if xdg else self.home / ".config"

    @property
    def codex_home(self) -> Path:
        c = self.environ.get("CODEX_HOME")
        return Path(c) if c else self.home / ".codex"


# -- files --------------------------------------------------------------------------------------------


class Unsafe(ValueError):
    """A file fiden will not rewrite: the reason, and what to add by hand."""

    def __init__(self, reason: str, snippet: str = ""):
        super().__init__(reason)
        self.snippet = snippet


def _backup(path: Path, base: Path, env: Env, backed: set[Path]) -> Path | None:
    """Copy `path` under `<base>/.fiden/backups/<stamp>/` once per run, before its first change."""
    if not path.exists() or path in backed:
        return None
    try:
        rel = path.resolve().relative_to(base.resolve())
    except ValueError:
        rel = Path(*path.resolve().parts[1:])
    dest = base / ".fiden" / "backups" / env.stamp / rel
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(path, dest)
    backed.add(path)
    return dest


def _write(path: Path, text: str) -> None:
    """Atomically, keeping the file's permissions (a config can hold secrets: never widen them)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    mode = path.stat().st_mode & 0o777 if path.exists() else None
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as f:
            f.write(text)
        if mode is not None:
            os.chmod(tmp, mode)
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def _command_of(entry: Any) -> list[str]:
    """An MCP entry's command line, in any of the four formats."""
    if not isinstance(entry, dict):
        return []
    cmd = entry.get("command")
    argv = list(cmd) if isinstance(cmd, list) else [cmd] if isinstance(cmd, str) else []
    args = entry.get("args")
    if isinstance(args, list):
        argv += args
    return [str(a) for a in argv]


def owned(entry: Any) -> bool:
    """An MCP entry that runs `fiden mcp` (directly, by a path, or through uvx / uv run)."""
    argv = _command_of(entry)
    return len(argv) >= 2 and argv[-1] == "mcp" and re.sub(r"\.exe$", "", Path(argv[-2]).name) == "fiden"


# -- JSON configs (Claude Code, Cursor, OpenCode) -------------------------------------------------------

_COMMENT = re.compile(r'"(?:\\.|[^"\\])*"|(//[^\n]*|/\*.*?\*/)', re.S)
_TRAILING = re.compile(r'"(?:\\.|[^"\\])*"|(,)(\s*[}\]])', re.S)


def _blank_comments(text: str) -> str:
    """`text` with each comment replaced by spaces (newlines kept): JSON, at the same offsets."""
    return _COMMENT.sub(lambda m: re.sub(r"[^\n]", " ", m.group(0)) if m.group(1) else m.group(0), text)


def _loads(text: str) -> Any:
    plain = _TRAILING.sub(lambda m: m.group(2) if m.group(1) else m.group(0), _blank_comments(text))
    return json.loads(plain)


def _parse_json(path: Path, snippet: str) -> tuple[dict, str]:
    """The document (JSON, or JSONC: comments and trailing commas allowed) and its text."""
    if not path.exists():
        return {}, ""
    text = path.read_text(encoding="utf-8")
    if not text.strip():
        return {}, text
    try:
        doc = _loads(text)
    except json.JSONDecodeError as exc:
        raise Unsafe(f"{path.name} is not valid JSON ({exc.msg}, line {exc.lineno})", snippet) from None
    if not isinstance(doc, dict):
        raise Unsafe(f"{path.name} is not a JSON object", snippet)
    return doc, text


def _dig(doc: dict, keys: tuple[str, ...], create: bool) -> dict | None:
    node: Any = doc
    for k in keys:
        if not isinstance(node, dict):
            return None
        if k not in node:
            if not create:
                return None
            node[k] = {}
        node = node[k]
    return node if isinstance(node, dict) else None


# Where each object member is in the text, so an edit touches fiden's member alone and the rest of
# the file (its formatting, comments and key order) stays byte for byte.
@dataclass
class _Obj:
    open: int  # offset of "{"
    close: int  # offset of "}"
    members: dict[str, tuple[int, int, int, Any]]  # key -> (key start, value start, value end, child _Obj)


_WS = re.compile(r"\s*")
_STR = re.compile(r'"(?:\\.|[^"\\])*"')
_ATOM = re.compile(r"-?\d[\d.eE+-]*|true|false|null")


def _scan(t: str, i: int) -> tuple[int, Any]:
    """(end offset of the value at `i`, its _Obj when it is an object) in comment-blanked text."""
    i = _WS.match(t, i).end()  # type: ignore[union-attr]
    c = t[i : i + 1]
    if c == "{":
        obj, j = _Obj(i, -1, {}), i + 1
        while True:
            j = _WS.match(t, j).end()  # type: ignore[union-attr]
            if t[j] == "}":
                obj.close = j
                return j + 1, obj
            m = _STR.match(t, j)
            if m is None:
                raise ValueError(f"expected a key at {j}")
            key = json.loads(m.group(0))
            j = _WS.match(t, m.end()).end()  # type: ignore[union-attr]
            if t[j] != ":":
                raise ValueError(f"expected ':' at {j}")
            vstart = _WS.match(t, j + 1).end()  # type: ignore[union-attr]
            vend, child = _scan(t, vstart)
            obj.members[key] = (m.start(), vstart, vend, child)
            j = _WS.match(t, vend).end()  # type: ignore[union-attr]
            if t[j] == ",":
                j += 1
    if c == "[":
        j = i + 1
        while True:
            j = _WS.match(t, j).end()  # type: ignore[union-attr]
            if t[j] == "]":
                return j + 1, None
            j, _ = _scan(t, j)
            j = _WS.match(t, j).end()  # type: ignore[union-attr]
            if t[j] == ",":
                j += 1
    m = _STR.match(t, i) or _ATOM.match(t, i)
    if m is None:
        raise ValueError(f"unexpected {c!r} at {i}")
    return m.end(), None


def _indent_at(text: str, pos: int) -> str:
    line = text.rfind("\n", 0, pos) + 1
    return re.match(r"[ \t]*", text[line:]).group(0)  # type: ignore[union-attr]


def _member_text(key: str, value: Any, indent: str) -> str:
    body = json.dumps(value, indent=2, ensure_ascii=False).replace("\n", "\n" + indent)
    return f"{json.dumps(key)}: {body}"


def _edit_json(text: str, keys: tuple[str, ...], entry: dict | None) -> str:
    """`text` with fiden's member under `keys` set to `entry` (None: removed), as a minimal edit."""
    t = _blank_comments(text)
    _, obj = _scan(t, 0)
    if not isinstance(obj, _Obj):
        raise ValueError("not an object")
    path = [*keys, SERVER]
    depth = 0
    while (
        depth < len(path) - 1 and path[depth] in obj.members and isinstance(obj.members[path[depth]][3], _Obj)
    ):
        obj = obj.members[path[depth]][3]
        depth += 1
    key = path[depth]
    if entry is None:
        if depth != len(path) - 1 or key not in obj.members:
            return text
        names = list(obj.members)
        k0, _, v1, _ = obj.members[key]
        i = names.index(key)
        if len(names) == 1:
            return text[: obj.open + 1] + text[obj.close :]
        if i > 0:  # from the end of the member before it (its comma) to the end of this one
            return text[: obj.members[names[i - 1]][2]] + text[v1:]
        return text[:k0] + text[obj.members[names[1]][0] :]
    value: Any = entry
    for k in reversed(path[depth + 1 :]):
        value = {k: value}
    if key in obj.members:  # replace the value in place
        _, v0, v1, _ = obj.members[key]
        return (
            text[:v0]
            + json.dumps(value, indent=2, ensure_ascii=False).replace("\n", "\n" + _indent_at(text, v0))
            + text[v1:]
        )
    if obj.members:
        last = list(obj.members.values())[-1]
        indent = _indent_at(text, last[0]) if "\n" in t[obj.open : last[0]] else None
        after = last[2]
        j = _WS.match(t, after).end()  # type: ignore[union-attr]
        trailing = t[j] == ","
        at = j + 1 if trailing else after
        sep = "" if trailing else ","
        if indent is None:  # all on one line: stay on one line
            return text[:at] + f"{sep} " + _member_text(key, value, "").replace("\n", " ") + text[at:]
        return (
            text[:at]
            + f"{sep}\n{indent}"
            + _member_text(key, value, indent)
            + ("," if trailing else "")
            + text[at:]
        )
    outer = _indent_at(text, obj.open)
    indent = outer + "  "
    return (
        text[: obj.open + 1]
        + f"\n{indent}"
        + _member_text(key, value, indent)
        + f"\n{outer}"
        + text[obj.close :]
    )


def json_entry(
    path: Path, keys: tuple[str, ...], entry: dict | None, force: bool = False
) -> tuple[str | None, str]:
    """The text `path` should hold with fiden's entry under `keys` set to `entry` (None: removed),
    or None when nothing changes; and the status word. Only fiden's member is edited: the rest of
    the file (formatting, comments, key order) is kept as it is. Raises Unsafe."""
    snippet = json.dumps(_nest(keys, {SERVER: entry}), indent=2) if entry is not None else ""
    doc, text = _parse_json(path, snippet)
    table = _dig(doc, keys, create=entry is not None)
    if table is None:
        if entry is None:
            return None, "absent"
        raise Unsafe(f"{'.'.join(keys)} in {path.name} is not an object", snippet)
    current = table.get(SERVER)
    if entry is None:
        if current is None:
            return None, "absent"
        if not owned(current) and not force:
            return None, "kept"
        del table[SERVER]
        status = "removed"
    else:
        if current == entry:
            return None, "unchanged"
        if current is not None and not owned(current) and not force:
            return None, "kept"
        table[SERVER] = entry
        status = "updated" if current is not None else "added"
    if not text.strip():
        return json.dumps(doc, indent=2, ensure_ascii=False) + "\n", status
    try:
        new = _edit_json(text, keys, entry)
        ok = _loads(new) == doc
    except (ValueError, IndexError):
        ok = False
    if not ok:
        raise Unsafe(f"{path.name} is laid out in a way fiden does not edit safely", snippet)
    return new, status


def _nest(keys: tuple[str, ...], value: Any) -> Any:
    for k in reversed(keys):
        value = {k: value}
    return value


# -- TOML (Codex) ---------------------------------------------------------------------------------------

_HEADER = re.compile(r"^\s*\[\[?\s*([^\]]+?)\s*\]\]?\s*(#.*)?$")


def _toml_key(name: str) -> str:
    return name if re.fullmatch(r"[A-Za-z0-9_-]+", name) else json.dumps(name)


def _toml_value(v: Any) -> str:
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, int | float):
        return str(v)
    if isinstance(v, list):
        return "[" + ", ".join(_toml_value(x) for x in v) + "]"
    return json.dumps(str(v))  # a TOML basic string is a JSON string for the characters used here


def toml_block(table: str, entry: dict) -> str:
    lines = [f"[{table}]"] + [f"{_toml_key(k)} = {_toml_value(v)}" for k, v in entry.items()]
    return "\n".join(lines) + "\n"


def toml_entry(
    path: Path, table: tuple[str, str], entry: dict | None, force: bool = False
) -> tuple[str | None, str]:
    """As `json_entry`, for `[mcp_servers.fiden]` in a TOML file, edited as text: the table (and its
    sub-tables) is replaced, appended or cut, and nothing else in the file changes."""
    name = ".".join(_toml_key(t) for t in table)
    snippet = toml_block(name, entry) if entry is not None else ""
    text = path.read_text(encoding="utf-8") if path.exists() else ""
    try:
        doc = tomllib.loads(text)
    except tomllib.TOMLDecodeError as exc:
        raise Unsafe(f"{path.name} is not valid TOML ({exc})", snippet) from None
    servers = doc.get(table[0], {})
    current = servers.get(table[1]) if isinstance(servers, dict) else None
    if entry is None and current is None:
        return None, "absent"
    if entry is not None and current == entry:
        return None, "unchanged"
    if current is not None and not owned(current) and not force:
        return None, "kept"
    lines = text.splitlines(keepends=True)
    start = end = None
    for i, line in enumerate(lines):
        m = _HEADER.match(line)
        if not m:
            continue
        key = tuple(k.strip().strip("\"'") for k in m.group(1).split("."))
        if start is None and key[:2] == table:
            start = i
        elif start is not None and key[:2] != table:
            end = i
            break
    if current is not None and start is None:
        raise Unsafe(
            f"{path.name} defines {name} in a form fiden does not edit (inline or dotted keys)", snippet
        )
    if start is not None:
        end = len(lines) if end is None else end
        while end > start + 1 and not lines[end - 1].strip():  # keep the blank lines before the next table
            end -= 1
        before, after = lines[:start], lines[end:]
        block = [toml_block(name, entry)] if entry is not None else []
        if entry is None and before and not before[-1].strip() and (not after or not after[0].strip()):
            before = before[:-1]  # the blank line that separated the table from what came before it
        new = "".join(before + block + after)
        status = "removed" if entry is None else "updated"
    else:
        sep = "" if not text or text.endswith("\n\n") else "\n" if text.endswith("\n") else "\n\n"
        new = text + sep + toml_block(name, entry or {})
        status = "added"
    # the edit must change fiden's table and nothing else
    try:
        check = tomllib.loads(new)
    except tomllib.TOMLDecodeError as exc:  # pragma: no cover - the block is generated
        raise Unsafe(f"editing {path.name} would break it ({exc})", snippet) from None
    want = json.loads(json.dumps(doc))
    if entry is None:
        del want[table[0]][table[1]]
        if not want[table[0]] and table[0] not in check:
            del want[table[0]]
    else:
        want.setdefault(table[0], {})[table[1]] = entry
    if json.loads(json.dumps(check)) != want:
        raise Unsafe(f"{path.name} is laid out in a way fiden does not edit safely", snippet)
    return new, status


# -- the agents -----------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Agent:
    name: str
    title: str
    binaries: tuple[str, ...]
    home_dirs: tuple[str, ...]  # relative to HOME (or ~/.config for OpenCode)
    project_marks: tuple[str, ...]
    invoke: str  # how a user starts a skill: "/fiden-instrument"


AGENTS = {
    a.name: a
    for a in (
        Agent("claude-code", "Claude Code", ("claude",), (".claude", ".claude.json"), (".claude", ".mcp.json"), "/"),
        Agent("codex", "Codex", ("codex",), (".codex",), (".codex", "AGENTS.md"), "$"),
        Agent("cursor", "Cursor", ("cursor", "cursor-agent"), (".cursor",), (".cursor", ".cursorrules"), "/"),
        Agent("opencode", "OpenCode", ("opencode",), (".config/opencode",),
              ("opencode.json", "opencode.jsonc", ".opencode"), "/"),
    )
}  # fmt: skip


def detect(env: Env) -> list[str]:
    """The coding agents this machine or project uses: a binary on PATH, a config directory in HOME,
    or the agent's files in the project."""
    found = []
    for a in AGENTS.values():
        homes = [
            env.config_home / "opencode" if d == ".config/opencode" else env.home / d for d in a.home_dirs
        ]
        if a.name == "codex":
            homes.append(env.codex_home)
        if (
            any(env.which(b) for b in a.binaries)
            or any(p.exists() for p in homes)
            or any((env.root / m).exists() for m in a.project_marks if m != "AGENTS.md")
        ):
            found.append(a.name)
    return found


def _fiden_argv(glob: bool, env: Env) -> list[str]:
    """How a config runs fiden's MCP server. A project's config is shared, so it names `fiden` on
    PATH; a user's names this fiden by its full path (apps started from a dock often lack ~/.local/bin
    on their PATH)."""
    if not glob:
        return ["fiden", "mcp"]
    exe = env.which("fiden")
    if exe is None and Path(sys.argv[0]).name == "fiden":
        exe = str(Path(sys.argv[0]).resolve())
    return [exe or "fiden", "mcp"]


def skill_dirs(agents: list[str], glob: bool, env: Env) -> dict[Path, list[str]]:
    """Where the skills go, and for which agents. Cursor and OpenCode also read `.claude/skills` and
    `.agents/skills`, and Codex reads `.agents/skills`: each skill is written once per folder that is
    needed, not once per agent (an agent that finds two copies lists the skill twice)."""
    base = env.home if glob else env.root
    out: dict[Path, list[str]] = {}
    if "claude-code" in agents:
        out[base / ".claude" / "skills"] = ["claude-code"] + [
            a for a in ("cursor", "opencode") if a in agents
        ]
    others: list[str] = [
        a for a in ("codex", "cursor", "opencode") if a in agents and a not in sum(out.values(), [])
    ]
    if others:
        out[base / ".agents" / "skills"] = others
    return out


def mcp_target(agent: str, glob: bool, env: Env) -> tuple[Path, str, tuple[str, ...]]:
    """(config file, format, the keys of the servers table) for `agent`."""
    root = env.root
    if agent == "claude-code":
        return (env.home / ".claude.json" if glob else root / ".mcp.json"), "json", ("mcpServers",)
    if agent == "cursor":
        return (env.home if glob else root) / ".cursor" / "mcp.json", "json", ("mcpServers",)
    if agent == "codex":
        return (env.codex_home if glob else root / ".codex") / "config.toml", "toml", ("mcp_servers",)
    # opencode: an existing file wins (json or jsonc, in the root or in .opencode/), else opencode.json
    where = [env.config_home / "opencode"] if glob else [root, root / ".opencode"]
    existing = [d / f for d in where for f in ("opencode.jsonc", "opencode.json") if (d / f).is_file()]
    path = existing[0] if existing else where[0] / "opencode.json"
    return path, "json", _opencode_keys(path, env)


def _opencode_keys(path: Path, env: Env) -> tuple[str, ...]:
    """OpenCode 2 reads servers under `mcp.servers`; OpenCode 1 under `mcp` itself. A config that
    already says which wins; else the installed version; else 2 (the current documentation)."""
    try:
        doc, _ = _parse_json(path, "")
    except Unsafe:
        doc = {}
    mcp = doc.get("mcp")
    if isinstance(mcp, dict) and mcp:
        if isinstance(mcp.get("servers"), dict):
            return ("mcp", "servers")
        if any(isinstance(v, dict) and "type" in v for v in mcp.values()):
            return ("mcp",)
    exe = env.which("opencode")
    if exe:
        try:
            out = env.run([exe, "--version"], capture_output=True, text=True, timeout=10).stdout
            m = re.search(r"(\d+)\.\d+", out or "")
            if m and int(m.group(1)) < 2:
                return ("mcp",)
        except (OSError, subprocess.SubprocessError):
            pass
    return ("mcp", "servers")


def mcp_entry(agent: str, keys: tuple[str, ...], argv: list[str]) -> dict:
    if agent == "opencode":
        e: dict[str, Any] = {"type": "local", "command": argv}
        e.update({"disabled": False} if keys == ("mcp", "servers") else {"enabled": True})
        return e
    if agent == "cursor":
        return {"type": "stdio", "command": argv[0], "args": argv[1:]}
    if agent == "claude-code":
        return {"type": "stdio", "command": argv[0], "args": argv[1:]}
    return {"command": argv[0], "args": argv[1:]}  # codex


# -- doing it -------------------------------------------------------------------------------------------


@dataclass
class Plan:
    agents: list[str]
    glob: bool = False
    uninstall: bool = False
    force: bool = False
    dry_run: bool = False
    skills: bool = True
    mcp: bool = True
    # a sealed project's Claude Code read-deny rules (`fiden.sealed.manage.deny_rules`): written to
    # .claude/settings.local.json, so an agent working here cannot read the held-out answers
    deny: list[str] = field(default_factory=list)


def deny_entry(path: Path, rules: list[str], remove: bool = False) -> tuple[str | None, str]:
    """The text `path` (Claude Code settings) should hold with `rules` in `permissions.deny` (removed
    with `remove`), or None when nothing changes; and the status word. Other rules and settings are
    kept. Raises Unsafe for a file with comments (rewriting it would drop them)."""
    snippet = json.dumps({"permissions": {"deny": rules}}, indent=2)
    doc, text = _parse_json(path, snippet)
    if text.strip() and _blank_comments(text) != text:
        raise Unsafe(f"{path.name} has comments, which fiden would drop", snippet)
    perms = doc.get("permissions", {})
    deny = perms.get("deny", []) if isinstance(perms, dict) else None
    if not isinstance(deny, list):
        raise Unsafe(f"permissions.deny in {path.name} is not a list", snippet)
    if remove:
        kept = [r for r in deny if r not in rules]
        if len(kept) == len(deny):
            return None, "absent"
        new, status = kept, "removed"
    else:
        missing = [r for r in rules if r not in deny]
        if not missing:
            return None, "unchanged"
        new, status = deny + missing, "added" if not deny else "updated"
    doc.setdefault("permissions", {})["deny"] = new
    return json.dumps(doc, indent=2, ensure_ascii=False) + "\n", status


def _exclude_from_git(root: Path, rel: str) -> None:
    """Keep a local file out of git (`.git/info/exclude`), as Claude Code does for the ones it writes."""
    info = root / ".git" / "info"
    if not (root / ".git").is_dir():
        return
    f = info / "exclude"
    lines = f.read_text().splitlines() if f.exists() else []
    if rel not in lines:
        info.mkdir(parents=True, exist_ok=True)
        f.write_text("\n".join([*lines, rel]) + "\n")


def _deny(plan: Plan, env: Env, backed: set[Path]) -> Change:
    path = env.root / ".claude" / "settings.local.json"
    try:
        new, status = deny_entry(path, plan.deny, remove=plan.uninstall)
    except Unsafe as exc:
        return Change("claude-code", "deny", path, "manual", str(exc), exc.snippet)
    status = _apply(path, new, status, env, env.root, plan, backed)
    if new is not None and not plan.dry_run and not plan.uninstall:
        _exclude_from_git(env.root, ".claude/settings.local.json")
    return Change("claude-code", "deny", path, status, "read: " + ", ".join(plan.deny))


def _apply(path: Path, new: str | None, status: str, env: Env, base: Path, plan: Plan,
           backed: set[Path]) -> str:  # fmt: skip
    if new is None or plan.dry_run:
        return status
    b = _backup(path, base, env, backed)
    _write(path, new)
    return status + (f" (backup: {_shown(b, env)})" if b else "")


def _skill(dest: Path, name: str, plan: Plan, env: Env) -> tuple[str, str]:
    """(status, note) for one skill folder."""
    target = dest / name
    marker = target / MARKER
    mine = marker.is_file()
    if mine:
        try:
            recorded = json.loads(marker.read_text()).get("sha256")
        except (json.JSONDecodeError, OSError, AttributeError):
            recorded = None
        on_disk = {
            str(p.relative_to(target)): p.read_bytes()
            for p in sorted(target.rglob("*"))
            if p.is_file() and p != marker
        }
        edited = recorded != _digest(on_disk)
    else:
        edited = False
    if plan.uninstall:
        if not target.exists():
            return "absent", ""
        if not mine and not plan.force:
            return "kept", "not written by fiden setup"
        if edited and not plan.force:
            return "kept", "edited since fiden setup wrote it (--force removes it)"
        if not plan.dry_run:
            shutil.rmtree(target)
        return "removed", ""
    want = skill_files(name)
    if target.exists() and not mine and not plan.force:
        return "kept", f"a skill named {name} that fiden did not write is there (--force replaces it)"
    if mine and edited and not plan.force:
        return "kept", "edited since fiden setup wrote it (--force overwrites it)"
    if mine and not edited:
        on_disk = {str(p.relative_to(target)): p.read_bytes() for p in target.rglob("*")
                   if p.is_file() and p != marker}  # fmt: skip
        if on_disk == want:
            return "unchanged", ""
    status = "updated" if target.exists() else "added"
    if not plan.dry_run:
        if target.exists():
            shutil.rmtree(target)
        for rel, data in want.items():
            p = target / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(data)
        marker.write_text(json.dumps({"fiden": __version__, "sha256": _digest(want)}) + "\n")
    return status, ""


OPENCODE_COMMAND = """---
description: {description}
---
{mark}
Load the `{name}` skill and follow it. $ARGUMENTS
"""


def _skill_description(name: str) -> str:
    text = skill_files(name).get("SKILL.md", b"").decode()
    m = re.search(r"^description:\s*(.+)$", text, re.M)
    first = (m.group(1).strip() if m else name).split(". ")[0]
    return first.rstrip(".").replace("\n", " ")[:200]


def _opencode_command(dest: Path, name: str, plan: Plan) -> str:
    path = dest / f"{name}.md"
    text = OPENCODE_COMMAND.format(description=_skill_description(name), mark=COMMAND_MARK, name=name)
    current = path.read_text() if path.exists() else None
    mine = current is not None and COMMAND_MARK in current
    if plan.uninstall:
        if current is None:
            return "absent"
        if not mine and not plan.force:
            return "kept"
        if not plan.dry_run:
            path.unlink()
        return "removed"
    if current == text:
        return "unchanged"
    if current is not None and not mine and not plan.force:
        return "kept"
    if not plan.dry_run:
        _write(path, text)
    return "updated" if current is not None else "added"


def _claude_user_mcp(entry: dict | None, plan: Plan, env: Env, backed: set[Path]) -> Change:
    """Claude Code's user-scope servers live in ~/.claude.json, a file Claude Code itself rewrites
    while it runs: with the `claude` CLI there, it makes the change; without it, the file is merged."""
    path = env.home / ".claude.json"
    exe = env.which("claude")
    try:
        doc, _ = _parse_json(path, "")
    except Unsafe as exc:
        return Change("claude-code", "mcp", path, "manual", str(exc))
    found = doc.get("mcpServers") if isinstance(doc, dict) else None
    servers: dict = found if isinstance(found, dict) else {}
    current = servers.get(SERVER)
    if exe is None:
        try:
            new, status = json_entry(path, ("mcpServers",), entry, plan.force)
        except Unsafe as exc:
            return Change("claude-code", "mcp", path, "manual", str(exc), exc.snippet)
        return Change("claude-code", "mcp", path, _apply(path, new, status, env, env.home, plan, backed),
                      "" if status != "kept" else "an mcpServers.fiden entry that does not run fiden mcp")  # fmt: skip
    if entry is None and current is None:
        return Change("claude-code", "mcp", path, "absent")
    if entry is not None and current == entry:
        return Change("claude-code", "mcp", path, "unchanged")
    if current is not None and not owned(current) and not plan.force:
        return Change(
            "claude-code", "mcp", path, "kept", "an mcpServers.fiden entry that does not run fiden mcp"
        )
    status = "removed" if entry is None else "updated" if current is not None else "added"
    if plan.dry_run:
        return Change("claude-code", "mcp", path, status, "with claude mcp")
    _backup(path, env.home, env, backed)
    calls = []
    if current is not None:
        calls.append([exe, "mcp", "remove", "--scope", "user", SERVER])
    if entry is not None:
        calls.append([exe, "mcp", "add-json", "--scope", "user", SERVER, json.dumps(entry)])
    for argv in calls:
        r = env.run(argv, capture_output=True, text=True, timeout=60)
        if r.returncode:
            err = (r.stderr or r.stdout or "").strip().splitlines()
            return Change(
                "claude-code", "mcp", path, "failed", f"{' '.join(argv[:4])}: {err[-1] if err else 'failed'}"
            )
    return Change("claude-code", "mcp", path, status, "with claude mcp")


def run(plan: Plan, env: Env) -> list[Change]:
    changes: list[Change] = []
    backed: set[Path] = set()
    base = env.home if plan.glob else env.root
    if plan.skills:
        for dest, users in skill_dirs(plan.agents, plan.glob, env).items():
            for name in SKILLS:
                status, note = _skill(dest, name, plan, env)
                changes.append(Change(",".join(users), "skill", dest / name, status, note))
        if "opencode" in plan.agents:
            dest = (env.config_home / "opencode" if plan.glob else env.root / ".opencode") / "commands"
            for name in SKILLS:
                changes.append(
                    Change("opencode", "command", dest / f"{name}.md", _opencode_command(dest, name, plan))
                )
    if plan.mcp:
        argv = _fiden_argv(plan.glob, env)
        for agent in plan.agents:
            path, fmt, keys = mcp_target(agent, plan.glob, env)
            entry = None if plan.uninstall else mcp_entry(agent, keys, argv)
            if agent == "claude-code" and plan.glob:
                changes.append(_claude_user_mcp(entry, plan, env, backed))
                continue
            try:
                if fmt == "toml":
                    new, status = toml_entry(path, (keys[0], SERVER), entry, plan.force)
                else:
                    new, status = json_entry(path, keys, entry, plan.force)
            except Unsafe as exc:
                changes.append(Change(agent, "mcp", path, "manual", str(exc), exc.snippet))
                continue
            note = (
                f"a {SERVER} entry that does not run fiden mcp (--force replaces it)"
                if status == "kept"
                else ""
            )
            emptied = plan.uninstall and status == "removed" and _empty(fmt, new)
            if emptied and not plan.dry_run:
                path.unlink()  # the file held fiden's entry alone (fiden made it): nothing to back up
                changes.append(Change(agent, "mcp", path, "removed"))
                continue
            changes.append(
                Change(agent, "mcp", path, _apply(path, new, status, env, base, plan, backed), note)
            )
    if plan.deny and "claude-code" in plan.agents and not plan.glob:
        changes.append(_deny(plan, env, backed))
    return changes


def sealed_deny(root: Path) -> list[str]:
    """The read-deny rules of the sealed project at `root`, if it is one (else [])."""
    from fiden import settings as settings_mod
    from fiden.sealed import manage
    from fiden.sealed.store import SealedError, for_settings

    try:
        st = settings_mod.load(start=root)
        store = for_settings(st) if st.path is not None else None
    except (SealedError, ValueError, OSError):
        return []
    return manage.deny_rules(st, store) if store is not None else []


def _empty(fmt: str, text: str | None) -> bool:
    """Whether a config is empty once fiden's entry is out: nothing but empty tables (and $schema)."""
    if text is None:
        return False
    if fmt == "toml":
        doc = tomllib.loads(text)
    else:
        doc = _loads(text)
        doc.pop("$schema", None)

    def hollow(d: Any) -> bool:
        return isinstance(d, dict) and all(hollow(v) for v in d.values())

    return hollow(doc)


# -- the command ------------------------------------------------------------------------------------------


def _shown(path: Path, env: Env) -> str:
    for base, prefix in ((env.root, ""), (env.home, "~/")):
        try:
            return prefix + str(path.resolve().relative_to(base.resolve()))
        except ValueError:
            continue
    return str(path)


def report(changes: list[Change], plan: Plan, env: Env) -> str:
    scope = "for every project (~)" if plan.glob else f"for this project ({env.root})"
    verb = "would change" if plan.dry_run else "removed from" if plan.uninstall else "set up"
    lines = [f"fiden setup: {verb} {', '.join(AGENTS[a].title for a in plan.agents)} {scope}"]
    for c in changes:
        who = ", ".join(AGENTS[a].title for a in c.agent.split(","))
        lines.append(f"  {c.what:<7} {_shown(c.path, env):<44} {c.status}" + (f": {c.note}" if c.note else "")
                     + f"  [{who}]")  # fmt: skip
        if c.snippet:
            lines.append(
                "          add this by hand:\n"
                + "\n".join("            " + s for s in c.snippet.splitlines())
            )
    return "\n".join(lines)


def next_steps(plan: Plan, changes: list[Change]) -> str:
    """What to do next with what this run set up: the skills' lines only when it installed the skills,
    the MCP server's only when it registered the server; nothing when it set up neither."""
    if plan.uninstall or plan.dry_run or not (plan.skills or plan.mcp):
        return ""
    lines = ["", "Next, in your coding agent, in this repository:"]
    if plan.skills:
        for a in plan.agents:
            agent = AGENTS[a]
            lines.append(
                f"  {agent.title:<12} {agent.invoke}fiden-instrument   trace the agent, see how it fails"
            )
        lines.append("  then " + " or ".join(sorted({f"{AGENTS[a].invoke}fiden-setup" for a in plan.agents}))
                     + " (wire it up for eval and gate) and " + " / ".join(sorted({f"{AGENTS[a].invoke}fiden" for a in plan.agents}))
                     + " (improve it, proven)")  # fmt: skip
        if not plan.mcp:
            lines.append("  Without fiden's MCP server (--no-mcp), the skills run fiden's commands instead.")
    else:
        titles = ", ".join(AGENTS[a].title for a in plan.agents)
        lines.append(
            f"  ask {titles} to improve the agent with fiden's MCP tools: power_check, failure_clusters,"
        )
        lines.append(
            "  evaluate on val, then gate once (fiden setup without --no-skills adds the skills that teach it)"
        )
    lines.append("  fiden ui shows the runs it records, live, in a local page.")
    if plan.mcp:
        if "claude-code" in plan.agents and not plan.glob:
            lines.append("  Claude Code asks once to approve the project's MCP server (.mcp.json).")
        if "codex" in plan.agents and not plan.glob:
            lines.append(
                "  Codex reads .codex/config.toml in trusted projects only; fiden setup --global registers it for all."
            )
        try:
            import mcp  # noqa: F401
        except ImportError:
            from fiden.onboard.install import install_command

            lines.append(
                f"  The MCP server needs the mcp extra, which is not installed: {install_command('mcp')}"
            )
    return "\n".join(lines)


def cmd_setup(a) -> int:
    env = Env(root=Path.cwd(), home=Path.home())
    agents = a.agent or detect(env)
    unknown = [x for x in agents if x not in AGENTS]
    if unknown:
        raise SystemExit(f"fiden setup: unknown agent {', '.join(unknown)}: one of {', '.join(AGENTS)}")
    if not agents:
        print(
            "fiden setup: no coding agent found (Claude Code, Codex, Cursor, OpenCode: none on PATH, none\n"
            "configured in ~ or here). Name one: fiden setup --agent claude-code (or codex, cursor, opencode)"
        )
        return 1
    plan = Plan(sorted(set(agents), key=list(AGENTS).index), glob=a.glob, uninstall=a.uninstall, force=a.force,
                dry_run=a.dry_run, skills=not a.no_skills, mcp=not a.no_mcp,
                deny=[] if a.glob else sealed_deny(env.root))  # fmt: skip
    if not (plan.skills or plan.mcp or plan.deny):
        raise SystemExit("fiden setup: nothing to do: --no-skills and --no-mcp leave neither fiden's skills nor "
                         "its MCP server to " + ("remove" if plan.uninstall else "set up") + " (drop one of them)")  # fmt: skip
    changes = run(plan, env)
    print(report(changes, plan, env))
    print(next_steps(plan, changes), end="" if plan.uninstall or plan.dry_run else "\n")
    return 1 if any(c.status in ("failed", "manual") for c in changes) else 0


def register(sub) -> None:
    p = sub.add_parser(
        "setup",
        help="install fiden's skills and MCP server for Claude Code, Codex, Cursor and OpenCode",
        description="Install fiden's skills (/fiden-instrument, /fiden-setup, /fiden) and register its MCP "
        "server for the coding agents found here (or those named with --agent), for this project, or "
        "for every project with --global. Existing config files are merged, never overwritten, and "
        "backed up under .fiden/backups/ first.",
    )
    p.add_argument("--agent", action="append", metavar="NAME", choices=list(AGENTS),
                   help=f"set up this agent (repeatable): {', '.join(AGENTS)} (default: the ones found)")  # fmt: skip
    p.add_argument("--global", dest="glob", action="store_true",
                   help="for every project: ~/.claude, ~/.codex, ~/.cursor, ~/.config/opencode")  # fmt: skip
    p.add_argument("--uninstall", action="store_true", help="remove what fiden setup added")
    p.add_argument(
        "--force", action="store_true", help="replace (or remove) a fiden entry or skill that is not fiden's"
    )
    p.add_argument("--dry-run", action="store_true", help="say what would change, change nothing")
    p.add_argument("--no-skills", action="store_true", help="only the MCP server")
    p.add_argument("--no-mcp", action="store_true", help="only the skills")
    p.set_defaults(fn=cmd_setup)
