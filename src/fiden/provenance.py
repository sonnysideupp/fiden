"""What a result depends on, computed one way for the run cache, the test-set fingerprint and certify.

`provenance(project)` is `Provenance(code, tests, recordings, fiden)`:

- `code`: the content of the source the project's agent and scorers load. Starting from the build
  (and every guard suite's build) and every scorer, fiden follows the modules, functions and classes
  they reach through their globals and closures, keeping the source files outside the interpreter's
  environment (the standard library, site-packages, a virtualenv) and outside fiden itself. Each such
  file's git repository contributes every file git tracks or would track, tracked plus untracked
  files that are not ignored (`git ls-files --cached --others --exclude-standard`), read by content:
  the path relative to the repository and a hash of the bytes. A file in no repository contributes
  the files of its directory, recursively (at most 5,000; beyond that the code is unversioned and
  nothing is cached). Left out: git-ignored files, the project's work dir, directories fiden wrote
  as output (`fiden gate --out`, `optimize --out`, ...: they hold an `OUTPUT_MARKER` file, so
  writing a gate's report next to the code does not change the code), `.git`, `.fiden`,
  `__pycache__`, virtualenvs and tool caches, and untracked logs and editor or OS litter (`*.log`,
  `nohup.out`, `.DS_Store`, `Thumbs.db`, `desktop.ini`, swap and backup files, `.idea/`, `.vscode/`;
  `JUNK`): `fiden gate ... > gate.log` must not make the next gate see new code. A tracked file is
  always counted, whatever its name: a committed log the agent reads is part of what it runs on.
  (A directory in no repository has no tracked files, so there the litter is left out by name.)
  `code_manifest` keeps every file's hash, so what moved the digest can be named (`manifest_changes`). A project that sets `code_version` declares its code
  version instead, and that string is used as is.
  Not covered: installed dependencies, environment variables, git-ignored files the agent reads, and
  data behind a connection. Pin those in the config or the declared code version.
- `tests`: the test-set fingerprint (`fiden.evals.gate.project_fingerprint`): the test cases, each
  scorer's closure (its source; the source of every function, method and class it reaches in user
  code, in any module, through globals, closures, attributes and imported modules; the plain data
  they read; a class scorer's instance data; `functools.partial` arguments; its declared `version`
  and `scale`, a judge's `scorer_version` and deterministic checks' version), and every guard suite's
  cases and scorer, and the project's error rules (`[errors]`, `fiden.attribution.ErrorRules`) when
  they change how runs are scored (`error_rules_version`: a rule that fails ungrounded passes).
- `recordings`: the cassettes every suite replays from (their recorded calls, states, swaps and held
  components), hashed per case: the run cache keys each run on its own case's recording.
- `fiden`: fiden's version.

A config's own values are part of every run's key; `config_identity` adds what a value names but
does not show: a `local:<name>` model is keyed on the digest of the weights registered now. A
`local:<name>@<url>` model's weights are not visible (`unseen_models`): its runs are not cached.

The run cache keys a run on `code`, the run's recording, `fiden`, the scorer's fingerprint, the error
rules' version and the case
(`fiden.optimize.cache`); the gate refuses a test set whose `tests` changed; certify takes each side's
`code` from its own checkout and refuses a head whose `tests` differ from the base's.

Fast: one `git ls-files` per repository; each file's hash is kept for the process, by path, size,
modification time and inode, so a later call hashes only files that changed; a project's code
digest is computed once per Project object, and again by each command that runs it
(`EvalRuntime`), so a long-running process sees files edited between commands."""

from __future__ import annotations

import functools
import hashlib
import inspect
import json
import os
import subprocess
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from fiden.project import Project, Suite

SKIP_DIRS = frozenset({".git", ".fiden", "__pycache__", ".venv", "venv", "node_modules", ".pytest_cache",
                       ".ruff_cache", ".mypy_cache", ".tox", ".nox"})  # fmt: skip
MAX_WALK_FILES = 5000
OUTPUT_MARKER = ".fiden-output"  # in a directory fiden wrote as a command's output: not code
# untracked files that are never code: logs a command's output was redirected to, editor and OS litter
JUNK_NAMES = frozenset({".DS_Store", "Thumbs.db", "desktop.ini", "nohup.out", ".directory"})
JUNK_SUFFIXES = (".log", ".swp", ".swo", ".swx", "~", ".orig", ".rej", ".bak")
JUNK_DIRS = frozenset({".idea", ".vscode"})


def junk(rel: str) -> bool:
    """An untracked file at `rel` that is litter, not code (see the module doc): a log, an editor's
    swap or backup file, an OS's folder metadata, an IDE's settings."""
    parts = Path(rel).parts
    if not parts:
        return False
    name = parts[-1]
    return (name in JUNK_NAMES or name.endswith(JUNK_SUFFIXES) or name.startswith(".#")
            or (name.startswith("#") and name.endswith("#")) or any(d in JUNK_DIRS for d in parts[:-1]))  # fmt: skip


_internal = threading.local()


class internal:
    """`with internal():` around what fiden does for itself (hashing the code's files, git to read the
    code version): `fiden.footprint` does not count it as something the agent's runs read or started."""

    def __enter__(self):
        _internal.depth = getattr(_internal, "depth", 0) + 1
        return self

    def __exit__(self, *exc) -> None:
        _internal.depth -= 1


def in_internal() -> bool:
    return getattr(_internal, "depth", 0) > 0


def output_dir(path: str | Path) -> Path:
    """Make `path` (and its parents) as a directory of a command's results, marked so that the code
    digest leaves it out: `fiden gate --out out` inside an unversioned project, or an untracked one
    in a repository, must not make the next gate see changed code (and spend a new look)."""
    out = Path(path)
    out.mkdir(parents=True, exist_ok=True)
    marker = out / OUTPUT_MARKER
    if not marker.exists():
        marker.write_text("fiden wrote this directory as a command's output. Its files are not part of the\n"
                          "project's code version (fiden.provenance). Delete this file to count them.\n")  # fmt: skip
    return out


_lock = threading.Lock()
_file_hashes: dict[str, tuple[tuple[int, int, int], str]] = {}  # path -> ((size, mtime, inode), sha)
_repos: dict[str, str | None] = {}  # directory -> its git top level, or None


@dataclass(frozen=True)
class Provenance:
    code: str
    tests: str
    recordings: str
    fiden: str

    def to_dict(self) -> dict:
        return dict(self.__dict__)


def provenance(project: Project) -> Provenance:
    from fiden.evals.gate import project_fingerprint

    return Provenance(
        project.code(), project_fingerprint(project), recordings_digest(project), fiden_version()
    )


def recordings_digest(project: Project) -> str:
    """The `recordings` part of the provenance: every suite's recording of every case, hashed."""
    rec = hashlib.sha256()
    for s in [project.primary, *project.guards]:
        for c in sorted(s.cases, key=lambda c: c.id):
            rec.update(f"{s.name}|{c.id}|{recording_digest(s, c) or '-'}\n".encode())
    return rec.hexdigest()[:16]


def config_identity(config: Any) -> Any:
    """`config` as the result cache and a gate's identity see it: every `local:` model spec in it
    (at any depth) replaced by the weights it runs now (`fiden.train.local.identity`), so runs of an
    adapter that was retrained since are never reused for the new weights. Anything else is as is."""
    if isinstance(config, str):
        if not config.startswith("local:"):
            return config
        from fiden.train.local import identity

        try:
            return identity(config)
        except ValueError:  # a spec that can't be parsed (a non-loopback URL): it fails when it runs
            return config
    if isinstance(config, dict):
        return {k: config_identity(v) for k, v in config.items()}
    if isinstance(config, (list, tuple)):
        return [config_identity(v) for v in config]
    return config


def _canonical(value: Any, depth: int = 0) -> Any:
    """`value` as plain JSON that two values share only when they are equal: plain JSON as it is
    (so the keys of every JSON config stay what they were), anything else tagged with its type and
    its data (a dataclass's fields, an object's attributes), never its `str()`, which collides
    (`Decimal("1")` and `"1"`) or holds a memory address (`<object at 0x...>`, never the same twice)."""
    import dataclasses
    import enum
    import re

    if depth > 40:
        return {"__deep__": True}
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        return (
            value
            if value == value and value not in (float("inf"), float("-inf"))
            else {"__float__": repr(value)}
        )
    if isinstance(value, (list, tuple)):
        return [_canonical(v, depth + 1) for v in value]
    if isinstance(value, dict):
        if all(isinstance(k, str) for k in value):
            return {k: _canonical(v, depth + 1) for k, v in value.items()}
        pairs = [[_canonical(k, depth + 1), _canonical(v, depth + 1)] for k, v in value.items()]
        return {"__pairs__": sorted(pairs, key=lambda kv: json.dumps(kv, sort_keys=True))}
    tag = f"{type(value).__module__}.{type(value).__qualname__}"
    if isinstance(value, (set, frozenset)):
        items = sorted((_canonical(v, depth + 1) for v in value), key=lambda x: json.dumps(x, sort_keys=True))
        return {"__set__": items}
    if isinstance(value, bytes):
        return {"__bytes__": hashlib.sha256(value).hexdigest()}
    if isinstance(value, enum.Enum):
        return {"__type__": tag, "name": value.name}
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return {"__type__": tag, "fields": {f.name: _canonical(getattr(value, f.name), depth + 1)
                                            for f in dataclasses.fields(value)}}  # fmt: skip
    if inspect.isfunction(value) or inspect.isclass(value) or inspect.ismethod(value):
        fn = getattr(value, "__func__", value)
        code = getattr(fn, "__code__", None)
        body = hashlib.sha256(code.co_code + repr(code.co_consts).encode()).hexdigest()[:16] if code else ""
        return {
            "__callable__": f"{getattr(fn, '__module__', '')}.{getattr(fn, '__qualname__', '')}",
            "code": body,
        }
    state = getattr(value, "__dict__", None)
    if isinstance(state, dict) and state:
        return {"__type__": tag, "state": _canonical(state, depth + 1)}
    return {"__type__": tag, "repr": re.sub(r" at 0x[0-9a-fA-F]+", "", repr(value))[:2000]}


def config_json(config: Any) -> str:
    """The text a config is hashed by (`_canonical`, keys sorted). Plain JSON configs read exactly as
    `json.dumps(config, sort_keys=True)` does."""
    return json.dumps(_canonical(config), sort_keys=True)


def unseen_models(config: Any) -> list[str]:
    """The `local:` specs in `config` (at any depth) that name a server by URL
    (`local:<name>@http://127.0.0.1:PORT/v1`): fiden can't see the weights behind one, so their runs
    are never cached, and each counts as fresh evidence."""
    if isinstance(config, str):
        return [config] if config.startswith("local:") and "://" in config else []
    if isinstance(config, dict):
        return [s for v in config.values() for s in unseen_models(v)]
    if isinstance(config, (list, tuple)):
        return [s for v in config for s in unseen_models(v)]
    return []


def error_rules_version(project) -> str | None:
    """The version of the project's error rules that changes scores, or None when they change none."""
    rules = getattr(project, "errors", None)
    return rules.version if rules is not None and rules.version else None


def fiden_version() -> str:
    import fiden

    return str(getattr(fiden, "__version__", "unknown"))


# -- which files are the user's -------------------------------------------------------------------
@functools.cache
def _excluded_dirs() -> tuple[Path, ...]:
    import fiden

    env = {Path(p).resolve() for p in (sys.prefix, sys.base_prefix, sys.exec_prefix)}
    return (*env, Path(fiden.__file__).resolve().parent)


def _within(path: Path, root: Path) -> bool:
    try:
        path.relative_to(root)
        return True
    except ValueError:
        return False


@functools.lru_cache(maxsize=4096)
def user_file(path: str | None) -> Path | None:
    """`path` resolved, when it is a source file of the user's own (not the interpreter's
    environment, an installed package or fiden), else None."""
    if not path or path.startswith("<"):
        return None
    p = Path(path).resolve()
    if "site-packages" in p.parts or "dist-packages" in p.parts or not p.is_file():
        return None
    return None if any(_within(p, d) for d in _excluded_dirs()) else p


def _unwrap(obj: Any) -> Any:
    while True:
        if isinstance(obj, functools.partial):
            obj = obj.func
        elif inspect.ismethod(obj):
            obj = obj.__func__
        else:
            return obj


def _source_files(roots: list[Any]) -> set[Path]:
    """The user's source files the objects reach: their own, and those of every module, function and
    class reachable from their globals and closures, followed through user files only."""
    files: set[Path] = set()
    seen: set[int] = set()
    stack = list(roots)
    while stack:
        obj = _unwrap(stack.pop())
        if id(obj) in seen:
            continue
        seen.add(id(obj))
        file, scope = None, None
        if inspect.isfunction(obj):
            file, scope = obj.__code__.co_filename, obj.__globals__
            stack.extend(c.cell_contents for c in obj.__closure__ or () if _filled(c))
            if getattr(obj, "__wrapped__", None) is not None:
                stack.append(obj.__wrapped__)
        elif inspect.ismodule(obj):
            file, scope = getattr(obj, "__file__", None), vars(obj)
        elif inspect.isclass(obj):
            stack.extend(v for v in vars(obj).values() if inspect.isfunction(v))
            stack.extend(b for b in obj.__mro__[1:] if b is not object)
            continue
        elif callable(obj):  # an instance with __call__: its class, and what it holds
            stack.append(type(obj))
            with _suppress():
                stack.extend(v for v in vars(obj).values() if callable(v) or inspect.ismodule(v))
            continue
        else:
            continue
        path = user_file(file)
        if path is None or path in files:
            continue
        files.add(path)
        stack.extend(
            v for v in (scope or {}).values()
            if inspect.ismodule(v) or inspect.isfunction(v) or inspect.isclass(v)
        )  # fmt: skip
    return files


class _suppress:
    def __enter__(self):
        return self

    def __exit__(self, *exc) -> bool:
        return exc[0] is not None and issubclass(exc[0], (TypeError, AttributeError))


def _filled(cell) -> bool:
    try:
        cell.cell_contents  # noqa: B018 - an empty cell raises
        return True
    except ValueError:
        return False


# -- hashing files --------------------------------------------------------------------------------
def _repo(directory: Path) -> Path | None:
    key = str(directory)
    with _lock:
        if key in _repos:
            top = _repos[key]
            return Path(top) if top else None
    git = ["git", "rev-parse", "--show-toplevel"]  # git from PATH, as the user's shell finds it
    with internal():
        out = subprocess.run(git, cwd=directory, capture_output=True, text=True)  # noqa: S603
    top = str(Path(out.stdout.strip()).resolve()) if out.returncode == 0 and out.stdout.strip() else None
    with _lock:
        _repos[key] = top
    return Path(top) if top else None


def file_hash(path: Path) -> str | None:
    """sha256 of a file's bytes, kept for the process until its size, time or inode change."""
    try:
        st = path.stat()
    except OSError:
        return None
    sig = (st.st_size, st.st_mtime_ns, st.st_ino)
    key = str(path)
    with _lock:
        known = _file_hashes.get(key)
    if known is not None and known[0] == sig:
        return known[1]
    try:
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
    except OSError:
        return None
    with _lock:
        _file_hashes[key] = (sig, digest)
    return digest


def _skipped(rel: str, root: Path, exclude: list[Path]) -> bool:
    parts = Path(rel).parts
    if any(p in SKIP_DIRS for p in parts[:-1]) or parts[-1].endswith((".pyc", ".pyo")):
        return True
    return bool(exclude) and any(_within(root / rel, e) for e in exclude)


def _ls_files(root: Path, *which: str) -> set[str] | None:
    with internal():
        out = subprocess.run(["git", "ls-files", "-z", *which],  # noqa: S603, S607 - git from PATH, as the user's shell finds it
                             cwd=root, capture_output=True)  # fmt: skip
    if out.returncode != 0:
        return None
    return {p for p in out.stdout.decode("utf-8", "surrogateescape").split("\0") if p}


def repo_files(root: Path) -> list[str] | None:
    """The files of `root` git tracks or would track (tracked, plus untracked files not ignored and
    not litter, `junk`), relative to it; None when `root` is not a git checkout's top level."""
    tracked = _ls_files(root, "--cached")
    untracked = _ls_files(root, "--others", "--exclude-standard")
    if tracked is None or untracked is None:
        return None
    return sorted(tracked | {p for p in untracked if not junk(p)})


def _walk(root: Path) -> list[str] | None:
    paths: list[str] = []
    for d, dirs, names in os.walk(root):
        dirs[:] = sorted(x for x in dirs if x not in SKIP_DIRS)
        paths += [rel for f in names if not junk(rel := str((Path(d) / f).relative_to(root)))]
        if len(paths) > MAX_WALK_FILES:
            return None
    return sorted(paths)


def tree_manifest(root: Path, exclude: list[Path] | None = None) -> dict[str, str] | None:
    """Each of `root`'s files the code digest reads (see the module doc), relative to it, and the
    sha256 of its bytes; None when there are too many to hash."""
    with internal():  # reading every file to hash it is fiden's, not the agent's (fiden.footprint)
        return _tree_manifest(root, exclude)


def _tree_manifest(root: Path, exclude: list[Path] | None) -> dict[str, str] | None:
    exclude = [e.resolve() for e in exclude or []]
    paths = repo_files(root) if _repo(root) == root else _walk(root)
    if paths is None:
        return None
    outputs = [root / Path(rel).parent for rel in paths if Path(rel).name == OUTPUT_MARKER]
    exclude += [o.resolve() for o in outputs]
    out: dict[str, str] = {}
    for rel in paths:
        if _skipped(rel, root, exclude):
            continue
        digest = file_hash(root / rel)
        if digest is not None:  # a tracked file deleted from the checkout is left out: that is a change
            out[rel] = digest
    return out


def _manifest_hash(files: dict[str, str]) -> str:
    h = hashlib.sha256()
    for rel in sorted(files):
        h.update(f"{rel}\0{files[rel]}\n".encode("utf-8", "surrogateescape"))
    return h.hexdigest()


def tree_digest(root: Path, exclude: list[Path] | None = None) -> str | None:
    """A hash of the content of `root`'s files (`tree_manifest`): its git files when it is a
    repository's top level, else every file under it; None when there are too many to hash."""
    files = tree_manifest(root, exclude)
    return None if files is None else _manifest_hash(files)


def code_roots(project: Project) -> list[Path]:
    """The repositories (or directories) holding the source the project's builds and scorers reach:
    what the code digest reads."""
    objs: list[Any] = [project.build, project.scorer]
    objs += [x for g in project.guards for x in (g.build, g.scorer) if x is not None]
    files = _source_files(objs)
    roots = {(_repo(f.parent) or f.parent) for f in files}
    if not roots:  # nothing of the user's reached (a notebook, a built-in agent): the working directory's
        roots = {_repo(Path.cwd()) or Path.cwd()}
    return sorted(roots)


def code_manifest(project: Project) -> dict[str, dict[str, str]] | None:
    """Every file the code digest reads, by root: {root: {path relative to it: sha256}}; None when a
    root has too many files to hash (the code is unversioned). Computed with `code_digest`, once per
    Project object."""
    code_digest(project)
    return project.__dict__.get("_code_manifest")


def code_digest(project: Project) -> str:
    """The `code` part of the provenance (see the module doc): the content of the repositories (or
    directories) holding the source the project's builds and scorers reach. Computed once per
    Project object."""
    known = project.__dict__.get("_code_digest")
    if known is not None:
        return known
    manifest: dict[str, dict[str, str]] | None = {}
    for root in code_roots(project):
        files = tree_manifest(root, exclude=[Path(project.workdir)])
        if files is None or manifest is None:
            manifest = None
            continue
        manifest[str(root)] = files
    if manifest is None:
        out = f"unversioned-{time.time_ns()}"  # never matches a cached run
    else:
        out = (
            "src-"
            + hashlib.sha256(
                "|".join(sorted(_manifest_hash(f) for f in manifest.values())).encode()
            ).hexdigest()[:16]
        )
    project.__dict__["_code_digest"] = out
    project.__dict__["_code_manifest"] = manifest
    return out


@dataclass(frozen=True)
class ManifestChange:
    """What moved between two code manifests, as paths (with the root's name when there are several
    roots): files whose bytes changed, files added, files removed."""

    changed: list[str]
    added: list[str]
    removed: list[str]
    roots_moved: bool = False  # the roots themselves differ: nothing per file can be said

    @property
    def paths(self) -> list[str]:
        return sorted({*self.changed, *self.added, *self.removed})

    def line(self, limit: int = 5) -> str:
        """`README.md changed, notes.txt added`, at most `limit` paths, then how many more."""
        if self.roots_moved:
            return "the code is in other directories now"
        parts = ([f"{p} changed" for p in self.changed] + [f"{p} added" for p in self.added]
                 + [f"{p} removed" for p in self.removed])  # fmt: skip
        more = len(parts) - limit
        return ", ".join(parts[:limit]) + (f" and {more} more" if more > 0 else "")


def manifest_changes(old: dict[str, dict[str, str]], new: dict[str, dict[str, str]]) -> ManifestChange:
    """What changed from code manifest `old` to `new` (`code_manifest`)."""
    if set(old) != set(new):
        return ManifestChange([], [], [], roots_moved=True)
    several = len(new) > 1

    def show(root: str, rel: str) -> str:
        return f"{Path(root).name}/{rel}" if several else rel

    changed, added, removed = [], [], []
    for root in sorted(new):
        a, b = old[root], new[root]
        changed += [show(root, r) for r in sorted(set(a) & set(b)) if a[r] != b[r]]
        added += [show(root, r) for r in sorted(set(b) - set(a))]
        removed += [show(root, r) for r in sorted(set(a) - set(b))]
    return ManifestChange(changed, added, removed)


# -- recordings ------------------------------------------------------------------------------------
def _plain(value: Any) -> Any:
    import dataclasses

    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return {type(value).__qualname__: _plain(dataclasses.asdict(value))}
    if isinstance(value, dict):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)) or type(value).__name__ == "deque":
        return [_plain(v) for v in value]
    if isinstance(value, (set, frozenset)):
        return sorted((_plain(v) for v in value), key=repr)
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    to_dict = getattr(value, "to_dict", None)
    if callable(to_dict):
        with _suppress():
            return _plain(to_dict())
    if hasattr(value, "__dict__"):
        return {type(value).__qualname__: _plain(vars(value))}
    return repr(value)


def cassette_digest(cassette: Any) -> str | None:
    """A hash of a recording's content as it is now, or None for no recording. Not remembered per
    object: a cassette is mutable (calls recorded into it, states set), and a digest kept from before
    a change would key runs of the new recording on the old one's."""
    if cassette is None:
        return None
    own = getattr(cassette, "digest", None)  # a sandbox environment hashes what it serves itself
    if callable(own):
        return str(own())
    data = _plain(cassette)
    return hashlib.sha256(json.dumps(data, sort_keys=True, default=repr).encode()).hexdigest()[:16]


def recording_digest(suite: Suite, case) -> str | None:
    """The recording `suite` replays `case` from, hashed, as `evaluate` would pick it."""
    cas = suite.cassettes
    if cas is None:
        return None
    rec = cas(case) if callable(cas) else (cas or {}).get(case.id)
    return cassette_digest(rec)


__all__ = [
    "ManifestChange",
    "Provenance",
    "cassette_digest",
    "code_digest",
    "code_manifest",
    "code_roots",
    "internal",
    "junk",
    "manifest_changes",
    "provenance",
    "recording_digest",
    "recordings_digest",
    "tree_digest",
    "tree_manifest",
]
