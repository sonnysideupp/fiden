"""Certify any change: `fiden gate --base REF --head REF`.

A change is whatever differs between two checkouts of the agent's repository: a prompt edited in
code, a new verifier, a model swap, a config file, written by a person, a coding agent or another
platform's optimizer. The gate judges it the way it judges a candidate config, on the base side's
pinned test set:

1. Each side is materialized: a git ref in a temporary `git worktree` (removed afterwards with
   `git worktree remove`), a path as it is.
2. The project is loaded from each side, in that side's checkout, so each has its own build, config,
   guards and code version (the content of the checkout's files, `fiden.provenance`: the result cache
   keys runs on it).
3. A head whose test set (cases, scorer with the code it imports, guard suites) differs from the
   base's is refused before anything runs: a change must not edit the tests that judge it.
4. `fiden.actions.run_gate` pairs base and head on the test cases and every guard suite. Every agent
   run happens in a subprocess inside its side's checkout (`WorktreeRunner`), so the code runs as
   committed: its own imports, files and module state, never the other side's. The runs come back
   unscored, and every output, the head's and the base's alike, is scored by the base side's scorer
   in a subprocess inside the base checkout: what the fingerprint cannot see (a gold file the scorer
   reads when called, a helper it reaches at run time) is still the base's. The scoring side owns
   every outcome: whatever the head's subprocess reports about its runs (a score, "passed", "not
   run") is discarded, and each run is judged from its output and spans alone
   (`fiden.evals.runner.score_outputs(trust_outcomes=False)`). The head's subprocess gets a scratch
   work dir of its own, never the gate's: only this process writes the result cache, the evidence
   store and the history.
5. Each head with fresh test runs spends one look at the test set (`fiden.evals.evidence`), as a
   candidate config does.

The report says what changed: files, and the prompts, models and parameters that changed where they
can be found (the config, prompt files, string and number constants in Python files).

Both sides run in ONE Python environment, the one fiden runs in: only the code in each checkout
differs. A change to a dependency (a new version in the lock file) takes effect on both sides, so
the gate cannot judge a dependency bump; it judges the code and config that differ between them.
A worktree holds what git tracks and nothing else: git-ignored runtime files (`.env`, a local
database, recordings) are absent unless named with `copy_ignored`, which copies each from the
caller's checkout into every worktree side, and refuses anything git tracks or that is outside it."""

from __future__ import annotations

import ast
import contextlib
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
import threading
import time
import weakref
from collections import Counter
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from fiden.project import Project, load_project
from fiden.text import clip


class ChangeError(RuntimeError):
    """A side could not be materialized or loaded, or a run in it failed."""


# -- the side subprocesses alive in this process -----------------------------------------------------------
_LIVE: set[subprocess.Popen] = set()
_LIVE_LOCK = threading.Lock()


def _spawn(cmd: list[str], **kw) -> subprocess.Popen:
    proc = subprocess.Popen(cmd, **kw)  # noqa: S603 - argument list, no shell; the program is fiden's own choice
    with _LIVE_LOCK:
        _LIVE.add(proc)
    return proc


def _done(proc: subprocess.Popen) -> None:
    with _LIVE_LOCK:
        _LIVE.discard(proc)


def stop_children(timeout: float = 5.0) -> int:
    """Stop every side subprocess this process started and that is still running: SIGTERM, then SIGKILL
    after `timeout` seconds. Called on Ctrl-C and SIGTERM (`fiden.cli.run`): the runs are made in worker
    threads, which wait for their subprocess, so without it an interrupted gate waits for its runs to
    finish, and a gate stopped with SIGTERM leaves them running. Returns how many it stopped."""
    with _LIVE_LOCK:
        procs = [p for p in _LIVE if p.poll() is None]
    for p in procs:
        with contextlib.suppress(OSError):
            p.terminate()
    end = time.monotonic() + timeout
    for p in procs:
        try:
            p.wait(timeout=max(0.0, end - time.monotonic()))
        except subprocess.TimeoutExpired:
            with contextlib.suppress(OSError):
                p.kill()
            p.wait()
    return len(procs)


def _git(cwd: str | Path, *args: str, check: bool = True) -> subprocess.CompletedProcess:
    out = subprocess.run(["git", *args], cwd=cwd, capture_output=True, text=True)  # noqa: S603, S607 - argument list, no shell; the program is fiden's own choice; git/claude from PATH, as the user's shell finds them
    if check and out.returncode != 0:
        raise ChangeError(f"git {' '.join(args)}: {(out.stderr or out.stdout).strip()}")
    return out


def _within(path: Path, root: Path) -> bool:
    try:
        path.relative_to(root)
        return True
    except ValueError:
        return False


# -- the two sides --------------------------------------------------------------------------------
@dataclass
class Side:
    """One side of a change. `top` is the checkout's top-level directory and `dir` the directory the
    project is loaded from inside it (the caller's position in its own checkout, mirrored)."""

    name: str  # "base" or "head"
    ref: str  # as given: a git ref or a path
    top: Path
    dir: Path
    commit: str | None = None  # the full sha, for a git ref
    worktree: bool = False  # materialized by us; removed afterwards
    project: Project | None = None
    files: dict[str, str] = field(default_factory=dict)  # path -> git blob id

    def to_dict(self) -> dict:
        return {
            "ref": self.ref,
            "commit": self.commit,
            "code_version": self.project.code() if self.project else None,
        }


def resolve(repo: Path, ref: str) -> str | None:
    """The commit `ref` names in `repo`, or None."""
    out = _git(repo, "rev-parse", "--verify", "--quiet", f"{ref}^{{commit}}", check=False)
    return (out.stdout.strip() or None) if out.returncode == 0 else None


class Worktrees:
    """Temporary `git worktree`s, each in one temporary directory: `add(repo, commit, name)` makes one
    (detached at `commit`), `remove(path)` removes it early, and `close()` removes every one left
    (`git worktree remove`, then the directory when it is empty). Nothing else is deleted: a worktree
    git refuses to remove is left in place with a warning.

    The directory is made at the first `add`, and `close()` also runs when the object is collected or
    the process exits (weakref.finalize), so a caller that never adds or never closes leaves nothing
    behind."""

    def __init__(self, prefix: str = "fiden-change-"):
        self.prefix = prefix
        self.added: list[tuple[Path, Path]] = []
        self._dirs: list[Path] = []  # the parent directory, once made
        self._finalizer = weakref.finalize(self, Worktrees._close, self.added, self._dirs)

    @property
    def parent(self) -> Path:
        if not self._dirs:
            self._dirs.append(Path(tempfile.mkdtemp(prefix=self.prefix)))
        return self._dirs[0]

    def add(self, repo: Path, commit: str, name: str) -> Path:
        path = self.parent / name
        _git(repo, "worktree", "add", "--detach", "--quiet", str(path), commit)
        self.added.append((repo, path))
        return path

    def remove(self, path: Path) -> None:
        for repo, p in list(self.added):
            if p == path:
                self.added.remove((repo, p))
                self._remove(repo, p)
                _git(repo, "worktree", "prune", check=False)

    @staticmethod
    def _remove(repo: Path, path: Path) -> None:
        # --force: the runs leave untracked files (bytecode, caches) in a checkout made for them
        out = _git(repo, "worktree", "remove", "--force", str(path), check=False)
        if out.returncode != 0:
            print(f"[fiden] could not remove the worktree {path}: {out.stderr.strip()}", file=sys.stderr)

    def close(self) -> None:
        Worktrees._close(self.added, self._dirs)

    @staticmethod
    def _close(added: list[tuple[Path, Path]], dirs: list[Path]) -> None:
        taken = list(added)
        added.clear()
        for repo, path in reversed(taken):
            Worktrees._remove(repo, path)
        for repo in {r for r, _ in taken}:
            _git(repo, "worktree", "prune", check=False)
        for d in dirs:
            with contextlib.suppress(OSError):
                d.rmdir()  # only when empty: never a recursive delete
        dirs.clear()


@contextlib.contextmanager
def worktrees() -> Iterator[Callable[[Path, str, str], Path]]:
    """Yields add(repo, commit, name) -> the new worktree's path (`Worktrees.add`); on exit, every
    worktree added is removed (`Worktrees.close`)."""
    trees = Worktrees()
    try:
        yield trees.add
    finally:
        trees.close()


def _top(path: Path) -> Path | None:
    out = _git(path, "rev-parse", "--show-toplevel", check=False)
    return Path(out.stdout.strip()).resolve() if out.returncode == 0 else None


def _directory(ref: str, commit: str | None) -> bool:
    """Whether a side named `ref` (resolving to `commit` as a git ref, or None) is a directory: one
    that is not also a ref, or one written as a path (`.`, `..`, `a/b`)."""
    return Path(ref).expanduser().is_dir() and (commit is None or ref in (".", "..") or os.sep in ref)


def _uncommitted(repo: Path) -> list[str]:
    """Tracked files with uncommitted changes in `repo`'s working tree."""
    out = _git(repo, "status", "--porcelain", "--untracked-files=no", check=False).stdout
    return [line[3:] for line in out.splitlines() if line]


def check_sides(base: str, head: str, repo: Path | None, progress: bool = True) -> None:
    """Refuse a change that is no change (`--base` and `--head` the same commit: the gate would
    certify a commit against itself), and say when uncommitted changes are left out of a head given
    as a commit, before any worktree is made."""
    if repo is None:
        return
    b, h = resolve(repo, base), resolve(repo, head)
    head_is_commit = h is not None and not _directory(head, h)
    dirty = _uncommitted(repo) if head_is_commit else []
    shown = ", ".join(dirty[:5]) + (f" and {len(dirty) - 5} more" if len(dirty) > 5 else "")
    if b is not None and head_is_commit and not _directory(base, b) and b == h:
        raise ChangeError(
            f"--base {base} and --head {head} are the same commit ({b[:12]}): there is no change to certify"
            + (f". The uncommitted changes ({shown}) are not part of any commit: commit them, or pass "
               "--head . to certify the working tree" if dirty else "")
        )  # fmt: skip
    if dirty and progress:
        print(f"NOTE  uncommitted changes to {shown} are not part of --head {head}: the gate runs commit "
              f"{h[:12]}. Commit them, or pass --head . to certify the working tree", file=sys.stderr)  # fmt: skip


def open_side(name: str, ref: str, repo: Path | None, rel: Path, add) -> Side:
    """A git ref in `repo` (materialized with `add`), else an existing directory."""
    commit = resolve(repo, ref) if repo is not None else None
    path = Path(ref).expanduser()
    if _directory(ref, commit):
        top = _top(path.resolve()) or path.resolve()
        return Side(name, ref, top, top / rel)
    if commit is None:
        where = f"in {repo}" if repo is not None else "(not in a git repository)"
        raise ChangeError(f"--{name} {ref}: neither a git ref {where} nor a directory")
    top = add(repo, commit, name).resolve()
    return Side(name, ref, top, top / rel, commit=commit, worktree=True)


# -- loading a side -------------------------------------------------------------------------------
def _side_paths(entries: list[str], caller: Path | None, top: Path) -> list[str]:
    """`entries` (sys.path) with every directory of the caller's checkout swapped for the same
    directory in this side's checkout (an editable install's `src`, PYTHONPATH). The interpreter's
    own environment stays (a virtualenv inside the checkout)."""
    if caller is None or caller == top:
        return entries
    env = _environment()
    out = []
    for e in entries:
        p = Path(e or ".").resolve()
        if _within(p, caller) and not any(_within(p, v) for v in env):
            mirrored = top / p.relative_to(caller)
            out.append(str(mirrored) if mirrored.exists() else e)
        else:
            out.append(e)
    return out


def _environment() -> list[Path]:
    return list({Path(p).resolve() for p in (sys.prefix, sys.base_prefix, sys.exec_prefix)})


def _user_module(name: str, module, env: list[Path]) -> bool:
    """A module loaded from a source file outside the interpreter's environment and not fiden's:
    one that a side's code could mean by the same name (an `agent` or `app` of another checkout)."""
    if name == "fiden" or name.startswith("fiden."):
        return False  # fiden itself, even when it is installed from a checkout
    file = getattr(module, "__file__", None)
    if not file:
        return False
    where = Path(file).resolve()
    return not any(_within(where, v) for v in env) and "site-packages" not in where.parts


@contextlib.contextmanager
def inside(directory: Path, top: Path, caller: Path | None) -> Iterator[None]:
    """Import from `directory` (the working directory and first on sys.path) as a fresh process
    would: modules other checkouts loaded under the same names are hidden meanwhile, and on exit
    every module the side loaded is forgotten (the other side imports its own) and the hidden ones
    come back."""
    env, path, cwd = _environment(), list(sys.path), os.getcwd()
    hidden = {n: m for n, m in list(sys.modules.items()) if _user_module(n, m, env)}
    for name in hidden:
        del sys.modules[name]
    before = set(sys.modules)
    sys.path[:] = [str(directory), *_side_paths(sys.path, caller, top)]
    os.chdir(directory)
    try:
        yield
    finally:
        os.chdir(cwd)
        sys.path[:] = path
        for name in set(sys.modules) - before:
            if _user_module(name, sys.modules.get(name), env):
                del sys.modules[name]
        for name, module in hidden.items():
            sys.modules.setdefault(name, module)


def side_spec(spec: str, caller: Path | None, side: Side) -> str:
    """The project spec as it reads in `side`'s checkout: a file path in the caller's checkout
    becomes the same file in the side's; a module name stays (imported from the side's directory)."""
    target, sep, attr = spec.partition(":")
    if not target.endswith(".py"):
        return spec
    path = Path(target).expanduser().resolve()
    if caller is not None and _within(path, caller):
        path = side.top / path.relative_to(caller)
    elif not Path(target).is_absolute():
        path = side.dir / target
    return str(path) + sep + attr


def use_workdir(project: Project, workdir: str | Path) -> None:
    project.workdir = str(workdir)
    for scorer in [project.scorer, *(g.scorer for g in project.guards)]:
        bind = getattr(scorer, "bind_workdir", None)
        if bind is not None:
            bind(project.workdir)


def load_side(side: Side, spec: str, caller: Path | None, workdir: str | Path | None = None) -> Project:
    """The project as `side` has it. `workdir`: the work dir it uses from the start (before its split
    is taken, so the split is read with the assignments that work dir's evidence store recorded)."""
    if not side.dir.is_dir():
        raise ChangeError(f"--{side.name} {side.ref}: there is no {side.dir.relative_to(side.top)} in it")
    with inside(side.dir, side.top, caller):
        try:
            project = load_project(spec)
        except Exception as exc:  # the side's own code failed to import: say which side
            raise ChangeError(
                f"--{side.name} {side.ref}: loading {spec}: {type(exc).__name__}: {exc}"
            ) from exc
        if project.runner is not None:
            raise ChangeError(f"--{side.name} {side.ref}: the project sets its own runner")
        if workdir is not None:
            use_workdir(project, workdir)
        # computed here, while this side's modules are importable: splitting may embed case text
        project.splits()
        project.code()  # the checkout's content, taken once
    return project


# -- running a side -------------------------------------------------------------------------------
class WorktreeRunner:
    """Runs a project's evaluations in a subprocess inside its own checkout: `python -m fiden.certify`
    with that directory as the working directory and first on sys.path. Each run's trace is streamed
    back as it finishes (progress lines keep moving); the traces come back in the order `evaluate`
    returns them. The agent's prints go to stderr, never to the gate's output."""

    def __init__(self, side: Side, spec: str, workdir: str | Path, caller: Path | None,
                 python: str = sys.executable, *, workers: int | None = None,
                 limits: dict[str, int] | None = None, scratch: bool = False):  # fmt: skip
        """`workers`: agent runs at once in the subprocess (default: the side's project's own);
        `limits`: fiden.toml's [concurrency], the model calls at once per provider there too.
        `scratch`: the subprocess gets a fresh, empty work dir of its own (removed afterwards) instead
        of `workdir`: a side whose code is not trusted (a change's head) is never handed the result
        cache, the evidence store or the history, which only this process writes."""
        self.side, self.spec, self.workdir, self.caller, self.python = (
            side,
            spec,
            str(workdir),
            caller,
            python,
        )
        self.workers, self.limits, self.scratch = workers, dict(limits or {}), scratch
        self._server: _Server | None = None
        self._serving = 0  # nested serving() blocks
        self._serving_lock = threading.Lock()
        self._scorer: _Server | None = None  # scoring() blocks: a subprocess for `score` calls only
        self._scoring = 0

    @contextlib.contextmanager
    def serving(self) -> Iterator[None]:
        """Keep one subprocess up in the checkout while the block runs: every call in it (`__call__`,
        `score`) is a request to that process, which loaded the project once and builds each config's
        agent once, instead of a process of its own. For many small calls: the interleaved schedule
        (`EvalRuntime.run_schedule`) makes one run per call. Nested blocks share the process."""
        with self._serving_lock:
            if self._serving == 0:
                self._server = _Server(self)
            self._serving += 1
        try:
            yield
        finally:
            with self._serving_lock:
                self._serving -= 1
                server = self._server if self._serving == 0 else None
                if server is not None:
                    self._server = None
            if server is not None:
                server.close()

    @contextlib.contextmanager
    def scoring(self) -> Iterator[None]:
        """Keep one subprocess up in the checkout for `score` calls only, while the block runs: each
        run's output is scored as its run finishes (`fiden.evals.runtime`), one request per run, without
        loading the project once per run. Evaluations (`__call__`) are not sent to it, so they still
        stream each run back as it finishes. Inside `serving()` that process scores too."""
        with self._serving_lock:
            if self._scoring == 0 and self._server is None:
                self._scorer = _Server(self)
            self._scoring += 1
        try:
            yield
        finally:
            with self._serving_lock:
                self._scoring -= 1
                server = self._scorer if self._scoring == 0 else None
                if server is not None:
                    self._scorer = None
            if server is not None:
                server.close()

    def __call__(self, suite, config: dict, cases: list, *, trials: int, name: str, on_trace=None, wait=None,
                 jobs=None, score_workers=None, score: bool = True):  # fmt: skip
        """Run `config` on these cases in the checkout. `score=False` leaves the runs unscored (each
        with its whole output), for `score` (of this side or another) to score."""
        request = {
            "mode": "evaluate" if score else "run",
            "suite": suite.name,
            "config": config,
            "cases": [c.id for c in cases],
            "trials": trials,
            # only these (case, trial) runs, when the result cache holds the others
            "jobs": [[c.id, k] for c, k in jobs] if jobs is not None else None,
            "score_workers": score_workers,
            "name": name,
            "max_wait": wait.max_wait if wait is not None else None,
        }
        server = self._server
        if server is not None:
            return server.call(request, config, on_trace)
        return self._spawn(request, config, on_trace)

    def score(self, suite, result, cases: list, *, name: str, on_trace=None, score_workers=None,
              trust_outcomes: bool = True):  # fmt: skip
        """Score unscored runs (`__call__(..., score=False)`, of any side) with this checkout's scorer
        for `suite`, in a subprocess inside this checkout. `trust_outcomes=False` for another side's
        runs: every outcome they report is discarded (`fiden.evals.runner.score_outputs`)."""
        request = {"mode": "score", "suite": suite.name, "cases": [c.id for c in cases], "name": name,
                   "score_workers": score_workers, "trust_outcomes": trust_outcomes}  # fmt: skip
        server = self._server or self._scorer
        if server is not None:
            return server.call(request, result.config, on_trace, traces=result.traces)
        return self._spawn(request, result.config, on_trace, traces=result.traces)

    def _base_request(self) -> dict:
        """What every request to this checkout's subprocess carries: where and what to load."""
        return {"spec": self.spec, "dir": str(self.side.dir), "top": str(self.side.top),
                "caller": str(self.caller) if self.caller else None, "workers": self.workers,
                "limits": self.limits}  # fmt: skip

    def _spawn(self, request: dict, config: dict, on_trace, traces: list | None = None):
        from fiden.evals.runner import RunResult
        from fiden.tracing.span import Trace

        with tempfile.TemporaryDirectory(prefix="fiden-run-") as tmp:
            t = Path(tmp)
            request = {
                **request,
                **self._base_request(),
                "workdir": str(t / "workdir") if self.scratch else self.workdir,
                "events": str(t / "events.jsonl"),
                "result": str(t / "result.jsonl"),
                "error": str(t / "error.txt"),
            }
            if traces is not None:
                request["traces"] = str(t / "traces.jsonl")
                Path(request["traces"]).write_text(
                    "".join(json.dumps(x.to_dict(), default=str) + "\n" for x in traces)
                )
            (t / "request.json").write_text(json.dumps(request, default=str))
            proc = _spawn([self.python, "-m", "fiden.certify", str(t / "request.json")],
                          cwd=self.side.dir, stdin=subprocess.DEVNULL)  # fmt: skip
            offset = 0
            try:
                while True:
                    finished = proc.poll() is not None
                    offset = _follow(Path(request["events"]), offset, on_trace)
                    if finished:
                        break
                    time.sleep(0.05)
            finally:
                if proc.poll() is None:
                    proc.kill()
                    proc.wait()
                _done(proc)
            if proc.returncode != 0:
                err = Path(request["error"])
                why = err.read_text().strip() if err.exists() else f"exit code {proc.returncode}"
                raise ChangeError(f"the {self.side.name} side's runs failed in {self.side.dir}: {why}")
            lines = Path(request["result"]).read_text().splitlines()
            return RunResult(config, [Trace.from_dict(json.loads(x)) for x in lines if x])


def _follow(path: Path, offset: int, on_trace) -> int:
    """Hand each complete new line of `path` from `offset` to `on_trace`; the new offset."""
    if not path.exists():
        return offset
    with path.open("rb") as f:
        f.seek(offset)
        data = f.read()
    end = data.rfind(b"\n") + 1
    if on_trace is not None and end:
        from fiden.tracing.span import Trace

        for line in data[:end].splitlines():
            if line.strip():
                on_trace(Trace.from_dict(json.loads(line)))
    return offset + end


class _Server:
    """A WorktreeRunner's subprocess kept up across calls (`WorktreeRunner.serving`): `python -m
    fiden.certify --serve`, which loads the project once, then reads one request per line on stdin
    and answers each (its traces, or its error) on a pipe of its own, as soon as it is done; requests
    run at once up to the runner's workers. Every caller thread waits for its own answer."""

    def __init__(self, runner: WorktreeRunner):
        self.runner = runner
        self._tmp = tempfile.TemporaryDirectory(prefix="fiden-serve-")
        t = Path(self._tmp.name)
        req = {**runner._base_request(), "error": str(t / "error.txt"),
               "workdir": str(t / "workdir") if runner.scratch else runner.workdir}  # fmt: skip
        (t / "request.json").write_text(json.dumps(req, default=str))
        self._error_file = t / "error.txt"
        read, write = os.pipe()
        try:
            self._proc = _spawn(
                [runner.python, "-m", "fiden.certify", "--serve", str(t / "request.json"), str(write)],
                cwd=runner.side.dir, stdin=subprocess.PIPE, pass_fds=(write,),
            )  # fmt: skip
        finally:
            os.close(write)
        self._answers = os.fdopen(read, "rb")
        self._lock = threading.Lock()
        self._pending: dict[int, list] = {}  # request id -> [event, answer]
        self._next = 0
        self._dead: str | None = None
        self._reader = threading.Thread(target=self._read, name="fiden-serve", daemon=True)
        self._reader.start()

    def _read(self) -> None:
        for line in self._answers:
            if not line.strip():
                continue
            msg = json.loads(line)
            with self._lock:
                slot = self._pending.pop(msg["id"], None)
            if slot is not None:
                slot[1] = msg
                slot[0].set()
        self._proc.wait()
        err = self._error_file.read_text().strip() if self._error_file.exists() else ""
        why = err or f"exit code {self._proc.returncode}"
        with self._lock:
            self._dead = why
            pending, self._pending = self._pending, {}
        for slot in pending.values():
            slot[1] = {"error": why}
            slot[0].set()

    def call(self, request: dict, config: dict, on_trace, traces: list | None = None):
        from fiden.evals.runner import RunResult
        from fiden.tracing.span import Trace

        slot = [threading.Event(), None]
        with self._lock:
            if self._dead is not None:
                raise ChangeError(f"the {self.runner.side.name} side's runs failed in {self.runner.side.dir}: "
                                  f"{self._dead}")  # fmt: skip
            rid, self._next = self._next, self._next + 1
            self._pending[rid] = slot
            body = {**request, "id": rid}
            if traces is not None:
                body["traces"] = [x.to_dict() for x in traces]
            try:
                self._proc.stdin.write((json.dumps(body, default=str) + "\n").encode())
                self._proc.stdin.flush()
            except (BrokenPipeError, OSError):
                self._pending.pop(rid, None)
                raise ChangeError(f"the {self.runner.side.name} side's subprocess in {self.runner.side.dir} "
                                  "stopped") from None  # fmt: skip
        slot[0].wait()
        answer = slot[1]
        if "error" in answer:
            raise ChangeError(f"the {self.runner.side.name} side's runs failed in {self.runner.side.dir}: "
                              f"{answer['error']}")  # fmt: skip
        out = [Trace.from_dict(x) for x in answer["traces"]]
        if on_trace is not None:
            for t in out:
                on_trace(t)
        return RunResult(config, out)

    def close(self) -> None:
        with contextlib.suppress(OSError):
            self._proc.stdin.close()  # end of requests: it finishes what it has and exits
        try:
            self._proc.wait(timeout=60)
        except subprocess.TimeoutExpired:
            self._proc.kill()
            self._proc.wait()
        _done(self._proc)
        self._reader.join(timeout=10)
        self._answers.close()
        self._tmp.cleanup()


def _load(req: dict) -> Project:
    """This checkout's project, as a WorktreeRunner subprocess loads it."""
    top, caller = Path(req["top"]), Path(req["caller"]) if req["caller"] else None
    sys.path[:] = [req["dir"], *_side_paths(sys.path, caller, top)]
    project = load_project(req["spec"])
    use_workdir(project, req["workdir"])
    if req.get("limits"):
        from fiden import concurrency

        concurrency.configure(req["limits"])
    return project


def _answer(req: dict, project: Project, emit, builds: dict | None = None, traces: list | None = None):
    """One request's runs (or scores) in this checkout. `builds`: suite name -> the build, once per
    config (a serving subprocess builds each config's agent once)."""
    from fiden.limits import UsageWait

    suites = {"primary": project.primary, **{g.name: g for g in project.guards}}
    suite = suites.get(req["suite"])
    if suite is None:
        raise ChangeError(f"no suite {req['suite']!r} in {req['spec']}")
    by_id = {c.id: c for c in (project.cases if suite.name == "primary" else suite.cases)}
    missing = [i for i in req["cases"] + [i for i, _ in req.get("jobs") or []] if i not in by_id]
    if missing:
        raise ChangeError(f"{len(missing)} cases are not in this side's {suite.name} suite: {missing[:5]}")
    if req.get("mode") == "score":  # another run's outputs, scored with this checkout's scorer
        from fiden.evals.runner import RunResult, score_outputs

        workers = req.get("score_workers") or project.workers
        scored = score_outputs(traces or [], [by_id[i] for i in req["cases"]], suite.scorer, workers, emit,
                               errors=project.errors, trust_outcomes=req.get("trust_outcomes", True))  # fmt: skip
        return RunResult({}, scored)
    wait = UsageWait(max_wait=req["max_wait"]) if req["max_wait"] is not None else None
    build = None
    if builds is not None:
        from fiden.evals.runtime import _once

        build = builds.setdefault(suite.name, _once(suite.build or project.build))
    return _run(req, project, suite, by_id, emit, wait, build)


def _serve(request_file: str, out_fd: str) -> int:
    """The subprocess side of WorktreeRunner.serving: load the project once, answer requests (one per
    line on stdin) until stdin closes, up to `workers` at once, each answer one line on `out_fd`."""
    from concurrent.futures import ThreadPoolExecutor

    from fiden.tracing.span import Trace

    os.dup2(2, 1)  # the agent's prints go to stderr
    req = json.loads(Path(request_file).read_text())
    out = os.fdopen(int(out_fd), "wb")
    lock = threading.Lock()

    def send(msg: dict) -> None:
        line = (json.dumps(msg, default=str) + "\n").encode()
        with lock:
            out.write(line)
            out.flush()

    try:
        project = _load(req)
    except (SystemExit, KeyboardInterrupt) as exc:
        return _stopped(req, exc)
    except BaseException as exc:
        import traceback

        Path(req["error"]).write_text(f"{type(exc).__name__}: {exc}\n\n{traceback.format_exc()[-4000:]}")
        print(traceback.format_exc(), file=sys.stderr)
        return 1
    builds: dict = {}

    def one(job: dict) -> None:
        try:
            todo = [Trace.from_dict(x) for x in job.pop("traces", None) or []]
            # one run (or score) per request: the caller's pool is the concurrency
            job = {**job, "spec": req["spec"], "workers": 1, "score_workers": 1}
            result = _answer(job, project, None, builds, todo)
            send({"id": job["id"], "traces": [t.to_dict() for t in result.traces]})
        except BaseException as exc:  # an answer for this request; the process serves on
            send({"id": job["id"], "error": f"{type(exc).__name__}: {exc}"})

    pool = ThreadPoolExecutor(
        max(1, req.get("workers") or project.workers or 1), thread_name_prefix="fiden-serve"
    )
    try:
        for line in sys.stdin.buffer:
            if line.strip():
                pool.submit(one, json.loads(line))
    except (SystemExit, KeyboardInterrupt) as exc:
        pool.shutdown(wait=False, cancel_futures=True)
        return _stopped(req, exc)
    finally:
        pool.shutdown(wait=True)
        out.close()
    return 0


def _stopped(req: dict, exc: BaseException) -> int:
    """A side subprocess stopped by the gate (SIGTERM, raised as SystemExit(143)) or by Ctrl-C: it
    says so in its error file, prints no traceback (the gate prints one line, "interrupted"), and
    exits with the signal's code."""
    code = exc.code if isinstance(exc, SystemExit) and isinstance(exc.code, int) else 130
    with contextlib.suppress(OSError):
        Path(req["error"]).write_text("stopped: the gate was interrupted\n")
    return code


def _child(request_file: str) -> int:
    """The subprocess side of WorktreeRunner: run one evaluation of this checkout's project."""
    os.dup2(2, 1)  # the agent's prints go to stderr
    req = json.loads(Path(request_file).read_text())
    try:
        from fiden.tracing.span import Trace

        project = _load(req)
        lock = threading.Lock()
        events = open(req["events"], "a")  # noqa: SIM115 - written to from the evaluation's threads

        def emit(t) -> None:
            with lock:
                events.write(json.dumps(t.to_dict(), default=str) + "\n")
                events.flush()

        traces = None
        if req.get("mode") == "score":
            lines = Path(req["traces"]).read_text().splitlines()
            traces = [Trace.from_dict(json.loads(x)) for x in lines if x]
        result = _answer(req, project, emit, traces=traces)
        events.close()
        body = "".join(json.dumps(t.to_dict(), default=str) + "\n" for t in result.traces)
        tmp = Path(req["result"] + ".tmp")
        tmp.write_text(body)
        tmp.replace(req["result"])
        return 0
    except (SystemExit, KeyboardInterrupt) as exc:  # stopped (the gate's SIGTERM, Ctrl-C): no traceback
        return _stopped(req, exc)
    except BaseException as exc:
        import traceback

        Path(req["error"]).write_text(f"{type(exc).__name__}: {exc}\n\n{traceback.format_exc()[-4000:]}")
        print(traceback.format_exc(), file=sys.stderr)
        return 1


def _run(req: dict, project, suite, by_id: dict, emit, wait, build=None):
    """The runs of one request: scored by this checkout's scorer, or (mode "run") left unscored."""
    from fiden.evals.runner import evaluate

    return evaluate(
        build or suite.build or project.build,
        req["config"],
        [by_id[i] for i in req["cases"]],
        None if req.get("mode") == "run" else suite.scorer,
        trials=req["trials"],
        workers=req.get("workers") or project.workers,
        cassettes=suite.cassettes,
        name=req["name"],
        on_trace=emit,
        replay=suite.replay,
        wait=wait,
        jobs=[(by_id[i], k) for i, k in req["jobs"]] if req.get("jobs") is not None else None,
        score_workers=req.get("score_workers"),
        errors=project.errors,
    )


# -- what changed ---------------------------------------------------------------------------------
_SKIP_DIRS = {
    ".git",
    ".fiden",
    "__pycache__",
    ".venv",
    "venv",
    "node_modules",
    ".pytest_cache",
    ".ruff_cache",
}


def _blob(data: bytes) -> str:
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()  # noqa: S324 - git's blob id


def tree(side: Side) -> dict[str, str]:
    """Every file of the side's checkout (path -> git blob id): the commit's tree for a git ref; for a
    directory, the files git tracks or would (ignored ones left out), else every file but caches."""
    if side.commit is not None:
        out = _git(side.top, "ls-tree", "-r", "-z", side.commit).stdout
        files = {}
        for entry in filter(None, out.split("\0")):
            meta, _, path = entry.partition("\t")
            files[path] = meta.split()[2]
        return files
    if _top(side.top) == side.top:
        out = _git(side.top, "ls-files", "-z", "--cached", "--others", "--exclude-standard").stdout
        paths = [p for p in out.split("\0") if p and (side.top / p).is_file()]
    else:
        paths = []
        for d, dirs, names in os.walk(side.top):
            dirs[:] = sorted(x for x in dirs if x not in _SKIP_DIRS)  # pruned before descending
            paths += [str((Path(d) / f).relative_to(side.top)) for f in names]
    return {p: _blob((side.top / p).read_bytes()) for p in sorted(paths)}


def _read(side: Side, path: str) -> str | None:
    file = side.top / path
    try:
        return file.read_text()
    except (OSError, UnicodeDecodeError):
        return None


_PROMPT_NAME = re.compile(r"prompt|instruction|system|template|persona|guideline|rubric|preamble", re.I)
_MODEL = re.compile(
    r"^(?:[\w.-]+[:/])?(?:claude|gpt|o[1-9]|gemini|llama|mistral|mixtral|command|qwen|deepseek|grok|"
    r"sonnet|opus|haiku|phi|gemma)[\w.:@/-]*$",
    re.I,
)
_PARAMS = {"temperature", "top_p", "top_k", "max_tokens", "max_output_tokens", "max_completion_tokens",
           "seed", "n", "frequency_penalty", "presence_penalty", "max_retries", "timeout", "k",
           "max_steps", "max_iterations", "reasoning_effort", "effort", "thinking_budget"}  # fmt: skip
_PROMPT_FILES = {".prompt", ".j2", ".jinja", ".jinja2", ".mustache", ".hbs", ".liquid"}


def _short(text: Any, n: int = 4000) -> Any:
    return clip(text, n, one_line=False) if isinstance(text, str) else text


def _is_prompt(name: str, value: Any) -> bool:
    return isinstance(value, str) and (bool(_PROMPT_NAME.search(name)) or "\n" in value or len(value) >= 200)


def _is_model(name: str, value: Any) -> bool:
    return isinstance(value, str) and ("model" in name.lower() or bool(_MODEL.match(value.strip())))


def _python_facts(source: str) -> dict | None:
    """What a Python file says about prompts, models and parameters: string constants assigned to a
    name ({name: [values]}), model-name strings anywhere (counted), and number constants given to a
    known model parameter (`temperature=0.2`, `MAX_TOKENS = 512`, counted)."""
    try:
        tree_ = ast.parse(source)
    except SyntaxError:
        return None
    strings: dict[str, list[str]] = {}
    models: Counter = Counter()
    params: Counter = Counter()

    def name_of(target) -> str | None:
        if isinstance(target, ast.Name):
            return target.id
        if isinstance(target, ast.Attribute):
            return target.attr
        if isinstance(target, ast.Constant) and isinstance(target.value, str):
            return target.value  # a dict key
        return None

    def number(node) -> bool:
        return (
            isinstance(node, ast.Constant)
            and isinstance(node.value, (int, float))
            and not isinstance(node.value, bool)
        )

    for node in ast.walk(tree_):
        pairs = []
        if isinstance(node, ast.Assign):
            pairs = [(name_of(t), node.value) for t in node.targets]
        elif isinstance(node, (ast.AnnAssign, ast.AugAssign)) and node.value is not None:
            pairs = [(name_of(node.target), node.value)]
        elif isinstance(node, ast.Dict):
            pairs = [(name_of(k), v) for k, v in zip(node.keys, node.values, strict=False) if k is not None]
        elif isinstance(node, ast.Call):
            pairs = [(k.arg, k.value) for k in node.keywords if k.arg]
        for name, value in pairs:
            if name is None:
                continue
            if isinstance(value, ast.Constant) and isinstance(value.value, str):
                strings.setdefault(name, []).append(value.value)
            elif number(value) and name.lower() in _PARAMS:
                params[f"{name}={value.value}"] += 1
        text = node.value.strip() if isinstance(node, ast.Constant) and isinstance(node.value, str) else ""
        if text and len(text) <= 80 and " " not in text and _MODEL.match(text):
            models[text] += 1
    return {"strings": strings, "models": models, "params": params}


def _counter_change(where: str, a: Counter, b: Counter) -> dict | None:
    gone, new = sorted((a - b).elements()), sorted((b - a).elements())
    if not gone and not new:
        return None
    return {
        "where": where,
        "base": ", ".join(dict.fromkeys(gone)) or None,
        "head": ", ".join(dict.fromkeys(new)) or None,
    }


def describe_change(base: Side, head: Side) -> dict:
    """The change from base to head: files added, modified and deleted; the config's changed keys; and
    the prompts, models and parameters that changed, where they can be found (the config, prompt files,
    and string or number constants in changed Python files). What is not listed may still have changed:
    code that builds a prompt at run time is a changed file, not a changed prompt."""
    a, b = base.files, head.files
    files = [{"path": p, "status": "deleted"} for p in sorted(set(a) - set(b))]
    files += [{"path": p, "status": "added"} for p in sorted(set(b) - set(a))]
    files += [{"path": p, "status": "modified"} for p in sorted(set(a) & set(b)) if a[p] != b[p]]
    files.sort(key=lambda f: f["path"])
    out: dict = {"base": base.to_dict(), "head": head.to_dict(), "files": files, "config": {},
                 "prompts": [], "models": [], "params": []}  # fmt: skip
    bc = base.project.base_config if base.project else {}
    hc = head.project.base_config if head.project else {}
    for key in sorted(set(bc) | set(hc), key=str):
        x, y = bc.get(key), hc.get(key)
        if x == y:
            continue
        out["config"][key] = {"base": _short(x, 400), "head": _short(y, 400)}
        entry = {"where": f"config: {key}", "base": _short(x), "head": _short(y)}
        if _is_prompt(str(key), x) or _is_prompt(str(key), y):
            out["prompts"].append(entry)
        elif _is_model(str(key), x) or _is_model(str(key), y):
            out["models"].append(entry)
        else:
            out["params"].append(entry)
    for f in files:
        path = f["path"]
        old = _read(base, path) if f["status"] != "added" else ""
        new = _read(head, path) if f["status"] != "deleted" else ""
        if old is None or new is None:
            continue  # binary
        suffix = Path(path).suffix.lower()
        if suffix in _PROMPT_FILES or (
            "prompt" in path.lower() and suffix in {".txt", ".md", ".yaml", ".yml", ""}
        ):
            out["prompts"].append({"where": path, "base": _short(old) or None, "head": _short(new) or None})
            continue
        if suffix != ".py":
            continue
        fa, fb = _python_facts(old), _python_facts(new)
        if fa is None or fb is None:
            continue
        sa, sb = fa["strings"], fb["strings"]
        for name in sorted(set(sa) | set(sb)):
            x, y = sa.get(name, []), sb.get(name, [])
            if x == y:
                continue
            xs, ys = "\n---\n".join(x) or None, "\n---\n".join(y) or None
            entry = {"where": f"{path}: {name}", "base": _short(xs), "head": _short(ys)}
            if any(_is_prompt(name, v) for v in x + y):
                out["prompts"].append(entry)
            elif "model" in name.lower() and any(_MODEL.match(v.strip()) for v in x + y):
                out["models"].append(entry)
        moved = _counter_change(path, fa["models"], fb["models"])
        if moved and not any(m["where"].startswith(f"{path}: ") for m in out["models"]):
            out["models"].append(moved)
        changed = _counter_change(path, fa["params"], fb["params"])
        if changed:
            out["params"].append(changed)
    return out


def change_lines(diff: dict, limit: int = 12) -> list[str]:
    """The change in a few lines, for the terminal."""
    b, h = diff["base"], diff["head"]

    def label(s: dict) -> str:
        return f"{s['ref']} ({s['commit'][:12]})" if s.get("commit") else s["ref"]

    files = diff["files"]
    lines = [f"CHANGE {label(b)} -> {label(h)}: {len(files)} file{'s' * (len(files) != 1)} changed"]
    for f in files[:limit]:
        lines.append(f"  {f['status']:<8} {f['path']}")
    if len(files) > limit:
        lines.append(f"  ... {len(files) - limit} more in gate.json")
    for kind in ("prompts", "models", "params"):
        for e in diff[kind][:limit]:
            lines.append(f"  {kind[:-1]:<8} {e['where']}" + _arrow(e))
    return lines


def _arrow(e: dict) -> str:
    def one(v):
        if v is None:
            return "(none)"
        return clip(str(v), 40)

    return f": {one(e['base'])} -> {one(e['head'])}"


# -- the gate -------------------------------------------------------------------------------------
def _loaded(side: Side) -> Project:
    """A side's project, once `load_side` has loaded it."""
    if side.project is None:
        raise RuntimeError(f"fiden certify: the {side.name} side's project is not loaded")
    return side.project


def certify(
    base: str,
    head: str = "HEAD",
    spec: str | None = None,
    *,
    start: str | Path | None = None,
    workdir: str | Path | None = None,
    copy_ignored: list[str] | tuple[str, ...] = (),
    limits: dict[str, int] | None = None,
    candidate: dict | None = None,
    prepare: Callable[[Project, str], None] | None = None,
    refuse: Callable[[dict, Side, Side], Any] | None = None,
    then: Callable[[Any, Project, Project], None] | None = None,
    **gate: Any,
):
    """The held-out gate for the change from `base` to `head` (git refs, or directories holding a
    checkout). `spec` names the project as in the caller's checkout (`module:attr` or
    `path/file.py:attr`); `start` is where in the checkout it is loaded from (default: the working
    directory); `workdir` is where the result cache, gate ledger and history live (default: the
    project's own, outside any temporary checkout). `copy_ignored` names git-ignored files or
    directories (relative to `start`) to copy into each worktree; `limits` is fiden.toml's
    [concurrency] for the subprocesses. `candidate` is the config the head's code runs (all of it or
    only its changes to the head's own config; default: the head's own config), for a candidate that
    is both a commit and a config (`fiden optimize --proposers code`); the base side always runs its
    own. The rest goes to `fiden.actions.run_gate`; its `concurrency` (agent runs at once) applies
    inside each side's subprocess too. Returns its GateRun, with `diff` set.

    The sealed gate (`fiden.sealed.gate`) hooks in three places: `prepare(project, side name)` on each
    side's project once it is loaded (it seals the test split), `refuse(diff, base, head)` before
    anything runs (a GateRun it returns is the verdict: the change touches what judges it), and
    `then(run, base project, head project)` after the gate, while both checkouts still exist."""
    from fiden.actions import run_gate

    if not spec:
        raise ValueError("no project: pass PROJECT (module:attr) or set `project` in fiden.toml")
    if "head" in gate:
        raise TypeError("certify takes the head as a ref or directory: no head argument")
    start = Path(start or Path.cwd()).resolve()
    caller = _top(start)
    rel = start.relative_to(caller) if caller is not None else Path()
    check_sides(base, head, caller, progress=gate.get("progress", True))
    with worktrees() as add:
        sides = [open_side("base", base, caller, rel, add), open_side("head", head, caller, rel, add)]
        copies = _ignored_files(copy_ignored, start, caller)
        for side in sides:
            if side.worktree:
                _copy_into(copies, caller, side.top)
            side.files = tree(side)
            side.project = load_side(side, side_spec(spec, caller, side), caller)
            if prepare is not None:
                prepare(side.project, side.name)
        b, h = sides
        bp, hp = _loaded(b), _loaded(h)
        if bp.code() == hp.code() and b.files != h.files:
            # a code version the project declares itself, the same on both sides of a change: the cache
            # would answer the head with the base's runs. Make each side's its own.
            for side in sides:
                ident = (
                    side.commit[:12]
                    if side.commit
                    else hashlib.sha256(json.dumps(side.files, sort_keys=True).encode()).hexdigest()[:12]
                )
                _loaded(side).code_version = f"{_loaded(side).code_version}@{ident}"
        shared = Path(workdir) if workdir is not None else _outside(Path(bp.workdir), b, caller)
        shared = shared.resolve()
        for side in sides:
            use_workdir(_loaded(side), shared)
            # the head's code never gets the shared work dir: its runs come back to this process, which
            # alone caches them, after the base side has scored them
            _loaded(side).runner = WorktreeRunner(side, side_spec(spec, caller, side), shared, caller,
                                                  workers=gate.get("concurrency"), limits=limits,
                                                  scratch=side is h)  # fmt: skip
        diff = {"project": bp.name, **describe_change(b, h)}
        refused = refuse(diff, b, h) if refuse is not None else None
        if refused is not None:
            refused.diff = diff
            return refused
        config = hp.base_config if candidate is None else candidate
        run = run_gate(bp, config, head=hp, **gate)
        run.diff = diff
        if then is not None:
            then(run, bp, hp)
        return run


class Checkouts:
    """Checkouts of the project's repository at given commits, for an optimizer whose candidates are
    code changes (`fiden.optimize.code`): each commit in a fresh `git worktree` (with the git-ignored
    files `copy_ignored` names copied in), its project loaded from there as `fiden gate --base/--head`
    loads a head (`load_side`), and its runs made there in a subprocess (`WorktreeRunner`, with a
    scratch work dir of its own), so a candidate is evaluated exactly as a later
    `fiden gate --base BASE --head COMMIT` would run it.

    `spec` names the project as in the caller's checkout and `start` is where in it the project is
    loaded from (default: the working directory), as for `certify`. Use it as a context manager (the
    optimizer opens it for its run): on exit every worktree is removed. Commits made in them stay in
    the repository; `keep` gives one a ref (`refs/fiden/code/<sha>`) so git never collects it."""

    REFS = "refs/fiden/code"

    def __init__(self, spec: str, start: str | Path | None = None, *, copy_ignored: list[str] | tuple[str, ...] = (),
                 limits: dict[str, int] | None = None, workers: int | None = None):  # fmt: skip
        if not spec:
            raise ValueError("no project: code changes need the project's spec (module:attr or file.py:attr)")
        self.spec = spec
        self.start = Path(start or Path.cwd()).resolve()
        top = _top(self.start)
        if top is None:
            raise ChangeError(f"{self.start} is not in a git repository: code changes are commits in one")
        self.repo, self.rel = top, self.start.relative_to(top)
        self.copies = _ignored_files(list(copy_ignored), self.start, top)
        self.limits, self.workers = dict(limits or {}), workers
        self._trees: Worktrees | None = None
        self._projects: dict[str, Project] = {}
        self._base: str | None = None

    def __enter__(self) -> Checkouts:
        self.open()
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def open(self) -> Worktrees:
        if self._trees is None:
            self._trees = Worktrees(prefix="fiden-code-")
        return self._trees

    def close(self) -> None:
        if self._trees is not None:
            self._trees.close()
        self._trees = None
        self._projects.clear()

    def base(self) -> str:
        """The commit code changes start from: HEAD when first asked. Refused when tracked files have
        uncommitted changes: the base config runs on the working tree, the candidates on commits, so
        the two would differ by more than the candidate's own change."""
        if self._base is None:
            commit = resolve(self.repo, "HEAD")
            if commit is None:
                raise ChangeError(f"{self.repo} has no commit yet: commit the agent first")
            dirty = [
                x
                for x in _git(self.repo, "status", "--porcelain", "--untracked-files=no").stdout.splitlines()
                if x
            ]
            if dirty:
                files = ", ".join(line[3:] for line in dirty[:5])
                raise ChangeError(f"{self.repo} has uncommitted changes to tracked files ({files}): commit or "
                                  "stash them first, so code candidates (commits on HEAD) differ from the base "
                                  "only by their own change")  # fmt: skip
            self._base = commit
        return self._base

    def checkout(self, commit: str, name: str) -> Path:
        """A fresh worktree at `commit` (its top directory), with the `copy_ignored` files in it."""
        top = self.open().add(self.repo, commit, name).resolve()
        _copy_into(self.copies, self.repo, top)
        return top

    def remove(self, top: Path) -> None:
        if self._trees is not None:
            self._trees.remove(top)

    def keep(self, commit: str) -> str:
        """A ref for `commit` (`refs/fiden/code/<sha>`), so it outlives the run: gate it with
        `fiden gate --base BASE --head REF`."""
        ref = f"{self.REFS}/{commit[:12]}"
        _git(self.repo, "update-ref", ref, commit)
        return ref

    def drop(self, ref: str) -> None:
        if ref.startswith(self.REFS + "/"):
            _git(self.repo, "update-ref", "-d", ref, check=False)

    def project(self, commit: str, base: Project) -> Project:
        """The project as `commit` has it, loaded from a fresh worktree, its runs made there (taken once
        per commit). `base` is the project the optimizer runs: its work dir is shared (the result cache,
        the split's record), and when it declares the same code version the commit's is made its own."""
        if commit in self._projects:
            return self._projects[commit]
        top = self.checkout(commit, f"code-{commit[:12]}")
        side = Side("head", commit, top, top / self.rel, commit=commit, worktree=True)
        workdir = Path(base.workdir).resolve()
        spec = side_spec(self.spec, self.repo, side)
        project = load_side(side, spec, self.repo, workdir=workdir)
        if project.errors is None and base.errors is not None:
            project.errors = base.errors  # fiden.toml's [errors] apply to every checkout of the project
        project.workers = base.workers  # as many runs at once on both sides
        if project.code() == base.code():  # a declared code version: the cache must not mix them
            project.code_version = f"{project.code_version}@{commit[:12]}"
        project.runner = WorktreeRunner(side, spec, workdir, self.repo, workers=self.workers or base.workers,
                                        limits=self.limits, scratch=True)  # fmt: skip
        self._projects[commit] = project
        return project


def _ignored_files(paths, start: Path, caller: Path | None) -> list[Path]:
    """The caller-checkout paths named by `copy_ignored`, each checked: inside the checkout, there,
    and ignored by git (a tracked file is already in every worktree, at that side's version)."""
    if not paths:
        return []
    if caller is None:
        raise ChangeError("--copy-ignored needs a git checkout to copy from")
    out = []
    for p in paths:
        full = (start / p).resolve() if not Path(p).is_absolute() else Path(p).resolve()
        if not _within(full, caller):
            raise ChangeError(f"--copy-ignored {p}: outside the checkout {caller}")
        if not full.exists():
            raise ChangeError(f"--copy-ignored {p}: no such file or directory")
        rel = full.relative_to(caller).as_posix()
        if _git(caller, "ls-files", "--", rel).stdout.strip():
            raise ChangeError(f"--copy-ignored {p}: git tracks it, so each side has its own version already")
        if _git(caller, "check-ignore", "-q", "--", rel, check=False).returncode != 0:
            raise ChangeError(f"--copy-ignored {p}: not ignored by git (add it to .gitignore, or commit it)")
        out.append(full)
    return out


def _copy_into(paths: list[Path], caller: Path | None, top: Path) -> None:
    import shutil

    for src in paths:
        dest = top / src.relative_to(caller)
        dest.parent.mkdir(parents=True, exist_ok=True)
        if src.is_dir():
            shutil.copytree(src, dest, symlinks=True, dirs_exist_ok=True)
        else:
            shutil.copy2(src, dest, follow_symlinks=False)


def _outside(workdir: Path, side: Side, caller: Path | None) -> Path:
    """The project's work dir, moved out of a temporary checkout into the caller's own."""
    if not workdir.is_absolute():
        return Path.cwd() / workdir
    if side.worktree and _within(workdir.resolve(), side.top):
        return (caller or Path.cwd()) / workdir.resolve().relative_to(side.top)
    return workdir


if __name__ == "__main__":
    import signal

    # SIGTERM (the gate stopping its sides) runs this process's cleanup, as Ctrl-C does: a project that
    # started servers of its own closes them instead of leaving them behind
    def _exit(*_):
        raise SystemExit(143)

    signal.signal(signal.SIGTERM, _exit)
    sys.exit(_serve(sys.argv[2], sys.argv[3]) if sys.argv[1] == "--serve" else _child(sys.argv[1]))
