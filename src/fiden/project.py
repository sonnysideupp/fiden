"""A Project ties an agent to fiden: how to build it from a config, what it is tested on, how
answers are scored, and what the optimizer may change. The CLI loads one by `module:attribute`."""

from __future__ import annotations

import contextlib
import hashlib
import importlib
import sqlite3
import subprocess
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from fiden.attribution import ErrorRules
from fiden.errors import Refused
from fiden.evals.cases import Case, Splits, assignments, case_text, scheme, split
from fiden.evals.gate import fingerprint
from fiden.evals.scoring import Scorer
from fiden.optimize.space import SearchSpace


@dataclass
class Suite:
    """A set of cases scored one way. Guard suites protect what the optimizer is not targeting: other
    components of a multi-agent system (with their own `build`), the end-to-end task, safety cases."""

    name: str
    cases: list[Case]
    scorer: Scorer
    build: Callable[[dict], Callable[..., Any]] | None = None  # None: the project's build
    cassettes: Any = None
    trials: int | None = None
    replay: set[str] | None = None  # components replayed from cassettes besides tools/retrievers
    # The fingerprint of the test set these cases are, when they are one (the end-to-end test set
    # guarding a component search): the gate ledger counts each candidate they judge against it too.
    ledger: str | None = None


@dataclass
class Project:
    name: str
    build: Callable[[dict], Callable[..., Any]]
    base_config: dict
    cases: list[Case]
    scorer: Scorer
    space: SearchSpace = field(default_factory=SearchSpace)
    guards: list[Suite] = field(default_factory=list)
    fractions: tuple[float, float, float] = (0.6, 0.2, 0.2)  # train / validation / test
    case_text: Callable[[Case], str] | None = case_text  # what near-duplicate detection compares
    max_similarity: float = 0.6  # cases at least this similar are near-duplicates: same group, same split
    embed: Callable[[list[str]], list[list[float]]] | None = None  # also merge paraphrases (local embedder)
    max_cosine: float = 0.92
    split_salt: str = "fiden"
    trials: int = 1
    workers: int = 1
    cassettes: Any = None
    replay: set[str] | None = None  # e.g. {"planner"}: hold an upstream LLM fixed while testing downstream
    # part of the result-cache key; None: the content of the source the project loads (`code()`)
    code_version: str | None = None
    workdir: str = ".fiden"
    groundtruth: Any = None  # a fiden.groundtruth.GroundTruthSpec: drafting brief, extra keys, verify
    # What counts as a tool error, and how infra errors are retried (fiden.attribution.ErrorRules);
    # None: `[errors]` in fiden.toml, else the defaults
    errors: ErrorRules | None = None
    testgen: Any = None  # a fiden.evals.testsets.CaseSpec: how `tests generate --to-power` writes a case
    behavior: str | None = None  # intended behavior; default: BEHAVIOR.md (see fiden.behavior)
    # Where the agent runs: None runs it in this process; a `fiden.certify.WorktreeRunner` runs each
    # evaluation in a subprocess inside the project's own checkout (`fiden gate --base/--head`). Called
    # as runner(suite, config, cases, trials=, name=, on_trace=, wait=, jobs=, score_workers=) -> RunResult;
    # `jobs`, when given, is the (case, trial) runs to make, the others being in the result cache.
    runner: Callable[..., Any] | None = field(default=None, repr=False, compare=False)
    # A sealed project (fiden.sealed): its test split is the sealed store's gate set, placeholders
    # outside the gate's own process. Set by `fiden.actions.configured_project` and the sealed gate.
    sealed: Any = field(default=None, repr=False, compare=False)
    _splits: tuple[str, Splits] | None = field(default=None, init=False, repr=False, compare=False)

    def __post_init__(self):
        if self.behavior is None:
            from fiden import behavior

            self.behavior = behavior.text()
        for scorer in [self.scorer, *(g.scorer for g in self.guards)]:
            bind = getattr(scorer, "bind_workdir", None)  # cache_verdicts() stores verdicts here
            if bind is not None:
                bind(self.workdir)

    def splits(self) -> Splits:
        """The train / val / test split (`fiden.evals.cases.split`), keeping every assignment the
        evidence store recorded. Reading it writes nothing: a run records it first (`keep_splits`)."""
        key = fingerprint(self.cases, self.scorer)  # re-split if the cases change
        if self.sealed is not None:
            key += self.sealed.key
        if self._splits is None or self._splits[0] != key:  # embedding is not free: split once
            from fiden.evals.evidence import EvidenceStore

            store = EvidenceStore(self.workdir)
            sch = scheme(self.split_salt, self.fractions)
            try:  # nothing (and no store made) before anything ran
                recorded = store.split_records(sch)
            except (sqlite3.Error, OSError) as exc:
                raise self._unrecorded(store, "read", exc) from exc
            finally:
                store.close()
            made = split(self.cases, self.fractions, self.split_salt, self.case_text, self.max_similarity,
                         self.embed, self.max_cosine, recorded=recorded)  # fmt: skip
            if self.sealed is not None:  # the test split is the sealed gate set, never a repository case
                made = self.sealed.apply(made)
            self._splits = (key, made)
        return self._splits[1]

    def keep_splits(self) -> None:
        """Record the current split's new assignments (`splits`) in the evidence store. Every run
        calls it before it is made, with or without the result cache: a split assignment is
        evidence, not a cached result. A store it cannot write raises `SplitsNotRecorded`."""
        from fiden.evals.evidence import EvidenceStore

        made = self.splits()
        store = EvidenceStore(self.workdir)
        sch = scheme(self.split_salt, self.fractions)
        try:
            recorded = store.split_records(sch)
            placeholders = {c.id for c in made.test if c.meta.get("sealed")}  # not cases: never recorded
            new = {k: v for k, v in assignments(made).items() if k not in recorded and k not in placeholders}
            if new:
                store.record_splits(sch, new)
        except (sqlite3.Error, OSError) as exc:
            raise self._unrecorded(store, "record", exc) from exc
        finally:
            store.close()

    def _unrecorded(self, store, verb: str, exc: Exception) -> Exception:
        from fiden.errors import SplitsNotRecorded

        return SplitsNotRecorded(
            f"fiden: cannot {verb} the split of {self.name}'s cases in {store.path} ({exc}). Each case's split "
            "is recorded before anything runs on it, so that adding cases never moves one (a test case later "
            "trained on). Make the work dir writable (or set workdir to one that is) and run again"
        )

    def code(self) -> str:
        """The code version runs are keyed on: `code_version` when the project declares one, else the
        content of the source its builds and scorers load (`fiden.provenance`), taken once per Project."""
        if self.code_version is not None:
            return self.code_version
        from fiden.provenance import code_digest

        return code_digest(self)

    @property
    def primary(self) -> Suite:
        return Suite("primary", self.cases, self.scorer, None, self.cassettes, self.trials, self.replay)


def git_head(cwd: str | None = None) -> str:
    """HEAD plus a hash of uncommitted changes to tracked files: what run history records as the code
    a run was on. (Runs are keyed on `Project.code()`, which also sees untracked files.)"""
    try:
        from fiden.provenance import internal

        def git(*args: str) -> str:
            with internal():  # fiden's own subprocess, not one the agent started (fiden.footprint)
                out = subprocess.run(["git", *args], capture_output=True, text=True, cwd=cwd, check=True)  # noqa: S603, S607 - argument list, no shell; git from PATH, as the user's shell finds it
            return out.stdout

        sha = git("rev-parse", "HEAD").strip()[:12]
        changes = git("diff", "HEAD")
        return sha + (f"+{hashlib.sha256(changes.encode()).hexdigest()[:8]}" if changes else "")
    except (OSError, subprocess.CalledProcessError):
        return f"unversioned-{time.time_ns()}"  # never matches a cached result


class NotLoadable(Refused, ImportError):
    """A spec (`file.py:attr`, `package.module:attr`) names a file, module or attribute that is not
    there, or an object of the wrong kind: a mistake in the name, not in the code it names. The
    command line prints the message and exits 64 (`fiden.exit_codes.USAGE`). An ImportError too, so
    callers that catch import failures catch it."""


class ImportFailed(ImportError):
    """The user's own module raised while it was imported (a SyntaxError, a missing dependency of
    theirs, an exception at module level). `__cause__` is that exception: the command line prints its
    traceback, then "error importing your project x.py: <exc>", and exits 70 (`fiden.exit_codes`),
    without calling it an internal error of fiden's."""

    def __init__(self, target: str, what: str, exc: BaseException):
        super().__init__(f"error importing your {what} {target}: {type(exc).__name__}: {exc}")
        self.target, self.what = target, what


def _shown(target: str) -> str:
    """A file target as the user would write it: relative to the working directory when inside it."""
    try:
        return str(Path(target).resolve().relative_to(Path.cwd().resolve()))
    except ValueError:
        return target


def _missing(exc: ModuleNotFoundError, name: str) -> bool:
    """Whether `exc` says the module `name` itself (or a package on its path) is not there, rather
    than something it imports."""
    missing = exc.name or ""
    return bool(missing) and (name == missing or name.startswith(missing + "."))


def load_attr(spec: str, default: str, fresh: bool = False, what: str = "code"):
    """The object at `package.module:attr` or `path/to/file.py:attr` (attr defaults to `default`).
    `fresh` re-imports the module, so a long-running process (fiden loop) sees new code.

    A file, module or attribute that is not there raises NotLoadable; the module raising while it is
    imported raises ImportFailed (from the module's exception). `what` names it in those messages."""
    target, _, attr = spec.partition(":")
    attr = attr or default
    shown = _shown(target) if target.endswith(".py") else target
    if target.endswith(".py"):
        path = Path(target).resolve()
        if not path.is_file():
            raise NotLoadable(f"fiden: no {what} at {shown}: no such file")
        with contextlib.suppress(ValueError):
            sys.path.remove(str(path.parent))
        sys.path.insert(0, str(path.parent))  # first, so this file wins over same-named modules
        name = path.stem
        cached = sys.modules.get(name)
        if cached is not None and Path(getattr(cached, "__file__", "") or "").resolve() != path:
            del sys.modules[name]  # another file with the same name was loaded before: load this one
    else:
        if str(Path.cwd()) not in sys.path:
            sys.path.insert(0, str(Path.cwd()))
        name = target
    try:
        module = importlib.import_module(name)
        if fresh:
            module = importlib.reload(module)
    except ModuleNotFoundError as exc:
        if _missing(exc, name):
            raise NotLoadable(f"fiden: no {what} at {shown}: no module named {exc.name!r}") from None
        raise ImportFailed(shown, what, exc) from exc
    except Refused:  # fiden itself refused while the module ran (a damaged work-dir store): its message
        raise
    except Exception as exc:  # noqa: BLE001 - whatever the user's module raised, reported as theirs
        raise ImportFailed(shown, what, exc) from exc
    try:
        return getattr(module, attr)
    except AttributeError:
        raise NotLoadable(
            f"fiden: {shown} has no {attr!r}: define {attr} there, or name it as {shown}:NAME"
        ) from None


def load_project(spec: str, fresh: bool = False) -> Project:
    """`package.module:attr` or `path/to/file.py:attr`; attr may be a Project or a zero-arg factory.
    `fresh` re-imports the module, so a long-running process (fiden loop) sees new cases."""
    obj = load_attr(spec, "project", fresh, what="project")
    project = obj() if callable(obj) and not isinstance(obj, Project) else obj
    if not isinstance(project, Project):
        raise NotLoadable(f"fiden: {spec} is a {type(project).__name__}, not a fiden Project")
    return project
