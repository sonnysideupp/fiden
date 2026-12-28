"""Where traces and experiments already live: the platforms `fiden start`, `fiden doctor` and
`fiden verify` read, found from environment variables.

A platform is a `Platform`: its name, the environment variables that configure it (secret ones are
only ever checked for presence), and up to two readers built on its importer's API client:

- `recent(window)`: the traces of a bounded recent window (`fiden start`);
- `experiment(name, window)`: one experiment's runs with their scores (`fiden verify`), as traces
  whose `meta` names the dataset item each run was for.

Langfuse, LangSmith and Phoenix are built in. Another importer registers itself with `register(...)`
when its module is imported (add the module to `_BUILTINS`), or from an installed package through the
`fiden.platforms` entry point group, whose entry points name a `Platform` or a function returning one.
Nothing here sends anything anywhere: the readers only read, with the clients' pacing and retries."""

from __future__ import annotations

import importlib
import os
import sys
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field

from fiden.tracing.span import Trace

ENTRY_POINT_GROUP = "fiden.platforms"


class PlatformError(RuntimeError):
    """A platform could not be read: missing keys, an unknown experiment, an HTTP error. The message
    never holds a credential (the API clients mask them)."""


@dataclass
class Window:
    """What to read: runs started in [since, until), at most `limit` traces (`max_rows` raw rows),
    `rate` requests a minute (None: the client's default)."""

    since: float
    until: float | None = None
    limit: int = 500
    max_rows: int | None = None
    rate: float | None = None
    progress: Callable[[str], None] = field(default=lambda m: None)
    environ: Mapping[str, str] | None = None

    @property
    def env(self) -> Mapping[str, str]:
        return os.environ if self.environ is None else self.environ

    @property
    def rows(self) -> int:
        """Raw rows (spans, runs, observations) to read at most: `max_rows`, else 50 per trace."""
        return self.max_rows or self.limit * 50

    def newest(self, traces: list[Trace], capped: bool) -> list[Trace]:
        """The `limit` newest traces. When the row cap stopped the read (`capped`), the oldest trace
        read is likely cut (rows come newest first), so it is left out."""
        traces = sorted(traces, key=lambda t: t.start, reverse=True)
        if capped and len(traces) > 1:
            traces = traces[:-1]
        return sorted(traces[: self.limit], key=lambda t: t.start)


@dataclass(frozen=True)
class Platform:
    name: str
    title: str
    secrets: tuple[str, ...]  # env vars holding credentials: presence is reported, never values
    settings: tuple[str, ...] = ()  # other env vars it reads (host, project): safe to show
    required: tuple[tuple[str, ...], ...] = ()  # each tuple: at least one of these must be set
    setup: str = ""  # one line: how to configure it
    experiment_syntax: str = ""  # how `fiden verify` names one of its experiments
    recent: Callable[[Window], list[Trace]] | None = None
    experiment: Callable[[str, Window], list[Trace]] | None = None
    where: Callable[[Mapping[str, str]], str] | None = None  # host / project, no secrets

    def configured(self, env: Mapping[str, str] | None = None) -> bool:
        """Every required variable group has a value: the platform can be read."""
        env = os.environ if env is None else env
        return bool(self.required) and all(any(_set(env, k) for k in group) for group in self.required)

    def partly_configured(self, env: Mapping[str, str] | None = None) -> bool:
        """Some of its variables are set but not all it needs: a likely mistake."""
        env = os.environ if env is None else env
        return not self.configured(env) and any(_set(env, k) for g in self.required for k in g)

    def missing(self, env: Mapping[str, str] | None = None) -> list[str]:
        env = os.environ if env is None else env
        return [" or ".join(g) for g in self.required if not any(_set(env, k) for k in g)]


def _set(env: Mapping[str, str], key: str) -> bool:
    return bool((env.get(key) or "").strip())


_REGISTRY: dict[str, Platform] = {}
_LOADED = False
# Modules that register a platform when imported, in the order `fiden start` prefers them.
_BUILTINS = ("fiden.onboard.builtin",)


def register(platform: Platform) -> Platform:
    """Make a platform available to `fiden start`, `doctor` and `verify` (a later one of the same
    name replaces it)."""
    _REGISTRY[platform.name] = platform
    return platform


def _load() -> None:
    global _LOADED
    if _LOADED:
        return
    _LOADED = True
    for mod in _BUILTINS:
        importlib.import_module(mod)
    from importlib.metadata import entry_points

    for ep in entry_points(group=ENTRY_POINT_GROUP):
        if ep.name in _REGISTRY:
            continue
        try:
            obj = ep.load()
            register(obj() if callable(obj) and not isinstance(obj, Platform) else obj)
        except Exception as exc:  # a broken plugin must not break fiden's own commands
            print(f"[fiden] could not load platform {ep.name!r} ({ep.value}): {exc}", file=sys.stderr)


def platforms() -> list[Platform]:
    """Every registered platform, built-ins first."""
    _load()
    return list(_REGISTRY.values())


def get(name: str) -> Platform | None:
    _load()
    return _REGISTRY.get(name)


def detect(env: Mapping[str, str] | None = None) -> list[Platform]:
    """The platforms the environment configures, in preference order."""
    return [p for p in platforms() if p.configured(env)]
