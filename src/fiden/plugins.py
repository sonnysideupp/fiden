"""One registry for everything fiden can be extended with: trace platforms, trace sources, sinks,
trainers and model providers.

A `Registry` maps a name to a plugin. Three things fill it, and a name is looked up in this order:

1. `register(name, obj)` at run time (a test, or code that sets fiden up): it replaces the others;
2. the built-ins, given as `"module:attr"` references when the registry is made;
3. an installed package's entry points in the registry's group (`[project.entry-points."fiden.sinks"]`
   and so on), whose values are references too.

Nothing is imported until it is used: `names()` and `entries()` read references and entry-point
metadata only, and `get(name)` imports the one module it needs (entry points are not even read when
the name is a built-in), so `fiden --help` costs nothing per plugin. A built-in shadows an installed
plugin of the same name; `fiden plugins` shows both.

Errors say what to do. An unknown name is `UnknownPlugin` (a `ValueError`) listing the names there
are; a plugin that cannot be imported or is not what its kind needs is `PluginError` (a `Refused`:
the command line prints it and exits 64, without a traceback), naming the plugin, the package it came
from and the error. `load_all()`, which commands that offer every plugin use (`fiden start`, `fiden
doctor`), warns about a broken one on stderr and goes on without it.

The registries themselves are at the bottom of this module; each kind's own module re-exports its
registry with the helpers it always had (`fiden.onboard.platforms.register`, `fiden.llm.register`,
`fiden.train.register_trainer`, `fiden.sinks.SINKS`). `docs/integrations/plugins.md` shows a plugin
of every kind."""

from __future__ import annotations

import importlib
import sys
from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from fiden.errors import Refused

if TYPE_CHECKING:
    import argparse

    from fiden.llm import ChatModel
    from fiden.onboard.platforms import Platform
    from fiden.sinks.base import Sink
    from fiden.tracing.sources import TraceSource
    from fiden.train.backends import Trainer

BUILTIN = "builtin"
RUNTIME = "registered"


class UnknownPlugin(ValueError):
    """No plugin of this kind has the name; the message lists the ones there are."""

    def __init__(self, kind: str, name: str, available: list[str]):
        self.kind, self.name, self.available = kind, name, available
        super().__init__(f"unknown {kind} {name!r}; available: {', '.join(available) or 'none'}")


class PluginError(Refused):
    """A plugin could not be loaded: its module failed to import, it has no such attribute, or it is
    not what its kind needs. The message names the plugin, where it came from and the error."""


@dataclass(frozen=True)
class Entry:
    """One registered name, as `fiden plugins` lists it: where it comes from (`builtin`,
    `registered` at run time, or the distribution whose entry point names it) and its reference.
    `shadowed` marks an entry point hidden by a built-in or registered plugin of the same name."""

    kind: str
    group: str
    name: str
    source: str
    ref: str
    shadowed: bool = False


def _ref(obj: Any) -> str:
    if isinstance(obj, str):
        return obj
    module = getattr(obj, "__module__", None) or type(obj).__module__
    qual = getattr(obj, "__qualname__", None) or type(obj).__qualname__
    return f"{module}:{qual}"


def _import(ref: str) -> Any:
    module, sep, attr = ref.partition(":")
    if not sep or not module or not attr:
        raise ValueError(f"{ref!r} is not a module:attr reference")
    obj: Any = importlib.import_module(module)
    for part in attr.split("."):
        obj = getattr(obj, part)
    return obj


class LazyChoices:
    """A registry's names as argparse `choices`, read when argparse first looks at them (to check a
    value or print help), not when the parser is built. See `Registry.offer`."""

    def __init__(self, names: Callable[[], list[str]]):
        self._names = names

    def __iter__(self) -> Iterator[str]:
        return iter(self._names())

    def __contains__(self, value: object) -> bool:
        return value in self._names()

    def __len__(self) -> int:
        return len(self._names())

    def __repr__(self) -> str:
        return repr(self._names())


class Registry[T]:
    """Plugins of one `kind` by name: `builtins` (name -> "module:attr", lazy), the entry points of
    `group`, and whatever is `register`ed. `adapt` turns a loaded object into the plugin (a factory
    called, a type checked) and raises `TypeError` when it is not one; it runs once per plugin."""

    def __init__(
        self,
        kind: str,
        group: str,
        builtins: Mapping[str, str],
        *,
        adapt: Callable[[Any], T] | None = None,
    ):
        self.kind, self.group = kind, group
        self._builtins = dict(builtins)
        self._adapt = adapt
        self._registered: dict[str, T | str] = {}
        self._loaded: dict[str, T] = {}
        self._failed: dict[str, PluginError] = {}
        self._eps: dict[str, Any] | None = None  # name -> EntryPoint, read on first need

    def __repr__(self) -> str:
        return f"Registry({self.kind!r}, {self.group!r})"

    # -- filling -------------------------------------------------------------------------------------

    def register(self, name: str, obj: T | str) -> T | str:
        """Make `name` this plugin (an object, or a "module:attr" reference loaded on first use),
        replacing a built-in or installed one of the same name. Returns `obj`."""
        self._registered[name] = obj
        self._loaded.pop(name, None)
        self._failed.pop(name, None)
        return obj

    def unregister(self, name: str) -> None:
        """Undo `register(name, ...)`; a built-in or installed plugin of that name shows again."""
        self._registered.pop(name, None)
        self._loaded.pop(name, None)
        self._failed.pop(name, None)

    def _entry_points(self) -> dict[str, Any]:
        if self._eps is None:
            from importlib.metadata import entry_points

            eps: dict[str, Any] = {}
            try:
                found = list(entry_points(group=self.group))
            except Exception as exc:  # noqa: BLE001 - broken metadata must not break fiden's own commands
                print(f"[fiden] could not read the {self.group!r} entry points: {exc}", file=sys.stderr)
                found = []
            for ep in found:
                eps.setdefault(ep.name, ep)  # the first installed one of a name wins
            self._eps = eps
        return self._eps

    # -- reading ------------------------------------------------------------------------------------

    def names(self) -> list[str]:
        """Every name, without importing anything: the built-ins in their order, then installed
        plugins, then names registered at run time."""
        out = list(self._builtins)
        out += [n for n in self._entry_points() if n not in self._builtins]
        out += [n for n in self._registered if n not in out]
        return out

    def __iter__(self) -> Iterator[str]:
        return iter(self.names())

    def __contains__(self, name: object) -> bool:
        if name in self._registered or name in self._builtins:
            return True
        return isinstance(name, str) and name in self._entry_points()

    def _target(self, name: str) -> tuple[str | None, Any]:
        """(`builtin`, `registered` or None for an entry point; the object, reference or
        EntryPoint). KeyError if there is none of that name."""
        if name in self._registered:
            return RUNTIME, self._registered[name]
        if name in self._builtins:
            return BUILTIN, self._builtins[name]
        return None, self._entry_points()[name]

    def find(self, name: str) -> T | None:
        """The plugin `name`, or None when there is none. `PluginError` when it fails to load."""
        if name in self._loaded:
            return self._loaded[name]
        if name in self._failed:
            raise self._failed[name]
        try:
            source, target = self._target(name)
        except KeyError:
            return None
        try:
            if source is None:  # an entry point
                obj = target.load()
            elif isinstance(target, str):
                obj = _import(target)
            else:
                obj = target
            plugin = self._adapt(obj) if self._adapt is not None else obj
        except Exception as exc:  # noqa: BLE001 - any failure of a plugin's code is reported, with its name
            # the distribution's name is read only now: reading it parses its metadata
            where = {BUILTIN: "built in", RUNTIME: "registered"}.get(source) or f"from {_dist(target)}"
            ref = str(target.value) if source is None else _ref(target)
            err = PluginError(
                f"could not load {self.kind} {name!r} ({where}, {ref}): {type(exc).__name__}: {exc}"
            )
            self._failed[name] = err
            raise err from exc
        self._loaded[name] = plugin
        return plugin

    def get(self, name: str) -> T:
        """The plugin `name`: `UnknownPlugin` (listing the names there are) when there is none,
        `PluginError` when it fails to load."""
        plugin = self.find(name)
        if plugin is None:
            raise UnknownPlugin(self.kind, name, self.names())
        return plugin

    def load_all(self, warn: Callable[[str], None] | None = None) -> list[T]:
        """Every plugin, in `names()` order. One that fails to load is left out, with a warning
        (stderr by default): a broken plugin must not break fiden's own commands."""
        warn = warn or (lambda m: print(f"[fiden] {m}", file=sys.stderr))
        out = []
        for name in self.names():
            was_failed = name in self._failed
            try:
                plugin = self.find(name)
            except PluginError as exc:
                if not was_failed:  # once per process
                    warn(str(exc))
                continue
            if plugin is not None:
                out.append(plugin)
        return out

    def entries(self) -> list[Entry]:
        """What `fiden plugins` lists: every name with its source, and the installed ones that a
        built-in or registered plugin of the same name shadows. Imports nothing."""
        out = [Entry(self.kind, self.group, n, BUILTIN, ref) for n, ref in self._builtins.items()
               if n not in self._registered]  # fmt: skip
        for name, ep in self._entry_points().items():
            shadowed = name in self._builtins or name in self._registered
            out.append(Entry(self.kind, self.group, name, _dist(ep), str(ep.value), shadowed))
        out += [Entry(self.kind, self.group, n, RUNTIME, _ref(obj)) for n, obj in self._registered.items()]
        return out

    def offer(self, action: argparse.Action) -> argparse.Action:
        """Make an argparse argument take one of the names: `registry.offer(p.add_argument(...))`.
        The choices are set after `add_argument`, which formats them at once, so building the
        parser reads no entry points; argparse reads them when it checks a value or prints help."""
        action.choices = LazyChoices(self.names)
        return action


def _dist(ep: Any) -> str:
    """The distribution an entry point comes from, by name (or `installed` when it does not say)."""
    return str(getattr(getattr(ep, "dist", None), "name", None) or "installed")


# -- adapters: what a loaded object must be ----------------------------------------------------------


def _platform(obj: Any) -> Platform:
    from fiden.onboard.platforms import Platform

    if callable(obj) and not isinstance(obj, Platform):
        obj = obj()  # a function returning one
    if not isinstance(obj, Platform):
        raise TypeError(f"expected a fiden.onboard.platforms.Platform, got {type(obj).__name__}")
    return obj


def _source(obj: Any) -> TraceSource:
    from fiden.tracing.sources import TraceSource

    if callable(obj) and not isinstance(obj, TraceSource):
        obj = obj()
    if not isinstance(obj, TraceSource):
        raise TypeError(f"expected a fiden.tracing.sources.TraceSource, got {type(obj).__name__}")
    return obj


def _callable(what: str) -> Callable[[Any], Any]:
    def check(obj: Any) -> Any:
        if not callable(obj):
            raise TypeError(f"expected {what}, got {type(obj).__name__}")
        return obj

    return check


# -- the registries -----------------------------------------------------------------------------------

# Trace platforms `fiden start`, `doctor` and `verify` read, in the order `fiden start` prefers them.
# Braintrust is fiden's own entry point (pyproject.toml), as a third party's platform would be.
PLATFORMS: Registry[Platform] = Registry(
    "platform",
    "fiden.platforms",
    {
        "langfuse": "fiden.onboard.builtin:LANGFUSE",
        "langsmith": "fiden.onboard.builtin:LANGSMITH",
        "phoenix": "fiden.onboard.builtin:PHOENIX",
    },
    adapt=_platform,
)

# Trace formats `fiden import` reads (a file, detected or named with --format; or a service's API).
SOURCES: Registry[TraceSource] = Registry(
    "trace source",
    "fiden.sources",
    {
        "otlp": "fiden.tracing.sources.otlp:SOURCE",
        "atif": "fiden.tracing.sources.atif:SOURCE",
        "raindrop": "fiden.tracing.sources.raindrop:SOURCE",
        "phoenix": "fiden.tracing.sources.phoenix:SOURCE",
        "langsmith": "fiden.tracing.sources.langsmith:SOURCE",
        "langfuse": "fiden.tracing.sources.langfuse:SOURCE",
        "braintrust": "fiden.tracing.sources.braintrust:SOURCE",
        "openai-agents": "fiden.tracing.sources.openai_agents:SOURCE",
        "promptfoo": "fiden.tracing.sources.promptfoo:SOURCE",
        "openinference": "fiden.tracing.sources.otlp:OPENINFERENCE",  # OTLP/JSON, named for what it carries
        "traceloop": "fiden.tracing.sources.otlp:TRACELOOP",
        "fiden": "fiden.tracing.sources.own:SOURCE",
    },
    adapt=_source,
)

# Where `fiden push` writes results: classes with from_env(dry_run=..., scrub=..., per_minute=..., **kw).
SINKS: Registry[type[Sink]] = Registry(
    "sink",
    "fiden.sinks",
    {
        "braintrust": "fiden.sinks.braintrust:BraintrustSink",
        "langfuse": "fiden.sinks.langfuse:LangfuseSink",
        "langsmith": "fiden.sinks.langsmith:LangSmithSink",
        "phoenix": "fiden.sinks.phoenix:PhoenixSink",
        "raindrop": "fiden.sinks.raindrop:RaindropSink",
    },
    adapt=_callable("a sink class"),
)

# Training backends for `fiden train run --backend`: factories (**options) -> Trainer.
TRAINERS: Registry[Callable[..., Trainer]] = Registry(
    "training backend",
    "fiden.trainers",
    {"mlx": "fiden.train.backends:MLXTrainer"},
    adapt=_callable("a trainer factory"),
)

# Model providers for `provider:model` specs (--llm, judge = ...): factories (rest) -> ChatModel.
MODELS: Registry[Callable[[str], ChatModel]] = Registry(
    "model provider",
    "fiden.llm",
    {
        "anthropic": "fiden.llm:_anthropic",
        "claude-code": "fiden.llm:_claude_code",
        "openai": "fiden.llm:_openai",
        "fiden": "fiden.llm:_fiden",
        "local": "fiden.llm:_local",
    },
    adapt=_callable("a model factory (rest) -> chat model"),
)

REGISTRIES: tuple[Registry[Any], ...] = (PLATFORMS, SOURCES, SINKS, TRAINERS, MODELS)
