"""One registry for every kind of plugin (`fiden.plugins`): lazy lookup, built-ins before installed
entry points, clear errors for unknown and broken plugins, and `fiden plugins`."""

import json
import subprocess
import sys
import textwrap

import pytest

from fiden import cli, plugins
from fiden.plugins import PluginError, Registry, UnknownPlugin

PLUGIN = """
LOADED = True


class Sink:
    default_rate = 30

    @classmethod
    def from_env(cls, **kw):
        return cls()


def boom():
    raise RuntimeError("acme is not configured")
"""


class FakeDist:
    def __init__(self, name):
        self.name = name


class FakeEP:
    def __init__(self, name, value, group, dist="acme-fiden"):
        self.name, self.value, self.group, self.dist = name, value, group, FakeDist(dist)

    def load(self):
        return plugins._import(self.value)


@pytest.fixture
def acme(tmp_path, monkeypatch):
    """An installed package `acme-fiden` with plugins in some of fiden's entry point groups; the
    registries are restored afterwards."""
    (tmp_path / "acme_plugin.py").write_text(PLUGIN)
    monkeypatch.syspath_prepend(str(tmp_path))
    sys.modules.pop("acme_plugin", None)
    installed: dict[str, list[FakeEP]] = {}

    def install(group, name, value, dist="acme-fiden"):
        installed.setdefault(group, []).append(FakeEP(name, value, group, dist))

    from importlib.metadata import entry_points

    real = list(entry_points(group="fiden.platforms"))  # fiden's own: braintrust
    monkeypatch.setattr(
        "importlib.metadata.entry_points",
        lambda group: (real if group == "fiden.platforms" else []) + installed.get(group, []),
    )
    for reg in plugins.REGISTRIES:
        for attr in ("_registered", "_loaded", "_failed"):
            monkeypatch.setattr(reg, attr, dict(getattr(reg, attr)))
        monkeypatch.setattr(reg, "_eps", None)
    yield install
    sys.modules.pop("acme_plugin", None)


# -- the registry ---------------------------------------------------------------------------------------


def test_lookup_is_lazy_and_builtins_need_no_entry_points(monkeypatch):
    reg = Registry("thing", "fiden.test-things", {"json": "json:dumps", "later": "acme_never_imported:X"})
    calls = []
    monkeypatch.setattr("importlib.metadata.entry_points", lambda group: calls.append(group) or [])
    assert reg.get("json") is json.dumps and calls == []  # a built-in: no entry point is read
    assert reg.names() == ["json", "later"] and calls == ["fiden.test-things"]
    assert "acme_never_imported" not in sys.modules  # listed, never imported
    assert "later" in reg and "nope" not in reg and reg.find("nope") is None


def test_an_unknown_name_lists_the_available_ones():
    reg = Registry("widget", "fiden.test-widgets", {"a": "json:dumps", "b": "json:loads"})
    with pytest.raises(UnknownPlugin, match=r"unknown widget 'c'; available: a, b") as e:
        reg.get("c")
    assert isinstance(e.value, ValueError) and e.value.available == ["a", "b"]


def test_a_broken_plugin_is_named_with_its_error_and_skipped_by_load_all(acme):
    acme("fiden.platforms", "acme", "acme_plugin:boom")
    acme("fiden.platforms", "gone", "acme_missing_module:PLATFORM", dist="gone-pkg")
    with pytest.raises(PluginError) as e:
        plugins.PLATFORMS.get("acme")
    msg = str(e.value)
    assert "platform 'acme'" in msg and "from acme-fiden" in msg and "acme_plugin:boom" in msg
    assert "RuntimeError: acme is not configured" in msg
    warned = []
    names = [p.name for p in plugins.PLATFORMS.load_all(warn=warned.append)]
    assert names == ["langfuse", "langsmith", "phoenix", "braintrust"]  # fiden's own still work
    assert len(warned) == 1 and "'gone'" in warned[0] and "ModuleNotFoundError" in warned[0]
    assert plugins.PLATFORMS.load_all(warn=warned.append) and len(warned) == 1  # once per process


def test_a_plugin_of_the_wrong_type_is_refused_by_name(acme):
    acme("fiden.platforms", "text", "json:__name__")
    with pytest.raises(
        PluginError, match=r"platform 'text' .*expected a fiden.onboard.platforms.Platform, got str"
    ):
        plugins.PLATFORMS.get("text")


def test_registered_beats_builtin_beats_installed(acme):
    acme("fiden.sinks", "langfuse", "acme_plugin:Sink")  # shadowed by the built-in
    acme("fiden.sinks", "acme", "acme_plugin:Sink")
    from fiden.sinks import sink_class
    from fiden.sinks.langfuse import LangfuseSink

    assert sink_class("langfuse") is LangfuseSink and sink_class("acme").__name__ == "Sink"
    entries = {(e.name, e.source): e for e in plugins.SINKS.entries()}
    assert entries[("langfuse", "acme-fiden")].shadowed and not entries[("acme", "acme-fiden")].shadowed
    plugins.SINKS.register("langfuse", "acme_plugin:Sink")
    assert sink_class("langfuse").__name__ == "Sink"
    plugins.SINKS.unregister("langfuse")
    assert sink_class("langfuse") is LangfuseSink
    with pytest.raises(ValueError, match="unknown sink 'nope'; one of"):
        sink_class("nope")


def test_every_kind_takes_an_installed_plugin(acme):
    acme("fiden.trainers", "acme", "acme_plugin:Sink")
    acme("fiden.llm", "acme", "acme_plugin:to_traces")
    from fiden.train.backends import make_trainer

    assert type(make_trainer("acme")).__name__ == "Sink"
    assert "acme" in plugins.MODELS.names()
    with pytest.raises(ValueError, match=r"no training backend 'nope' \(have: acme, mlx\)"):
        make_trainer("nope")


def test_building_the_parser_reads_no_plugin_and_no_entry_point_but_platforms():
    code = textwrap.dedent("""
        import sys
        from fiden import plugins
        from fiden.cli._parser import build
        build()
        print([r.group for r in plugins.REGISTRIES if r._eps is not None])
        plugin_modules = ("fiden.sinks.langfuse", "fiden.sinks.langsmith",
                          "fiden.sinks.phoenix", "fiden.sinks.braintrust", "fiden.train")
        print(sorted(m for m in sys.modules if m.startswith(plugin_modules)))
    """)
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True).stdout
    # `fiden start`'s help names the platforms, as it always did; nothing else is read
    assert out.splitlines() == ["['fiden.platforms']", "[]"]


# -- fiden plugins --------------------------------------------------------------------------------------


def test_fiden_plugins_lists_builtins_and_installed_with_their_source(acme, capsys):
    acme("fiden.sinks", "acme", "acme_plugin:Sink")
    acme("fiden.sinks", "langfuse", "acme_plugin:Sink")
    assert cli.main(["plugins"]) == 0
    out = capsys.readouterr().out
    lines = [" ".join(line.split()) for line in out.splitlines()]
    assert "platform langfuse builtin fiden.onboard.builtin:LANGFUSE" in lines
    assert "platform braintrust fiden fiden.onboard.braintrust:PLATFORM" in lines  # fiden's own entry point
    assert "sink acme acme-fiden acme_plugin:Sink" in lines
    assert "sink langfuse acme-fiden acme_plugin:Sink shadowed" in lines and "fiden.sinks" in out
    assert "acme_plugin" not in sys.modules  # listing imports nothing
    assert cli.main(["plugins", "--kind", "sink", "--json"]) == 0
    listed = json.loads(capsys.readouterr().out)
    assert {r["kind"] for r in listed} == {"sink"} and any(r.get("status") == "shadowed" for r in listed)


def test_fiden_plugins_check_names_a_broken_plugin_and_exits_64(acme, capsys):
    acme("fiden.platforms", "acme", "acme_plugin:boom")
    assert cli.run(["plugins", "--check", "--kind", "platform"]) == 64
    out, err = capsys.readouterr()
    assert "acme" in out and " error" in out and "Traceback" not in out + err
    assert "could not load platform 'acme' (from acme-fiden, acme_plugin:boom): RuntimeError" in out


def test_a_broken_platform_does_not_break_fiden_start(acme, capsys):
    acme("fiden.platforms", "acme", "acme_plugin:boom")
    assert cli.main(["start", "--demo", "--quiet"]) == 0
    assert "could not load platform 'acme'" in capsys.readouterr().err
