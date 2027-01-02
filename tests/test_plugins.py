"""One registry for every kind of plugin (`fiden.plugins`): lazy lookup, built-ins before installed
entry points, clear errors for unknown and broken plugins, `fiden plugins`, and the trace sources
`fiden import` dispatches through."""

import json
import subprocess
import sys
import textwrap

import pytest

from fiden import cli, plugins
from fiden.plugins import PluginError, Registry, UnknownPlugin
from fiden.tracing.sources import TraceSource
from fiden.tracing.span import Span, Trace
from fiden.tracing.tree import detach_root, pick_root

PLUGIN = """
from fiden.tracing.sources import TraceSource
from fiden.tracing.span import Span, Trace

LOADED = True


def to_traces(records, feedback=None, threshold=0.5, **options):
    return [Trace(trace_id=str(r["acme_id"]), name="acme", inputs=r.get("q"), output=r.get("a"),
                  spans=[Span(span_id="s", parent_id=None, name="answer", kind="llm")]) for r in records]


def fetch(options, say):
    say(f"reading acme since {options.since:.0f}")
    return {"acme_id": 7, "q": "hi", "a": "hello"}  # one JSON value, read back as a file of one record


SOURCE = TraceSource("acme", "an Acme export", lambda first: "acme_id" in first, to_traces, fetch)
GREEDY = TraceSource("greedy", "anything", lambda first: True, to_traces)  # would take every file
FIRST = TraceSource("first", "first", lambda first: "acme_id" in first, to_traces, order=5)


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
    acme("fiden.sources", "text", "json:__name__")
    with pytest.raises(
        PluginError, match=r"platform 'text' .*expected a fiden.onboard.platforms.Platform, got str"
    ):
        plugins.PLATFORMS.get("text")
    with pytest.raises(
        PluginError, match=r"trace source 'text' .*expected a fiden.tracing.sources.TraceSource"
    ):
        plugins.SOURCES.get("text")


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
        plugin_modules = ("fiden.tracing.sources", "fiden.sinks.langfuse", "fiden.sinks.langsmith",
                          "fiden.sinks.phoenix", "fiden.sinks.braintrust", "fiden.train")
        print(sorted(m for m in sys.modules if m.startswith(plugin_modules)))
    """)
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True).stdout
    # `fiden start`'s help names the platforms, as it always did; nothing else is read
    assert out.splitlines() == ["['fiden.platforms']", "[]"]


# -- fiden plugins --------------------------------------------------------------------------------------


def test_fiden_plugins_lists_builtins_and_installed_with_their_source(acme, capsys):
    acme("fiden.sources", "acme", "acme_plugin:SOURCE")
    acme("fiden.sinks", "langfuse", "acme_plugin:Sink")
    assert cli.main(["plugins"]) == 0
    out = capsys.readouterr().out
    lines = [" ".join(line.split()) for line in out.splitlines()]
    assert "platform langfuse builtin fiden.onboard.builtin:LANGFUSE" in lines
    assert "platform braintrust fiden fiden.onboard.braintrust:PLATFORM" in lines  # fiden's own entry point
    assert "trace source acme acme-fiden acme_plugin:SOURCE" in lines
    assert "sink langfuse acme-fiden acme_plugin:Sink shadowed" in lines and "fiden.sources" in out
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


# -- trace sources --------------------------------------------------------------------------------------


def test_an_installed_source_is_detected_after_the_builtins_and_imports(acme, tmp_path, capsys):
    acme("fiden.sources", "acme", "acme_plugin:SOURCE")
    acme("fiden.sources", "greedy", "acme_plugin:GREEDY")
    (tmp_path / "acme.jsonl").write_text('{"acme_id": 1, "q": "q", "a": "a"}\n')
    (tmp_path / "fid.jsonl").write_text(json.dumps(Trace(trace_id="t", name="x").to_dict()) + "\n")
    from fiden.tracing.sources import import_file

    assert import_file(tmp_path / "fid.jsonl")[0] == "fiden"  # a built-in format stays the built-in's
    assert import_file(tmp_path / "acme.jsonl")[0] == "acme"
    out = str(tmp_path / "traces.jsonl")
    assert cli.main(["import", str(tmp_path / "acme.jsonl"), "--format", "acme", "--out", out]) == 0
    assert "imported 1 traces from acme" in capsys.readouterr().out
    with pytest.raises(SystemExit):  # argparse checks --format against every source there is
        cli.main(["import", str(tmp_path / "acme.jsonl"), "--format", "nope", "--out", out])
    err = capsys.readouterr().err
    assert "invalid choice: 'nope'" in err
    choices = err.split("choose from", 1)[1].replace("'", "")  # newer Pythons list the choices unquoted
    assert "otlp" in choices and "acme" in choices


def test_a_source_may_ask_to_be_detected_first(acme, tmp_path):
    acme("fiden.sources", "first", "acme_plugin:FIRST")
    (tmp_path / "a.jsonl").write_text('{"acme_id": 1}\n')
    from fiden.tracing.sources import detect, read_json_records

    assert detect(read_json_records(tmp_path / "a.jsonl")) == "first"


def test_fiden_import_reads_an_installed_sources_api(acme, tmp_path, capsys):
    acme("fiden.sources", "acme", "acme_plugin:SOURCE")
    out, raw = tmp_path / "t.jsonl", tmp_path / "raw.json"
    assert cli.main(["import", "acme", "--out", str(out), "--since", "2d", "--save-raw", str(raw)]) == 0
    printed = capsys.readouterr().out
    assert "reading acme since" in printed and "imported 1 traces from acme API" in printed
    assert json.loads(raw.read_text()) == {"acme_id": 7, "q": "hi", "a": "hello"}


def test_fiden_start_names_a_files_format_by_its_source():
    from fiden.plugins import SOURCES

    titles = {s.name: s.title for s in SOURCES.load_all()}
    assert titles == {"otlp": "OTLP", "atif": "an ATIF document", "raindrop": "a Raindrop export", "phoenix": "a Phoenix export", "langsmith": "a LangSmith export",
                      "langfuse": "a Langfuse export", "braintrust": "a Braintrust export",
                      "openai-agents": "an OpenAI Agents SDK export", "promptfoo": "a promptfoo file",
                      "openinference": "OTLP/JSON with OpenInference spans",
                      "traceloop": "OTLP/JSON from OpenLLMetry (Traceloop)", "fiden": "fiden traces"}  # fmt: skip
    assert all(isinstance(s, TraceSource) for s in SOURCES.load_all())


def test_the_old_importers_module_re_exports_the_sources():
    from fiden.tracing import importers, sources
    from fiden.tracing.sources import _common, braintrust, langfuse, langsmith, otlp, phoenix

    assert importers.from_otlp is otlp.from_otlp and importers.from_phoenix is phoenix.from_phoenix
    assert (
        importers.from_langfuse is langfuse.from_langfuse
        and importers.from_langsmith is langsmith.from_langsmith
    )
    assert importers.from_braintrust is braintrust.from_braintrust
    assert importers.import_file is sources.import_file and importers.detect is sources.detect
    assert importers.parse_time is importers._time is _common.parse_time
    assert set(importers.__all__) <= set(vars(importers))


# -- one root rule --------------------------------------------------------------------------------------


def test_pick_root_takes_the_earliest_of_the_first_tier_with_candidates():
    assert pick_root(([], [3, 1], [0]), key=lambda x: x) == 1
    assert pick_root(([], [], [5, 4]), key=lambda x: x) == 4
    with pytest.raises(ValueError):
        pick_root(([], []), key=lambda x: x)


def test_detach_root_drops_an_agent_root_and_keeps_a_bare_call():
    def spans(kind):
        root = Span(span_id="r", parent_id=None, name="run", kind=kind)
        return root, [root, Span(span_id="a", parent_id="r", name="a", kind="tool"),
                      Span(span_id="b", parent_id="a", name="b", kind="tool")]  # fmt: skip

    root, all_ = spans("agent")
    body = detach_root(all_, root)
    assert [s.span_id for s in body] == ["a", "b"] and body[0].parent_id is None and body[1].parent_id == "a"
    root, all_ = spans("llm")
    assert detach_root(all_, root) is all_ and all_[1].parent_id == "r"
