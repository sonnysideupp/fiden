"""The wiring of every `fiden` command: each leaf of the parser has a named, module-level handler
that takes the parsed arguments, its `--help` works through `fiden.cli.run`, and every command that
can run without a model, a server or the network runs for real against a copy of the example
project (examples/tiny_sql_agent, whose agent is deterministic).

A handler that is never called in a test can be wired wrong without anyone noticing: bug N12 was a
worker job factory (a lambda) called with keyword arguments it did not take, on every real run."""

from __future__ import annotations

import argparse
import inspect
import json
import shutil
import socket
import sys
from pathlib import Path

import pytest

from fiden.cli import run
from fiden.cli._parser import build


def _leaves(parser: argparse.ArgumentParser, path: tuple[str, ...] = ()):
    subs = [a for a in parser._actions if isinstance(a, argparse._SubParsersAction)]
    if not subs:
        yield path, parser
        return
    for name, sp in subs[0].choices.items():
        yield from _leaves(sp, (*path, name))


LEAVES = dict(_leaves(build()))
IDS = [" ".join(p) for p in LEAVES]


# -- every leaf: a named handler that takes the arguments -------------------------------------------
@pytest.mark.parametrize("path", LEAVES, ids=IDS)
def test_every_command_has_a_named_module_level_handler(path):
    fn = LEAVES[path].get_default("fn")
    assert inspect.isfunction(fn), f"fiden {' '.join(path)}: no handler"
    assert fn.__name__.startswith("cmd_") and fn.__name__ != "<lambda>", fn.__qualname__
    assert fn.__qualname__ == fn.__name__, f"{fn.__qualname__}: a nested function"
    assert getattr(sys.modules[fn.__module__], fn.__name__) is fn  # what a test can patch
    inspect.signature(fn).bind(argparse.Namespace())  # called as fn(a): no other required argument


def test_every_cmd_function_handles_a_command():
    import fiden.cli as pkg
    from fiden.onboard import agents as onboard_agents
    from fiden.onboard import cli as onboard_cli

    modules = [sys.modules[f"fiden.cli.{p.stem}"] for p in Path(pkg.__file__).parent.glob("*.py")
               if p.stem not in ("__init__", "__main__")]  # fmt: skip
    defined = {
        (m.__name__, name)
        for m in [*modules, onboard_cli, onboard_agents]
        for name, obj in vars(m).items()
        if name.startswith("cmd_") and inspect.isfunction(obj) and obj.__module__ == m.__name__
    }
    wired = {(fn.__module__, fn.__name__) for fn in (p.get_default("fn") for p in LEAVES.values())}
    assert defined == wired


# -- every leaf: --help through the console script's entry point ------------------------------------
@pytest.mark.parametrize("path", LEAVES, ids=IDS)
def test_every_command_prints_its_help(path, capsys):
    assert run([*path, "--help"]) == 0
    assert capsys.readouterr().out.startswith(f"usage: fiden {' '.join(path)} ")


@pytest.mark.parametrize("path", LEAVES, ids=IDS)
def test_every_argument_says_what_it_is(path):
    """`fiden X --help` and docs/reference/cli.md show every argument with its help: none is blank."""
    blank = [a.option_strings[0] if a.option_strings else a.dest for a in LEAVES[path]._actions if not a.help]
    assert not blank, f"fiden {' '.join(path)}: {blank} have no help="


def test_the_top_level_help_lists_every_command():
    import re

    from fiden.cli import _parser

    listed = set(re.findall(r"^  fiden (\w+)", _parser.__doc__, re.M))
    commands = {path[0] for path in LEAVES}
    assert commands - listed == set(), "commands missing from fiden.cli._parser's docstring"


# -- the commands that run with no model, server or network: for real --------------------------------
# Each runs in its own empty directory (its .fiden work dir there), on the example project and the
# traces, candidate and gate the `ran` fixture made once. {spec} {traces} {otlp} {candidate} {gate}
# {tmp} are filled in. Some end in a refusal from the handler itself (it needs labels, a key, a
# model): that still runs the handler, which is what this checks; the expected text is the handler's.
REAL = {
    "start": (["start", "--demo", "--quiet"], 0, "no model calls"),
    "doctor": (["doctor", "--project", "{spec}"], 0, "passed"),
    "verify": (["verify", "--demo", "--quiet"], 2, "no model calls"),
    "init": (["init", "--list"], 0, "langgraph"),
    "eval": (["eval", "{spec}", "--split", "val", "--quiet"], 0, "[quality]"),
    "optimize": (
        ["optimize", "{spec}", "--rounds", "1", "--proposers", "sweep", "--out", "{tmp}/opt", "--quiet"],
        0,
        "config: {tmp}/opt/config.json",
    ),  # fmt: skip
    "simplify": (["simplify", "{spec}", "--candidate", "{candidate}", "--max-runs", "20"], 0, "simplified:"),
    # a fresh work dir has no validation result of the candidate, so the gate would refuse it (exit 64,
    # test_val_check.py); the module's fixture gates it after `fiden optimize` recorded one
    "gate": (
        ["gate", "{spec}", "--candidate", "{candidate}", "--out", "{tmp}/g", "--quiet", "--skip-val-check"],
        0,
        "gate run",
    ),
    "compare": (["compare", "{gate}"], 0, "latency counts past"),
    "fingerprint": (["fingerprint", "{spec}"], 0, ""),
    # an empty directory has no fiden.toml, so nothing is sealed; the human-only ones refuse without a TTY
    "seal migrate": (["seal", "migrate"], 64, "sealing needs a fiden.toml"),
    "seal add": (["seal", "add", "{traces}"], 64, "this project is not sealed"),
    "seal refresh": (["seal", "refresh", "{traces}"], 64, "this project is not sealed"),
    "seal status": (["seal", "status"], 64, "this project is not sealed"),
    "seal report": (["seal", "report"], 64, "for a person at a terminal"),
    "seal approve": (["seal", "approve"], 64, "for a person at a terminal"),
    "seal unseal": (["seal", "unseal"], 64, "for a person at a terminal"),
    "power": (["power", "{spec}", "--plan", "--gate", "{gate}"], 0, "assumes:"),
    "splits": (["splits", "{spec}"], 0, "near-duplicate groups merged"),
    "checks ci": (["checks", "ci", "{spec}", "--limit", "3"], 64, "no checks in"),
    "judge label": (["judge", "label", "--traces", "{traces}", "-n", "0"], 0, "0 outputs to label"),
    "judge calibrate": (["judge", "calibrate", "--traces", "{traces}"], 64, "run `fiden judge label` first"),
    "judge audit": (["judge", "audit", "--traces", "{traces}", "--project", "{spec}"], 64, "no judge view"),
    "judge reference": (
        ["judge", "reference", "--traces", "{traces}", "--grader", "{tmp}/grader.py:grade", "--samples", "1"],
        0,
        "graded",
    ),  # fmt: skip
    "judge plan": (["judge", "plan", "--traces", "{traces}"], 64, "run `fiden judge reference` first"),
    "judge queue": (["judge", "queue", "--show"], 64, "no annotation queue yet"),
    "judge agreement": (["judge", "agreement", "--traces", "{traces}"], 64, "run `fiden judge plan` first"),
    "tests draft": (["tests", "draft", "--traces", "{traces}"], 64, "tests draft needs --llm"),
    "tests spec": (["tests", "spec", "{tmp}/intents.txt", "--project", "{spec}"], 64, "needs --llm"),
    "tests generate": (["tests", "generate", "-n", "1", "--project", "{spec}"], 64, "needs --llm"),
    "tests list": (["tests", "list"], 0, ""),
    "tests corrections": (["tests", "corrections", "--out", "{tmp}/c.jsonl"], 0, "wrote 0 reviewed drafts"),
    "tests stats": (["tests", "stats"], 0, "0 confirmed, 0 waiting"),
    "comment": (["comment", "{gate}/report.md", "--optional"], 0, "not a pull-request run"),
    "loop": (["loop", "{spec}", "--once"], 0, "0 new traces"),
    "monitor": (["monitor", "{spec}", "--once"], 0, "0 new traces"),
    "worker": (
        ["worker", "--server", "http://127.0.0.1:1", "--project", "{spec}"],
        64,
        "$FIDEN_WORKER_TOKEN is not set",
    ),  # fmt: skip
    "issues list": (["issues", "list", "--status", "all", "--json"], 0, '"issues": []'),
    "issues show": (["issues", "show", "ISS-1"], 64, "no issue 'ISS-1'"),
    "issues ack": (["issues", "ack", "1"], 64, "no issue '1'"),
    "issues resolve": (["issues", "resolve", "1", "--note", "fixed in #12"], 64, "no issue '1'"),
    "issues ignore": (["issues", "ignore", "1"], 64, "no issue '1'"),
    "issues reopen": (["issues", "reopen", "1"], 64, "no issue '1'"),
    "issues tag": (["issues", "tag", "1", "money"], 64, "no issue '1'"),
    "issues refresh": (["issues", "refresh"], 64, "nothing scored yet"),
    "issues alerts": (["issues", "alerts"], 0, "no alert destinations"),
    "reviewers add": (["reviewers", "add", "alice"], 0, "revoke with: fiden reviewers remove"),
    "reviewers remove": (["reviewers", "remove", "alice"], 0, "alice can no longer sign in"),  # added first
    "reviewers list": (["reviewers", "list"], 0, "no reviewers yet"),
    "clusters": (["clusters", "{traces}"], 0, "failure types"),
    "blame": (["blame", "{spec}", "--traces", "{traces}", "--plan"], 0, "swap runs planned"),
    "graph": (["graph", "{traces}"], 0, "data flow"),
    "sandbox": (["sandbox", "build", "--traces", "{traces}", "--dir", "{tmp}/sb"], 0, "production runs,"),
    "improve": (["improve", "{spec}", "--traces", "{traces}", "--plan"], 0, "plan only: nothing was run"),
    "train export": (
        [
            "train",
            "export",
            "{spec}",
            "--component",
            "writer",
            "--component-traces",
            "{traces}",
            "--format",
            "sft",
            "--out",
            "{tmp}/rows",
        ],
        64,
        "no model to draft it",
    ),  # fmt: skip
    "train run": (
        ["train", "run", "--data", "{tmp}/rows", "--base", "b", "--name", "n"],
        64,
        "no manifest.json",
    ),  # fmt: skip
    "train register": (["train", "register", "tiny", "--base", "{tmp}/base"], 0, "model: local:tiny@"),
    "train models": (["train", "models"], 0, "no local models"),
    "rescore": (["rescore", "{spec}", "{traces}", "--out", "{tmp}/r.jsonl"], 0, "0 verdicts changed"),
    "show": (["show", "{traces}", "--limit", "1"], 0, "tool:TinySQLAgent.execute"),
    "import": (["import", "{otlp}", "--out", "{tmp}/imp.jsonl"], 0, "imported 14 traces from otlp"),
    "push": (["push", "langfuse", "--run", "{gate}", "--dry-run"], 0, "fiden.verdict"),
    "otlp": (["otlp", "{traces}", "{tmp}/o.json"], 0, "wrote 42 spans from 14 traces"),
    "export": (["export", "{traces}", "{tmp}/t.atif.jsonl"], 0, "wrote 42 spans from 14 traces to"),
    "plugins": (["plugins", "--check"], 0, "fiden.onboard.braintrust:PLATFORM"),
    "setup": (["setup", "--agent", "codex", "--dry-run"], 0, "would change Codex for this project"),
}
# the rest serve until stopped, or need a model or training dependencies to get past their arguments
NOT_RUN = {
    "mcp": "serves MCP until stopped",
    "review": "serves the review page until stopped",
    "collect": "serves OTLP/HTTP until stopped",
    "ui": "serves a page until stopped (tests/test_ui.py runs its server)",
    "train serve": "serves a local model until stopped",
    "checks synth": "--llm is required: every run calls a model",
}


def test_every_command_is_run_or_says_why_not():
    assert set(REAL) | set(NOT_RUN) == set(IDS)
    assert not set(REAL) & set(NOT_RUN)


@pytest.fixture(scope="module", autouse=True)
def _offline():
    """No network and no model keys, for the whole module (the `ran` fixture too): a command that
    tried either fails here."""

    def refuse(self, address):
        raise OSError(f"test_cli_commands: no network ({address!r})")

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(socket.socket, "connect", refuse)
        mp.setattr(socket.socket, "connect_ex", refuse)
        for name in ("ANTHROPIC_API_KEY", "OPENAI_API_KEY", "FIDEN_WORKER_TOKEN", "GITHUB_TOKEN",
                     "GITHUB_REPOSITORY", "GITHUB_EVENT_PATH", "GITHUB_EVENT_NAME", "FIDEN_MODELS"):  # fmt: skip
            mp.delenv(name, raising=False)
        yield


@pytest.fixture(scope="module")
def ran(tmp_path_factory):
    """The example's validation traces (and as OTLP/JSON), an optimized candidate and its gate, made
    once for the module from a copy of the example."""
    from example_support import fresh_copy

    root = tmp_path_factory.mktemp("cli_commands")
    with fresh_copy(root) as ex, pytest.MonkeyPatch.context() as mp:
        mp.chdir(root)
        spec, traces = ex.spec, root / "t.jsonl"
        assert run(["eval", spec, "--split", "val", "--traces", str(traces), "--quiet"]) == 0
        assert run(["otlp", str(traces), str(root / "o.json")]) == 0
        opt = [
            "optimize",
            spec,
            "--rounds",
            "1",
            "--proposers",
            "sweep",
            "--out",
            str(root / "opt"),
            "--quiet",
        ]
        assert run(opt) == 0
        candidate = root / "opt" / "config.json"
        assert run(["gate", spec, "--candidate", str(candidate), "--out", str(root / "g"), "--quiet"]) == 0
        yield {"spec": spec, "traces": str(traces), "otlp": str(root / "o.json"), "candidate": str(candidate),
               "gate": str(root / "g")}  # fmt: skip


@pytest.mark.parametrize("name", sorted(REAL))
def test_command_runs(name, ran, tmp_path, monkeypatch, capsys):
    from example_support import SHARED_NAMES

    argv, code, expected = REAL[name]
    monkeypatch.chdir(tmp_path)
    shutil.copytree(ran["gate"], tmp_path / "gate")  # a command that writes into it writes into its own
    (tmp_path / "intents.txt").write_text("a headcount\n")
    (tmp_path / "grader.py").write_text(
        "def grade(t):\n    return bool((t.outcome or {}).get('passed')), 'the recorded verdict'\n"
    )
    if name == "reviewers remove":
        assert run(["reviewers", "add", "alice"]) == 0
    values = {**ran, "gate": str(tmp_path / "gate"), "tmp": str(tmp_path)}
    argv = [arg.format(**values) for arg in argv]
    path, shared = list(sys.path), {m: sys.modules[m] for m in SHARED_NAMES if m in sys.modules}
    capsys.readouterr()
    try:
        got = run(argv)
    finally:  # what loading the project adds to sys.path and sys.modules, taken back
        sys.path[:] = path
        for m in SHARED_NAMES:
            sys.modules.pop(m, None)
        sys.modules.update(shared)
    out, err = capsys.readouterr()
    assert got == code, f"fiden {' '.join(argv)}: exit {got}\n{out}\n{err}"
    assert expected.format(**values) in out + err
    if name == "otlp":
        assert json.loads((tmp_path / "o.json").read_text())["resourceSpans"]


@pytest.mark.parametrize("command", [["show"], ["clusters"], ["graph"]])
def test_a_file_that_is_not_traces_is_a_usage_error_naming_the_line(command, tmp_path, monkeypatch, capsys):
    """A traces argument that is not JSON Lines of traces (a .env named by mistake, a binary file, a
    JSON record that is not a trace) was a crash with a traceback (exit 70). It is a usage error (64)
    naming the file and the line, and quoting none of its content."""
    from fiden.exit_codes import USAGE

    monkeypatch.chdir(tmp_path)
    (tmp_path / ".env").write_text("# keys\nOPENAI_API_KEY=sk-live-ENVSECRET1234567890abcdef\n")
    (tmp_path / "bin.jsonl").write_bytes(b"\xff\xfe\x00\x01binary\n")
    (tmp_path / "bad.jsonl").write_text('{"trace_id": "abcd1234", "name": "run", "spans": 5}\n')
    for name, what in (
        (".env", "line 1 is not JSON (Expecting value)"),
        ("bin.jsonl", "it is not UTF-8 text"),
        ("bad.jsonl", "line 1 is not a trace (TypeError)"),
    ):
        assert run([*command, name]) == USAGE
        out, err = capsys.readouterr()
        assert err.strip() == f"fiden: {name}: not a traces file (JSON Lines, one trace per line): {what}"
        assert "ENVSECRET" not in out + err and "Traceback" not in err
