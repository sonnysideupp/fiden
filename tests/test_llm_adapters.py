"""Every model is an adapter, resolved from a spec string."""

import importlib

import pytest

from fiden.llm import AnthropicChat, ClaudeCodeChat, OpenAICompatChat, make_llm, register

ADAPTER = """
class EchoChat:
    def __init__(self, prefix="echo"):
        self.prefix = prefix

    def complete(self, messages):
        return f"{self.prefix}: {messages[-1]['content']}"


def make_chat():
    return EchoChat("factory")


INSTANCE = EchoChat("instance")
NOT_A_MODEL = object()
"""


llm = importlib.import_module("fiden.llm")  # `fiden.llm` the attribute is the @fd.llm decorator


def test_built_in_providers(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-not-a-key")
    assert make_llm(None) is None and make_llm("") is None
    assert isinstance(make_llm("anthropic:claude-x"), AnthropicChat)
    monkeypatch.setattr("shutil.which", lambda name: f"/usr/bin/{name}")  # CI has no Claude Code
    assert isinstance(make_llm("claude-code:haiku"), ClaudeCodeChat)
    o = make_llm("openai:qwen@http://localhost:8000/v1")
    assert isinstance(o, OpenAICompatChat) and o.model == "qwen" and "localhost:8000" in o.base_url


def test_registered_provider_and_own_adapter_by_reference(tmp_path, monkeypatch):
    register("echo", lambda rest: type("E", (), {"complete": lambda self, m: rest})())
    assert make_llm("echo:hi").complete([]) == "hi"
    (tmp_path / "my_adapters.py").write_text(ADAPTER)
    msg = [{"role": "user", "content": "x"}]
    assert make_llm(f"{tmp_path}/my_adapters.py:EchoChat").complete(msg) == "echo: x"  # a class
    assert make_llm(f"{tmp_path}/my_adapters.py:make_chat").complete(msg) == "factory: x"  # a factory
    monkeypatch.syspath_prepend(str(tmp_path))
    assert make_llm("my_adapters:INSTANCE").complete(msg) == "instance: x"  # module:attr, an instance
    with pytest.raises(TypeError, match="complete"):
        make_llm("my_adapters:NOT_A_MODEL")
    with pytest.raises(ValueError, match="anthropic:<model>"):
        make_llm("nope:model")


def test_installed_packages_register_through_entry_points(monkeypatch):
    class EP:
        name = "fromplugin"

        def load(self):
            return lambda rest: type("P", (), {"complete": lambda self, m: "plugin " + rest})()

    from fiden.plugins import MODELS

    monkeypatch.setattr(MODELS, "_eps", None)  # read the (patched) entry points again
    monkeypatch.setattr(MODELS, "_loaded", dict(MODELS._loaded))
    monkeypatch.setattr(
        "importlib.metadata.entry_points", lambda group: [EP()] if group == "fiden.llm" else []
    )
    assert make_llm("fromplugin:m1").complete([]) == "plugin m1"


def test_cli_reports_a_bad_llm_spec_without_a_traceback():
    from fiden import cli

    with pytest.raises(SystemExit, match="unknown LLM"):
        cli.make_llm("nope:x")
