"""stop sequences and max_tokens on fiden's ChatModel interface."""

import stat
import sys
import time

import pytest

from fiden.budget import Budget, BudgetChat
from fiden.errors import Unavailable
from fiden.llm import ClaudeCodeChat, FunctionChat, ScriptedChat, accepts, complete, cut_at_stop
from fiden.redact import RedactingChat


def test_cut_at_stop_takes_the_earliest_sequence():
    assert cut_at_stop("Thought: x\nObservation: y\nAction", ["Action", "Observation:"]) == "Thought: x\n"
    assert cut_at_stop("no stop here", ["</code>"]) == "no stop here"
    assert cut_at_stop("abc", None) == "abc" and cut_at_stop("abc", [""]) == "abc"


class Plain:
    """An adapter written before stop/max_tokens existed."""

    def complete(self, messages):
        return "answer<tool_result>invented</tool_result>"


def test_complete_passes_controls_to_adapters_that_take_them_and_cuts_for_the_rest():
    assert not accepts(Plain(), "stop")
    assert complete(Plain(), [{"role": "user", "content": "q"}], stop=["<tool_result"]) == "answer"
    chat = ScriptedChat(["Thought: go\nObservation: made up"])
    out = complete(chat, [{"role": "user", "content": "q"}], stop=["Observation:"], max_tokens=50)
    assert out == "Thought: go\n" and chat.options == [{"stop": ["Observation:"], "max_tokens": 50}]
    assert FunctionChat(lambda m: "a STOP b").complete([], stop=["STOP"]) == "a "


def test_wrappers_pass_controls_through():
    inner = ScriptedChat(["mail a@b.com then STOP and more"])
    chat = BudgetChat(RedactingChat(inner, ["email"]), Budget(llm_calls=5))
    out = chat.complete([{"role": "user", "content": "write to a@b.com"}], stop=["STOP"], max_tokens=9)
    assert out == "mail a@b.com then " and inner.options[0] == {"stop": ["STOP"], "max_tokens": 9}
    assert "a@b.com" not in inner.calls[0][0]["content"]


FAKE_CLI = r"""#!{python}
import json, os, sys, time
sys.stdin.read()
args = sys.argv[1:]
mode = os.environ.get("FAKE_MODE", "stream")
if "stream-json" not in args:
    print(json.dumps({{"is_error": False, "result": "whole reply", "usage": {{"input_tokens": 3, "output_tokens": 2}}}}))
    sys.exit(0)
def ev(e):
    print(json.dumps({{"type": "stream_event", "event": e}}), flush=True)
if mode == "limit":
    print(json.dumps({{"type": "result", "is_error": True, "result": "usage limit reached, resets 8:50am"}}))
    sys.exit(1)
ev({{"type": "message_start", "message": {{"usage": {{"input_tokens": 100, "cache_read_input_tokens": 20}}}}}})
for chunk in ["Thought: I will search.\nAc", "tion: {{}}\nObser", "vation: invented result"]:
    ev({{"type": "content_block_delta", "delta": {{"type": "text_delta", "text": chunk}}}})
if mode == "cap":
    open(os.environ["FAKE_ENV_OUT"], "w").write(os.environ.get("CLAUDE_CODE_MAX_OUTPUT_TOKENS", ""))
    print(json.dumps({{"type": "result", "is_error": True, "result": "Claude's response exceeded the output token maximum"}}))
    sys.exit(1)
time.sleep(30)  # a runaway reply: must have been stopped before this
print(json.dumps({{"type": "result", "is_error": False, "result": "too late"}}))
"""


@pytest.fixture
def fake_claude(tmp_path):
    path = tmp_path / "claude"
    path.write_text(FAKE_CLI.format(python=sys.executable))
    path.chmod(path.stat().st_mode | stat.S_IEXEC)
    return str(path)


def test_claude_code_stops_the_process_at_the_first_stop_sequence(fake_claude, monkeypatch):
    monkeypatch.setenv("FAKE_MODE", "stream")
    chat = ClaudeCodeChat("haiku", binary=fake_claude, timeout=20)
    t0 = time.monotonic()
    out = chat.complete([{"role": "user", "content": "q"}], stop=["Observation:"])
    assert time.monotonic() - t0 < 10  # not the 30 s the runaway would take
    assert out == "Thought: I will search.\nAction: {}\n"
    i, o, _ = chat.last_usage()
    assert i == 120 and o == len(out) // 4
    assert chat.complete([{"role": "user", "content": "q"}]) == "whole reply"  # no controls: as before


def test_claude_code_max_tokens_keeps_the_cut_reply(fake_claude, monkeypatch, tmp_path):
    monkeypatch.setenv("FAKE_MODE", "cap")
    monkeypatch.setenv("FAKE_ENV_OUT", str(tmp_path / "env.txt"))
    chat = ClaudeCodeChat("haiku", binary=fake_claude, max_tokens=64)
    out = chat.complete([{"role": "user", "content": "q"}])
    assert out.startswith("Thought: I will search.") and out.endswith("invented result")
    assert (tmp_path / "env.txt").read_text() == "64"


def test_claude_code_plan_limit_while_streaming_is_unavailable(fake_claude, monkeypatch):
    monkeypatch.setenv("FAKE_MODE", "limit")
    with pytest.raises(Unavailable, match="resets 8:50am"):
        ClaudeCodeChat("haiku", binary=fake_claude).complete([{"role": "user", "content": "q"}], stop=["X"])


def test_claude_code_instances_share_one_process_wide_limit(fake_claude, monkeypatch):
    from fiden import concurrency

    monkeypatch.setattr(concurrency, "_LIMITS", {})
    monkeypatch.setenv("FIDEN_CLAUDE_CODE_WORKERS", "2")
    a, b = ClaudeCodeChat("haiku", binary=fake_claude), ClaudeCodeChat("sonnet", binary=fake_claude)
    assert a._slots is b._slots
    own = ClaudeCodeChat("haiku", binary=fake_claude, workers=3)
    assert own._slots is not a._slots
    assert a._slots._value == 2


def test_a_claude_code_model_builds_without_the_cli_and_says_so_at_the_first_call(tmp_path):
    # a project that names a claude-code judge must still load where Claude Code is not installed
    from fiden.llm import ClaudeCodeChat

    chat = ClaudeCodeChat("haiku", binary=str(tmp_path / "no-such-claude"))
    with pytest.raises(RuntimeError, match="not found: install Claude Code"):
        chat.complete([{"role": "user", "content": "q"}])
