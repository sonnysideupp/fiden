"""Chat model clients for proofloop's own LLM work (labelling failures, proposing prompt edits,
paraphrasing cases). Standard library only. Anything with `complete(messages) -> str` works, so a local
model (MLX, llama.cpp, vLLM) can be plugged in directly.

Use a different model family from the agent's for judging and proposing where possible: a model grading
or editing its own family's output shares its blind spots."""

from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request
from collections.abc import Callable, Iterable
from typing import Protocol

from proofloop.errors import Unavailable


class ChatModel(Protocol):
    def complete(self, messages: list[dict]) -> str: ...


def _post(url: str, body: dict, headers: dict, timeout: float, retries: int = 3) -> dict:
    data = json.dumps(body).encode()
    for attempt in range(retries + 1):
        req = urllib.request.Request(url, data=data, headers={"content-type": "application/json", **headers})
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return json.loads(resp.read())
        except urllib.error.HTTPError as exc:
            if exc.code in (429, 500, 502, 503, 529) and attempt < retries:
                time.sleep(2**attempt)
                continue
            raise RuntimeError(
                f"{url}: HTTP {exc.code}: {exc.read()[:500].decode(errors='replace')}"
            ) from exc
    raise RuntimeError("unreachable")


class AnthropicChat:
    def __init__(self, model: str = "claude-sonnet-5-5", max_tokens: int = 4096, timeout: float = 300):
        self.model, self.max_tokens, self.timeout = model, max_tokens, timeout
        self.key = os.environ.get("ANTHROPIC_API_KEY")
        if not self.key:
            raise RuntimeError("ANTHROPIC_API_KEY is not set")

    def complete(self, messages: list[dict]) -> str:
        system = "\n\n".join(m["content"] for m in messages if m["role"] == "system")
        body = {
            "model": self.model,
            "max_tokens": self.max_tokens,
            "messages": [m for m in messages if m["role"] != "system"],
            **({"system": system} if system else {}),
        }
        headers = {"x-api-key": self.key, "anthropic-version": "2023-06-01"}
        out = _post("https://api.anthropic.com/v1/messages", body, headers, self.timeout)
        return "".join(b.get("text", "") for b in out.get("content", []) if b.get("type") == "text")


class ClaudeCodeChat:
    """Claude through the local `claude` CLI (Claude Code's non-interactive mode), billed to the
    signed-in claude.ai plan instead of an API key. For development runs only: each call starts a
    process (a few seconds), and calls count against the plan's usage limits, so `max_calls` caps a
    run. The default Claude Code system prompt, tools, MCP servers, settings and CLAUDE.md files are
    all switched off, so the model sees only the messages given."""

    def __init__(
        self,
        model: str = "haiku",
        max_calls: int = 2000,
        timeout: float = 300,
        workers: int = 4,
        binary: str = "claude",
    ):
        import shutil
        import tempfile
        import threading

        self.model, self.max_calls, self.timeout, self.binary = model, max_calls, timeout, binary
        if not shutil.which(binary):
            raise RuntimeError(f"{binary!r} not found: install Claude Code and sign in (`claude auth login`)")
        self.calls = 0
        self.cost_usd = 0.0  # list-price equivalent Claude Code reports; not billed on a plan
        self._lock = threading.Lock()
        self._slots = threading.Semaphore(workers)
        self._cwd = tempfile.mkdtemp(prefix="proofloop-cc-")  # no project CLAUDE.md in scope

    @staticmethod
    def _prompt(messages: list[dict]) -> tuple[str, str]:
        system = "\n\n".join(m["content"] for m in messages if m["role"] == "system")
        turns = [m for m in messages if m["role"] != "system"]
        if len(turns) == 1:
            return system, turns[0]["content"]
        convo = "\n\n".join(f"<{m['role']}>\n{m['content']}\n</{m['role']}>" for m in turns)
        return system, (
            "The conversation so far is below. Write only the assistant's next message, with no tags.\n\n"
            + convo
        )

    def complete(self, messages: list[dict]) -> str:
        import subprocess

        with self._lock:
            if self.calls >= self.max_calls:
                raise Unavailable(f"ClaudeCodeChat: max_calls={self.max_calls} reached")
            self.calls += 1
        system, prompt = self._prompt(messages)
        cmd = [
            self.binary, "-p", "--model", self.model,
            "--system-prompt", system or "You are a helpful assistant.",
            "--tools", "", "--strict-mcp-config", "--setting-sources", "",
            "--no-session-persistence", "--output-format", "json",
        ]  # fmt: skip
        env = {k: v for k, v in os.environ.items() if k != "ANTHROPIC_API_KEY"}  # use the plan, not a key
        for attempt in range(4):
            with self._slots:
                proc = subprocess.run(
                    cmd,
                    input=prompt,
                    capture_output=True,
                    text=True,
                    timeout=self.timeout,
                    cwd=self._cwd,
                    env=env,
                )
            try:
                out = json.loads(proc.stdout)
            except json.JSONDecodeError:
                out = {"is_error": True, "result": (proc.stderr or proc.stdout)[:500]}
            if not out.get("is_error"):
                with self._lock:
                    self.cost_usd += float(out.get("total_cost_usd") or 0)
                return out.get("result") or ""
            msg = str(out.get("result", ""))
            if "limit" in msg.lower() and "reset" in msg.lower():
                raise Unavailable(f"Claude plan usage limit reached: {msg[:300]}")
            if attempt < 3:
                time.sleep(2 ** (attempt + 1))
        raise RuntimeError(f"claude -p failed: {msg[:500]}")


class OpenAICompatChat:
    """Any OpenAI-compatible /chat/completions endpoint (OpenAI, vLLM, Ollama, LM Studio, mlx_lm.server)."""

    def __init__(
        self,
        model: str,
        base_url: str = "https://api.openai.com/v1",
        api_key_env: str = "OPENAI_API_KEY",
        max_tokens: int = 4096,
        timeout: float = 300,
    ):
        self.model, self.base_url, self.max_tokens, self.timeout = (
            model,
            base_url.rstrip("/"),
            max_tokens,
            timeout,
        )
        self.key = os.environ.get(api_key_env, "")

    def complete(self, messages: list[dict]) -> str:
        body = {"model": self.model, "messages": messages, "max_tokens": self.max_tokens, "temperature": 0}
        headers = {"authorization": f"Bearer {self.key}"} if self.key else {}
        out = _post(f"{self.base_url}/chat/completions", body, headers, self.timeout)
        return out["choices"][0]["message"]["content"] or ""


class FunctionChat:
    """Adapt any `fn(messages) -> str`."""

    def __init__(self, fn: Callable[[list[dict]], str]):
        self.fn = fn

    def complete(self, messages: list[dict]) -> str:
        return self.fn(messages)


class ScriptedChat:
    """Deterministic replies for tests: a list consumed in order, or a function of the last message."""

    def __init__(self, replies: Iterable[str] | Callable[[str], str]):
        self._fn = replies if callable(replies) else None
        self._queue = None if callable(replies) else list(replies)
        self.calls: list[list[dict]] = []

    def complete(self, messages: list[dict]) -> str:
        self.calls.append(messages)
        if self._fn is not None:
            return self._fn(messages[-1]["content"])
        if not self._queue:
            raise RuntimeError("ScriptedChat ran out of replies")
        return self._queue.pop(0)


def extract_json(text: str):
    """The first JSON object or array in a model reply (tolerates ```json fences and prose)."""
    starts = [i for i in (text.find("{"), text.find("[")) if i >= 0]
    if not starts:
        raise ValueError("no JSON in reply")
    start = min(starts)
    decoder = json.JSONDecoder()
    for i in range(start, len(text)):
        if text[i] in "{[":
            try:
                return decoder.raw_decode(text[i:])[0]
            except json.JSONDecodeError:
                continue
    raise ValueError("no parseable JSON in reply")
