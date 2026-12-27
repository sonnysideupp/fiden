"""Chat model adapters for fiden's own LLM work (drafting tests, labelling failures, proposing prompt
edits, judging). Every model is an adapter: anything with `complete(messages) -> str`. No LiteLLM and
no provider SDKs: the built-in adapters use the standard library only.

A model is named by a spec string, resolved by `make_llm`:

- `fiden:<name>` (fiden's hosted, continuously tuned models, with $FIDEN_API_KEY);
- `anthropic:<model>`, `openai:<model>[@base_url]` (any OpenAI-compatible server: vLLM, Ollama,
  OpenRouter, Together, Azure...), `claude-code:<model>` (the local Claude Code CLI);
- a provider you registered: `register("bedrock", lambda model: BedrockChat(model))`, or one an
  installed package registers through the `fiden.llm` entry point group;
- your own adapter by reference: `mymodule:MyChat` or `path/to/adapters.py:make_chat`, an object
  with `complete`, a class, or a zero-argument factory returning one.

Use a different model family from the agent's for judging and proposing where possible: a model grading
or editing its own family's output shares its blind spots."""

from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request
from collections.abc import Callable, Iterable
from typing import Any, Protocol

from fiden.errors import Unavailable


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


class _Usage:
    """Calls, tokens and (when the provider reports it) cost, for budgets and the spend summary."""

    def _count(self, input_tokens: int = 0, output_tokens: int = 0, cost_usd: float = 0.0) -> None:
        import threading

        lock = self.__dict__.setdefault("_usage_lock", threading.Lock())
        with lock:
            u = self.__dict__.setdefault(
                "usage", {"calls": 0, "input_tokens": 0, "output_tokens": 0, "cost_usd": 0.0}
            )
            u["calls"] += 1
            u["input_tokens"] += int(input_tokens or 0)
            u["output_tokens"] += int(output_tokens or 0)
            u["cost_usd"] += float(cost_usd or 0)
            local = self.__dict__.setdefault("_usage_local", threading.local())
        local.last = (int(input_tokens or 0), int(output_tokens or 0), float(cost_usd or 0))

    def last_usage(self) -> tuple[int, int, float] | None:
        """(input tokens, output tokens, cost) of this thread's last call, once; None if not reported."""
        local = self.__dict__.get("_usage_local")
        last = getattr(local, "last", None)
        if local is not None:
            local.last = None
        return last


class AnthropicChat(_Usage):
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
        u = out.get("usage") or {}
        self._count(
            int(u.get("input_tokens") or 0) + int(u.get("cache_read_input_tokens") or 0)
            + int(u.get("cache_creation_input_tokens") or 0),
            u.get("output_tokens", 0),
        )  # fmt: skip
        return "".join(b.get("text", "") for b in out.get("content", []) if b.get("type") == "text")


class ClaudeCodeChat(_Usage):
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
        self._cwd = tempfile.mkdtemp(prefix="fiden-cc-")  # no project CLAUDE.md in scope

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
                u = out.get("usage") or {}
                self._count(
                    int(u.get("input_tokens") or 0) + int(u.get("cache_read_input_tokens") or 0)
                    + int(u.get("cache_creation_input_tokens") or 0),
                    u.get("output_tokens", 0),
                    out.get("total_cost_usd") or 0,
                )  # fmt: skip
                return out.get("result") or ""
            msg = str(out.get("result", ""))
            if "limit" in msg.lower() and "reset" in msg.lower():
                raise Unavailable(f"Claude plan usage limit reached: {msg[:300]}")
            if attempt < 3:
                time.sleep(2 ** (attempt + 1))
        raise RuntimeError(f"claude -p failed: {msg[:500]}")


class OpenAICompatChat(_Usage):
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
        u = out.get("usage") or {}
        self._count(u.get("prompt_tokens", 0), u.get("completion_tokens", 0))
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


class FidenChat(_Usage):
    """fiden's hosted models, `fiden:<name>` (`fiden:judge`, `fiden:proposer`, `fiden:setup`), with a key
    from fiden cloud in $FIDEN_API_KEY. The prompts and models behind them are tuned on outcomes across
    teams (which verdicts reviewers overturned, which fixes passed the gate and were merged) and keep
    changing; `version` names the one serving now, so cached verdicts never outlive it. What is sent is
    what any adapter is sent, after the privacy filter (RedactingChat) when one is configured."""

    def __init__(self, model: str = "judge", timeout: float = 300):
        self.model, self.timeout = model, timeout
        self.url = os.environ.get("FIDEN_API_URL", "https://api.fiden.ai").rstrip("/")
        self.key = os.environ.get("FIDEN_API_KEY")
        if not self.key:
            raise RuntimeError(f"fiden:{model} needs FIDEN_API_KEY (from fiden cloud: Settings > API keys)")
        self._version: str | None = None

    def _call(self, method: str, path: str, body: dict | None = None) -> dict:
        from fiden import __version__

        req = urllib.request.Request(
            self.url + path, data=json.dumps(body).encode() if body is not None else None, method=method,
            headers={"Authorization": f"Bearer {self.key}", "Content-Type": "application/json",
                     "User-Agent": f"fiden/{__version__}"},
        )  # fmt: skip
        for attempt in range(4):
            try:
                with urllib.request.urlopen(req, timeout=self.timeout) as r:  # noqa: S310
                    return json.loads(r.read() or b"{}")
            except urllib.error.HTTPError as exc:
                try:
                    msg = json.loads(exc.read() or b"{}").get("error") or exc.reason
                except (json.JSONDecodeError, AttributeError):
                    msg = exc.reason
                if exc.code == 401:
                    raise RuntimeError(f"fiden:{self.model}: FIDEN_API_KEY was refused ({msg})") from exc
                if exc.code == 402:  # out of credit: stop cleanly, like a budget
                    raise Unavailable(f"fiden:{self.model}: {msg}") from exc
                if exc.code in (429, 500, 502, 503) and attempt < 3:
                    time.sleep(2**attempt)
                    continue
                if exc.code == 429:
                    raise Unavailable(f"fiden:{self.model}: rate limited ({msg})") from exc
                raise RuntimeError(f"fiden:{self.model}: HTTP {exc.code}: {msg}") from exc
        raise RuntimeError("unreachable")

    @property
    def version(self) -> str:
        if self._version is None:
            self._version = str(self._call("GET", f"/v1/models/{self.model}").get("version") or "")
        return self._version

    def complete(self, messages: list[dict]) -> str:
        out = self._call("POST", "/v1/complete", {"model": self.model, "messages": messages})
        u = out.get("usage") or {}
        self._count(
            int(u.get("input_tokens") or 0), int(u.get("output_tokens") or 0), float(u.get("cost_usd") or 0)
        )
        if out.get("version"):
            self._version = str(out["version"])
        return str(out.get("text") or "")


# -- resolving spec strings ----------------------------------------------------------------------------

_PROVIDERS: dict[str, Callable[[str], ChatModel]] = {}


def register(provider: str, factory: Callable[[str], ChatModel]) -> None:
    """Make `provider:<rest>` resolve to `factory(rest)`."""
    _PROVIDERS[provider] = factory


def _openai(rest: str) -> ChatModel:
    model, _, url = rest.partition("@")
    return OpenAICompatChat(model, url or "https://api.openai.com/v1")


register("anthropic", lambda rest: AnthropicChat(rest or "claude-sonnet-5-5"))
register("claude-code", lambda rest: ClaudeCodeChat(rest or "haiku"))  # billed to the signed-in plan
register("openai", _openai)
register("fiden", lambda rest: FidenChat(rest or "judge"))  # hosted, with FIDEN_API_KEY
_ENTRY_POINTS_LOADED = False


def _load_entry_points() -> None:
    global _ENTRY_POINTS_LOADED
    if _ENTRY_POINTS_LOADED:
        return
    _ENTRY_POINTS_LOADED = True
    from importlib.metadata import entry_points

    for ep in entry_points(group="fiden.llm"):
        if ep.name not in _PROVIDERS:
            _PROVIDERS[ep.name] = ep.load()


def _adapter(obj: Any, spec: str) -> ChatModel:
    if isinstance(obj, type) or callable(obj) and not hasattr(obj, "complete"):
        obj = obj()
    if not callable(getattr(obj, "complete", None)):
        raise TypeError(f"{spec} is not a chat model adapter: it needs a complete(messages) -> str method")
    return obj


def _load_reference(spec: str) -> ChatModel:
    import importlib
    import sys
    from pathlib import Path

    target, _, attr = spec.partition(":")
    if target.endswith(".py"):
        path = Path(target).resolve()
        sys.path.insert(0, str(path.parent))
        module = importlib.import_module(path.stem)
    else:
        sys.path.insert(0, str(Path.cwd()))
        module = importlib.import_module(target)
    return _adapter(getattr(module, attr), spec)


def make_llm(spec: str | None) -> ChatModel | None:
    """The adapter a spec string names (see the module docstring), or None for an empty spec."""
    if not spec:
        return None
    provider, sep, rest = spec.partition(":")
    if provider not in _PROVIDERS:
        _load_entry_points()
    if provider in _PROVIDERS:
        return _adapter(_PROVIDERS[provider](rest), spec)
    if sep and (provider.endswith(".py") or "." in provider or rest[:1].isupper()):
        return _load_reference(spec)
    known = ", ".join(f"{p}:<model>" for p in sorted(_PROVIDERS))
    raise ValueError(f"unknown LLM {spec!r}: use {known}, or your adapter as module:Class or file.py:factory")
