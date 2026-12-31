"""Chat model adapters for fiden's own LLM work (drafting tests, labelling failures, proposing prompt
edits, judging). Every model is an adapter: anything with `complete(messages) -> str`. No LiteLLM and
no provider SDKs: the built-in adapters use the standard library only.

A model is named by a spec string, resolved by `make_llm`:

- `fiden:<name>` (fiden's hosted, continuously tuned models, with $FIDEN_API_KEY);
- `anthropic:<model>`, `openai:<model>[@base_url]` (any OpenAI-compatible server: vLLM, Ollama,
  OpenRouter, Together, Azure...), `claude-code:<model>` (the local Claude Code CLI);
- `local:<name>[@<digest>]`: an open model (and its fine-tuned adapter) served on this machine
  (`fiden.train.local`; loopback only, no API key, zero API cost);
- a provider you registered: `register("bedrock", lambda model: BedrockChat(model))`, or one an
  installed package registers through the `fiden.llm` entry point group;
- your own adapter by reference: `mymodule:MyChat` or `path/to/adapters.py:make_chat`, an object
  with `complete`, a class, or a zero-argument factory returning one.

Use a different model family from the agent's for judging and proposing where possible: a model grading
or editing its own family's output shares its blind spots.

Call controls. Every built-in adapter's `complete` also takes `stop=[...]` (the reply ends before the
first stop sequence) and `max_tokens=N` (a cap on the reply). Adapters you write may ignore them:
`fiden.llm.complete(chat, messages, stop=..., max_tokens=...)` passes them to adapters that accept
them and cuts the reply at a stop sequence afterwards for those that don't."""

from __future__ import annotations

import inspect
import json
import os
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable, Iterable
from typing import Any, Protocol

from fiden.concurrency import AdaptiveLimit, is_rate_limit, provider_limit
from fiden.errors import ModelTimeoutError, ProviderError, Unavailable
from fiden.tracing.http_api import (
    RETRY_STATUSES,
    RetryAfterTooLong,
    retry_after_seconds,
    retrying,
    safe_urlopen,
)


class ChatModel(Protocol):
    """`complete(messages) -> str`; built-in adapters also take keyword-only `stop` and `max_tokens`."""

    def complete(self, messages: list[dict]) -> str: ...


def cut_at_stop(text: str, stop: list[str] | None) -> str:
    """`text` up to (not including) the earliest stop sequence, as model APIs return it."""
    if not stop or not text:
        return text
    cut = min((i for i in (text.find(s) for s in stop if s) if i >= 0), default=-1)
    return text if cut < 0 else text[:cut]


_ACCEPTS: dict[tuple[type, str], bool] = {}


def accepts(chat: Any, keyword: str) -> bool:
    """Whether `chat.complete` takes `keyword` (by name or through **kwargs)."""
    key = (type(chat), keyword)
    if key not in _ACCEPTS:
        try:
            params = inspect.signature(chat.complete).parameters.values()
            _ACCEPTS[key] = any(p.name == keyword or p.kind is p.VAR_KEYWORD for p in params)
        except (TypeError, ValueError):
            _ACCEPTS[key] = False
    return _ACCEPTS[key]


def complete(
    chat: Any, messages: list[dict], *, stop: list[str] | None = None, max_tokens: int | None = None
) -> str:
    """Call any adapter with stop sequences and a reply cap. Adapters that accept them get them (and
    stop generating early); for others the reply is cut at the first stop sequence afterwards (the
    model has then spent the tokens, but the caller sees the same text)."""
    kw: dict[str, Any] = {}
    if stop and accepts(chat, "stop"):
        kw["stop"] = list(stop)
    if max_tokens and accepts(chat, "max_tokens"):
        kw["max_tokens"] = max_tokens
    return cut_at_stop(chat.complete(messages, **kw), stop)


def _post(
    url: str,
    body: dict,
    headers: dict,
    timeout: float,
    retries: int = 3,
    provider: str | None = None,
    follow_redirects: bool = True,
) -> dict:
    """POST JSON, holding a slot of `provider`'s concurrency limit (`fiden.concurrency`) while the
    request is in flight; a rate limit shrinks that limit and is retried after a backoff.
    `follow_redirects=False` makes a redirect an error (a local model stays on loopback)."""
    data = json.dumps(body).encode()
    slots = provider_limit(provider) if provider else None
    opts = {} if follow_redirects else {"follow_redirects": False}

    def once(attempt: int) -> dict:
        req = urllib.request.Request(url, data=data, headers={"content-type": "application/json", **headers})  # noqa: S310 - safe_urlopen refuses every scheme but http(s)
        try:
            if slots is None:
                with safe_urlopen(req, timeout=timeout, **opts) as resp:
                    return json.loads(resp.read())
            with slots, safe_urlopen(req, timeout=timeout, **opts) as resp:
                out = json.loads(resp.read())
            slots.succeeded()
            return out
        except urllib.error.HTTPError as exc:
            if exc.code in (429, 529) and slots is not None:
                slots.throttled()
            raise

    try:
        return _retrying(once, retries)
    except urllib.error.HTTPError as exc:
        resets = _resets(exc)
        body = exc.read()[:500].decode(errors="replace")
        if exc.code == 429:  # still rate limited: the run could not be made, it did not fail
            raise Unavailable(f"{url}: HTTP 429 rate limited: {body}", resets_at=resets) from exc
        if exc.code >= 500:  # the provider's failure, not the request's
            raise ProviderError(f"{url}: HTTP {exc.code}: {body}") from exc
        raise RuntimeError(f"{url}: HTTP {exc.code}: {body}") from exc


def _resets(exc: urllib.error.HTTPError) -> float | None:
    """When an error response says to retry (Retry-After, read by `fiden.tracing.http_api`), as a
    Unix time; None when it does not say or says something that is not a finite time."""
    asked = retry_after_seconds(exc.headers)
    return None if asked is None else time.time() + asked


def _retrying(call: Callable[[int], Any], retries: int) -> Any:
    """`call` with fiden's one retry loop (`fiden.tracing.http_api.retrying`): an HTTP error of a
    retried status is sent again after a backoff, or after its Retry-After when that is longer. A
    Retry-After over a minute is not waited out here: the error is raised at once, with when the
    limit resets, and a longer wait is the caller's to make (see fiden.limits). A dropped connection
    is not retried: the model may have run, and the error says so."""
    try:
        return retrying(
            call,
            retries=retries,
            retry_on=lambda e: isinstance(e, urllib.error.HTTPError) and e.code in RETRY_STATUSES,
            max_retry_after=60.0,
        )
    except RetryAfterTooLong as long:
        raise long.__cause__ from None  # the HTTP error, which the caller reports with when it resets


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

    def complete(
        self, messages: list[dict], *, stop: list[str] | None = None, max_tokens: int | None = None
    ) -> str:
        system = "\n\n".join(m["content"] for m in messages if m["role"] == "system")
        body = {
            "model": self.model,
            "max_tokens": max_tokens or self.max_tokens,
            "messages": [m for m in messages if m["role"] != "system"],
            **({"system": system} if system else {}),
            **({"stop_sequences": [x for x in stop if x.strip()]} if stop else {}),
        }
        headers = {"x-api-key": self.key, "anthropic-version": "2023-06-01"}
        out = _post(
            "https://api.anthropic.com/v1/messages", body, headers, self.timeout, provider="anthropic"
        )
        u = out.get("usage") or {}
        self._count(
            int(u.get("input_tokens") or 0) + int(u.get("cache_read_input_tokens") or 0)
            + int(u.get("cache_creation_input_tokens") or 0),
            u.get("output_tokens", 0),
        )  # fmt: skip
        text = "".join(b.get("text", "") for b in out.get("content", []) if b.get("type") == "text")
        return cut_at_stop(text, stop)  # the API rejects whitespace-only stops: cut those here


_STALLED = "stalled"  # how a ClaudeCodeChat call its watchdog stopped says so


def _shared_slots(binary: str) -> AdaptiveLimit:
    """One limit on concurrent `claude -p` processes for the whole process, shared by every
    ClaudeCodeChat (the agent's models, the judge, the proposer): they all draw on one CLI and one
    plan. Size: $FIDEN_CLAUDE_CODE_WORKERS (default 4), or [concurrency] claude-code in fiden.toml."""
    return provider_limit("claude-code" if binary == "claude" else f"claude-code:{binary}")


_empty: tuple[int, str] | None = None  # (pid, path) of this process's empty working directory
_empty_lock = threading.Lock()


def _empty_dir() -> str:
    """An empty directory for `claude -p` to run in, so no project's CLAUDE.md is in scope: one per
    process, made at the first call and removed when the process exits (a forked child neither
    reuses nor removes its parent's)."""
    global _empty
    with _empty_lock:
        if _empty is None or _empty[0] != os.getpid() or not os.path.isdir(_empty[1]):
            import atexit
            import tempfile

            _empty = (os.getpid(), tempfile.mkdtemp(prefix="fiden-cc-"))
            atexit.register(_remove_empty, *_empty)
        return _empty[1]


def _remove_empty(pid: int, path: str) -> None:
    if os.getpid() == pid:
        import shutil

        shutil.rmtree(path, ignore_errors=True)


class ClaudeCodeChat(_Usage):
    """Claude through the local `claude` CLI (Claude Code's non-interactive mode), billed to the
    signed-in claude.ai plan instead of an API key. For development runs only: each call starts a
    process (a few seconds), and calls count against the plan's usage limits, so `max_calls` caps a
    run. The default Claude Code system prompt, tools, MCP servers, settings and CLAUDE.md files are
    all switched off, so the model sees only the messages given.

    Concurrency: every instance shares one process-wide limit on running CLI processes
    ($FIDEN_CLAUDE_CODE_WORKERS, default 4), unless `workers` gives this instance its own. The limit
    halves when the CLI reports a rate or usage limit and grows back as calls succeed
    (`fiden.concurrency`).

    Every call streams the reply. `stop` and `max_tokens` (per call, or `max_tokens` for every call)
    end the process at the first stop sequence or at the cap, so a ReAct model that would write its
    own "Observation:" and play out an imagined run is cut off at once rather than paid for in full.
    Output tokens of a call cut short are estimated (characters / 4): the CLI reports none.

    Stalls: a call whose CLI writes nothing for `idle_timeout` seconds (its stream sends events as the
    reply is written, so silence means it hung), or that runs past `timeout` seconds in all, is
    killed and tried once more; a second stall raises `fiden.errors.ModelTimeoutError`, a transient
    provider error, so the run it was part of is left out and run again rather than failed, and the
    slot it held goes to the next call. `idle_timeout=None` turns the inactivity check off."""

    billed_per_token = False  # the plan pays: what the CLI reports as cost is a list-price equivalent

    def __init__(
        self,
        model: str = "haiku",
        max_calls: int = 2000,
        timeout: float = 300,
        workers: int | None = None,
        binary: str = "claude",
        max_tokens: int | None = None,
        idle_timeout: float | None = 120,
    ):
        import shutil

        self.model, self.max_calls, self.timeout, self.binary = model, max_calls, timeout, binary
        self.max_tokens, self.idle_timeout = max_tokens, idle_timeout
        self._found = bool(shutil.which(binary))  # checked again at the first call, not here: a project that
        # names this judge must still load (fiden splits, fingerprint, doctor) where the CLI is not installed
        self.calls = 0
        self.cost_usd = 0.0  # list-price equivalent Claude Code reports; not billed on a plan
        self._lock = threading.Lock()
        self._slots = AdaptiveLimit(f"claude-code:{model}", workers) if workers else _shared_slots(binary)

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

    def _cmd(self, system: str, fmt: str) -> list[str]:
        cmd = [
            self.binary, "-p", "--model", self.model,
            "--system-prompt", system or "You are a helpful assistant.",
            "--tools", "", "--strict-mcp-config", "--setting-sources", "",
            "--no-session-persistence", "--output-format", fmt,
        ]  # fmt: skip
        return cmd + (["--verbose", "--include-partial-messages"] if fmt == "stream-json" else [])

    def complete(
        self, messages: list[dict], *, stop: list[str] | None = None, max_tokens: int | None = None
    ) -> str:
        import shutil

        if not self._found:
            self._found = bool(shutil.which(self.binary))
            if not self._found:
                raise RuntimeError(
                    f"{self.binary!r} not found: install Claude Code and sign in (`claude auth login`)"
                )
        with self._lock:
            if self.calls >= self.max_calls:
                raise Unavailable(f"ClaudeCodeChat: max_calls={self.max_calls} reached")
            self.calls += 1
        system, prompt = self._prompt(messages)
        env = {k: v for k, v in os.environ.items() if k != "ANTHROPIC_API_KEY"}  # use the plan, not a key
        cap = max_tokens or self.max_tokens
        return self._complete_streamed(system, prompt, env, [x for x in stop or [] if x], cap)

    def _complete_streamed(
        self, system: str, prompt: str, env: dict, stop: list[str], cap: int | None
    ) -> str:
        if cap:
            env = {**env, "CLAUDE_CODE_MAX_OUTPUT_TOKENS": str(cap)}
        cmd = self._cmd(system, "stream-json")
        error, stalls = "", 0
        for attempt in range(4):
            with self._slots:
                text, usage, error = self._stream(cmd, prompt, env, stop)
            if error is not None and error.startswith(_STALLED):
                stalls += 1
                if stalls >= 2:  # it hung twice: the provider's trouble, worth a rerun of the run
                    raise ModelTimeoutError(f"claude -p {error}")
                continue
            if error is None:
                self._slots.succeeded()
                self._count(usage[0], usage[1], usage[2])
                with self._lock:
                    self.cost_usd += usage[2]
                return text
            if "limit" in error.lower() and "reset" in error.lower():
                self._slots.throttled()
                raise Unavailable(f"Claude plan usage limit reached: {error[:300]}")
            if is_rate_limit(error):
                self._slots.throttled()
            if attempt < 3:
                time.sleep(2 ** (attempt + 1))
        raise RuntimeError(f"claude -p failed: {error[:500]}")

    def _watch(self, proc, heard: list[float], stalled: list[str], done: threading.Event) -> None:
        """Kill `proc` when it has written nothing for `idle_timeout` seconds or run past `timeout`,
        saying why in `stalled`."""
        started = time.monotonic()
        while not done.wait(0.25):
            now = time.monotonic()
            if self.idle_timeout is not None and now - heard[0] > self.idle_timeout:
                why = f"{_STALLED}: no output for {self.idle_timeout:g}s (idle_timeout)"
            elif now - started > self.timeout:
                why = f"{_STALLED}: still running after {self.timeout:g}s (timeout)"
            else:
                continue
            stalled.append(why)
            proc.kill()
            return

    def _stream(
        self, cmd: list[str], prompt: str, env: dict, stop: list[str]
    ) -> tuple[str, tuple[int, int, float], str | None]:
        """(text up to the first stop sequence, (input tokens, output tokens, cost), error or None)."""
        import subprocess
        import tempfile

        with tempfile.TemporaryFile(mode="w+") as err:  # a file, not a pipe: stderr can't block the CLI
            proc = subprocess.Popen(  # noqa: S603 - argument list, no shell; the program is fiden's own choice
                cmd,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=err,
                text=True,
                cwd=_empty_dir(),  # no project CLAUDE.md in scope
                env=env,
            )
            heard, stalled = [time.monotonic()], []
            done = threading.Event()
            watch = threading.Thread(target=self._watch, args=(proc, heard, stalled, done), daemon=True,
                                     name="fiden-claude-watch")  # fmt: skip
            watch.start()
            text, in_tok, out_tok, cost, stopped, error = "", 0, None, 0.0, False, None
            longest = max((len(x) for x in stop), default=0)
            stdin, stdout = proc.stdin, proc.stdout
            if stdin is None or stdout is None:  # Popen was given PIPE for both: never
                raise RuntimeError("claude -p: no pipes to the process")
            try:
                stdin.write(prompt)
                stdin.close()
                for line in stdout:
                    heard[0] = time.monotonic()
                    try:
                        ev = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    if ev.get("type") == "stream_event":
                        e = ev.get("event") or {}
                        kind = e.get("type")
                        if kind == "message_start":
                            u = (e.get("message") or {}).get("usage") or {}
                            in_tok = sum(int(u.get(k) or 0) for k in
                                         ("input_tokens", "cache_read_input_tokens", "cache_creation_input_tokens"))  # fmt: skip
                        elif (
                            kind == "content_block_delta"
                            and (e.get("delta") or {}).get("type") == "text_delta"
                        ):
                            before = len(text)
                            text += e["delta"].get("text", "")
                            if stop:  # look only where a new stop sequence could have completed
                                window = text[max(0, before - longest) :]
                                cut = cut_at_stop(window, stop)
                                if len(cut) < len(window):
                                    text, stopped = text[: max(0, before - longest) + len(cut)], True
                                    break
                        elif kind == "message_delta":
                            out_tok = int(((e.get("usage") or {}).get("output_tokens")) or 0)
                    elif ev.get("type") == "result":
                        cost = float(ev.get("total_cost_usd") or 0)
                        if ev.get("is_error"):
                            error = str(ev.get("result") or "error")
                        elif not text:
                            text = ev.get("result") or ""
            finally:
                done.set()
                if proc.poll() is None:
                    proc.kill()
                proc.wait()
                watch.join(timeout=5)
                err.seek(0)
                stderr = err.read()
        if stalled:  # killed by the watchdog: whatever it wrote before is not a reply
            return "", (in_tok, out_tok or 0, cost), stalled[0]
        if stop and not stopped:
            text = cut_at_stop(text, stop)  # a reply that came whole (no partial messages)
        if not stopped and error is None and proc.returncode not in (0, None) and not text:
            error = (stderr or f"exit {proc.returncode}")[:500]
        if error and "output token maximum" in error and text:
            error = None  # the cap was reached: a cut reply, as with max_tokens on the API
        if out_tok is None or stopped:
            out_tok = max(out_tok or 0, len(text) // 4)
        return text, (in_tok, out_tok, cost), error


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
        host = urllib.parse.urlparse(self.base_url).hostname or ""
        local = host in ("localhost", "127.0.0.1", "::1", "0.0.0.0") or host.endswith(".local")  # noqa: S104 - compares a host name, binds nothing
        self.provider = "local" if local else "openai"  # whose concurrency limit its calls take
        self.follow_redirects = True  # LocalChat turns this off: a local model is never sent elsewhere

    def complete(
        self, messages: list[dict], *, stop: list[str] | None = None, max_tokens: int | None = None
    ) -> str:
        body = {
            "model": self.model,
            "messages": messages,
            "max_tokens": max_tokens or self.max_tokens,
            "temperature": 0,
            **({"stop": list(stop)[:4]} if stop else {}),  # OpenAI takes at most 4; the rest are cut here
        }
        headers = {"authorization": f"Bearer {self.key}"} if self.key else {}
        out = _post(f"{self.base_url}/chat/completions", body, headers, self.timeout, provider=self.provider,
                    follow_redirects=self.follow_redirects)  # fmt: skip
        u = out.get("usage") or {}
        self._count(u.get("prompt_tokens", 0), u.get("completion_tokens", 0))
        return cut_at_stop(out["choices"][0]["message"]["content"] or "", stop)


class FunctionChat:
    """Adapt any `fn(messages) -> str`."""

    def __init__(self, fn: Callable[[list[dict]], str]):
        self.fn = fn

    def complete(
        self, messages: list[dict], *, stop: list[str] | None = None, max_tokens: int | None = None
    ) -> str:
        return cut_at_stop(self.fn(messages), stop)


class ScriptedChat:
    """Deterministic replies for tests: a list consumed in order, or a function of the last message."""

    def __init__(self, replies: Iterable[str] | Callable[[str], str]):
        self._fn = replies if callable(replies) else None
        self._queue = None if callable(replies) else list(replies)
        self.calls: list[list[dict]] = []
        self.options: list[dict] = []  # stop / max_tokens of each call

    def complete(
        self, messages: list[dict], *, stop: list[str] | None = None, max_tokens: int | None = None
    ) -> str:
        """Replies are cut at a stop sequence, as a model API would."""
        self.calls.append(messages)
        self.options.append({"stop": stop, "max_tokens": max_tokens})
        if self._fn is not None:
            return cut_at_stop(self._fn(messages[-1]["content"]), stop)
        if not self._queue:
            raise RuntimeError("ScriptedChat ran out of replies")
        return cut_at_stop(self._queue.pop(0), stop)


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

        req = urllib.request.Request(  # noqa: S310 - safe_urlopen refuses every scheme but http(s)
            self.url + path, data=json.dumps(body).encode() if body is not None else None, method=method,
            headers={"Authorization": f"Bearer {self.key}", "Content-Type": "application/json",
                     "User-Agent": f"fiden/{__version__}"},
        )  # fmt: skip
        slots = provider_limit("fiden")

        def once(attempt: int) -> dict:
            try:
                with slots, safe_urlopen(req, timeout=self.timeout) as r:
                    out = json.loads(r.read() or b"{}")
            except urllib.error.HTTPError as exc:
                if exc.code == 429:
                    slots.throttled()
                raise
            slots.succeeded()
            return out

        try:
            return _retrying(once, 3)
        except urllib.error.HTTPError as exc:
            try:
                msg = json.loads(exc.read() or b"{}").get("error") or exc.reason
            except (json.JSONDecodeError, AttributeError):
                msg = exc.reason
            if exc.code == 401:
                raise RuntimeError(f"fiden:{self.model}: FIDEN_API_KEY was refused ({msg})") from exc
            if exc.code == 402:  # out of credit: stop cleanly, like a budget
                raise Unavailable(f"fiden:{self.model}: {msg}") from exc
            if exc.code == 429:
                raise Unavailable(
                    f"fiden:{self.model}: rate limited ({msg})", resets_at=_resets(exc)
                ) from exc
            if exc.code >= 500:
                raise ProviderError(f"fiden:{self.model}: HTTP {exc.code}: {msg}") from exc
            raise RuntimeError(f"fiden:{self.model}: HTTP {exc.code}: {msg}") from exc

    @property
    def version(self) -> str:
        if self._version is None:
            self._version = str(self._call("GET", f"/v1/models/{self.model}").get("version") or "")
        return self._version

    def complete(
        self, messages: list[dict], *, stop: list[str] | None = None, max_tokens: int | None = None
    ) -> str:
        body: dict[str, Any] = {"model": self.model, "messages": messages}
        if stop:
            body["stop"] = list(stop)
        if max_tokens:
            body["max_tokens"] = max_tokens
        out = self._call("POST", "/v1/complete", body)
        u = out.get("usage") or {}
        self._count(
            int(u.get("input_tokens") or 0), int(u.get("output_tokens") or 0), float(u.get("cost_usd") or 0)
        )
        if out.get("version"):
            self._version = str(out["version"])
        return cut_at_stop(str(out.get("text") or ""), stop)


def label(chat: Any) -> str:
    """A readable name for an adapter, such as `claude-code:haiku` (wrappers are looked through)."""
    seen = 0
    while getattr(chat, "inner", None) is not None and seen < 10:  # BudgetChat, RedactingChat
        chat, seen = chat.inner, seen + 1
    prefix = {
        "AnthropicChat": "anthropic",
        "ClaudeCodeChat": "claude-code",
        "OpenAICompatChat": "openai",
        "FidenChat": "fiden",
        "LocalChat": "local",
    }.get(type(chat).__name__)
    model = getattr(chat, "model", None)
    model = model if isinstance(model, str) else None
    if prefix and model:
        return f"{prefix}:{model}"
    return str(model or type(chat).__name__)


# -- resolving spec strings ----------------------------------------------------------------------------


def register(provider: str, factory: Callable[[str], ChatModel]) -> None:
    """Make `provider:<rest>` resolve to `factory(rest)` (`fiden.plugins.MODELS`)."""
    from fiden.plugins import MODELS

    MODELS.register(provider, factory)


# the built-in providers, which `fiden.plugins.MODELS` names


def _anthropic(rest: str) -> ChatModel:
    return AnthropicChat(rest or "claude-sonnet-5-5")


def _claude_code(rest: str) -> ChatModel:
    return ClaudeCodeChat(rest or "haiku")  # billed to the signed-in plan


def _openai(rest: str) -> ChatModel:
    model, _, url = rest.partition("@")
    return OpenAICompatChat(model, url or "https://api.openai.com/v1")


def _fiden(rest: str) -> ChatModel:
    return FidenChat(rest or "judge")  # hosted, with FIDEN_API_KEY


def _local(rest: str) -> ChatModel:
    from fiden.train.local import make_local_chat  # an open model served on this machine

    return make_local_chat(rest)


def _adapter(obj: Any, spec: str) -> ChatModel:
    if isinstance(obj, type) or callable(obj) and not hasattr(obj, "complete"):
        obj = obj()
    if not callable(getattr(obj, "complete", None)):
        raise TypeError(f"{spec} is not a chat model adapter: it needs a complete(messages) -> str method")
    return obj


def _load_reference(spec: str) -> ChatModel:
    from fiden.project import load_attr  # a same-named file loaded before is not mistaken for this one

    return _adapter(load_attr(spec, spec.partition(":")[2]), spec)


def make_llm(spec: str | None) -> ChatModel | None:
    """The adapter a spec string names (see the module docstring), or None for an empty spec."""
    if not spec:
        return None
    from fiden.plugins import MODELS

    provider, sep, rest = spec.partition(":")
    factory = MODELS.find(provider)
    if factory is not None:
        return _adapter(factory(rest), spec)
    if sep and (provider.endswith(".py") or "." in provider or rest[:1].isupper()):
        return _load_reference(spec)
    known = ", ".join(f"{p}:<model>" for p in sorted(MODELS.names()))
    raise ValueError(f"unknown LLM {spec!r}: use {known}, or your adapter as module:Class or file.py:factory")
