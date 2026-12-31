"""How many model calls run at once, per provider, and backing off when a provider says slow down.

Every built-in model adapter (`fiden.llm`) takes a slot from its provider's `provider_limit` for each
call, so the agent's own models, the judge and the proposer share one limit per provider, however
many runs are in flight. The defaults:

| provider | calls at once | set with |
|---|---|---|
| `claude-code` (the local CLI, billed to a plan) | 4 | `$FIDEN_CLAUDE_CODE_WORKERS`, `[concurrency] claude-code` |
| `anthropic`, `openai`, `fiden` (hosted APIs) | 16 | `$FIDEN_CONCURRENCY_ANTHROPIC` etc., `[concurrency] anthropic` |
| `local` (an OpenAI-compatible server on localhost: vLLM, Ollama, mlx_lm) | 8 | `$FIDEN_CONCURRENCY_LOCAL`, `[concurrency] local` |

The limit adapts: a rate limit (HTTP 429/529, "overloaded") or a usage limit halves it, and it grows
back by one after as many successful calls in a row as the current limit, up to the configured
maximum (additive increase, multiplicative decrease). Waiting for a usage limit to reset is the
evaluation's job (`fiden.limits.UsageWait`); this only keeps the calls that do run from piling onto
a provider that is pushing back.

How many agent runs are in flight is set separately (`--concurrency`, `[concurrency] runs`,
`Project.workers`): more than one needs a thread-safe agent."""

from __future__ import annotations

import os
import threading
import time
from dataclasses import dataclass, field

DEFAULTS = {"claude-code": 4, "anthropic": 16, "openai": 16, "fiden": 16, "local": 8}
_ENV = {"claude-code": "FIDEN_CLAUDE_CODE_WORKERS"}


def _env_name(provider: str) -> str:
    return (
        _ENV.get(provider)
        or "FIDEN_CONCURRENCY_" + "".join(c if c.isalnum() else "_" for c in provider).upper()
    )


@dataclass
class AdaptiveLimit:
    """At most `limit` calls at once; `limit` halves on `throttled()` and grows back toward `maximum`."""

    provider: str
    maximum: int
    limit: int = 0
    active: int = 0
    peak: int = 0
    calls: int = 0
    throttles: int = 0
    _ok: int = 0
    _cv: threading.Condition = field(default_factory=threading.Condition, repr=False)

    def __post_init__(self):
        self.maximum = max(1, int(self.maximum))
        self.limit = self.limit or self.maximum

    def __enter__(self) -> AdaptiveLimit:
        with self._cv:
            while self.active >= self.limit:
                self._cv.wait()
            self.active += 1
            self.calls += 1
            self.peak = max(self.peak, self.active)
        return self

    def __exit__(self, *exc) -> None:
        with self._cv:
            self.active -= 1
            self._cv.notify_all()

    def throttled(self) -> None:
        """The provider pushed back (rate or usage limit): halve the limit."""
        with self._cv:
            self.limit = max(1, self.limit // 2)
            self._ok = 0
            self.throttles += 1

    def succeeded(self) -> None:
        with self._cv:
            self._ok += 1
            if self.limit < self.maximum and self._ok >= self.limit:
                self.limit, self._ok = self.limit + 1, 0
                self._cv.notify_all()

    def set_maximum(self, n: int) -> None:
        with self._cv:
            self.maximum = max(1, int(n))
            self.limit = self.maximum
            self._ok = 0
            self._cv.notify_all()

    @property
    def _value(self) -> int:  # what threading.Semaphore exposes: free slots
        return self.limit - self.active

    def report(self) -> dict:
        return {"max": self.maximum, "limit": self.limit, "peak": self.peak, "calls": self.calls,
                "throttled": self.throttles}  # fmt: skip


_LIMITS: dict[str, AdaptiveLimit] = {}
_LOCK = threading.Lock()


def provider_limit(provider: str) -> AdaptiveLimit:
    """The process-wide limit for `provider` (created on first use from the environment or the
    defaults; `configure` overrides it)."""
    with _LOCK:
        lim = _LIMITS.get(provider)
        if lim is None:
            base = provider.split(":", 1)[0]
            raw = os.environ.get(_env_name(provider)) or os.environ.get(_env_name(base))
            try:
                n = int(raw) if raw else DEFAULTS.get(base, 8)
            except ValueError:
                n = DEFAULTS.get(base, 8)
            lim = _LIMITS[provider] = AdaptiveLimit(provider, n)
        return lim


def configure(limits: dict[str, int]) -> None:
    """Set provider maxima (from fiden.toml's [concurrency]); `runs` is not a provider and is skipped.
    An environment variable set for a provider wins over the file."""
    for provider, n in limits.items():
        if provider == "runs" or os.environ.get(_env_name(provider)):
            continue
        provider_limit(provider).set_maximum(int(n))


def backoff_sleep(seconds: float) -> None:
    """Wait `seconds` before a run that a transient error (a rate limit, an overload, the network)
    spoiled is made again: the one sleep the evaluation's retries take (`fiden.evals.runner`,
    `EvalRuntime.run_schedule`), so a test can stand in a clock for it and see each wait."""
    time.sleep(seconds)


def is_rate_limit(text: str) -> bool:
    t = text.lower()
    return any(k in t for k in ("rate limit", "rate_limit", "overloaded", "429", "529", "too many requests"))


def report() -> dict[str, dict]:
    """Per provider used so far: configured max, current limit, peak calls at once, calls, throttles."""
    with _LOCK:
        return {p: lim.report() for p, lim in sorted(_LIMITS.items()) if lim.calls}


def reset() -> None:
    """Forget every limit (tests)."""
    with _LOCK:
        _LIMITS.clear()
