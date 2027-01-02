"""Full tool recording: every tool call's arguments and whole response, redacted and size-capped.

By default a span keeps every string up to 20,000 characters (`fiden.tracing.codec.MAX_STR`) and cuts
the rest, which is fine for reading a trace but not for serving it back: a sandbox that hands the agent
a cut result is not the world production saw (`fiden.tracing.coverage` finds such cuts after the fact).
`record_tools()` turns on full recording, opt-in, for tool and retriever calls:

- **Whole values.** Arguments and responses are encoded without the string cut (the same tagged JSON,
  so a replay rebuilds the same Python types).
- **A size cap.** A call whose arguments and response together exceed `max_bytes` of JSON is kept the
  ordinary way (strings cut) and marked incomplete, so nothing downstream mistakes it for whole.
- **Redaction you control.** `redact(tool, args, output) -> (args, output)` sees the raw Python values
  before anything is stored (the agent still gets the real response); `pii` replaces the kinds
  `fiden.redact` knows (emails, secrets, card numbers, ...) in every string with a *stable* placeholder,
  `<email:3f2a9c1b>`: the same value always gets the same placeholder, so a new run's call, redacted the
  same way (`redact_args`), still matches the recording. A hook that raises stores neither value
  (fail closed) and marks the call incomplete.

Each recorded call's span gets `attrs["io"]`: `{"complete": bool, "bytes": n, "sha": ...}` (plus `cap`
when the cap applied and `redacted` when anything was replaced). `fiden.sandbox` builds its fixtures
only from complete calls.

    fd.record_tools(max_bytes=2_000_000, pii=("secret", "email"), redact=my_hook)
    fd.record_tools(None)  # off again
"""

from __future__ import annotations

import hashlib
import json
import os
import re
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from typing import Any

from fiden.tracing.codec import MAX_STR, encode

DEFAULT_MAX_BYTES = 1_000_000
SALT_ENV = "FIDEN_REDACT_SALT"
_DEFAULT_SALT = "fiden-redact-v1"
RECORDED_KINDS = ("tool", "retriever")


@dataclass
class ToolRecording:
    """How tool and retriever calls are recorded (see the module doc)."""

    max_bytes: int = DEFAULT_MAX_BYTES  # JSON bytes of arguments + response, per call
    redact: Callable[[str, Any, Any], tuple[Any, Any]] | None = None
    pii: tuple[str, ...] = ()  # fiden.redact kinds: "secret", "email", "card", "ssn", "phone", "ip"
    tools: frozenset[str] | None = None  # only these span names (None: every tool and retriever)
    salt: str | None = None  # for the stable placeholders (default: $FIDEN_REDACT_SALT, else fiden's)
    _rules: list = field(default_factory=list, init=False, repr=False)

    def __post_init__(self):
        if self.max_bytes <= 0:
            raise ValueError("max_bytes must be positive")
        self.pii = tuple(self.pii)
        if self.tools is not None:
            self.tools = frozenset(self.tools)
        if self.pii:
            from fiden.redact import _PATTERNS

            unknown = [k for k in self.pii if k not in _PATTERNS]
            if unknown:
                raise ValueError(f"unknown redaction kinds {unknown}; known: {sorted(_PATTERNS)}")
            self._rules = [(k, re.compile(p)) for k in _PATTERNS if k in self.pii for p in _PATTERNS[k]]

    def covers(self, kind: str, name: str) -> bool:
        return kind in RECORDED_KINDS and (self.tools is None or name in self.tools)

    # -- redaction -------------------------------------------------------------------------------------
    def _placeholder(self, kind: str, value: str) -> str:
        salt = self.salt or os.environ.get(SALT_ENV) or _DEFAULT_SALT
        return f"<{kind}:{hashlib.sha256(f'{salt}|{value}'.encode()).hexdigest()[:8]}>"

    def _scrub(self, text: str, found: set[str]) -> str:
        from fiden.redact import _luhn

        for kind, rx in self._rules:

            def sub(m: re.Match, kind: str = kind) -> str:
                value = m.group(0)
                if kind == "card" and not _luhn(re.sub(r"\D", "", value)):
                    return value
                if kind == "phone" and len(re.sub(r"\D", "", value)) < 7:
                    return value
                found.add(kind)
                if "value" in m.re.groupindex and m.group("value") is not None:
                    start, end = m.span("value")
                    lo = m.start()
                    return value[: start - lo] + self._placeholder(kind, m.group("value")) + value[end - lo :]
                return self._placeholder(kind, value)

            text = rx.sub(sub, text)
        return text

    def _walk(self, value: Any, found: set[str]) -> Any:
        if isinstance(value, str):
            return self._scrub(value, found)
        if isinstance(value, list):
            return [self._walk(v, found) for v in value]
        if isinstance(value, dict):
            return {k: (v if k.startswith("__") and k != "__dict__" and isinstance(v, str) else self._walk(v, found))
                    for k, v in value.items()}  # fmt: skip
        return value

    def redact_args(self, name: str, encoded_args: Any) -> Any:
        """A new run's (encoded) arguments, redacted the way recorded ones were: what to match them by.
        The custom hook sees the decoded arguments and `None` for the output."""
        if self.redact is None and not self._rules:
            return encoded_args
        from fiden.tracing.codec import OpaqueValue, decode

        out = encoded_args
        if self.redact is not None:
            try:
                args, _ = self.redact(name, decode(encoded_args), None)
            except (OpaqueValue, Exception):  # noqa: BLE001 - an unmatchable call, not a crash
                return {"__opaque__": "<arguments the redaction hook could not process>"}
            out = encode(args, max_str=None)
        return self._walk(out, set()) if self._rules else out

    # -- recording -------------------------------------------------------------------------------------
    def capture(self, name: str, args: dict, output: Any, error: bool = False) -> tuple[Any, Any, dict]:
        """(encoded args, encoded output, the `io` attribute) for one finished call. `args` are the raw
        bound arguments (without `self`), `output` the raw return value (None when the call raised)."""
        redacted: set[str] = set()
        if self.redact is not None:
            try:
                args, output = self.redact(name, args, None if error else output)
            except Exception as exc:  # noqa: BLE001 - fail closed: store neither value
                msg = f"<not recorded: the redaction hook raised {type(exc).__name__}>"
                return (
                    {"__opaque__": msg},
                    (None if error else {"__opaque__": msg}),
                    {
                        "complete": False,
                        "reason": "redaction hook failed",
                    },
                )
            redacted.add("hook")
        enc_args = encode(args, max_str=None)
        enc_out = None if error else encode(output, max_str=None)
        if self._rules:
            enc_args, enc_out = self._walk(enc_args, redacted), self._walk(enc_out, redacted)
        text = json.dumps([enc_args, enc_out], sort_keys=True, default=str, ensure_ascii=False)
        size = len(text.encode())
        io: dict[str, Any] = {"complete": True, "bytes": size,
                              "sha": hashlib.sha256(text.encode()).hexdigest()[:16]}  # fmt: skip
        if redacted:
            io["redacted"] = sorted(redacted)
        if size > self.max_bytes:  # keep what a trace ordinarily keeps, marked as cut
            enc_args = _recut(enc_args)
            enc_out = None if error else _recut(enc_out)
            io = {"complete": False, "bytes": size, "cap": self.max_bytes, "reason": "over max_bytes",
                  **({"redacted": sorted(redacted)} if redacted else {})}  # fmt: skip
        return enc_args, enc_out, io


def _recut(value: Any) -> Any:
    """An encoded value with long strings cut as `encode` cuts them by default."""
    if isinstance(value, str):
        return value if len(value) <= MAX_STR else value[:MAX_STR] + f"... [{len(value) - MAX_STR} chars cut]"
    if isinstance(value, list):
        return [_recut(v) for v in value]
    if isinstance(value, dict):
        return {k: _recut(v) for k, v in value.items()}
    return value


_policy: ToolRecording | None = None


def record_tools(
    max_bytes: int | None = DEFAULT_MAX_BYTES,
    *,
    redact: Callable[[str, Any, Any], tuple[Any, Any]] | None = None,
    pii: Iterable[str] = (),
    tools: Iterable[str] | None = None,
    salt: str | None = None,
) -> ToolRecording | None:
    """Turn full tool recording on for this process (see the module doc); `record_tools(None)` turns
    it off. Returns the policy in force."""
    global _policy
    if max_bytes is None:
        _policy = None
        return None
    _policy = ToolRecording(
        max_bytes, redact, tuple(pii), frozenset(tools) if tools is not None else None, salt
    )
    return _policy


def policy() -> ToolRecording | None:
    return _policy


def set_policy(value: ToolRecording | None) -> None:
    global _policy
    _policy = value


__all__ = ["DEFAULT_MAX_BYTES", "ToolRecording", "policy", "record_tools", "set_policy"]
