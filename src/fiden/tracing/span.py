"""The trace data model: a tree of spans, one per component call, with exact boundary inputs/outputs.

Every part of an agent system (the agent itself, a sub-agent, an LLM call, a tool, a retriever) is a
span. Inputs and outputs are stored encoded (see codec) so any subtree can be replayed later with the
recorded values fed back in."""

from __future__ import annotations

import dataclasses
import hashlib
import json
from dataclasses import dataclass, field
from typing import Any

from fiden.tracing.codec import plain

KINDS = ("agent", "llm", "tool", "retriever", "component")

# Typed span fields. Writers set them through `Span.set` (or the constructor's `attrs`), which routes these
# keys out of the free-form `attrs`; traces stored before the fields existed carry them in `attrs` and are
# lifted the same way when read.
TYPED = ("status", "error_type", "finish_reason", "model", "usage")
# Where a span sits in a multi-agent system, set the same way: `component` and `attempt` (see `Span`).
PLACED = ("component", "attempt")
_STATUS = {"success": "ok", "completed": "ok", "ok": "ok", "error": "error", "canceled": "cancelled"}


def error_type(exc: BaseException) -> str:
    """An exception's type as `Span.error_type` keeps it: `KeyError`, `anthropic.RateLimitError` (the
    top-level package and the class, as providers document their errors)."""
    cls = type(exc)
    top = cls.__module__.split(".", 1)[0]
    return cls.__qualname__ if top in ("builtins", "__main__") else f"{top}.{cls.__qualname__}"


@dataclass
class Span:
    span_id: str
    parent_id: str | None
    name: str
    kind: str
    inputs: Any = None  # encoded
    output: Any = None  # encoded
    error: str | None = None
    start: float = 0.0
    end: float = 0.0
    attrs: dict = field(default_factory=dict)
    replay: str | None = (
        None  # None (ran live), "hit" (served from recording), "live" (miss, ran live), "swap" (known-good output)
    )
    # how the step ended, where its source says: ok, error, cancelled, interrupted, pending
    status: str | None = None
    # the exception's type, module-qualified where the source kept it (`anthropic.RateLimitError`)
    error_type: str | None = None
    # why a model call stopped, as the provider put it: stop, end_turn, length, max_tokens, refusal, ...
    finish_reason: str | None = None
    model: str | None = None  # the model a model call used
    usage: Any = (
        None  # a model call's token counts (encoded): {"input_tokens", "output_tokens"} or the provider's
    )
    # the logical agent or role the span belongs to in a multi-agent system ("researcher", a LangGraph
    # node, a CrewAI agent's role), as its source says; None where it says nothing. A span with none
    # belongs to the component of its nearest ancestor that has one (`fiden.tracing.tree.components`).
    component: str | None = None
    # the retry index: 0 for the first try of a call, n for its n-th retry, where the source says
    # (LangGraph's node attempt, an HTTP resend count, fiden's own export). Sources that don't say are
    # read by `fiden.tracing.tree.attempts`: a call that repeats a failed sibling's exact inputs.
    attempt: int = 0

    def __post_init__(self) -> None:
        if self.attrs is None:
            self.attrs = {}
        elif any(k in self.attrs for k in TYPED + PLACED):
            attrs, self.attrs = self.attrs, {}
            self.set(attrs)
        if not isinstance(self.attempt, int) or isinstance(self.attempt, bool) or self.attempt < 0:
            self.attempt = _attempt(self.attempt) or 0

    def set(self, attrs: dict) -> None:
        """Record these (encoded) attributes: the typed ones (`TYPED`, `PLACED`) into their fields,
        unless already set there, the rest into `attrs`."""
        for k, v in attrs.items():
            if k in PLACED:
                self._place(k, v)
                continue
            if k not in TYPED:
                self.attrs[k] = v
                continue
            if v is None or getattr(self, k) is not None:
                continue
            if k == "usage":
                self.usage = v
            elif isinstance(v := plain(v), (str, int, float)) and str(v):
                v = str(v)
                setattr(self, k, _STATUS.get(v.lower(), v.lower()) if k == "status" else v)
            else:
                self.attrs[k] = v  # not a value this field holds: kept as it came

    def _place(self, k: str, v: Any) -> None:
        v = plain(v)
        if k == "component":
            if (
                self.component is None
                and isinstance(v, (str, int))
                and not isinstance(v, bool)
                and str(v).strip()
            ):
                self.component = str(v).strip()
            elif self.component is None and v is not None:
                self.attrs[k] = v  # not a name: kept as it came
        elif (n := _attempt(v)) is not None:
            self.attempt = self.attempt or n
        elif v is not None:
            self.attrs[k] = v

    @property
    def duration_s(self) -> float:
        return max(0.0, self.end - self.start)

    def to_dict(self) -> dict:
        d = dataclasses.asdict(self)
        for k in TYPED:  # unset typed fields are left out: records stay as small as before they existed
            if d[k] is None:
                del d[k]
        if d["component"] is None:
            del d["component"]
        if not d["attempt"]:
            del d["attempt"]
        return d

    @classmethod
    def from_dict(cls, d: dict) -> Span:
        return cls(**{f.name: d.get(f.name) for f in dataclasses.fields(cls) if f.name in d})


def _attempt(v: Any) -> int | None:
    """A retry index from a source's value: a non-negative whole number (or its text)."""
    if isinstance(v, bool):
        return None
    if isinstance(v, str) and v.strip().isdigit():
        v = int(v.strip())
    if isinstance(v, float) and v.is_integer():
        v = int(v)
    return v if isinstance(v, int) and v >= 0 else None


@dataclass
class Trace:
    trace_id: str
    name: str
    inputs: Any = None  # encoded
    output: Any = None  # encoded
    error: str | None = None
    start: float = 0.0
    end: float = 0.0
    spans: list[Span] = field(default_factory=list)
    case_id: str | None = None
    outcome: dict = field(default_factory=dict)  # score, passed, detail, expected, feedback
    meta: dict = field(default_factory=dict)  # config, trial, git sha, replay stats

    @property
    def passed(self) -> bool | None:
        return self.outcome.get("passed")

    @property
    def duration_s(self) -> float:
        return max(0.0, self.end - self.start)

    def children(self, span_id: str | None) -> list[Span]:
        return [s for s in self.spans if s.parent_id == span_id]

    def find(self, kind: str | None = None, name: str | None = None) -> list[Span]:
        return [
            s for s in self.spans if (kind is None or s.kind == kind) and (name is None or s.name == name)
        ]

    def errored_spans(self) -> list[Span]:
        return [s for s in self.spans if s.error]

    @property
    def replay_misses(self) -> int:
        return sum(s.replay == "live" for s in self.spans)

    def to_dict(self) -> dict:
        """Long strings are stored once per trace and referenced from each span: an agent's model calls
        each carry the whole conversation so far, so storing every copy grows with the square of the
        conversation's length."""
        d = dataclasses.asdict(self)
        blobs: dict[str, Any] = {}
        d["spans"] = [_intern(s.to_dict(), blobs) for s in self.spans]
        if blobs:
            d["blobs"] = blobs
        return d

    @classmethod
    def from_dict(cls, d: dict) -> Trace:
        names = {f.name for f in dataclasses.fields(cls)}
        kwargs = {k: v for k, v in d.items() if k in names and k != "spans"}
        blobs = d.get("blobs") or {}
        spans = [Span.from_dict(_expand(s, blobs) if blobs else s) for s in d.get("spans", [])]
        return cls(spans=spans, **kwargs)

    def summary(self, max_chars: int = 3000, notes: list[str] | tuple[str, ...] = ()) -> str:
        """A compact, readable account of the run for humans and LLM proposers. `notes` are lines
        shown after the verdict (`fiden show` adds the run's error class)."""
        lines = [f"trace {self.trace_id} ({self.name})" + (f" case={self.case_id}" if self.case_id else "")]
        lines.append(f"input: {_short(plain(self.inputs), 600)}")
        if self.error:
            lines.append(f"CRASHED: {self.error}")
        else:
            lines.append(f"output: {_short(plain(self.output), 600)}")
        if "expected" in self.outcome:
            lines.append(f"expected: {_short(self.outcome['expected'], 400)}")
        if self.outcome:
            passed = self.outcome.get("passed")
            verdict = (
                "PASS" if passed else "FAIL" if passed is False
                else "NOT RUN" if self.outcome.get("unavailable") else "UNSCORED"
            )  # fmt: skip
            detail = self.outcome.get("detail")
            lines.append(f"verdict: {verdict}" + (f" ({detail})" if detail else ""))
        lines.extend(notes)
        for s, depth in _tree_order(self.spans):
            out = f"ERROR {s.error}" if s.error else _short(plain(s.output), 300)
            if not s.error and s.status in ("cancelled", "interrupted", "pending"):
                out = s.status.upper() + ("" if s.output is None else f" {out}")  # did not finish
            lines.append(f"{'  ' * depth}- {s.kind}:{s.name} -> {out}")
        text = "\n".join(lines)
        return text if len(text) <= max_chars else text[:max_chars] + "\n... [trace cut]"


_BLOB_MIN = 256
_BLOB_KEY = "$blob"  # codec keys never start with "$"


def _intern(value: Any, blobs: dict[str, Any]) -> Any:
    """Children first, then the parent: any string, list or object whose stored form is at least
    _BLOB_MIN bytes goes into `blobs` once, keyed by content, and is replaced by a reference. Inside
    such a value, entries of _REF_MIN bytes or more are stored the same way. Equal values share
    storage, so a large record passed to many calls, or changed in one field between calls, is not
    copied whole each time."""
    return _walk(value, blobs)[0]


_REF_MIN = 64
_REF_SIZE = 30  # {"$blob": "<16 hex>"}


def _walk(value: Any, blobs: dict[str, Any]) -> tuple[Any, int]:
    """(value with large parts replaced by references, approximate stored size in bytes)."""
    if isinstance(value, str):
        size = len(value) + 2
        return (_store(value, blobs), _REF_SIZE) if size >= _BLOB_MIN else (value, size)
    if isinstance(value, dict):
        items = [(k, *_walk(v, blobs)) for k, v in value.items()]
        size = sum(len(str(k)) + 4 + n for k, _, n in items) + 2
        if size < _BLOB_MIN:
            return {k: v for k, v, _ in items}, size
        return _store({k: _store(v, blobs) if n >= _REF_MIN else v for k, v, n in items}, blobs), _REF_SIZE
    if isinstance(value, list):
        items = [_walk(v, blobs) for v in value]
        size = sum(n + 2 for _, n in items) + 2
        if size < _BLOB_MIN:
            return [v for v, _ in items], size
        return _store([_store(v, blobs) if n >= _REF_MIN else v for v, n in items], blobs), _REF_SIZE
    return value, len(str(value))


def _store(value: Any, blobs: dict[str, Any]) -> Any:
    if isinstance(value, dict) and len(value) == 1 and _BLOB_KEY in value:
        return value  # already a reference
    body = value if isinstance(value, str) else json.dumps(value, sort_keys=True, default=str)
    h = hashlib.sha256(body.encode()).hexdigest()[:16]
    blobs[h] = value
    return {_BLOB_KEY: h}


def _expand(value: Any, blobs: dict[str, Any]) -> Any:
    if isinstance(value, dict):
        if len(value) == 1 and _BLOB_KEY in value:
            return _expand(blobs[value[_BLOB_KEY]], blobs)
        return {k: _expand(v, blobs) for k, v in value.items()}
    if isinstance(value, list):
        return [_expand(v, blobs) for v in value]
    return value


def _tree_order(spans: list[Span]) -> list[tuple[Span, int]]:
    """Spans depth first, each followed by its children, with their depth; siblings keep the list's
    order (start time). A span whose parent is not in the list is a top-level one."""
    ids = {s.span_id for s in spans}
    children: dict[str | None, list[Span]] = {}
    for s in spans:
        children.setdefault(s.parent_id if s.parent_id in ids else None, []).append(s)
    out: list[tuple[Span, int]] = []
    seen: set[int] = set()

    def walk(parent: str | None, depth: int) -> None:
        for s in children.get(parent, []):
            if id(s) not in seen:  # a cycle in bad data must not recurse forever
                seen.add(id(s))
                out.append((s, depth))
                walk(s.span_id, depth + 1)

    walk(None, 0)
    out += [(s, 0) for s in spans if id(s) not in seen]  # only in a cycle: still shown
    return out


def _brief(value: Any) -> Any:
    """Drop bulk that says nothing to a reader: long numeric arrays (logprobs, embeddings)."""
    if isinstance(value, list):
        if len(value) > 10 and all(isinstance(v, int | float) and not isinstance(v, bool) for v in value):
            return f"<{len(value)} numbers>"
        return [_brief(v) for v in value]
    if isinstance(value, dict):
        return {k: _brief(v) for k, v in value.items()}
    return value


def _short(value: Any, n: int) -> str:
    value = _brief(value)
    text = value if isinstance(value, str) else repr(value)
    text = " ".join(text.split())
    return text if len(text) <= n else text[:n] + "…"
