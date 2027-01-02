"""Fixtures: recorded tool responses, keyed by normalized arguments and session state.

A fixture is one recorded call: which tool, its normalized arguments (hashed: `key`), the session
state it ran in (`state`: which writes the run had made before it, as a set, so the order of
commutative writes does not matter), and what it returned or raised. It also keeps where it came
from (trace, span, case, release, time) and the *shape* of the response (its structure without the
values: keys, types, tags), which is how a changed tool is noticed (`fiden.sandbox.sync`).

Only calls recorded whole become fixtures: a response cut by a size cap, a call with no recorded
result, and a response a model simulated are counted (`Compiled.skipped`) and never served. A cut is
what `fiden.tracing.coverage` calls one: a truncation marker at the end, or several different results
that stop at exactly one length with nothing longer (an exporter's or a platform's cap, `size_caps`).
That second rule needs the other results, so it is applied over every run the sandbox holds
(`Sandbox.add` passes `caps`), and a cap that only shows once more traffic arrives withdraws the
fixtures it cut. A call fiden recorded itself (`fd.record_tools`: `attrs["io"]`) says whether it is
whole, and that is taken as it is. Copies of
recorded sub-steps (`attrs.replayed`) and calls that were themselves served from a recording are left
out: their source is the fixture.

ABE's rule is kept: fixtures preserve what production returned, errors and empty results included,
not an idealized payload (arXiv 2611.05454)."""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable
from dataclasses import asdict, dataclass, field
from typing import Any

from fiden.sandbox.normalize import canonical, digest, exact
from fiden.text import clip
from fiden.tracing.codec import OpaqueValue, decode, plain
from fiden.tracing.coverage import REPLAYABLE_KINDS, call_text, is_cut, size_caps
from fiden.tracing.production import production
from fiden.tracing.span import Span, Trace

SERVED_MARKS = ("hit", "swap", "simulated", "miss")  # a span whose response did not come from the tool


def state_key(writes: Iterable[str], domain: str = "default") -> str:
    """The state of `domain` after these writes (`domain|tool|key`), in any order: "" before any write
    to it. Writes to another domain (another system: an email outbox, a ledger) leave it as it was."""
    ws = sorted({w for w in writes if w.split("|", 1)[0] == domain})
    return digest(ws) if ws else ""


def write_key(domain: str, tool: str, key: str) -> str:
    return f"{domain}|{tool}|{key}"


def shape_of(value: Any, _depth: int = 0) -> Any:
    """The structure of an encoded value without its data: dict keys, value types, codec tags."""
    if _depth > 12:
        return "…"
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "bool"
    if isinstance(value, int | float):
        return "number"
    if isinstance(value, str):
        return "str"
    if isinstance(value, list):
        kinds = []
        for v in value[:20]:
            s = shape_of(v, _depth + 1)
            if s not in kinds and s != "null":
                kinds.append(s)
        return ["list", *sorted(kinds, key=canonical)]
    if isinstance(value, dict):
        if "__dataclass__" in value or "__pydantic__" in value:
            tag = "__dataclass__" if "__dataclass__" in value else "__pydantic__"
            return {tag: value[tag], "fields": shape_of(value.get("fields"), _depth + 1)}
        if "__tuple__" in value or "__set__" in value:
            return shape_of(value.get("__tuple__", value.get("__set__")), _depth)
        if "__dict__" in value:
            return {k: shape_of(v, _depth + 1) for k, v in sorted(value["__dict__"].items())}
        for tag in ("__datetime__", "__date__", "__decimal__", "__float__", "__enum__"):
            if tag in value:
                return tag.strip("_")
        return {k: shape_of(v, _depth + 1) for k, v in sorted(value.items())}
    return type(value).__name__


def shape_digest(value: Any) -> str:
    return digest(shape_of(value))


@dataclass
class Fixture:
    tool: str
    key: str  # digest of the normalized arguments
    state: str  # the session state it ran in ("": before any write)
    output: Any  # encoded
    error: str | None
    trace_id: str
    span_id: str
    case_id: str | None = None
    release: str | None = None
    at: float = 0.0
    shape: str = ""  # shape_digest of the output ("" for an error)
    args: Any = None  # the normalized arguments, for reading and for a simulator's examples
    index: int = 0  # the k-th call with this key in this state in its trace (0-based)
    superseded: str | None = None  # why it is no longer served (fiden.sandbox.sync)

    def to_dict(self) -> dict:
        keep = ("output", "state", "error")
        return {k: v for k, v in asdict(self).items() if v not in (None, "") or k in keep}

    @classmethod
    def from_dict(cls, d: dict) -> Fixture:
        fields_ = {f for f in cls.__dataclass_fields__}
        return cls(**{k: v for k, v in d.items() if k in fields_})


@dataclass
class Compiled:
    fixtures: list[Fixture] = field(default_factory=list)
    skipped: Counter = field(default_factory=Counter)  # why calls were not made fixtures
    tools: dict[str, dict] = field(default_factory=dict)  # name -> {"kind", "calls", "shapes": Counter}


def _text(value: Any) -> str | None:
    value = plain(value)
    if value is None:
        return None
    return value if isinstance(value, str) else json.dumps(value, default=str, ensure_ascii=False)


def _io_says(s: Span) -> dict | None:
    """fiden's own record of whether it kept the call whole (`fd.record_tools`), if it made one."""
    io = s.attrs.get("io") if isinstance(s.attrs, dict) else None
    return io if isinstance(io, dict) and "complete" in io and not io.get("args_only") else None


def cap_reason(length: int) -> str:
    return f"result cut at the size cap ({length:,} characters)"


def caps_of(traces: Iterable[Trace]) -> list[int]:
    """The size cap these runs' tool results show (`fiden.tracing.coverage.size_caps`), if any."""
    return size_caps(text for t in traces for s in t.spans if s.kind in REPLAYABLE_KINDS
                     if (text := call_text(s)))  # fmt: skip


def complete(s: Span, caps: Iterable[int] = ()) -> tuple[bool, str]:
    """Whether a recorded call can be served back whole, and why not. `caps`: lengths at which a size
    cap cut results (`caps_of` over the runs it came with)."""
    io = _io_says(s)
    if io is not None:
        return (bool(io["complete"]), str(io.get("reason") or "cut at the size cap"))
    if s.inputs is None:
        return False, "no arguments recorded"
    if s.error:
        return True, ""
    text = _text(s.output)
    if text is None:
        return False, "no result recorded"
    if is_cut(text):
        return False, "result cut short"
    if len(text) in set(caps):
        return False, cap_reason(len(text))
    try:
        decode(s.output)
    except OpaqueValue:
        return False, "result cannot be rebuilt"
    except Exception:  # noqa: BLE001 - a class that moved or no longer loads: can't serve it
        return False, "result cannot be rebuilt"
    return True, ""


def tool_spans(t: Trace, names: set[str] | None = None) -> list[Span]:
    """The tool and retriever calls of a run, in the order they started."""
    out = [s for s in t.spans if (s.kind in REPLAYABLE_KINDS or (names and s.name in names))
           and not (s.attrs or {}).get("replayed")]  # fmt: skip
    return sorted(out, key=lambda s: s.start)


def compile_traces(traces: Iterable[Trace], policy: Callable[[str], Any] | None = None,
                   caps: Iterable[int] | None = None) -> Compiled:  # fmt: skip
    """Fixtures from recorded runs. `policy(tool)` is the sandbox's policy for a tool (its
    `normalizer`, `effects` and state `domain`); default: exact arguments, a read, one domain. `caps`:
    the size caps to apply (default: the ones these runs show, `caps_of`)."""
    traces = list(traces)
    cap_set = set(caps_of(traces) if caps is None else caps)
    out = Compiled()
    for t in traces:
        release = production(t).release
        writes: list[str] = []
        seen: Counter = Counter()
        for s in tool_spans(t):
            info = out.tools.setdefault(s.name, {"kind": s.kind, "calls": 0, "shapes": Counter()})
            info["calls"] += 1
            if s.replay in SERVED_MARKS:
                out.skipped["served, not recorded"] += 1
                continue
            ok, why = complete(s, cap_set)
            if not ok:
                out.skipped[why] += 1
                continue
            pol = policy(s.name) if policy is not None else None
            domain = pol.domain if pol is not None else "default"
            args = plain(s.inputs)
            normalized = pol.normalizer(args) if pol is not None else exact(args)
            key = digest(normalized)
            state = state_key(writes, domain)
            k = seen[(s.name, key, state)]
            seen[(s.name, key, state)] += 1
            shape = "" if s.error else shape_digest(s.output)
            if shape:
                info["shapes"][shape] += 1
            out.fixtures.append(Fixture(
                s.name, key, state, s.output, s.error, t.trace_id, s.span_id, t.case_id, release,
                float(s.start or t.start or 0.0), shape, _clip(normalized), k,
            ))  # fmt: skip
            if pol is not None and pol.effects == "write" and not s.error:
                writes.append(write_key(domain, s.name, key))
    return out


def _clip(value: Any, limit: int = 4000) -> Any:
    text = canonical(value)
    return value if len(text) <= limit else clip(text, limit, one_line=False)


class FixtureIndex:
    """Fixtures by (tool, key, state), each list newest release first and, within a run, in call order."""

    def __init__(self, fixtures: Iterable[Fixture]):
        self.by: dict[tuple[str, str, str], list[Fixture]] = defaultdict(list)
        self.by_key: dict[tuple[str, str], int] = Counter()
        self.by_tool: dict[str, list[Fixture]] = defaultdict(list)
        self.by_trace: dict[str, list[Fixture]] = defaultdict(list)
        for f in fixtures:
            if f.superseded:
                continue
            self.by[(f.tool, f.key, f.state)].append(f)
            self.by_key[(f.tool, f.key)] += 1
            self.by_tool[f.tool].append(f)
            self.by_trace[f.trace_id].append(f)
        for v in self.by.values():
            v.sort(key=lambda f: (-f.at, f.trace_id, f.index))

    def lookup(self, tool: str, key: str, state: str, own: tuple[str, ...], k: int,
               shared: bool) -> tuple[Fixture | None, str]:  # fmt: skip
        """The fixture for the k-th call (0-based) with this key in this state: from the case's own
        runs (`own`, most preferred first), that run's k-th such call (its last once k runs past them: a
        repeated read of unchanged state gets the same answer); else, for a shared tool, the newest
        other run's. (fixture, "own" | "pooled"), or (None, "")."""
        rows = self.by.get((tool, key, state), [])
        if own and rows:
            runs: dict[str, list[Fixture]] = defaultdict(list)
            for f in rows:
                runs[f.trace_id].append(f)
            for tid in own:
                if tid in runs:
                    seq = sorted(runs[tid], key=lambda f: f.index)
                    return seq[min(k, len(seq) - 1)], "own"
        if shared and rows:
            return rows[0], "pooled"
        return None, ""

    def other_states(self, tool: str, key: str, state: str) -> int:
        """Recorded calls with these arguments in another session state."""
        return self.by_key.get((tool, key), 0) - len(self.by.get((tool, key, state), []))


__all__ = ["Compiled", "Fixture", "FixtureIndex", "cap_reason", "caps_of", "compile_traces", "complete",
           "shape_digest", "shape_of", "state_key", "tool_spans", "write_key"]  # fmt: skip
