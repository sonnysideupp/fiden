"""Replay coverage: could recorded runs be replayed, tool call by tool call?

A gate replays each case's tool calls from its recording, and a call it cannot replay runs live: past
10% of replayable calls (`GatePolicy.max_replay_miss_rate`) the verdict is INCONCLUSIVE. Before any
of that, the recording itself decides what is possible. A tool call can be replayed when the trace
kept its arguments and its whole result (or its error). It cannot when:

- **the result is missing**: the span has no output and no error (an exporter dropped it, or the
  platform stores only the model calls);
- **the result was cut**: it ends in a truncation marker ("...", "[truncated]", "(2,345 more
  characters)"), or it is one of several results that all stop at exactly the same length, which is
  what a platform's or exporter's size cap leaves behind. A replay would hand the agent the cut
  text, and a judge shown it grades a correct answer as unsupported.
- **the arguments are missing**, so the call cannot be matched to a new run's call.

Recorded runs that fiden made itself also say what happened on replay (`span.replay`: hit, live,
swap); those counts are reported as they are.

`coverage(traces)` reads the spans only; it runs nothing and calls no model."""

from __future__ import annotations

import json
import re
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Any

from fiden.tracing.codec import plain
from fiden.tracing.span import Span, Trace

REPLAYABLE_KINDS = ("tool", "retriever")

# The endings truncation leaves: an ellipsis, a bracketed or parenthesized note, a count of what was cut.
_CUT = re.compile(
    r"(?:\.\.\.|…)\s*[\]\)\}\"']*\s*$"
    r"|[\[\(<]\s*(?:\.\.\.\s*)?(?:truncated|cut|trimmed|omitted|clipped)\b[^\]\)>]{0,80}[\]\)>]\s*$"
    r"|\b(?:truncated|output (?:was )?(?:cut|trimmed))\b[^\n]{0,60}$"
    r"|[\[\(]\s*\+?[\d,]+\s+(?:more\s+)?(?:characters|chars|bytes|tokens|lines)(?:\s+\w+)?\s*[\]\)]\s*$",
    re.IGNORECASE,
)
_MIN_CAP = 200  # results shorter than this that share a length are a coincidence, not a cap
_MIN_CAPPED = 3  # results that must stop at one length before it counts as a cap


def _text(value: Any) -> str | None:
    value = plain(value)
    if value is None:
        return None
    return value if isinstance(value, str) else json.dumps(value, default=str, ensure_ascii=False)


def _has_args(s: Span) -> bool:
    v = plain(s.inputs)
    return v is not None


@dataclass
class Coverage:
    """What fraction of the recorded tool and retriever calls a replay could serve."""

    traces: int = 0
    with_tools: int = 0  # traces with at least one tool or retriever call
    calls: int = 0
    replayable: int = 0  # arguments and a whole result (or error) recorded
    missing_output: int = 0
    truncated: int = 0
    missing_args: int = 0
    errors: int = 0  # calls that failed: replayed as the same error
    caps: list[int] = field(default_factory=list)  # the length at which several different results stop
    by_tool: dict[str, list[int]] = field(default_factory=dict)  # name -> [calls, replayable]
    replay: Counter = field(default_factory=Counter)  # span.replay values from fiden's own replays
    examples: list[str] = field(default_factory=list)  # trace id: tool, why (a few)

    @property
    def share(self) -> float | None:
        return self.replayable / self.calls if self.calls else None

    @property
    def miss_rate(self) -> float | None:
        """Of fiden's own replayed calls, the share that ran live."""
        n = self.replay["hit"] + self.replay["live"]
        return self.replay["live"] / n if n else None

    def worst_tools(self, k: int = 3) -> list[tuple[str, int, int]]:
        rows = [(name, n, ok) for name, (n, ok) in self.by_tool.items() if ok < n]
        return sorted(rows, key=lambda r: (r[2] / r[1], -r[1]))[:k]

    def summary(self) -> str:
        if not self.calls:
            return f"no tool or retriever calls recorded in {self.traces} traces: nothing to replay"
        parts = []
        if self.truncated:
            parts.append(f"{self.truncated} cut short")
        if self.missing_output:
            parts.append(f"{self.missing_output} with no result")
        if self.missing_args:
            parts.append(f"{self.missing_args} with no arguments")
        why = f" ({', '.join(parts)})" if parts else ""
        return (
            f"{self.replayable} of {self.calls} tool calls ({self.share:.0%}) are recorded whole enough "
            f"to replay{why}, in {self.with_tools} of {self.traces} traces"
        )

    def to_dict(self) -> dict:
        return {
            "traces": self.traces,
            "with_tools": self.with_tools,
            "calls": self.calls,
            "replayable": self.replayable,
            "share": self.share,
            "missing_output": self.missing_output,
            "truncated": self.truncated,
            "missing_args": self.missing_args,
            "errors": self.errors,
            "caps": self.caps,
            "by_tool": {k: {"calls": v[0], "replayable": v[1]} for k, v in sorted(self.by_tool.items())},
            "replay": dict(self.replay),
            "miss_rate": self.miss_rate,
        }


def is_cut(text: str) -> bool:
    """Whether a result ends the way truncation leaves it."""
    return bool(_CUT.search(text[-200:]))


def size_caps(texts: Iterable[str]) -> list[int]:
    """The length at which a size cap cut results, if these results show one: several different
    results stop at exactly one length, and nothing recorded is longer (the same result fetched three
    times has one length too, and says nothing)."""
    distinct = {text for text in texts if text and len(text) >= _MIN_CAP}
    lengths = Counter(len(text) for text in distinct)
    longest = max(lengths, default=0)
    return [longest] if lengths.get(longest, 0) >= _MIN_CAPPED else []


def call_text(s: Span) -> str | None:
    """A tool call's result as the text a cap would have cut (None for an error or no result)."""
    return None if s.error else _text(s.output)


def coverage(traces: Iterable[Trace], examples: int = 5) -> Coverage:
    traces = list(traces)
    out = Coverage(traces=len(traces))
    calls: list[tuple[Trace, Span, str | None]] = []
    for t in traces:
        spans = [s for s in t.spans if s.kind in REPLAYABLE_KINDS]
        out.with_tools += bool(spans)
        for s in spans:
            calls.append((t, s, call_text(s)))
            if s.replay:
                out.replay[s.replay] += 1
    out.caps = size_caps(text for _, _, text in calls if text)
    caps = set(out.caps)
    for t, s, text in calls:
        out.calls += 1
        name = s.name.rsplit(".", 1)[-1] if s.name.startswith("tool.") else s.name
        row = out.by_tool.setdefault(name, [0, 0])
        row[0] += 1
        why = None
        if s.error:
            out.errors += 1
        elif text is None:
            out.missing_output += 1
            why = "no result recorded"
        elif is_cut(text) or len(text) in caps:
            out.truncated += 1
            why = f"result cut at {len(text):,} characters"
        if why is None and not _has_args(s):
            out.missing_args += 1
            why = "no arguments recorded"
        if why is None:
            out.replayable += 1
            row[1] += 1
        elif len(out.examples) < examples:
            out.examples.append(f"{t.trace_id}: {name}: {why}")
    return out
