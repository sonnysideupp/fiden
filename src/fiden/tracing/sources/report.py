"""What an import mapped and what it dropped, for `fiden import`'s report.

A source says what it left out while it reads (`dropped("a reason")`, `unmapped("an.attribute")`)
into the report that is collecting, if any: `with collecting() as report: ...`. Outside such a block
the calls do nothing, so a source costs nothing when nobody asks. What was mapped is counted from
the traces and cases that came out (`ImportReport.finish`), the same way for every source, so the
report never depends on a source remembering to say what it kept.

`ImportReport.lines()` is the text `fiden import` prints; `to_dict()` is what `--report FILE` writes."""

from __future__ import annotations

import contextlib
import contextvars
from collections import Counter
from collections.abc import Iterator
from dataclasses import dataclass, field
from typing import Any

from fiden.tracing.span import Trace

_CURRENT: contextvars.ContextVar[ImportReport | None] = contextvars.ContextVar(
    "fiden_import_report", default=None
)
_TOP = 8  # attribute names listed per line; the rest are counted


@dataclass
class ImportReport:
    """One import's account: records read, what came out, and what was left out and why."""

    fmt: str = ""
    records: int = 0
    dropped_records: Counter = field(default_factory=Counter)  # reason -> records
    unmapped_fields: Counter = field(default_factory=Counter)  # source field or attribute -> times seen
    notes: list[str] = field(default_factory=list)  # one-off remarks (a lossy mapping, a format limit)
    mapped: dict[str, Any] = field(default_factory=dict)  # counted by `finish`

    def drop(self, reason: str, n: int = 1) -> None:
        self.dropped_records[reason] += n

    def unmapped(self, name: str, n: int = 1) -> None:
        self.unmapped_fields[name] += n

    def note(self, text: str) -> None:
        if text not in self.notes:
            self.notes.append(text)

    def finish(self, traces: list[Trace], cases: list | None = None) -> ImportReport:
        """Count what the traces (and cases) carry: the fields every consumer of an import reads."""
        spans = [s for t in traces for s in t.spans]
        kinds = Counter(s.kind for s in spans)
        m: dict[str, Any] = {
            "traces": len(traces),
            "spans": len(spans),
            "span_kinds": dict(sorted(kinds.items())),
            "model_calls_with_model": sum(1 for s in spans if s.kind == "llm" and s.model),
            "model_calls_with_usage": sum(1 for s in spans if s.kind == "llm" and s.usage is not None),
            "model_calls_with_messages": sum(1 for s in spans if s.kind == "llm" and s.inputs is not None),
            "tool_calls_with_arguments": sum(1 for s in spans if s.kind == "tool" and s.inputs is not None),
            "tool_calls_with_results": sum(1 for s in spans if s.kind == "tool" and s.output is not None),
            "failed_spans": sum(1 for s in spans if s.error),
            "crashed_traces": sum(1 for t in traces if t.error),
            "with_session": sum(1 for t in traces if t.meta.get("session")),
            "with_user": sum(1 for t in traces if _user(t)),
            "with_release": sum(1 for t in traces if _release(t)),
            "with_feedback": sum(
                1 for t in traces if t.outcome.get("feedback") or t.outcome.get("feedback_labels")
            ),
            "with_expected": sum(1 for t in traces if t.outcome.get("expected") is not None),
            "with_cost": sum(1 for t in traces if t.meta.get("cost_usd") is not None),
        }
        if cases is not None:
            m["cases"] = len(cases)
            m["cases_with_expected"] = sum(1 for c in cases if c.expected not in (None, {}, []))
        self.mapped = m
        return self

    def to_dict(self) -> dict:
        return {
            "format": self.fmt,
            "records": self.records,
            "mapped": self.mapped,
            "dropped_records": dict(self.dropped_records.most_common()),
            "unmapped_fields": dict(self.unmapped_fields.most_common()),
            "notes": list(self.notes),
        }

    def lines(self) -> list[str]:
        """The report as `fiden import` prints it: what mapped, then what did not."""
        m = self.mapped
        out: list[str] = []
        if m.get("spans"):
            kinds = ", ".join(f"{n} {k}" for k, n in m["span_kinds"].items())
            out.append(f"  mapped: {m['traces']} traces, {m['spans']} spans ({kinds})")
            llm, tool = m["span_kinds"].get("llm", 0), m["span_kinds"].get("tool", 0)
            if llm:
                out.append(f"    model calls: {m['model_calls_with_model']}/{llm} with the model, "
                           f"{m['model_calls_with_usage']}/{llm} with token counts, "
                           f"{m['model_calls_with_messages']}/{llm} with their messages")  # fmt: skip
            if tool:
                out.append(f"    tool calls: {m['tool_calls_with_arguments']}/{tool} with arguments, "
                           f"{m['tool_calls_with_results']}/{tool} with results")  # fmt: skip
            t = m["traces"]
            facts = [f"{m[k]}/{t} {label}" for k, label in (
                ("with_session", "with a session"), ("with_user", "with a user"), ("with_release", "with a release"),
                ("with_feedback", "with feedback"), ("with_expected", "with an expected output"),
                ("with_cost", "with a cost")) if m.get(k)]  # fmt: skip
            if facts:
                out.append("    traces: " + ", ".join(facts))
            if m.get("failed_spans") or m.get("crashed_traces"):
                out.append(
                    f"    errors: {m['failed_spans']} failed spans, {m['crashed_traces']} crashed traces"
                )
        elif m.get("traces"):
            out.append(f"  mapped: {m['traces']} traces")
        if "cases" in m:
            out.append(
                f"  mapped: {m['cases']} test cases, {m['cases_with_expected']} with an expected outcome"
            )
        for reason, n in self.dropped_records.most_common():
            out.append(f"  dropped: {n} × {reason}")
        if self.unmapped_fields:
            names = [f"{k} ({n})" for k, n in self.unmapped_fields.most_common(_TOP)]
            rest = len(self.unmapped_fields) - _TOP
            out.append(
                "  not mapped: "
                + ", ".join(names)
                + (f", and {rest} more (--report FILE lists all)" if rest > 0 else "")
            )
        out += [f"  note: {n}" for n in self.notes]
        return out


def _obj(v: Any) -> dict[str, Any]:
    """`v` if it is a JSON object, else an empty one: a field read from a file may hold anything."""
    return v if isinstance(v, dict) else {}


def _user(t: Trace) -> bool:
    prod = t.meta.get("production")
    return bool(t.meta.get("user") or (isinstance(prod, dict) and prod.get("user")))


def _release(t: Trace) -> bool:
    prod = _obj(t.meta.get("production"))
    return bool(t.meta.get("release") or any(prod.get(k) for k in ("deploy", "commit", "version")))


@contextlib.contextmanager
def collecting(fmt: str = "") -> Iterator[ImportReport]:
    """Collect what sources report inside the block (nested blocks collect separately)."""
    report = ImportReport(fmt)
    token = _CURRENT.set(report)
    try:
        yield report
    finally:
        _CURRENT.reset(token)


def current() -> ImportReport | None:
    return _CURRENT.get()


def dropped(reason: str, n: int = 1) -> None:
    """Records (or spans) a source read and did not import, and why."""
    if n and (r := _CURRENT.get()) is not None:
        r.drop(reason, n)


def unmapped(name: str, n: int = 1) -> None:
    """A source field or attribute that fiden has no place for and leaves out."""
    if n and (r := _CURRENT.get()) is not None:
        r.unmapped(name, n)


def note(text: str) -> None:
    """A remark about the whole import: a lossy mapping, or what a format does not carry."""
    if (r := _CURRENT.get()) is not None:
        r.note(text)
