"""Does the judge see what the agent saw? A label-free check of a judge's input.

A judge can only grade what it is shown. Prompts are cut to fit (tool results trimmed, later calls dropped,
long outputs clipped), and a judge shown a trimmed tool result will call a correct price "unsupported". On a
production chat agent this was the cause of about two-thirds of the judge's failures, and nothing in the
verdicts themselves revealed it.

The audit compares, per judged trace, the facts the agent had (numbers in tool results and in its own output:
prices, stats, ids, dates) with the facts in the text the judge was given:

- **evidence shown**: the share of facts from tool results that appear in the judge's view;
- **output shown**: the same for the agent's output (a clipped answer is graded as a broken one);
- **calls shown**: tool calls whose name appears in the view;
- **blind citations**: for failed traces, facts the judge's reason cites that are in the agent's evidence but
  not in the judge's view. Each is a verdict the judge could not have checked.

The view is any function ``trace -> str``: by default fd.llm_judge's own prompt for the trace; for an outside
judge, a function that renders the trace the way that judge's code does."""

from __future__ import annotations

import json
import re
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from typing import Any

from fiden.tracing.codec import plain
from fiden.tracing.span import Trace

_NUM = re.compile(r"(?<![\w.])[+-]?\d[\d,]*(?:\.\d+)?%?(?![\w])")
_MISSING = re.compile(
    r"not (?:traceable|supported|grounded|backed|found|shown|present|visible|in (?:the|any) tool)|untraceable|unsupported"
    r"|no (?:tool|evidence|support)|cannot be verified|can't be verified|unverifiable|not verifiable|absent from",
    re.I,
)
_UUID = re.compile(r"\b[0-9a-fA-F]{8}-(?:[0-9a-fA-F]{4}-){3}[0-9a-fA-F]{12}\b")
_ID = re.compile(r"\b(?=[A-Za-z]*\d)(?=\d*[A-Za-z])[A-Za-z0-9_-]{6,}\b")


def _norm(token: str) -> str:
    t = token.replace(",", "").lstrip("+")
    if re.fullmatch(r"-?\d+\.0+%?", t):
        t = t.split(".")[0] + ("%" if t.endswith("%") else "")
    return t


def facts(text: str) -> set[str]:
    """Checkable tokens: numbers with at least two digits (prices, stats, amounts, dates) and mixed
    letter-digit ids. Single digits are too common to tell anything."""
    uuids = {u.lower() for u in _UUID.findall(text)}
    text = _UUID.sub(" ", text)  # whole, not as number and hex fragments
    out = uuids | {_norm(m) for m in _NUM.findall(text) if sum(ch.isdigit() for ch in m) >= 2}
    out |= {m for m in _ID.findall(text) if not m.isdigit()}
    return out


def _text(value: Any) -> str:
    value = plain(value)
    return value if isinstance(value, str) else json.dumps(value, default=str, ensure_ascii=False)


@dataclass
class TraceAudit:
    trace_id: str
    passed: bool | None
    evidence: int  # facts in tool results
    evidence_shown: int
    output: int  # facts in the agent's output
    output_shown: int
    calls: int
    calls_shown: int
    blind: list[str] = field(default_factory=list)  # facts a failed verdict cites that the judge never saw
    says_missing: bool = False  # a failed verdict says support was missing

    @property
    def evidence_share(self) -> float | None:
        return self.evidence_shown / self.evidence if self.evidence else None

    @property
    def output_share(self) -> float | None:
        return self.output_shown / self.output if self.output else None


def audit_trace(trace: Trace, view: str) -> TraceAudit:
    shown = facts(view)
    tools = [s for s in trace.spans if s.kind == "tool"]
    ev = set().union(*(facts(_text(s.output)) for s in tools)) if tools else set()
    out = facts(_text(trace.output))
    calls_shown = sum(1 for s in tools if s.name.rsplit(".", 1)[-1] in view)
    blind: list[str] = []
    says_missing = False
    if trace.outcome.get("passed") is False:
        detail = str(trace.outcome.get("detail") or "")
        blind = sorted((facts(detail) & (ev | out)) - shown)
        says_missing = bool(_MISSING.search(detail))
    return TraceAudit(trace.trace_id, trace.outcome.get("passed"), len(ev), len(ev & shown), len(out),
                      len(out & shown), len(tools), calls_shown, blind, says_missing)  # fmt: skip


@dataclass
class AuditReport:
    traces: list[TraceAudit]
    threshold: float = 0.9

    def _short(self, attr: str) -> list[TraceAudit]:
        return [t for t in self.traces if (v := getattr(t, attr)) is not None and v < self.threshold]

    def _is_short(self, t: TraceAudit) -> bool:
        return (t.evidence_share is not None and t.evidence_share < self.threshold) or t.calls_shown < t.calls

    def summary(self) -> dict:
        n = len(self.traces)
        fails = [t for t in self.traces if t.passed is False]
        ev = [t.evidence_share for t in self.traces if t.evidence_share is not None]
        return {
            "judged": n,
            "evidence_short": len(self._short("evidence_share")),
            "output_short": len(self._short("output_share")),
            "calls_dropped": sum(1 for t in self.traces if t.calls_shown < t.calls),
            "evidence_shown_mean": sum(ev) / len(ev) if ev else None,
            "failed": len(fails),
            "failed_blind": sum(1 for t in fails if t.blind),
            "failed_missing_short": sum(1 for t in fails if t.says_missing and self._is_short(t)),
            "failed_missing": sum(1 for t in fails if t.says_missing),
        }

    def render(self, examples: int = 5) -> str:
        s, n = self.summary(), max(1, len(self.traces))
        pct = lambda k: f"{s[k]} ({s[k] / n:.0%})"  # noqa: E731
        lines = [
            f"{s['judged']} judged traces",
            f"  tool-result facts missing from the judge's view (>{1 - self.threshold:.0%}): {pct('evidence_short')}",
            f"  output facts missing from the judge's view: {pct('output_short')}",
            f"  tool calls not shown at all: {pct('calls_dropped')}",
        ]
        if s["evidence_shown_mean"] is not None:
            lines.append(
                f"  on average the judge sees {s['evidence_shown_mean']:.0%} of the facts in the tool results"
            )
        if s["failed"]:
            lines.append(
                f"  failed verdicts citing facts the judge never saw: {s['failed_blind']} of {s['failed']}"
            )
            lines.append(
                f"  failed verdicts saying support was missing: {s['failed_missing']} of {s['failed']}, "
                f"{s['failed_missing_short']} of them where the judge's view was short of the evidence"
            )
        worst = sorted((t for t in self.traces if t.blind), key=lambda t: -len(t.blind))[:examples]
        for t in worst:
            lines.append(
                f"    {t.trace_id}: cites {', '.join(t.blind[:6])}, in the agent's evidence but not the judge's view"
            )
        if not (s["evidence_short"] or s["output_short"] or s["calls_dropped"] or s["failed_blind"]):
            lines.append("  the judge's view carries the agent's evidence and output")
        return "\n".join(lines)


def audit(traces: Iterable[Trace], view: Callable[[Trace], str], threshold: float = 0.9) -> AuditReport:
    """Audit the judged traces (those with an outcome) against `view`, the judge's input for each."""
    rows = [audit_trace(t, view(t)) for t in traces if t.outcome.get("passed") is not None]
    return AuditReport(rows, threshold)


def find_judge(scorer: Any) -> Any:
    """The judge inside a project's scorer, or None. A judge is any scorer with a
    `view(case, output, trace) -> str` method, the text it grades: fd.llm_judge (its prompt) and a
    DeepEval metric (`fiden.integrations.deepeval.metric_scorer`: the test case fields the metric
    reads). Wrappers are looked through: a scorer's `fallback` (ground-truth scorers) and
    `__wrapped__` (with_checks, cache_verdicts)."""
    for _ in range(8):
        if scorer is None:
            return None
        if callable(getattr(scorer, "view", None)):
            return scorer
        scorer = getattr(scorer, "fallback", None) or getattr(scorer, "__wrapped__", None)
    return None


def trace_case(t: Trace):
    """The case a recorded run was scored on, as far as the trace keeps it: its inputs and expected."""
    from fiden.evals.cases import Case

    inputs = plain(t.inputs)
    inputs = inputs if isinstance(inputs, dict) else {"input": inputs}
    return Case(t.case_id or t.trace_id, inputs, plain(t.outcome.get("expected")))


def judge_view(judge) -> Callable[[Trace], str]:
    """A judge's view of a recorded run: what it is shown for the trace's case and output."""
    return lambda t: judge.view(trace_case(t), plain(t.output), t)


llm_judge_view = judge_view  # the name it had when fd.llm_judge was the only judge
