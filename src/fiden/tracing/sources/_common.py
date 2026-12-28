"""What every trace source shares: times, numbers, a run's outcome from its feedback, a finished trace,
a span's place in a multi-agent system from its row's metadata, and scores filed by what they are
about (Langfuse's model, which LangSmith and Braintrust feedback are mapped onto)."""

from __future__ import annotations

import json
from collections import defaultdict
from datetime import UTC, datetime
from typing import Any

from fiden.tracing.langfuse_api import FIDEN_SCORE_PREFIX
from fiden.tracing.span import Trace
from fiden.tracing.tree import assign


def parse_time(value: Any) -> float:
    """Seconds since the epoch from an ISO string, epoch seconds/milliseconds, or OTLP nanoseconds.
    An ISO time without a zone (LangSmith's run rows) is UTC, never the machine's local time."""
    if value is None or value == "":
        return 0.0
    if isinstance(value, (int, float)) or (isinstance(value, str) and value.strip().isdigit()):
        x = float(value)
        return x / 1e9 if x > 1e14 else x / 1e3 if x > 1e11 else x
    try:
        when = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    except ValueError:
        return 0.0
    if when.tzinfo is None:  # no zone: UTC, as every API fiden reads means it (never the local zone)
        when = when.replace(tzinfo=UTC)
    return when.timestamp()


def nanos(value: Any) -> float:
    """OTLP times are always nanoseconds since the epoch."""
    try:
        return int(value or 0) / 1e9
    except (TypeError, ValueError):
        return 0.0


def maybe_json(value: Any) -> Any:
    if isinstance(value, str) and value[:1] in "[{":
        try:
            return json.loads(value)
        except ValueError:
            return value
    return value


def run_outcome(error: str | None, scores: dict[str, float], feedback: str | None, threshold: float) -> dict:
    out: dict = {}
    if scores:
        out["feedback"] = scores
    if error:
        out.update(passed=False, score=0.0, detail=f"crashed: {error}"[:500])
    elif feedback and feedback in scores:
        s = scores[feedback]
        out.update(passed=s >= threshold, score=s, detail=f"{feedback} = {s:g}")
    return out


def finish_trace(trace: Trace) -> Trace:
    trace.spans.sort(key=lambda s: (s.start, s.end))
    if trace.spans:
        trace.start = trace.start or min(s.start for s in trace.spans)
        trace.end = trace.end or max(s.end for s in trace.spans)
    return assign(trace)  # each span's component and attempt, where its own record left them out


# Run metadata that says which agent or role a step belongs to, and which try of it this is, in the
# platforms' row metadata (LangSmith, Langfuse, Braintrust): LangGraph's node (`langgraph_node`, which
# LangChain's callbacks pass down to every model and tool call inside the node), an agent's name, and
# fiden's own keys. First found wins.
META_COMPONENT = ("fiden.component", "fiden_component", "langgraph_node", "agent_name", "gen_ai.agent.name",
                  "agent.name")  # fmt: skip
META_ATTEMPT = ("fiden.attempt", "fiden_attempt", "attempt")


def placement(meta: Any) -> dict[str, Any]:
    """`{"component": ..., "attempt": ...}` from a row's metadata, with what it says (see
    META_COMPONENT); `Span.set` routes them to the span's fields."""
    meta = maybe_json(meta)
    if not isinstance(meta, dict):
        return {}
    out: dict[str, Any] = {}
    comp = next((meta[k] for k in META_COMPONENT if isinstance(meta.get(k), str) and meta[k].strip()), None)
    if comp is not None:
        out["component"] = comp.strip()
    for k in META_ATTEMPT:
        v = meta.get(k)
        if isinstance(v, int) and not isinstance(v, bool) and v >= 0:
            out["attempt"] = v
            break
    return out


def number(v: Any) -> float | None:
    if isinstance(v, bool) or v is None:
        return None
    try:
        x = float(v)
    except (TypeError, ValueError):
        return None
    return x if x == x else None  # not NaN


def amount(v: Any) -> float | None:
    if isinstance(v, bool):
        return None
    try:
        x = float(v)
    except (TypeError, ValueError):
        return None
    return x if x == x and x >= 0 else None  # not NaN, not negative


class Scores:
    """Scores by what they are about. A trace's feedback is its own scores, then its observations'
    (an evaluator on the final generation), then its session's (a thumbs-up on the conversation);
    for each name the most specific wins, and among equals the newest."""

    def __init__(self) -> None:
        self.by: dict[tuple[str, str], list[dict]] = defaultdict(list)

    def add(self, s: dict, trace_id: str | None = None) -> None:
        if str(s.get("name") or "").startswith(FIDEN_SCORE_PREFIX):
            return  # fiden's own results, written back by `fiden push`: never feedback
        subject = s.get("subject") if isinstance(s.get("subject"), dict) else None
        if subject:  # v3: {kind: trace|observation|session|experiment, id, traceId?}
            kind, sid = str(subject.get("kind", "")), subject.get("id")
            if kind == "observation":
                tid = subject.get("traceId") or s.get("traceId") or trace_id
                if tid:
                    self.by[("observation", str(tid))].append(s)
                elif sid:  # traceId is optional on an observation subject: resolved from the rows
                    self.by[("observation_id", str(sid))].append(s)
            elif kind in ("trace", "session") and sid:
                self.by[(kind, str(sid))].append(s)
            return
        if s.get("observationId") and (s.get("traceId") or trace_id):  # v1/v2 rows: flat ids
            self.by[("observation", str(s.get("traceId") or trace_id))].append(s)
        elif s.get("traceId") or trace_id:
            self.by[("trace", str(s.get("traceId") or trace_id))].append(s)
        elif s.get("sessionId"):
            self.by[("session", str(s["sessionId"]))].append(s)

    def resolve(self, trace_of: dict[str, str]) -> None:
        """File scores that named only an observation under that observation's trace."""
        for key in [k for k in self.by if k[0] == "observation_id"]:
            if key[1] in trace_of:
                self.by[("observation", trace_of[key[1]])] += self.by.pop(key)

    def for_trace(self, tid: str, session: str | None) -> tuple[dict[str, float], dict[str, str], str | None]:
        """(numeric scores, categorical and text scores, the newest non-empty correction)."""
        levels = [("trace", tid), ("observation", tid)] + ([("session", session)] if session else [])
        numeric: dict[str, float] = {}
        labels: dict[str, str] = {}
        correction = None
        for level in reversed(levels):  # least specific first, so more specific ones overwrite
            for s in sorted(self.by.get(level, []), key=lambda s: parse_time(s.get("timestamp"))):
                name, value = str(s.get("name") or "score"), s.get("value")
                dtype = str(s.get("dataType") or "").upper()
                if dtype == "CORRECTION":  # text, or (LangSmith) a corrected JSON output
                    text = s.get("stringValue") if value is None else value
                    if text not in (None, "", {}):
                        correction = text
                elif isinstance(value, bool) or (isinstance(value, (int, float)) and dtype != "CATEGORICAL"):
                    numeric[name] = float(value)
                elif isinstance(value, str) or s.get("stringValue"):
                    labels[name] = str(value if isinstance(value, str) else s.get("stringValue"))
                    numeric.pop(name, None)
        return numeric, labels, correction

    def reasons(self, tid: str, session: str | None) -> dict[str, str]:
        """The comment that came with each name's winning score (an evaluator's reason)."""
        levels = [("trace", tid), ("observation", tid)] + ([("session", session)] if session else [])
        out: dict[str, str] = {}
        for level in reversed(levels):
            for s in sorted(self.by.get(level, []), key=lambda s: parse_time(s.get("timestamp"))):
                if str(s.get("dataType") or "").upper() == "CORRECTION":
                    continue
                name = str(s.get("name") or "score")
                out.pop(name, None)
                if str(s.get("comment") or "").strip():
                    out[name] = str(s["comment"]).strip()[:2000]
        return out
