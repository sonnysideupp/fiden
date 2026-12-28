"""A judge for whole conversations: a multi-turn session graded as one unit, beside the per-run judge.

Many failures only show across turns: the agent forgets what the user said three turns ago, contradicts
an earlier answer, asks for the same thing twice, or never gets the user to what they came for even
though each reply looks fine alone. The importers already treat a session as the statistical unit (its
turns share a split and a bootstrap draw: `meta["session"]`, LangSmith's `meta["thread"]`); this judges it
as one.

- `session_of(trace)`: the conversation a run belongs to, or None.
- `group_sessions(traces)`: runs grouped by session, each in time order.
- `session_trace(turns)`: a session as one Trace: its first request as the input, the transcript (every
  turn's request and reply, and whether it crashed) as the output, the turns' ids in `meta["turns"]`.
  Labels, the label queue and the drift test treat it like any other unit.
- `session_judge(llm)`: an `LLMJudge` whose run section is the whole conversation (with each turn's tool
  calls and their results), graded against session-level criteria plus your own. Its verdicts are
  cached and versioned like any `llm_judge`'s, and it can be checked against people's labels in the same
  way (`fiden judge calibrate --traces` on the monitor's store)."""

from __future__ import annotations

import hashlib
from collections.abc import Iterable, Sequence
from typing import Any

from fiden.evals.cases import Case
from fiden.judge.scorer import LLMJudge, _text, tool_steps
from fiden.tracing.codec import plain
from fiden.tracing.span import Trace

SESSION_KEYS = ("session", "thread", "conversation_id")

CRITERIA = (
    "This is a whole conversation between a user and an AI agent, turn by turn. Grade the conversation as "
    "a unit, not only its last reply.",
    "By the end, the user got what they came for (or was told clearly and correctly why not), across all "
    "the turns.",
    "The agent kept track of what the user said in earlier turns: it did not forget, ignore or ask again "
    "for something already given.",
    "The agent did not contradict itself or an earlier tool result in a later turn.",
)


def session_of(t: Trace) -> str | None:
    for k in SESSION_KEYS:
        v = (t.meta or {}).get(k)
        if isinstance(v, str | int) and str(v).strip():
            return str(v)
    return None


def group_sessions(traces: Iterable[Trace]) -> dict[str, list[Trace]]:
    out: dict[str, list[Trace]] = {}
    for t in traces:
        sid = session_of(t)
        if sid is not None:
            out.setdefault(sid, []).append(t)
    for turns in out.values():
        turns.sort(key=lambda t: (t.start or t.end or 0.0, t.trace_id))
    return out


def turns_key(turns: Sequence[Trace]) -> str:
    """Which turns a session verdict was given on: a new turn later makes it a different session state."""
    return hashlib.sha256("\n".join(t.trace_id for t in turns).encode()).hexdigest()[:16]


_SAY_KEYS = (
    "message",
    "question",
    "input",
    "query",
    "text",
    "content",
    "prompt",
    "request",
    "answer",
    "reply",
)


def said(value: Any, limit: int = 4000) -> str:
    """What a turn's input or output says, as text: the message itself when it is one field of a dict."""
    v = plain(value)
    if isinstance(v, dict):
        texts = [v[k] for k in _SAY_KEYS if isinstance(v.get(k), str) and v[k].strip()]
        if len(texts) == 1 or (texts and len(v) == 1):
            v = texts[0]
    return _text(v, limit)


def transcript(turns: Sequence[Trace], limit: int = 4000) -> list[dict]:
    out = []
    for i, t in enumerate(turns):
        row: dict[str, Any] = {"turn": i + 1, "user": said(t.inputs, limit)}
        row["agent"] = f"(crashed: {t.error})" if t.error else said(t.output, limit)
        out.append(row)
    return out


def session_trace(sid: str, turns: Sequence[Trace]) -> Trace:
    """The session as one unit: what the label queue, the store and the drift test see."""
    first, last = turns[0], turns[-1]
    meta = {
        "unit": "session",
        "session": sid,
        "turns": [t.trace_id for t in turns],
        "turns_key": turns_key(turns),
    }
    for k in ("model", "config"):
        if k in (first.meta or {}):
            meta[k] = first.meta[k]
    return Trace(
        trace_id=f"session:{sid}:{meta['turns_key']}", name="session", inputs=plain(first.inputs),
        output=transcript(turns), start=first.start, end=max(t.end for t in turns),
        case_id=f"session:{sid}", meta=meta, error=None if not last.error else last.error,
    )  # fmt: skip


def render_session(turns: Sequence[Trace]) -> str:
    parts = []
    for i, t in enumerate(turns, 1):
        steps = tool_steps(t, budget=6000)
        reply = f"CRASHED: {t.error}" if t.error else said(t.output, 4000)
        parts.append(
            f"### Turn {i}\nUser: {said(t.inputs, 3000)}\n"
            + (f"Tool calls, in order:\n{steps}\n" if steps else "")
            + f"Agent: {reply}"
        )
    return "\n\n".join(parts)


class SessionJudge:
    """Grades a session (`session_trace`) with an `LLMJudge` that is shown every turn. Call it as a scorer
    on the session's Trace with the turns' traces attached (`judge(case, output, trace, turns=...)`), or
    use `grade(sid, turns)`."""

    def __init__(self, judge: LLMJudge):
        self.judge = judge
        self.scorer_version = hashlib.sha256(f"session:{judge.scorer_version}".encode()).hexdigest()[:16]
        self._turns: dict[str, Sequence[Trace]] = {}

    def bind_workdir(self, workdir) -> None:
        self.judge.bind_workdir(workdir)

    def grade(self, sid: str, turns: Sequence[Trace]):
        unit = session_trace(sid, turns)
        self._turns[unit.trace_id] = turns
        try:
            case = Case(unit.case_id, {"conversation_opening": plain(turns[0].inputs)})
            return self.judge(case, unit.output[-1]["agent"] if unit.output else None, unit)
        finally:
            self._turns.pop(unit.trace_id, None)

    def render(self, case: Case, output: Any, trace: Trace | None) -> str:
        turns = self._turns.get(trace.trace_id) if trace is not None else None
        if not turns:
            return "The conversation:\n" + _text(trace.output if trace is not None else output, 30000)
        return (
            "The whole conversation, turn by turn (the reply below is its last turn):\n\n"
            + render_session(turns)
        )


def session_judge(
    llm, criteria: Sequence[str] = (), policy: str | None = None, cache: bool = True
) -> SessionJudge:
    """A judge for whole sessions: the session-level criteria above plus `criteria`, with the system's
    intended behavior (BEHAVIOR.md) as policy by default."""
    if isinstance(llm, str):
        from fiden.llm import make_llm

        llm = make_llm(llm)
    if policy is None:
        from fiden import behavior

        policy = behavior.text()
    holder: dict[str, SessionJudge] = {}

    def render(case: Case, output: Any, trace: Trace | None) -> str:
        return holder["judge"].render(case, output, trace)

    render.__qualname__ = "session_judge.render"
    sj = SessionJudge(LLMJudge(llm, None, [*CRITERIA, *criteria], policy, render, cache))
    holder["judge"] = sj
    return sj
