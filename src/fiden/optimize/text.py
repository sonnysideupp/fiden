"""Small pieces the proposers share: what a run's feedback says, which text parameter failures implicate,
and delimited blocks (few-shot examples, induced rules) inside a prompt that can be put in, replaced and
taken out again without touching the rest of the text."""

from __future__ import annotations

import re

from fiden.optimize.space import Param, SearchSpace
from fiden.tracing.span import Trace

EXAMPLES = "examples"
RULES = "rules"


def _markers(kind: str) -> tuple[str, str]:
    return f"[fiden:{kind}]", f"[/fiden:{kind}]"


def strip_block(text: str, kind: str) -> str:
    """The text without its `kind` block (and the blank line before it)."""
    start, end = _markers(kind)
    pattern = re.compile(r"\n*" + re.escape(start) + r".*?" + re.escape(end) + r"\n?", re.S)
    return pattern.sub("", text).rstrip() if start in text else text


def block(text: str, kind: str) -> str | None:
    """The body of the `kind` block, if the text has one."""
    start, end = _markers(kind)
    m = re.search(re.escape(start) + r"\n?(.*?)\n?" + re.escape(end), text, re.S)
    return m.group(1) if m else None


def with_block(text: str, kind: str, body: str) -> str:
    """The text with its `kind` block replaced by (or appended as) `body`; an empty body removes it."""
    base = strip_block(text, kind)
    if not body.strip():
        return base
    start, end = _markers(kind)
    head = f"{base.rstrip()}\n\n" if base.strip() else ""
    return f"{head}{start}\n{body.strip()}\n{end}"


def feedback(t: Trace) -> str:
    """What the scorer said about a run: its detail (an LLM judge's rationale), its failure label."""
    o = t.outcome or {}
    parts = []
    if t.error:
        parts.append(f"crashed: {t.error[:300]}")
    if o.get("detail"):
        parts.append(str(o["detail"])[:600])
    failure = (o.get("labels") or {}).get("failure")
    if failure and failure not in parts:
        parts.append(f"problem: {str(failure)[:300]}")
    if not parts:
        parts.append("passed" if o.get("passed") else "failed (no detail)")
    return "; ".join(parts)


def text_params(space: SearchSpace, names: list[str] | None = None) -> list[Param]:
    """The free-text parameters a proposer may rewrite (an `<x>__examples` param holds demos, not an
    instruction)."""
    return [
        p
        for p in space.params
        if p.text and not p.name.endswith("__examples") and (names is None or p.name in names)
    ]


def implicated(params: list[Param], failures: list[Trace]) -> Param | None:
    """The text parameter whose component the failing runs' spans point at most: errored spans first,
    then the last model call. None when no parameter names a component the spans show."""
    if not params or not failures:
        return None
    votes: dict[str, float] = {}
    for t in failures:
        spans = t.errored_spans() or [s for s in t.spans if s.kind == "llm"][-1:]
        for s in spans:
            name = s.name.lower()
            for p in params:
                comp = (p.component or "").lower()
                if comp and (comp in name or name in comp):
                    votes[p.name] = votes.get(p.name, 0) + (2.0 if s.error else 1.0)
    if not votes:
        return None
    best = max(votes, key=lambda k: votes[k])
    return next(p for p in params if p.name == best)


def fenced(reply: str) -> str | None:
    """The body of the last ``` block of a reply (the GEPA reply format), or None."""
    blocks = re.findall(r"```[a-zA-Z0-9_-]*\n?(.*?)```", reply, re.S)
    if blocks:
        return blocks[-1].strip()
    return None
