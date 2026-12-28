"""Small pieces the proposers share: what a run's feedback says, which text parameter failures implicate,
delimited blocks (few-shot examples, induced rules) inside a prompt that can be put in, replaced and
taken out again without touching the rest of the text, edits applied to a text, and the check every
proposed text passes before it is raced (`vet_text`)."""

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


# -- proposed texts ------------------------------------------------------------------------------
# Meta text an optimizer model writes in place of the text it was asked to reproduce:
# "<EXISTING system_prompt verbatim, with this bullet added at the end>", "[rest unchanged]",
# "... (same as before)". Each pattern counts only where the original text does not have it too.
_PLACEHOLDERS = [
    re.compile(p, re.I)
    for p in (
        r"[<\[][^<>\[\]\n]{0,300}?\b(?:existing|current|original|previous|unchanged|verbatim|same as|"
        r"as before|rest of|remainder|omitted|truncated|abbreviated)\b[^<>\[\]\n]{0,300}?[>\]]",
        r"(?:\.\.\.|…)\s*[(\[]?\s*(?:same|unchanged|rest|as before|as above|etc\.?\s*unchanged)",
        r"\b(?:rest|remainder)\b[^.\n]{0,60}\b(?:unchanged|as before|verbatim|omitted|stays the same)\b",
        r"\b(?:same|unchanged)\s+as\s+(?:before|above|the\s+(?:current|existing|original|previous))\b",
        r"\b(?:existing|current|original|previous)\s+(?:system[ _]?prompt|prompt|instructions?|text|"
        r"content|rules)\b[^.\n]{0,60}\bverbatim\b",
        r"\bverbatim\b[^.\n]{0,60}\b(?:existing|current|original|previous)\s+(?:system[ _]?prompt|"
        r"prompt|instructions?|text|content|rules)\b",
    )
]
# A rationale that means to make the text shorter: a big cut is then what was asked for.
_SHORTEN = re.compile(
    r"\b(?:shorten\w*|shorter|condens\w*|trim\w*|compress\w*|concise\w*|cut(?:s|ting)?|remov\w*|delet\w*|"
    r"drop\w*|prun\w*|simplif\w*|consolidat\w*|dedup\w*|reduc\w*|fewer|tighten\w*|streamlin\w*|"
    r"brevity)\b",
    re.I,
)
LONG_TEXT = 1000  # chars: a text this long may not shrink below `MIN_KEPT` of itself unless meant to
MIN_KEPT = 0.5


def placeholder(old: str, new: str) -> str | None:
    """The first placeholder-like phrase in `new` that `old` does not contain, or None."""
    lower = old.lower()
    for pattern in _PLACEHOLDERS:
        for m in pattern.finditer(new):
            if m.group(0).lower() not in lower:
                return m.group(0)
    return None


def vet_text(old: str, new: str, intent: str = "") -> str | None:
    """Why a proposed value for a text parameter must not be used, or None when it may be raced.

    - It holds a placeholder instead of text (a model told to keep the text "verbatim" may write
      `<EXISTING system_prompt verbatim, with this bullet added>` and nothing else).
    - It cuts a long text (over `LONG_TEXT` chars) below `MIN_KEPT` of its length, and `intent` (the
      proposal's rationale, or the prompting tip it was written under) does not say it means to
      shorten it: a 15k-char prompt "edited" into 1k chars lost the rest by accident."""
    old, new = old or "", new or ""
    if (found := placeholder(old, new)) is not None:
        return f"looks like a placeholder, not the text itself: {found[:120]!r}"
    if len(old) > LONG_TEXT and len(new) < MIN_KEPT * len(old) and not _SHORTEN.search(intent or ""):
        return (
            f"shrinks the text from {len(old):,} to {len(new):,} chars ({len(new) / len(old):.0%}) without "
            "saying it means to shorten it"
        )
    return None


def vet_config(space: SearchSpace, parent: dict, config: dict, intent: str = "") -> str | None:
    """`vet_text` for every text parameter `config` changes from `parent`: "<param>: <why>", or None."""
    for p in space.params:
        if p.text and config.get(p.name) != parent.get(p.name):
            why = vet_text(str(parent.get(p.name) or ""), str(config.get(p.name) or ""), intent)
            if why is not None:
                return f"{p.name} {why}"
    return None


def apply_edits(text: str, edits) -> str:
    """`text` with `edits` applied in order: {"append": s} adds s at the end (on its own line);
    {"replace": span, "with": s} replaces `span`, which must occur exactly once in the text as it
    stands, by s ("" deletes it). Raises ValueError for an edit that cannot be applied as written."""
    if isinstance(edits, dict):
        edits = [edits]
    if not isinstance(edits, list) or not edits:
        raise ValueError("edits must be a non-empty list")
    for e in edits:
        if not isinstance(e, dict):
            raise ValueError(f"an edit must be an object, got {str(e)[:80]!r}")
        if "append" in e and "replace" not in e:
            add = str(e["append"]).strip()
            if not add:
                raise ValueError("an empty append")
            text = f"{text.rstrip()}\n{add}" if text.strip() else add
        elif "replace" in e and "with" in e:
            span, by = str(e["replace"]), str(e["with"])
            count = text.count(span) if span else 0
            if count != 1:
                where = "is not in" if count == 0 else f"occurs {count} times in"
                raise ValueError(f"the span to replace {where} the current text: {span[:80]!r}")
            text = text.replace(span, by, 1)
        else:
            raise ValueError(f"unknown edit {str(e)[:80]!r} (use append, or replace + with)")
    return text
