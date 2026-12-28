"""Specific claims a change adds to a prompt, for a reviewer to check.

An optimizer that writes instructions from training runs can bake a wrong fact into every future run
("`crewai reset-memories` has flags such as `-m`", when `-m` belongs to another command). Nothing in
the search checks such a claim against the agent's sources, and the judge catches it only when a
reply repeats it. This lists, without any model call, every sentence a change adds to a text
parameter that names something checkable: a code span, a command-line flag, a URL or path, a dotted
or snake_case or camelCase identifier, or a number. Reworded sentences count as added, so the list
errs on the side of showing too much.

Few-shot demo blocks are left out: they are copied from passing training runs, not written by the
optimizer."""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from fiden.optimize.text import EXAMPLES, strip_block

_CODE = re.compile(r"`[^`\n]+`")
_KINDS = [
    ("url", re.compile(r"https?://[^\s)>\]]+")),
    ("path", re.compile(r"(?<![\w/])(?:~|\.{1,2})?/[\w.-]+(?:/[\w.-]+)+")),
    ("flag", re.compile(r"(?<![\w-])--?[A-Za-z][\w-]*")),
    (
        "identifier",
        re.compile(
            r"\b[A-Za-z][A-Za-z0-9]*(?:_[A-Za-z0-9]+)+\b"  # snake_case
            r"|\b[a-z]+[A-Z][A-Za-z0-9]*\b"  # camelCase
            r"|\b[A-Z][a-z0-9]+[A-Z][A-Za-z0-9]*\b"  # PascalCase with a second capital
            r"|\b[A-Z]{2,}[a-z]{2,}[A-Za-z0-9]*\b"  # LLMConfig (an acronym alone is not specific)
            r"|\b[A-Za-z_]\w+(?:\.[A-Za-z_]\w+)+(?:\(\))?"  # dotted.names, module.call()
            r"|\b[A-Za-z_]\w*\(\)"  # call()
        ),
    ),
    ("number", re.compile(r"(?<![\w.])\d+(?:[.,:]\d+)*%?(?![\w])")),
]
_LIST_MARK = re.compile(r"^\s*(?:[-*+•]|\d+[.)]|#+)\s+")
_SENTENCE_END = re.compile(r"(?<=[.!?])\s+(?=[A-Z`\"'(\[])")


@dataclass
class Claim:
    param: str
    sentence: str
    markers: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {"param": self.param, "sentence": self.sentence, "markers": self.markers}


def sentences(text: str) -> list[str]:
    """Lines, then sentences within a line, without list markers; whitespace collapsed."""
    out = []
    for line in text.splitlines():
        line = _LIST_MARK.sub("", line).strip()
        if not line or set(line) <= set("`-=*_#|: "):  # blank, a fence or a rule
            continue
        out += [" ".join(s.split()) for s in _SENTENCE_END.split(line) if s.strip()]
    return out


def markers(sentence: str) -> list[str]:
    """The checkable things a sentence names, in order, each once."""
    found = [m.group(0) for m in _CODE.finditer(sentence)]
    rest = _CODE.sub(lambda m: " " * len(m.group(0)), sentence)  # what is inside a code span is listed once
    spans: list[tuple[int, str]] = []
    taken: list[tuple[int, int]] = []
    for _kind, pattern in _KINDS:
        for m in pattern.finditer(rest):
            if any(a <= m.start() < b for a, b in taken):  # part of a URL or path already listed
                continue
            taken.append((m.start(), m.end()))
            spans.append((m.start(), m.group(0).rstrip(".,;:")))
    found += [s for _, s in sorted(spans)]
    return list(dict.fromkeys(x for x in found if x))


def new_claims(base: dict, config: dict, names: list[str] | None = None) -> list[Claim]:
    """Each sentence `config` adds to a text value of `base` (outside few-shot demo blocks) that names
    something specific enough to check."""
    out = []
    for name in names if names is not None else sorted(set(base) | set(config)):
        old, new = base.get(name), config.get(name)
        if old == new or not isinstance(new, str) or name.endswith("__examples"):
            continue
        before = set(sentences(strip_block(old, EXAMPLES))) if isinstance(old, str) else set()
        for s in dict.fromkeys(sentences(strip_block(new, EXAMPLES))):
            if s in before:
                continue
            found = markers(s)
            if found:
                out.append(Claim(name, s, found))
    return out
