"""Argument normalizers: which calls are "the same call" to a stateful fake.

A fake matches a new run's call to a recorded one by its *normalized* arguments, so two calls that
differ only in what the tool ignores (whitespace in a query, key order, a request id) are one call.
A normalizer takes the call's arguments as plain JSON (`fiden.tracing.codec.plain`) and returns any
JSON value; fiden hashes its canonical form. Normalizing too little costs matches (a miss is reported,
never invented); normalizing too much serves one call's response to a different call, so a custom
normalizer must only erase what the tool really ignores.

- `exact`: canonical JSON (sorted keys). The default.
- `sql`: for a SQL argument: comments dropped, whitespace collapsed, keywords and unquoted identifiers
  lower-cased, a trailing semicolon dropped. String literals and quoted identifiers are kept as written.
- `drop(*keys)`: exact, without volatile keys (request ids, timestamps) at any depth.
- `by_name(name)`: one of the above from its name, for fiden.toml (`normalize = "sql"`).
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Callable
from typing import Any

Normalizer = Callable[[Any], Any]


def canonical(value: Any) -> str:
    return json.dumps(value, sort_keys=True, default=str, ensure_ascii=False, separators=(",", ":"))


def digest(value: Any) -> str:
    return hashlib.sha256(canonical(value).encode()).hexdigest()[:16]


def exact(args: Any) -> Any:
    return args


_SQL_TOKENS = re.compile(
    r"""(?P<str>'(?:[^']|'')*')|(?P<qid>"(?:[^"]|"")*")|(?P<dollar>\$(?P<tag>\w*)\$[\s\S]*?\$(?P=tag)\$)"""
    r"""|(?P<line>--[^\n]*)|(?P<block>/\*[\s\S]*?\*/)|(?P<ws>\s+)|(?P<word>[A-Za-z_][A-Za-z0-9_$]*)|(?P<other>.)""",
)


def sql_text(text: str) -> str:
    """One SQL statement in a canonical spelling (see the module doc)."""
    out: list[str] = []
    for m in _SQL_TOKENS.finditer(text):
        kind = m.lastgroup if m.lastgroup != "tag" else "dollar"
        tok = m.group(0)
        if kind in ("line", "block", "ws"):
            if out and out[-1] != " ":
                out.append(" ")
            continue
        if kind == "word":
            tok = tok.lower()
        out.append(tok)
    s = "".join(out).strip()
    # no space around punctuation: "a , b" and "a,b" are one query
    return _tight(s).rstrip(";").strip()


def _tight(s: str) -> str:
    """Remove spaces around punctuation outside quoted text."""
    parts = re.split(r"""('(?:[^']|'')*'|"(?:[^"]|"")*")""", s)
    return "".join(p if i % 2 else re.sub(r"\s*([(),;=<>+*/%-])\s*", r"\1", p) for i, p in enumerate(parts))


def sql(args: Any) -> Any:
    """Every string argument normalized as SQL (a tool taking one query, with or without options)."""
    if isinstance(args, str):
        return sql_text(args)
    if isinstance(args, dict):
        return {k: sql(v) for k, v in args.items()}
    if isinstance(args, list):
        return [sql(v) for v in args]
    return args


def drop(*keys: str) -> Normalizer:
    """Exact matching, ignoring these keys wherever they appear."""
    gone = set(keys)

    def norm(args: Any) -> Any:
        if isinstance(args, dict):
            return {k: norm(v) for k, v in args.items() if k not in gone}
        if isinstance(args, list):
            return [norm(v) for v in args]
        return args

    norm.__name__ = f"drop({', '.join(sorted(gone))})"
    return norm


BUILTIN: dict[str, Normalizer] = {"exact": exact, "sql": sql}


def by_name(name: str | Normalizer | None) -> Normalizer:
    if name is None:
        return exact
    if callable(name):
        return name
    if name.startswith("drop:"):
        return drop(*[k.strip() for k in name[5:].split(",") if k.strip()])
    if name not in BUILTIN:
        raise ValueError(f"unknown normalizer {name!r}: one of {sorted(BUILTIN)} or drop:KEY,KEY")
    return BUILTIN[name]


def name_of(norm: Normalizer) -> str:
    for k, v in BUILTIN.items():
        if v is norm:
            return k
    return getattr(norm, "__name__", repr(norm))


__all__ = ["Normalizer", "by_name", "canonical", "digest", "drop", "exact", "name_of", "sql", "sql_text"]
