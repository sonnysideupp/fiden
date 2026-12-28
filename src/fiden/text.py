"""Text that came from outside fiden (prompts, model output, case ids, config values, check details),
put into markdown safely. This is the one escaper behind `report.md`, the pull-request comment
(`fiden.compare.markdown`, `fiden.ship.github`), the optimizer's report (`fiden.ship`) and
`fiden improve`'s report.

- `clip(text, n)`: one line, cut to `n` characters with "…".
- `md_text(text)`: for a table cell, a heading or a list item. Markup is shown as typed: HTML is
  escaped (`<details>`, `<img>`, `<script>` are text), so are table pipes, backticks, link and image
  brackets and emphasis, and an `@name` gets a zero-width space after the `@` so it mentions nobody.
- `md_code(text)`: an inline code span, its fence longer than any run of backticks inside.
- `md_fence(text, info)`: a fenced block for whole prompts and replies, its fence longer than any
  run of backticks the text holds, so a ``` in a prompt cannot close it and turn the rest into
  markdown.
"""

from __future__ import annotations

import json
import re
from typing import Any

_ZWSP = "\u200b"
# Backslash-escapable ASCII punctuation that starts markup inline: emphasis, code, links, images,
# strikethrough, table cells. (`<`, `>` and `&` are escaped as HTML entities instead.) A `#` is markup
# only where a line starts and only as a heading (`# ` or a bare `#`), so only that is escaped: "#2
# built on #1" stays readable.
_PUNCT = re.compile(r"([\\`*\[\]|~!])")


def _str(value: Any) -> str:
    if value is None:
        return ""
    return value if isinstance(value, str) else json.dumps(value, default=str, ensure_ascii=False)


def clip(value: Any, n: int | None = None) -> str:
    """`value` as one line (any whitespace run is one space), cut to `n` characters with "…"."""
    text = " ".join(_str(value).split())
    return text if n is None or len(text) <= n else text[:n] + "…"


def md_text(value: Any, n: int | None = None) -> str:
    """`value` as literal text in markdown (cut to `n` first): nothing in it renders as markup."""
    text = clip(value, n)
    text = text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    text = _PUNCT.sub(r"\\\1", text)
    if re.match(r"#{1,6}(\s|$)", text):
        text = "\\" + text
    return text.replace("@", "@" + _ZWSP)


def _run(text: str) -> int:
    return max((len(m) for m in re.findall(r"`+", text)), default=0)


def md_code(value: Any, n: int | None = None, *, table: bool = True) -> str:
    """`value` as an inline code span (one line, cut to `n`). In a table (`table`, the default) a
    pipe is escaped: GitHub splits cells on it even inside code."""
    text = clip(value, n)
    if table:
        text = text.replace("|", "\\|")
    fence = "`" * (_run(text) + 1)
    pad = " " if text.startswith("`") or text.endswith("`") or not text.strip() else ""
    return f"{fence}{pad}{text}{pad}{fence}"


def md_fence(value: Any, info: str = "") -> list[str]:
    """`value` (several lines kept) as a fenced code block, as a list of lines."""
    text = _str(value)
    fence = "`" * max(3, _run(text) + 1)
    return [fence + re.sub(r"[^A-Za-z0-9_+-]", "", info), *text.splitlines(), fence]


def html_text(value: Any) -> str:
    """`value` escaped for HTML text or a quoted attribute."""
    return _str(value).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;").replace('"', "&quot;")
