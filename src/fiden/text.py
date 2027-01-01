"""Text that came from outside fiden (prompts, model output, case ids, config values, check details),
put into markdown safely. This is the one escaper behind `report.md`, the pull-request comment
(`fiden.compare.markdown`, `fiden.ship.github`), the optimizer's report (`fiden.ship`) and
`fiden improve`'s report; `html_text` is the one HTML escaper (`fiden.compare.html`, the review
page, the optimizer's report).

- `clip(text, n)`: one line, at most `n` characters, ending in "…" when cut (the one truncation
  helper: it also keeps lines, cuts at a word, notes how much was cut for a model, or counts
  terminal columns).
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
import unicodedata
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


def display_width(text: str) -> int:
    """The terminal columns `text` takes: a wide (East Asian) character two, a combining one none."""
    return sum(
        2 if unicodedata.east_asian_width(ch) in "WF" else 0 if unicodedata.combining(ch) else 1
        for ch in text
    )


def clip(
    value: Any,
    n: int | None = None,
    *,
    one_line: bool = True,
    words: bool = False,
    more: bool = False,
    columns: bool = False,
) -> str:
    """`value` as text (a string as it is, None as "", anything else as JSON), at most `n` long.

    - `one_line` (the default): any whitespace run is one space. `one_line=False` keeps the lines.
    - A longer text is cut to its first `n - 1` characters and "…": never longer than `n`. With
      `words`, the cut moves back to a space when one is in the last 40%, and trailing punctuation
      goes (a page's preview line).
    - `more`: the first `n` characters, then " … [K more characters]": for text a model reads,
      which should know it was cut and by how much.
    - `columns`: `n` counts terminal columns (`width`), not characters (a table in a terminal).
    """
    text = _str(value)
    if one_line:
        text = " ".join(text.split())
    if n is None or (display_width(text) if columns else len(text)) <= n:
        return text
    if more:
        return f"{text[:n]} … [{len(text) - n} more characters]"
    if columns:
        out, w = [], 0
        for ch in text:
            w += display_width(ch)
            if w > n - 1:
                break
            out.append(ch)
        return "".join(out) + "…"
    cut = text[: max(n - 1, 0)]
    if words:
        space = cut.rfind(" ")
        if space >= n * 0.6:
            cut = cut[:space]
        cut = cut.rstrip(" ,;:.")
    return cut + "…"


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


def slack_text(value: Any) -> str:
    """`value` escaped for Slack mrkdwn: only `& < >`, the three Slack decodes (quotes stay as typed)."""
    return _str(value).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def html_text(value: Any) -> str:
    """`value` escaped for HTML text or an attribute in either quotes: `& < > " '`."""
    import html  # here: most of fiden never writes HTML

    return html.escape(_str(value), quote=True)
