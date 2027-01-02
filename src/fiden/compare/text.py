"""The comparison in a terminal: `fiden gate` and `fiden compare DIR`.

A summary block (the verdict, the test change with its interval and sign test, what it covers,
costs, guards, slices), then one row per case. Every better/worse mark is a shape (▲ ▼ ◆) as well as
a color, and color is used only on a terminal that wants it (`NO_COLOR` turns it off)."""

from __future__ import annotations

import os
import sys

from fiden.compare import fmt
from fiden.compare.model import CaseRow, Comparison, Side
from fiden.text import clip, display_width

_ANSI = {"good": "32", "bad": "31", "warn": "33", "dim": "2", "bold": "1"}
_VERDICT_TONE = {
    "ACCEPTED": "good",
    "REJECTED": "bad",
    "INCONCLUSIVE": "warn",
    "INSUFFICIENT_EVIDENCE": "warn",
}
_VERDICT_MARK = {"ACCEPTED": "✓", "REJECTED": "✗", "INCONCLUSIVE": "!", "INSUFFICIENT_EVIDENCE": "?"}


DEFAULT_WIDTH = 110  # a file, a pipe or a CI log: no terminal to ask
MIN_WIDTH = 80  # the narrowest the case table fits in; narrower terminals wrap its lines


def terminal_width(width: int | None = None) -> int:
    """Columns to lay the output out in: `width`, else the terminal's (COLUMNS first, as
    `shutil.get_terminal_size` reads it), never fewer than MIN_WIDTH. A missing, zero or nonsense
    size is the default."""
    import shutil

    if width is None:
        try:
            width = shutil.get_terminal_size((DEFAULT_WIDTH, 24)).columns
        except (OSError, ValueError):
            width = DEFAULT_WIDTH
    return max(MIN_WIDTH, width if width > 0 else DEFAULT_WIDTH)


def wants_color(stream=None) -> bool:
    stream = stream or sys.stdout
    if os.environ.get("NO_COLOR"):
        return False
    if os.environ.get("FORCE_COLOR"):
        return True
    return bool(getattr(stream, "isatty", lambda: False)()) and os.environ.get("TERM") != "dumb"


class _Paint:
    def __init__(self, on: bool):
        self.on = on

    def __call__(self, text: str, tone: str | None) -> str:
        if not self.on or not tone or not text:
            return text
        return f"\x1b[{_ANSI[tone]}m{text}\x1b[0m"


def side_cell(s: Side, top: float) -> str:
    """2/2 (a pass count, when every trial scored 0 or 1), 0.75 (a mean score), or – (not run)."""
    if s.trials and s.binary and s.scored:
        return f"{s.passed}/{s.scored}" + ("" if s.scored == s.trials else f" (+{s.trials - s.scored}?)")
    if s.trials and not s.scored:
        return "unscored"
    if s.score is None:
        return "–"
    return fmt.score(s.score, top) if top > 1 else f"{s.score:.2f}"


def _mark(direction: int | None) -> str:
    return {1: "▲", -1: "▼"}.get(direction, " ")


def _tone(direction: int | None) -> str | None:
    return {1: "good", -1: "bad"}.get(direction)


def case_cells(c: CaseRow, comp: Comparison) -> dict[str, tuple[str, str | None]]:
    """Each column's text and tone for one case row."""
    unit = comp.cost_unit
    cells = {
        "case": (c.case, None),
        "group": (c.group, None),
        "base": (side_cell(c.base, comp.top), None),
        "cand": (side_cell(c.candidate, comp.top) if c.ran else "–", None if c.ran else "dim"),
        "score": (
            f"{_mark(c.dims.get('score'))} {fmt.score_delta(c.score_delta, comp.top)}"
            if c.score_delta is not None else "–",
            _tone(c.dims.get("score")),
        ),
        "latency": (
            f"{_mark(c.dims.get('latency'))} {fmt.seconds(c.latency_delta, sign=True, digits=comp.latency_digits)}"
            if c.latency_delta is not None else "–",
            _tone(c.dims.get("latency")),
        ),
        "cost": (
            f"{_mark(c.dims.get('cost'))} {fmt.metric(c.cost_delta, unit, sign=True)}"
            if c.cost_delta is not None else "–",
            _tone(c.dims.get("cost")),
        ),
        "replay": (str(c.replay_misses) if c.replay_misses else "–", "warn" if c.replay_misses else None),
        "class": (f"{c.symbol} {c.label}", {"regression": "bad", "improvement": "good", "tradeoff": "warn",
                                            "replay_miss": "warn", "not_run": "dim"}.get(c.klass)),
    }  # fmt: skip
    return cells


_HEAD = {"case": "CASE", "group": "GROUP", "base": "BASE", "cand": "CAND", "score": "Δ SCORE",
         "latency": "Δ LATENCY", "cost": "Δ COST", "replay": "LIVE", "class": "CLASS"}  # fmt: skip
_RIGHT = {"base", "cand", "score", "latency", "cost", "replay"}
_COST_HEAD = {"usd": "Δ COST", "tokens": "Δ TOKENS", "calls": "Δ CALLS"}


def _head(k: str, comp: Comparison) -> str:
    return _COST_HEAD.get(comp.cost_unit, "Δ COST") if k == "cost" else _HEAD[k]


def columns(comp: Comparison, width: int = 200) -> list[str]:
    cols = ["case"]
    if width >= 130 and any(
        len(g.cases) > 1 for g in comp.groups
    ):  # groups that hold variants, room for them
        cols.append("group")
    cols += ["base", "cand", "score"]
    if any(c.latency_delta is not None for c in comp.cases):
        cols.append("latency")
    if comp.cost_unit and any(c.cost_delta is not None for c in comp.cases):
        cols.append("cost")
    if comp.has_replay:
        cols.append("replay")
    return [*cols, "class"]


def table(comp: Comparison, rows: list[CaseRow], width: int = 100, color: bool = False) -> list[str]:
    paint = _Paint(color)
    cols = columns(comp, width)
    data = [case_cells(r, comp) for r in rows]
    widths = {k: max([display_width(_head(k, comp)), *(display_width(d[k][0]) for d in data)]) for k in cols}
    gap = 2
    fixed = sum(widths[k] for k in cols if k not in ("case", "group")) + gap * (len(cols) - 1) + 2
    room = max(12, width - fixed)
    if "group" in cols:
        g = min(widths["group"], max(8, room // 3))
        widths["group"] = g
        room = max(12, room - g - gap)
    widths["case"] = min(widths["case"], room)

    def line(cells: dict[str, tuple[str, str | None]], head: bool = False) -> str:
        parts = []
        for k in cols:
            text, tone = cells[k]
            text = clip(text, widths[k], columns=True)
            pad = " " * (widths[k] - display_width(text))
            text = pad + text if k in _RIGHT else text + pad
            parts.append(paint(text, "bold" if head else tone))
        return "  " + (" " * gap).join(parts).rstrip()

    out = [line({k: (_head(k, comp), None) for k in cols}, head=True)]
    out += [line(d) for d in data]
    return out


def _paired_text(p, unit: str, top: float = 1.0) -> str:
    if unit == "score":
        return f"{fmt.score(p.baseline, top)} → {fmt.score(p.candidate, top)}  " \
               f"{fmt.score_delta(p.delta, top)} {fmt.interval(p.ci_low, p.ci_high, top)}"  # fmt: skip
    d = fmt.seconds_digits(p.baseline, p.candidate, p.delta, p.ci_low, p.ci_high) if unit == "s" else None
    return (f"{fmt.metric(p.baseline, unit, digits=d)} → {fmt.metric(p.candidate, unit, digits=d)}  "
            f"Δ {fmt.metric(p.delta, unit, sign=True, digits=d)} "
            f"{fmt.metric_interval(p.ci_low, p.ci_high, unit, digits=d)}")  # fmt: skip


def cost_mark(comp: Comparison, m) -> tuple[str, str | None]:
    """Lower is better for latency and cost: ▲ when the whole interval is below 0 and the change
    reaches the practical threshold (`Comparison.cost_state`)."""
    side, words = comp.cost_state(m)
    return words, {-1: "good", 1: "bad"}.get(side)


def summary(comp: Comparison, color: bool = False, width: int | None = None) -> list[str]:
    paint = _Paint(color)
    tone = _VERDICT_TONE.get(comp.verdict)
    title = comp.project + (f" · component {comp.component}" if comp.component else "")
    finding = f" ({comp.finding})" if comp.finding else ""
    out = [paint(f"{_VERDICT_MARK.get(comp.verdict, '')} {comp.verdict}{finding}", tone) + f"  {title}"]
    label = 18
    room = terminal_width(width) - label - 2

    def row(name: str, text: str, t: str | None = None) -> None:
        import textwrap

        lines = textwrap.wrap(text, room, break_on_hyphens=False) or [""]
        name = clip(name, label - 1, columns=True)
        for i, part in enumerate(lines):
            out.append(f"  {(name if i == 0 else ''):<{label}}{paint(part, t)}")

    p = comp.primary
    if p is not None and p.n:
        row(f"test {comp.measure}", f"{fmt.score(p.baseline, comp.top)} → {fmt.score(p.candidate, comp.top)}")
        row("", comp.score_line(), _tone(comp.score_direction))
    elif comp.headline:
        row("stopped", comp.headline, "warn")
    cov = comp.coverage
    row("covers", cov.sentence(), "warn" if cov.partial or not cov.started else None)
    if cov.stopped:
        row("", f"stopped by {cov.mode} early stopping: {cov.why()}")
    if cov.not_run and cov.started:
        names = ", ".join(cov.not_run[:6]) + (
            f", … {len(cov.not_run) - 6} more" if len(cov.not_run) > 6 else ""
        )
        row("not run", f"{fmt.plural(len(cov.not_run), 'group')}: {names}", "dim")
    for m in comp.costs:
        mark, t = cost_mark(comp, m)
        row(f"{m.label.replace(' (s)', '')} / run", f"{_paired_text(m.paired, m.unit)}  {mark}", t)
    for m in comp.models:  # a local model in the change: what it is, what it was trained on, what it cost
        row("model", m.summary)
        for where, line in m.usage.items():
            row("local", f"{where}: {line}")
    for g in comp.guards:
        state = "PASS" if g.passed else "UNDECIDED" if g.undecided else "FAIL" if g.passed is False else ""
        text = _paired_text(g.paired, "score", comp.top) if g.paired else g.detail
        row(
            f"guard {g.name}",
            f"{text}  {state}",
            "good" if g.passed else "warn" if g.undecided else "bad" if g.passed is False else None,
        )
    for s in comp.slices[:8]:
        row(f"tag {s.tag}", f"{_paired_text(s.paired, 'score', comp.top)} {fmt.pvalue(s.paired.p_better)}, "
            f"{s.paired.wins} better / {s.paired.losses} worse of {fmt.plural(s.groups, 'group')}")  # fmt: skip
    for side, r in comp.replay.items():
        total = r["hits"] + r["misses"]
        if total:
            row(f"replay {side}", f"{r['misses']} of {total} replayable calls ran live ({r['misses'] / total:.0%})",
                "warn" if r["misses"] else None)  # fmt: skip
    errors = comp.error_rows
    for i, (cls, b, c, note) in enumerate(errors):  # where failures came from, runs per side
        row(
            "errors" if i == 0 else "",
            f"{cls:<10} {b:>4} → {c:<4} {note}",
            "warn" if cls == "infra" else None,
        )
    if comp.cases:
        row("cases", comp.counts_phrase())
    for w in comp.why:
        row("why", w, "warn" if comp.inconclusive else "bad")
    for i, w in enumerate(comp.settle_lines):
        row("to settle" if i == 0 else "", w, "warn")
    return out


def render(
    comp: Comparison,
    *,
    sort: str = "regressions",
    only: str | None = None,
    limit: int | None = None,
    width: int | None = None,
    color: bool = False,
    more_hint: str | None = None,
) -> str:
    """The summary and the case table (`limit` rows at most; `more_hint` says where the rest are),
    laid out in `width` columns (`terminal_width`)."""
    import textwrap

    width = terminal_width(width)
    out = summary(comp, color, width)
    rows = comp.select(sort, only)
    if not comp.cases:
        return "\n".join(out) + "\n"
    shown = rows if limit is None else rows[:limit]
    out.append("")
    if shown:
        out += table(comp, shown, width, color)
    else:
        out.append(f"  no {only}" if only else "  no case")
    if len(rows) > len(shown):
        out.append(f"  … {len(rows) - len(shown)} more" + (f" ({more_hint})" if more_hint else ""))
    th = comp.thresholds
    if comp.has_runs:
        note = ("▲ better, ▼ worse, whichever way the number moved (lower latency and cost are better); "
                f"latency counts past ±{th.latency_rel:.0%} (and {fmt.seconds(th.latency_abs_s)}), cost past "
                f"±{th.cost_rel:.0%}" + ("; LIVE: replayable calls that ran live" if comp.has_replay else ""))  # fmt: skip
        paint = _Paint(color)
        out += [
            paint(x, "dim") for x in textwrap.wrap(note, width, initial_indent="  ", subsequent_indent="  ")
        ]
    return "\n".join(out) + "\n"
