"""The comparison as one self-contained HTML page (`report.html`): no external asset, no dependency,
light and dark by `prefers-color-scheme` (or the page's theme button).

The page is rendered here, escaped, so it reads without JavaScript; the inline script only sorts,
filters, and draws a case's diff and runs from a JSON block that is escaped for a `<script>` element
(no `<`, `>` or `&` survives in it) and inserted as text nodes. The report holds each case's input and
outputs: it is a local file, written only with `--out`, never sent anywhere.

Meaning never rests on color alone: every better/worse mark is also a shape (▲ ▼ ◆) and a word, and
the colors in `THEMES` meet WCAG AA contrast on the backgrounds they are used on (tested)."""

from __future__ import annotations

import dataclasses
import json
import re
from importlib import resources

from fiden.compare import fmt
from fiden.compare.model import CLASSES, LABELS, SYMBOLS, CaseRow, Comparison, Paired, Trial
from fiden.text import html_text

# Color tokens. Text tokens must reach 4.5:1 on every background they sit on, UI marks 3:1
# (tests/test_compare.py checks the pairs in CONTRAST).
THEMES = {
    "light": {
        "bg": "#ffffff", "bg-elev": "#f6f7f9", "bg-sub": "#f9fafb", "bg-hover": "#f1f3f6",
        "border": "#dde1e7", "border-strong": "#868e9b",
        "text": "#16191f", "muted": "#596170", "accent": "#1f5fd1", "focus": "#1f5fd1",
        "good": "#12703a", "good-bg": "#e5f4ea", "bad": "#b3261e", "bad-bg": "#fce9e7",
        "warn": "#8a4f00", "warn-bg": "#fdf2df", "neutral-bg": "#eceff3", "neutral-bar": "#aab2bd",
        "ins-bg": "#cdf0d7", "ins-text": "#093d1c", "ins-line": "#12703a",
        "del-bg": "#fbd5d1", "del-text": "#6c140e", "del-line": "#b3261e",
    },
    "dark": {
        "bg": "#0e1116", "bg-elev": "#151a21", "bg-sub": "#12161c", "bg-hover": "#1b2129",
        "border": "#2a313b", "border-strong": "#68717f",
        "text": "#e6e9ee", "muted": "#9ba5b3", "accent": "#7fadff", "focus": "#7fadff",
        "good": "#5ad286", "good-bg": "#102a1a", "bad": "#ff8078", "bad-bg": "#3a1715",
        "warn": "#e9b04c", "warn-bg": "#30240e", "neutral-bg": "#1f252e", "neutral-bar": "#5c6673",
        "ins-bg": "#173d25", "ins-text": "#c9f4d5", "ins-line": "#5ad286",
        "del-bg": "#4b1c19", "del-text": "#ffd6d2", "del-line": "#ff8078",
    },
}  # fmt: skip
# (foreground, background, minimum ratio): every pair the stylesheet uses
CONTRAST = [
    *((fg, bg, 4.5) for fg in ("text", "muted", "accent", "good", "bad", "warn")
      for bg in ("bg", "bg-elev", "bg-sub", "bg-hover")),  # fmt: skip
    ("good", "good-bg", 4.5), ("bad", "bad-bg", 4.5), ("warn", "warn-bg", 4.5), ("muted", "neutral-bg", 4.5),
    ("ins-text", "ins-bg", 4.5), ("del-text", "del-bg", 4.5), ("bg", "text", 4.5),
    ("border-strong", "bg", 3.0), ("border-strong", "bg-sub", 3.0), ("focus", "bg", 3.0), ("good", "bg", 3.0), ("bad", "bg", 3.0),
]  # fmt: skip

_VERDICT = {
    "ACCEPTED": ("v-good", "✓", "Accepted"),
    "REJECTED": ("v-bad", "✗", "Rejected"),
    "INCONCLUSIVE": ("v-warn", "!", "Inconclusive"),
    "INSUFFICIENT_EVIDENCE": ("v-warn", "?", "Insufficient evidence"),
}
M = fmt.MINUS


def _asset(name: str) -> str:
    return resources.files("fiden.compare").joinpath("assets", name).read_text(encoding="utf-8")


def stylesheet() -> str:
    def block(t: dict) -> str:
        return " ".join(f"--{k}: {v};" for k, v in t.items())

    tokens = (
        f":root {{ color-scheme: light; {block(THEMES['light'])} }}\n"
        f'@media (prefers-color-scheme: dark) {{ :root:not([data-theme="light"]) {{ color-scheme: dark; '
        f"{block(THEMES['dark'])} }} }}\n"
        f':root[data-theme="dark"] {{ color-scheme: dark; {block(THEMES["dark"])} }}\n'
    )
    return _asset("report.css").replace("/*TOKENS*/", tokens)


def script_json(value) -> str:
    """JSON that is safe inside a <script> element: no <, > or & (so no </script>, no <!--), and no
    line separators that old parsers choke on."""
    text = json.dumps(value, ensure_ascii=False, separators=(",", ":"), sort_keys=True, default=str)
    for a, b in (("<", "\\u003c"), (">", "\\u003e"), ("&", "\\u0026"), (" ", "\\u2028"), (" ", "\\u2029")):
        text = text.replace(a, b)
    return text


def e(value) -> str:
    return html_text("" if value is None else str(value))


def _tone(direction: int | None) -> str:
    return {1: "good", -1: "bad"}.get(direction, "")


def _dcell(text: str, direction: int | None, word: str = "") -> str:
    """A delta cell: the shape, the number, and the word for screen readers."""
    mark = {1: "▲", -1: "▼"}.get(direction, "")
    sr = {1: "better", -1: "worse", 0: "no change past the threshold"}.get(direction, "")
    return (f'<td class="r num d {_tone(direction)}"><span class="m" aria-hidden="true">{mark}</span>{e(text)}'
            f'{f"<span class=\"sr\"> ({sr}{word})</span>" if sr else ""}</td>')  # fmt: skip


def glyph(
    p: Paired, scale: float = 100.0, unit: str = " pts", lower_better: bool = False, side: int | None = None
) -> str:
    """The interval as a bar around its point estimate, with 0 marked: an SVG with no text that
    matters (the numbers are beside it), labeled for screen readers."""
    lo, hi, d = p.ci_low * scale, p.ci_high * scale, p.delta * scale
    a, b = min(lo, 0.0, d), max(hi, 0.0, d)
    span = (b - a) or 1.0
    a, b = a - 0.08 * span, b + 0.08 * span

    def x(v: float) -> float:
        return round(8 + 284 * (v - a) / (b - a), 2)

    # which way it moved, past what counts: the interval's side, or the caller's (`cost_state`)
    side = (p.excludes_zero if side is None else side) * (-1 if lower_better else 1)
    tone = "t-good" if side > 0 else "t-bad" if side < 0 else "t-flat"
    label = f"Δ {d:+.1f}{unit}, interval {lo:.1f} to {hi:.1f}" + (
        ", entirely above 0" if p.ci_low > 0 else ", entirely below 0" if p.ci_high < 0 else ", includes 0"
    )
    return (
        f'<svg class="glyph {tone}" viewBox="0 0 300 26" preserveAspectRatio="xMinYMid meet" role="img" '
        f'aria-label="{e(label)}"><line class="axis" x1="8" y1="15" x2="292" y2="15"/>'
        f'<line class="zero" x1="{x(0)}" y1="3" x2="{x(0)}" y2="25"/>'
        f'<text x="{x(0) + 3}" y="9">0</text>'
        f'<line class="ci-bar" x1="{x(lo)}" y1="15" x2="{x(hi)}" y2="15"/>'
        f'<circle class="pt" cx="{x(d)}" cy="15" r="5"/></svg>'
    )


def _wlt(p: Paired) -> str:
    n = max(p.n, 1)
    return (
        f'<div class="wlt" aria-hidden="true"><span class="w" style="width:{100 * p.wins / n:.2f}%"></span>'
        f'<span class="t" style="width:{100 * p.ties / n:.2f}%"></span>'
        f'<span class="l" style="width:{100 * p.losses / n:.2f}%"></span></div>'
        f'<div class="line"><span class="good">▲ {p.wins} better</span> · <span class="v">= {p.ties} tied</span> · '
        f'<span class="bad">▼ {p.losses} worse</span> <span class="muted">of {fmt.plural(p.n, "group")}</span></div>'
    )


def _header(c: Comparison) -> str:
    cls, mark, word = _VERDICT.get(c.verdict, ("v-warn", "!", c.verdict.title()))
    p = c.primary
    if p is not None and p.n:
        k, unit = fmt.score_scale(c.top)
        scope = (f'<span class="scope">Early stop: {len(c.coverage.ran)} of {c.coverage.total_groups}<span class="wide"> groups ran</span></span>'
                 if c.coverage.stopped else "")  # fmt: skip
        tone = _tone(c.score_direction)
        arrow = {1: "▲ ", -1: "▼ "}.get(c.score_direction, "")
        head = (
            f'<span class="what">Test {e(c.measure)}</span>'
            f'<span class="num wide">{e(fmt.score(p.baseline, c.top))} → {e(fmt.score(p.candidate, c.top))}</span>'
            f'<span class="big num {tone}">{arrow}{e(fmt.score_delta(p.delta, c.top, M))}</span>'
            f'<span class="num muted">{e(c.score_bounds(M))}</span>'
            f'<span class="num">{e(c.test_stat())}</span>'
            f'<span class="num">{p.wins} better / {p.losses} worse<span class="wide"> of {fmt.plural(p.n, "group")}</span></span>{scope}'
        )
    else:
        head = f'<span class="what">{e(_sentence(c.headline or c.coverage.sentence()))}</span>'
    title = c.project + (f" · {c.component}" if c.component else "")
    return (
        '<header class="top" id="top"><div class="top-in">'
        f'<div class="brand"><span class="logo">fiden</span><span class="sep">/</span>'
        f'<span class="proj" title="{e(title)}">{e(title)}</span></div>'
        f'<div class="verdict {cls}"><span aria-hidden="true">{mark}</span>{e(word)}'
        + (f'<span class="finding">{e(c.finding)}</span>' if c.finding else "")
        + "</div>"
        f'<div class="headline">{head}</div>'
        '<button class="theme" id="theme" type="button"><span class="wide">Theme: </span><span class="tv">Auto</span></button>'
        "</div></header>"
    )


# `fiden` and its subcommand (one or two words), then its flags, placeholders (DIR, {gate}), files, numbers
_COMMAND = re.compile(
    r"\bfiden(?: [a-z][\w-]*){1,2}(?: (?:--?[A-Za-z][\w-]*|[A-Z][A-Z_]*\b|\{\w+\}|[\w./]+\.\w+|\d+\b))*"
)
_FLAG = re.compile(r"(?<![\w-])--[A-Za-z][\w-]*")


def _words(cmd: str) -> str:
    """A command's words, each kept whole: a line may break between them, never inside one (after the
    hyphen of `--to-power`)."""
    return " ".join(f'<span class="nw">{w}</span>' if "-" in w else w for w in cmd.split(" "))


def rich(text: str) -> str:
    """Escaped text with its fiden commands set as code and their flags never broken at a hyphen."""
    out, last = [], 0
    for m in _COMMAND.finditer(text):
        out.append(_flags(text[last : m.start()]))
        out.append(f'<code class="cmd">{_words(e(m.group(0)))}</code>')
        last = m.end()
    out.append(_flags(text[last:]))
    return "".join(out)


def _flags(text: str) -> str:
    return _FLAG.sub(lambda m: f'<code class="cmd nw">{m.group(0)}</code>', e(text))


def _notes(c: Comparison) -> str:
    out = []
    cov = c.coverage
    if not cov.started and c.verdict == "ACCEPTED":  # an earlier look's verdict, carried (fiden.evals.carry)
        out.append(f'<div class="note n-good" role="note"><strong>Carried forward; nothing was run.</strong>'
                   f'{e(_sentence(c.headline or cov.sentence()))}</div>')  # fmt: skip
    elif not cov.started:
        out.append(f'<div class="note n-warn" role="note"><strong>The candidate was not run.</strong>'
                   f'{e(_sentence(c.headline or cov.sentence()))}</div>')  # fmt: skip
    elif cov.stopped:
        groups = ", ".join(cov.not_run)
        out.append(
            f'<div class="note n-warn" role="note"><strong>Stopped early ({e(cov.mode)}).</strong>'
            f"{e(_sentence(cov.sentence()))} {e(_sentence(cov.why()))}"
            f'<div class="groups">Not run ({len(cov.not_run)}): {e(groups)}</div></div>'
        )
    elif cov.partial:
        out.append(
            f'<div class="note n-warn" role="note"><strong>Partial.</strong>{e(_sentence(cov.sentence()))}</div>'
        )
    if c.settle_lines:
        items = "".join(f"<li>{rich(w)}</li>" for w in c.settle_lines)
        out.append(f'<div class="note n-warn" role="note"><strong>Can\'t tell: what would settle it</strong>'
                   f"<ul>{items}</ul></div>")  # fmt: skip
    if c.why:
        title = "Why there is no verdict" if c.inconclusive else "Why it was not accepted"
        items = "".join(f"<li>{rich(w)}</li>" for w in c.why)
        out.append(f'<div class="note {"n-warn" if c.inconclusive else "n-bad"}" role="note"><strong>{title}</strong>'
                   f"<ul>{items}</ul></div>")  # fmt: skip
    for w in c.warnings:
        out.append(f'<div class="note n-warn" role="note"><strong>Scorer warning.</strong>{e(w)}</div>')
    return "".join(out)


def _cap(text: str) -> str:
    return text[:1].upper() + text[1:]


def _sentence(text: str) -> str:
    text = text.strip()
    return (text[:1].upper() + text[1:]).rstrip(".") + "." if text else text


def _score_card(c: Comparison) -> str:
    p = c.primary
    if p is None or not p.n:
        return ""
    k, unit = fmt.score_scale(c.top)
    scope = (
        f"{len(c.coverage.ran)} of {c.coverage.total_groups} groups"
        if c.coverage.stopped
        else fmt.plural(p.n, "group")
    )
    tone, words = c.score_state()
    if c.perm is not None:  # paired-v2: its permutation test's bounds and p, the statistic it decided on
        shown = dataclasses.replace(p, ci_low=c.perm.low, ci_high=c.perm.high)
        stat = (f"permutation test (one-sided, {c.perm.side}) "
                f'<span class="v num">{e(fmt.pvalue(c.perm.shown_p))}</span>')  # fmt: skip
        alpha = c.perm.shown_alpha  # worse is judged at the harm level
    else:
        shown = p
        stat = f'sign test (one-sided) <span class="v num">{e(fmt.pvalue(p.p_better))}</span>'
        alpha = c.alpha
    return (
        f'<section class="card primary" aria-label="Test score"><h3><span>Test {e(c.measure)} · {e(scope)}</span>'
        f'<span class="state {tone}">{e(words)}</span></h3>'
        f'<div><span class="delta num {_tone(c.score_direction)}">{e(fmt.score_delta(p.delta, c.top, M))}</span>'
        f'<span class="ci num">{e(c.score_bounds(M))}</span></div>'
        f"{glyph(shown, k, unit)}"
        f'<div class="line">Base <span class="v num">{e(fmt.score(p.baseline, c.top))}</span> → candidate '
        f'<span class="v num">{e(fmt.score(p.candidate, c.top))}</span> · {stat} at α = {alpha:.3g}</div>'
        f"{_wlt(p)}</section>"
    )


def _guard_cards(c: Comparison) -> str:
    out = []
    k, unit = fmt.score_scale(c.top)
    for g in c.guards:
        state = ('<span class="state good">✓ pass</span>' if g.passed else
                 '<span class="state warn">? undecided</span>' if g.undecided else
                 '<span class="state bad">✗ fail</span>' if g.passed is False else "")  # fmt: skip
        body = ""
        if g.paired is not None:
            p = g.paired
            body = (f'<div><span class="delta small num {_tone(p.excludes_zero)}">{e(fmt.score_delta(p.delta, c.top, M))}</span>'
                    f'<span class="ci num">{e(fmt.interval(p.ci_low, p.ci_high, c.top, M))}</span></div>{glyph(p, k, unit)}'
                    f'<div class="line">Base <span class="v num">{e(fmt.score(p.baseline, c.top))}</span> → '
                    f'<span class="v num">{e(fmt.score(p.candidate, c.top))}</span> · {p.wins} better / {p.losses} worse</div>')  # fmt: skip
        out.append(f'<section class="card"><h3><span>Guard: {e(g.name)}</span>{state}</h3>{body}'
                   f'<div class="line">{e(g.detail)}</div></section>')  # fmt: skip
    return "".join(out)


def _cost_cards(c: Comparison) -> str:
    out = []
    for m in c.costs:
        p = m.paired
        scale, unit = (
            (1000.0, " ms") if m.unit == "s" and max(abs(p.baseline), abs(p.candidate)) < 1 else (1.0, "")
        )
        side, words = c.cost_state(m)
        d = (
            fmt.seconds_digits(p.baseline, p.candidate, p.delta, p.ci_low, p.ci_high)
            if m.unit == "s"
            else None
        )
        word = ({-1: "good", 1: "bad"}.get(side, "muted"), words)
        tone = {-1: "good", 1: "bad"}.get(side, "")
        out.append(
            f'<section class="card"><h3><span>{e(_cap(m.label.replace(" (s)", "")))} per run</span>'
            f'<span class="state {word[0]}">{e(word[1])}</span></h3>'
            f'<div><span class="delta small num {tone}">{e(fmt.metric(p.delta, m.unit, M, sign=True, digits=d))}</span>'
            f'<span class="ci num">{e(fmt.metric_interval(p.ci_low, p.ci_high, m.unit, M, digits=d))}</span></div>'
            f"{glyph(p, scale, unit or ' ' + m.unit, lower_better=True, side=side)}"
            f'<div class="line"><span class="v num">{e(fmt.metric(p.baseline, m.unit, M, digits=d))}</span> → '
            f'<span class="v num">{e(fmt.metric(p.candidate, m.unit, M, digits=d))}</span> over {fmt.plural(p.n, "group")}</div></section>'
        )
    if any(r["hits"] + r["misses"] for r in c.replay.values()):
        parts = []
        for arm, r in c.replay.items():
            total = r["hits"] + r["misses"]
            if total:
                parts.append(f'<div class="line">{e(arm.title())}: <span class="v num">{r["misses"]} of {total}</span> '
                             f"replayable calls ran live ({r['misses'] / total:.0%})</div>")  # fmt: skip
        live = sum(r["misses"] for r in c.replay.values())
        out.append(f'<section class="card"><h3><span>Replay fidelity</span><span class="state {"warn" if live else "good"}">'
                   f'{"↯ some calls ran live" if live else "✓ every call replayed"}</span></h3>{"".join(parts)}</section>')  # fmt: skip
    return "".join(out)


def _side_text(c: CaseRow, side: str, top: float) -> tuple[str, str]:
    """(cell text, tooltip)."""
    s = c.base if side == "base" else c.candidate
    if side == "candidate" and not c.ran:
        return "not run", "the candidate did not run this case"
    if s.trials and not s.scored:
        return "unscored", "no trial of this case could be scored"
    if s.trials and s.binary:
        rate = s.passed / s.scored
        return f"{s.passed}/{s.scored}", f"{s.passed} of {s.scored} trials passed ({rate:.0%})"
    if s.score is None:
        return "–", ""
    text = fmt.score(s.score, top) if top > 1 else f"{s.score:.2f}"
    return text, f"mean score over {s.scored or 1} trial(s)"


def _columns(c: Comparison) -> list[tuple[str, str, str, str, int]]:
    """(key, header, type, css class, first sort direction)."""
    cols = [("case", "Case", "text", "c-case", 1), ("base", "Base", "num", "r", -1), ("cand", "Candidate", "num", "r", -1),
            ("score", "Δ score", "num", "r", 1)]  # fmt: skip
    if any(x.latency_delta is not None for x in c.cases):
        cols.append(("latency", "Δ latency", "num", "r", -1))
    if c.cost_unit and any(x.cost_delta is not None for x in c.cases):
        cols.append(("cost", f"Δ {_COST.get(c.cost_unit, 'cost')}", "num", "r", -1))
    if c.has_replay:  # only when something was replayable
        cols.append(("replay", "Ran live", "num", "r", -1))
    cols.append(("rank", "Class", "num", "", 1))
    return cols


_COST = {"usd": "cost", "tokens": "tokens", "calls": "model calls"}


def _num_attr(v: float | None) -> str:
    return "" if v is None else f"{v:.9g}"


def _row(i: int, rank: int, x: CaseRow, c: Comparison, cols: list) -> str:
    keys = {c_[0] for c_ in cols}
    base_t, base_tip = _side_text(x, "base", c.top)
    cand_t, cand_tip = _side_text(x, "candidate", c.top)
    attrs = {
        "data-i": str(i), "data-class": x.klass, "data-sdir": "" if x.dims.get("score") is None else str(x.dims["score"]),
        "data-search": f"{x.case} {x.group} {' '.join(x.tags)}".lower(), "data-kcase": x.case,
        "data-kbase": _num_attr(x.base.score), "data-kcand": _num_attr(x.candidate.score if x.ran else None),
        "data-kscore": _num_attr(x.score_delta), "data-klatency": _num_attr(x.latency_delta),
        "data-kcost": _num_attr(x.cost_delta), "data-kreplay": str(x.replay_misses), "data-krank": str(rank),
    }  # fmt: skip
    a = " ".join(f'{k}="{e(v)}"' for k, v in attrs.items())
    group = f'<div class="grp" title="{e(x.group)}">{e(x.group)}</div>' if x.group != x.case else ""
    cells = [
        f'<td class="c-case"><button class="expand" type="button" aria-expanded="false" aria-controls="d-{i}">'
        f'<span class="chev" aria-hidden="true">▶</span><span class="id mono" title="{e(x.case)}">{e(x.case)}</span>'
        f"<span class=sr> (show diff and runs)</span></button>{group}</td>",
        f'<td class="r num" title="{e(base_tip)}">{e(base_t)}</td>',
        f'<td class="r num" title="{e(cand_tip)}">{e(cand_t)}</td>',
        _dcell(fmt.score_delta(x.score_delta, c.top, M), x.dims.get("score")) if x.score_delta is not None
        else '<td class="r num muted">–</td>',
    ]  # fmt: skip
    if "latency" in keys:
        cells.append(_dcell(fmt.seconds(x.latency_delta, M, sign=True, digits=c.latency_digits), x.dims.get("latency")) if x.latency_delta
                     is not None else '<td class="r num muted">–</td>')  # fmt: skip
    if "cost" in keys:
        cells.append(_dcell(fmt.metric(x.cost_delta, c.cost_unit, M, sign=True), x.dims.get("cost")) if x.cost_delta
                     is not None else '<td class="r num muted">–</td>')  # fmt: skip
    if "replay" in keys:
        cells.append(
            f'<td class="r num {"warn" if x.replay_misses else "muted"}">{x.replay_misses or "–"}</td>'
        )
    cells.append(
        f'<td><span class="pill {x.klass}"><span aria-hidden="true">{x.symbol}</span>{e(x.label)}</span></td>'
    )
    detail = (f'<tr class="detail" id="d-{i}" hidden><td colspan="{len(cols)}"><div class="detail-in" data-i="{i}">'
              "</div></td></tr>")  # fmt: skip
    return f'<tr class="row {x.klass}" {a}>{"".join(cells)}</tr>{detail}'


def _trial_data(t: Trial, c: Comparison) -> dict:
    return {
        "trial": t.trial,
        "passed": t.passed,
        "unscored": t.unscored,
        "score_text": "unscored" if t.unscored else ("–" if t.score is None else f"{t.score:.2f}"),
        "latency_text": fmt.seconds(t.latency_s, M) if t.latency_s is not None else None,
        "tokens_text": f"{t.tokens:,.0f}" if t.tokens else None,
        "calls_text": f"{t.llm_calls:g}" if t.llm_calls is not None else None,
        "usd_text": fmt.metric(t.usd, "usd", M) if t.usd is not None else None,
        "replay_text": f"{t.replay_hits} replayed, {t.replay_misses} ran live"
        if t.replay_hits or t.replay_misses
        else None,
        "trace": t.trace,
        "detail": t.detail or None,
        "error": t.error,
        "error_class": t.error_class,
        "output": t.output,
        "spans": [
            {
                "depth": int(s.get("depth") or 0),
                "name": str(s.get("name") or ""),
                "kind": str(s.get("kind") or ""),
                "t": fmt.seconds(float(s.get("s") or 0.0), M),
                "error": bool(s.get("error")),
                "replay": s.get("replay") if s.get("replay") not in (None, "") else None,
            }
            for s in t.spans
        ],  # fmt: skip
    }


def _cases_section(c: Comparison) -> tuple[str, list]:
    if not c.cases:
        return "", []
    rows = c.select("regressions")
    cols = _columns(c)
    counts = c.counts
    chips = [
        f'<button class="chip" type="button" data-filter="all" aria-pressed="true">All<span class="n">{len(rows)}</span></button>'
    ]
    for k in CLASSES:
        if counts[k] or k == "regression":
            chips.append(f'<button class="chip" type="button" data-filter="{k}" aria-pressed="false"'
                         f'{" disabled" if not counts[k] else ""}><span aria-hidden="true">{SYMBOLS[k]} </span>'
                         f'{e(LABELS[k])}{"s" if k in ("regression", "tradeoff", "improvement", "tie") else ""}'
                         f'<span class="n">{counts[k]}</span></button>')  # fmt: skip
    head = []
    for key, label, typ, cls, first in cols:
        head.append(f'<th scope="col" class="{cls}" aria-sort="none"><button class="sort" type="button" data-key="{key}" '
                    f'data-type="{typ}" data-first="{first}">{e(label)}<span class="ind" aria-hidden="true"></span>'
                    "</button></th>")  # fmt: skip
    body = "".join(_row(i, i, x, c, cols) for i, x in enumerate(rows))
    body += f'<tr class="empty" id="empty-row" hidden><td colspan="{len(cols)}">No case matches.</td></tr>'
    th = c.thresholds
    legend = (f"Each case is its trials collapsed, matched by id. ▲ better, ▼ worse: score by any difference, latency "
              f"past ±{th.latency_rel:.0%} (and {fmt.seconds(th.latency_abs_s)}), cost past ±{th.cost_rel:.0%}. "
              "Regression: the score dropped; Improvement: the score rose; Tradeoff: the same score at a different latency or cost; Tie: no difference. "
              "Per case there is no interval: the intervals above are over case groups.")  # fmt: skip
    html = (
        f'<h2 id="cases">Cases <span class="count">{len(rows)}</span></h2>'
        f'<p class="muted" style="margin:0 0 8px;font-size:12.5px;max-width:110ch">{e(legend)}</p>'
        f'<div class="toolbar"><div class="chips" role="group" aria-label="Show cases">{"".join(chips)}</div>'
        '<input class="search" id="case-search" type="search" placeholder="Filter by case, group or tag" '
        'aria-label="Filter cases by id, group or tag">'
        f'<span class="showing" id="showing" aria-live="polite">Showing {len(rows)} of {len(rows)} cases</span></div>'
        '<noscript><p class="muted">Turn on JavaScript to sort, filter and open each case\'s diff.</p></noscript>'
        f'<div class="table-wrap"><table class="cases" id="case-table"><caption class="sr">Cases, regressions first'
        f"</caption><thead><tr>{''.join(head)}</tr></thead><tbody>{body}</tbody></table></div>"
    )
    data = [
        {"case": x.case, "group": x.group, "tags": x.tags, "input": x.input, "expected": x.expected,
         "base": [_trial_data(t, c) for t in x.base_trials],
         "candidate": [_trial_data(t, c) for t in x.candidate_trials]}
        for x in rows
    ]  # fmt: skip
    return html, data


def _fold(title: str, count: str, body: str, open_: bool = False) -> str:
    return (f'<details class="fold"{" open" if open_ else ""}><summary>{e(title)} <span class="count">{e(count)}'
            f"</span></summary>{body}</details>")  # fmt: skip


def _groups_section(c: Comparison) -> str:
    if not c.groups:
        return ""
    mark = {"better": ("good", "▲ better"), "worse": ("bad", "▼ worse"), "tie": ("muted", "= tie"),
            "not run": ("muted", "· not run"), "unscored": ("warn", "? unscored")}  # fmt: skip
    rows = []
    for g in sorted(c.groups, key=lambda g: (g.direction != "worse", g.direction != "better", g.group)):
        tone, word = mark.get(g.direction, ("", g.direction))
        rows.append(f'<tr><td class="mono">{e(g.group)}</td><td class="r num">{len(g.cases)}</td>'
                    f'<td class="r num">{e(fmt.score(g.baseline, c.top))}</td><td class="r num">{e(fmt.score(g.candidate, c.top))}</td>'
                    f'<td class="r num">{e(fmt.score_delta(g.delta, c.top, M))}</td><td class="{tone}">{e(word)}</td></tr>')  # fmt: skip
    body = ('<p class="muted" style="font-size:12.5px">The unit the interval resamples and the sign test counts: '
            "variants of one case are one group.</p>"
            '<table class="plain"><thead><tr><th>Group</th><th class="r">Cases</th><th class="r">Base</th>'
            '<th class="r">Candidate</th><th class="r">Δ</th><th>Sign test counts it as</th></tr></thead>'
            f"<tbody>{''.join(rows)}</tbody></table>")  # fmt: skip
    p = c.primary
    count = (
        f"{p.wins} better · {p.ties} tied · {p.losses} worse" if p is not None and p.n else str(len(c.groups))
    )
    if c.coverage.not_run and c.coverage.started:
        count += f" · {len(c.coverage.not_run)} not run"
    return _fold("Groups", count, body)


def _slices_section(c: Comparison) -> str:
    if not c.slices:
        return ""
    rows = []
    for s in c.slices:
        p = s.paired
        rows.append(f'<tr><td>{e(s.tag)}</td><td class="r num">{s.groups}</td><td class="r num">{e(fmt.score(p.baseline, c.top))}</td>'
                    f'<td class="r num">{e(fmt.score(p.candidate, c.top))}</td>'
                    f'<td class="r num {_tone(p.excludes_zero)}">{e(fmt.score_delta(p.delta, c.top, M))}</td>'
                    f'<td class="num muted">{e(fmt.interval(p.ci_low, p.ci_high, c.top, M))}</td>'
                    f'<td class="num">{e(fmt.pvalue(p.p_better))}</td><td class="num">{p.wins} / {p.losses}</td></tr>')  # fmt: skip
    body = ('<table class="plain"><thead><tr><th>Tag</th><th class="r">Groups</th><th class="r">Base</th>'
            f'<th class="r">Candidate</th><th class="r">Δ</th><th>{c.confidence:.0%} CI</th><th>Sign test</th>'
            f"<th>Better / worse</th></tr></thead><tbody>{''.join(rows)}</tbody></table>")  # fmt: skip
    return _fold("By tag", fmt.plural(len(c.slices), "tag"), body)


def _errors_section(c: Comparison) -> str:
    rows = c.error_rows
    if not rows:
        return ""
    body = "".join(f'<tr><td class="mono">{e(cls)}</td><td class="r num">{b}</td><td class="r num">{n}</td>'
                   f'<td class="muted">{e(note)}</td></tr>' for cls, b, n, note in rows)  # fmt: skip
    body = (f'<p class="muted" style="font-size:12.5px">Where failures came from, {e(c.error_scope)}. Infra runs '
            "(rate limits, outages, replay misses) were not run: they are left out of the scores.</p>"
            '<table class="plain"><thead><tr><th>Error class</th><th class="r">Base</th><th class="r">Candidate</th>'
            f"<th>Kinds (base/candidate)</th></tr></thead><tbody>{body}</tbody></table>")  # fmt: skip
    return _fold("Errors", c.error_brief, body)


def _models_section(c: Comparison) -> str:
    if not c.models:
        return ""
    items = "".join(
        f'<li><span class="nm mono">{e(m.param)}</span><span class="dt">{e(m.detail)}'
        + "".join(f"<br>{e(where)}: {e(line)}" for where, line in m.usage.items())
        + "</span></li>"
        for m in c.models
    )
    return _fold("Models in this change", fmt.plural(len(c.models), "local model"),
                 f'<ul class="checks models">{items}</ul>', True)  # fmt: skip


def _check_mark(x: dict) -> tuple[str, str, str]:
    """(tone, glyph, words) for a check: passed, failed, unverified, or trusted without being verified."""
    status = x.get("status", "")
    if status == "unverified":
        return "warn", "?", "unverified"
    if status == "trusted":
        return "warn", "✓", "trusted, not verified"
    return ("good", "✓", "passed") if x.get("passed") else ("bad", "✗", "failed")


def _checks_section(c: Comparison) -> str:
    if not c.checks:
        return ""
    items = "".join(
        f'<li><span class="{_check_mark(x)[0]}" aria-hidden="true">{_check_mark(x)[1]}</span>'
        f'<span class="nm">{e(x.get("name"))}<span class="sr"> {_check_mark(x)[2]}</span></span>'
        f'<span class="dt">{rich(str(x.get("detail") or ""))}</span></li>'
        for x in c.checks
    )
    open_ = sum(not x.get("passed") for x in c.checks)
    return _fold("Checks", c.checks_phrase, f'<ul class="checks">{items}</ul>', bool(open_))


def _change_section(c: Comparison) -> str:
    if c.diff is not None:
        d = c.diff
        files = d.get("files") or []
        rows = "".join(
            f'<tr><td>{e(f.get("status"))}</td><td class="mono val">{e(f.get("path"))}</td></tr>'
            for f in files[:200]
        )
        found = [(k, x) for k in ("prompts", "models", "params") for x in d.get(k) or []]
        frows = "".join(f'<tr><td>{e(k[:-1])}</td><td class="mono val">{e(x.get("where"))}</td><td class="val">{e(x.get("base"))}</td>'
                        f'<td class="val">{e(x.get("head"))}</td></tr>' for k, x in found[:200])  # fmt: skip
        base, head = d.get("base") or {}, d.get("head") or {}
        body = (f'<p>{e(base.get("ref"))} → {e(head.get("ref"))}: {fmt.plural(len(files), "file")} changed</p>'
                + (f'<table class="plain"><thead><tr><th>What</th><th>Where</th><th>Base</th><th>This change</th></tr>'
                   f"</thead><tbody>{frows}</tbody></table>" if frows else "")
                + (f'<table class="plain" style="margin-top:10px"><tbody>{rows}</tbody></table>' if rows else ""))  # fmt: skip
        return _fold("What changed", fmt.plural(len(files), "file"), body, True)
    if not c.change:
        return _fold(
            "What changed", "nothing", '<p class="muted">No setting differs from the base config.</p>'
        )

    def val(v) -> str:
        text = v if isinstance(v, str) else json.dumps(v, ensure_ascii=False, default=str)
        return f'<pre class="text mono" style="max-height:220px">{e(text)}</pre>'

    rows = "".join(f'<tr><td class="mono">{e(k)}</td><td class="val">{val(a)}</td><td class="val">{val(b)}</td></tr>'
                   for k, (a, b) in c.change.items())  # fmt: skip
    body = ('<table class="plain change"><thead><tr><th>Setting</th><th>Base</th><th>This change</th></tr></thead>'
            f"<tbody>{rows}</tbody></table>")  # fmt: skip
    return _fold("What changed", fmt.plural(len(c.change), "setting"), body, True)


def _footer(c: Comparison) -> str:
    from fiden import __version__

    parts = []
    if c.fingerprint:
        test = (
            "stratified permutation test"
            if c.perm is not None or c.design_name == "paired-v2"
            else "sign test"
        )
        harm = (f" (worse at {c.perm.harm_level:.3g})"
                if c.perm is not None and abs(c.perm.harm_level - c.alpha) > 1e-12 else "")  # fmt: skip
        parts.append(f"Test fingerprint <code>{e(c.fingerprint)}</code> · {c.confidence:.0%} confidence · "
                     f"{test} at α = {c.alpha:.3g}{harm}")  # fmt: skip
    if c.run_id:
        parts.append(f"Gate run <code>{e(c.run_id)}</code>")
    parts += [e(x) for x in c.timing]
    parts.append("This page holds each case's input and outputs. fiden wrote it to your disk only; nothing on it "
                 f"was uploaded. Made by fiden {e(__version__)}.")  # fmt: skip
    return "<footer>" + "".join(f"<p>{p}</p>" for p in parts) + "</footer>"


def _scrollable(html: str) -> str:
    """Every plain table in a box that scrolls sideways on a narrow screen, instead of the page."""
    import re

    return re.sub(r'(<table class="plain".*?</table>)', r'<div class="scroll-x">\1</div>', html, flags=re.S)


def render(c: Comparison) -> str:
    """report.html for one comparison."""
    cases_html, data = _cases_section(c)
    cards = _score_card(c) + _guard_cards(c) + _cost_cards(c)
    title = f"fiden gate · {c.project} · {_VERDICT.get(c.verdict, ('', '', c.verdict))[2]}"
    return (
        '<!doctype html><html lang="en"><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width, initial-scale=1">'
        '<meta name="color-scheme" content="light dark">'
        f"<title>{e(title)}</title><style>{stylesheet()}</style></head><body>"
        f"{_header(c)}<main>{_notes(c)}"
        f"{f'<div class=cards>{cards}</div>' if cards else ''}"
        f"{cases_html}{_scrollable(_groups_section(c) + _slices_section(c) + _errors_section(c) + _checks_section(c) + _models_section(c) + _change_section(c))}"
        f"{_footer(c)}</main>"
        f'<script type="application/json" id="fiden-data">{script_json({"cases": data})}</script>'
        f"<script>{_asset('report.js')}</script></body></html>\n"
    )
