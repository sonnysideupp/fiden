"""The comparison as markdown: `report.md` beside a gate's results, and the pull-request comment.

Both hold ids, numbers and short reasons, never a case's input or output (those stay in the local
report.html and gate_run.json). Every text that came from outside fiden (case ids, check details,
config values) is passed through the `[privacy]` filter (`fiden.sinks.base.Scrub`) and escaped, so
an id like `<script>` or `@someone` renders as text and pings nobody.

The comment puts the regressions table first, folds the rest into `<details>`, and stays under
GitHub's 65,536-character limit however many cases there are: tables are cut to fit, with a line
saying how many rows were left out and where they are."""

from __future__ import annotations

import json
from typing import Any

from fiden.compare import fmt
from fiden.compare.model import LABELS, CaseRow, Comparison, Paired
from fiden.ship.github import COMMENT_LIMIT, MARKER
from fiden.sinks.base import Scrub
from fiden.text import md_code, md_text

GITHUB_LIMIT = COMMENT_LIMIT
ICON = {"ACCEPTED": "✅", "REJECTED": "❌", "INCONCLUSIVE": "⚠️", "INSUFFICIENT_EVIDENCE": "⚠️"}
WHY = {
    "ACCEPTED": "better on held-out test cases, with no guard regressions.",
    "REJECTED": "shown worse on held-out test cases, or not safe (a guard shown worse, a must-pass case, or an "
    "integrity check failed). Don't merge.",
    "INCONCLUSIVE": "no verdict: some test cases could not be scored (model budget, outage), or too many "
    "tool calls ran live instead of replaying. Re-run the gate once that is fixed.",
    "INSUFFICIENT_EVIDENCE": "the test split could not have shown any change to be better (too few test "
    "cases the base config fails). Add test cases; this is not evidence against the change.",
}
UNDECIDED_WHY = ("not shown better, and not shown worse: the test cases can't tell. This is no evidence "
                 "against the change, and none for it: don't merge on it; see what would settle it.")  # fmt: skip
GUARD_WHY = ("shown better on held-out test cases, but a guard suite has too few cases to rule out harm or "
             "show it. This is no evidence against the change: don't merge on it yet; add the guard cases "
             "below and gate again.")  # fmt: skip
SPENT_WHY = ("not run: this candidate's earlier looks on these test cases spent its alpha, so a new look could "
             "not accept it. Why, and what can be done, is below.")  # fmt: skip
UNVERIFIED_WHY = ("no verdict: the change's local model is served at a URL, so fiden could not check "
                  "what it was trained on. Register it (fiden train register), or re-run the gate with "
                  "--trust-unverified-model to accept it unverified.")  # fmt: skip


def verdict_text(comp: Comparison, t: Text) -> str:
    """The verdict as written, with what it says about the change ("REJECTED (worse or not safe)"); a
    verdict that is not one of the four (a hand-edited gate.json) as escaped outside text."""
    if comp.verdict not in ICON:
        return t(comp.verdict, 40)
    return f"{comp.verdict} ({comp.finding})" if comp.finding else comp.verdict


def why(comp: Comparison) -> str:
    """What the verdict means, in one sentence: for an INCONCLUSIVE gate that only an unverified
    check held back, what that check needs."""
    held = [c for c in comp.checks if not c.get("passed")]
    if comp.verdict == "INCONCLUSIVE" and held and all(c.get("status") == "unverified" for c in held):
        return UNVERIFIED_WHY
    if comp.undecided and comp.settle.get("kind") == "guard":
        return GUARD_WHY
    if comp.undecided:
        return UNDECIDED_WHY
    if comp.verdict == "INSUFFICIENT_EVIDENCE" and comp.settle.get("kind") == "alpha":
        return SPENT_WHY
    return WHY.get(comp.verdict, "")


def length(text: str) -> int:
    """Characters as GitHub counts them (UTF-16 code units: an emoji is two)."""
    return len(text.encode("utf-16-le")) // 2


class Text:
    """Outside text for markdown: through the `[privacy]` filter, then escaped by `fiden.text` (the
    one markdown escaper): one line, HTML escaped (so `<script>` is text and a `<email_1>`
    placeholder survives), markup characters escaped, @-mentions defused."""

    def __init__(self, scrub: Scrub | None = None):
        from fiden.redact import DEFAULT_KINDS

        self.scrub = scrub if scrub is not None else Scrub(DEFAULT_KINDS)

    def __call__(self, value: Any, limit: int = 120) -> str:
        if value is None:
            return ""
        text = value if isinstance(value, str) else json.dumps(value, default=str, ensure_ascii=False)
        return md_text(self.scrub.text(text, limit))

    def raw(self, value: Any) -> str:
        """Through the `[privacy]` filter only, not escaped or cut: for a renderer that escapes."""
        if value is None:
            return ""
        return self.scrub.text(value if isinstance(value, str) else json.dumps(value, default=str), 10**6)

    def code(self, value: Any, limit: int = 60) -> str:
        """As a code span: markup inside one is shown as typed."""
        return md_code(
            self.scrub.text(value if isinstance(value, str) else json.dumps(value, default=str), limit)
        )


def _side(c: CaseRow, side: str, comp: Comparison) -> str:
    s = c.base if side == "base" else c.candidate
    if side == "candidate" and not c.ran:
        return "not run"
    if s.trials and s.binary and s.scored:
        return f"{s.passed}/{s.scored}"
    if s.trials and not s.scored:
        return "unscored"
    return "–" if s.score is None else fmt.score(s.score, comp.top) if comp.top > 1 else f"{s.score:.2f}"


def _arrow(d: int | None) -> str:
    return {1: "▲ ", -1: "▼ "}.get(d, "")


def _case_cells(c: CaseRow, comp: Comparison, t: Text) -> list[str]:
    cells = [t(c.case, 80), *([t(c.group, 60)] if _has_groups(comp) else []), _side(c, "base", comp),
             _side(c, "candidate", comp),
             _arrow(c.dims.get("score")) + fmt.score_delta(c.score_delta, comp.top) if c.score_delta is not None else "–"]  # fmt: skip
    if _has_latency(comp):
        cells.append(_arrow(c.dims.get("latency")) + fmt.seconds(c.latency_delta, sign=True, digits=comp.latency_digits)
                     if c.latency_delta is not None else "–")  # fmt: skip
    if _has_cost(comp):
        cells.append(_arrow(c.dims.get("cost")) + fmt.metric(c.cost_delta, comp.cost_unit, sign=True)
                     if c.cost_delta is not None else "–")  # fmt: skip
    if comp.has_replay:
        cells.append(str(c.replay_misses) if c.replay_misses else "–")
    cells.append(f"{c.symbol} {c.label}")
    return cells


def _has_groups(comp: Comparison) -> bool:
    """A group column only when some group holds more than one case (variants of one original)."""
    return any(len(g.cases) > 1 for g in comp.groups)


def _has_latency(comp: Comparison) -> bool:
    return any(c.latency_delta is not None for c in comp.cases)


def _has_cost(comp: Comparison) -> bool:
    return bool(comp.cost_unit) and any(c.cost_delta is not None for c in comp.cases)


def _case_head(comp: Comparison) -> list[str]:
    head = ["case", *(["group"] if _has_groups(comp) else []), "base", "this change", "Δ score"]
    if _has_latency(comp):
        head.append("Δ latency")
    if _has_cost(comp):
        head.append(f"Δ {_COST_NAME.get(comp.cost_unit or '', 'cost')}")
    if comp.has_replay:
        head.append("ran live")
    return [*head, "class"]


_COST_NAME = {"usd": "cost (USD)", "tokens": "tokens", "calls": "model calls"}


def _table(head: list[str], rows: list[list[str]], budget: int, more: str) -> list[str]:
    """A markdown table cut to `budget` characters, with a last line naming what was left out."""
    right = {"base", "this change", "Δ score", "Δ latency", "ran live"} | {
        h for h in head if h.startswith("Δ ")
    }
    out = [
        "| " + " | ".join(head) + " |",
        "|" + "|".join("---:" if h in right else "---" for h in head) + "|",
    ]
    used = sum(length(x) + 1 for x in out)
    for i, cells in enumerate(rows):
        line = "| " + " | ".join(cells) + " |"
        tail = f"\n_… {len(rows) - i} more rows {more}_"
        if used + length(line) + 1 + length(tail) > budget:
            out.append("")
            out.append(f"_… {len(rows) - i} more rows {more}_")
            return out
        out.append(line)
        used += length(line) + 1
    return out


def _paired_row(name: str, p: Paired, comp: Comparison, extra: str = "") -> str:
    return (
        f"| {name} | {fmt.score(p.baseline, comp.top)} | {fmt.score(p.candidate, comp.top)} | "
        f"**{fmt.score_delta(p.delta, comp.top)}** {fmt.interval(p.ci_low, p.ci_high, comp.top)} | "
        f"{fmt.pvalue(p.p_better)} | {p.wins} / {p.losses} of {p.n}{extra} |"
    )


def case_table(
    comp: Comparison,
    *,
    sort: str = "regressions",
    limit: int | None = None,
    more: str = "",
    scrub: Scrub | None = None,
) -> list[str]:
    """The case table, `limit` rows at most."""
    t = Text(scrub)
    rows = comp.select(sort)
    out = _table(_case_head(comp), [_case_cells(c, comp, t) for c in rows[:limit]], 10**9, more)
    if limit is not None and len(rows) > limit:
        out += ["", f"_… {len(rows) - limit} more rows {more}_"]
    return out


def stats_table(comp: Comparison, t: Text) -> list[str]:
    """The test score, every guard and cost metric, each with its interval. Under paired-v2 the test
    row shows what its verdict was decided on (the permutation test's one-sided bounds and p); guards
    keep their CI and sign test, so each cell names its statistic."""
    pct = f"{comp.confidence:.0%}"
    v2 = comp.perm is not None
    out = [f"| | base | this change | Δ ({pct} CI) | sign test (one-sided) | groups better / worse |"
           if not v2 else "| | base | this change | Δ [interval] | one-sided p | groups better / worse |",
           "|---|---:|---:|---|---|---|"]  # fmt: skip
    p = comp.primary
    if p is not None and p.n:
        note = " (early stop)" if comp.coverage.stopped else ""
        if v2:
            out.append(f"| test {t(comp.measure, 40)} | {fmt.score(p.baseline, comp.top)} | "
                       f"{fmt.score(p.candidate, comp.top)} | **{fmt.score_delta(p.delta, comp.top)}** "
                       f"{comp.score_bounds()} | {comp.test_stat()} | {p.wins} / {p.losses} of {p.n}{note} |")  # fmt: skip
        else:
            out.append(_paired_row(f"test {t(comp.measure, 40)}", p, comp, note))
    for g in comp.guards:
        state = " ✅" if g.passed else " ❔ undecided" if g.undecided else " ❌" if g.passed is False else ""
        if g.paired is not None and v2:
            q = g.paired
            out.append(f"| guard: {t(g.name, 40)}{state} | {fmt.score(q.baseline, comp.top)} | "
                       f"{fmt.score(q.candidate, comp.top)} | **{fmt.score_delta(q.delta, comp.top)}** "
                       f"{fmt.interval(q.ci_low, q.ci_high, comp.top)} {pct} CI | sign test {fmt.pvalue(q.p_better)} | "
                       f"{q.wins} / {q.losses} of {q.n} |")  # fmt: skip
        elif g.paired is not None:
            out.append(_paired_row(f"guard: {t(g.name, 40)}{state}", g.paired, comp))
    for m in comp.costs:
        r = m.paired
        side, words = comp.cost_state(m)
        d = (
            fmt.seconds_digits(r.baseline, r.candidate, r.delta, r.ci_low, r.ci_high)
            if m.unit == "s"
            else None
        )
        mark = {-1: "▲ lower", 1: "▼ higher"}.get(side, words)
        out.append(
            f"| {t(m.label.replace(' (s)', ''), 60)} per run | {fmt.metric(r.baseline, m.unit, digits=d)} | "
            f"{fmt.metric(r.candidate, m.unit, digits=d)} | {fmt.metric(r.delta, m.unit, sign=True, digits=d)} "
            f"{fmt.metric_interval(r.ci_low, r.ci_high, m.unit, digits=d)} | {mark} | |"
        )
    return out if len(out) > 2 else []


def callouts(comp: Comparison, t: Text) -> list[str]:
    """What the numbers cover, why it stopped, and why there is no verdict: never left implicit."""
    out = []
    cov = comp.coverage
    if not cov.started:
        out += [f"> **Not run.** {_sentence(t(comp.headline or cov.sentence(), 400))}", ""]
    elif cov.stopped:
        out += [f"> **Stopped early** ({t(cov.mode, 40)}): {_sentence(t(cov.sentence(), 300))} "
                f"{_sentence(t(cov.why(), 500))}", ""]  # fmt: skip
    elif cov.partial:
        out += [f"> **Partial.** {_sentence(t(cov.sentence(), 300))}", ""]
    if comp.settle_lines:
        out += ["> **What would settle it:**"]
        out += [f">  - {t(w, 400)}" for w in comp.settle_lines]
        out.append("")
    if comp.why:
        title = "Why there is no verdict" if comp.inconclusive else "Why it was not accepted"
        out += [f"> **{title}:**"]
        out += [f">  - {t(w, 400)}" for w in comp.why[:8]]
        out.append("")
    return out


def _sentence(text: str) -> str:
    text = text.strip()
    return (text[:1].upper() + text[1:]).rstrip(".") + "." if text else text


def _counts(comp: Comparison) -> str:
    return comp.counts_phrase()


def worse(comp: Comparison) -> list[CaseRow]:
    """The regressions table: every case whose score dropped."""
    return [c for c in comp.select("regressions") if c.klass == "regression"]


def _change(comp: Comparison, t: Text) -> list[str]:
    if comp.diff is not None:
        from fiden.ship.github import change_section

        return change_section(comp.diff, clean=t.raw)  # [privacy] on each value, then escaped
    if not comp.change:
        return ["No setting differs from the base config."]
    rows = ["| setting | base | this change |", "|---|---|---|"]
    rows += [f"| {t.code(k, 60)} | {t(a, 80)} | {t(b, 80)} |" for k, (a, b) in comp.change.items()]
    return rows


def _details(title: str, body: list[str]) -> list[str]:
    return ["<details>", f"<summary>{title}</summary>", "", *body, "", "</details>", ""]


def _groups_not_run(comp: Comparison, t: Text, limit: int = 200) -> list[str]:
    names = comp.coverage.not_run
    shown = ", ".join(t(g, 80) for g in names[:limit])
    return [shown + (f", … {len(names) - limit} more" if len(names) > limit else "")]


def _checks(comp: Comparison, t: Text) -> list[str]:
    mark = {"unverified": "⚠️ unverified:", "trusted": "☑️ trusted, not verified:"}
    return [f"- {mark.get(c.get('status', ''), '✅' if c.get('passed') else '❌')} **{t(c.get('name'), 60)}**: "
            f"{t(c.get('detail'), 400)}" for c in comp.checks]  # fmt: skip


def _models(comp: Comparison, t: Text) -> list[str]:
    out = []
    for m in comp.models:
        out.append(f"- **{t(m.param, 60)}** = {t(m.detail, 600)}")
        out += [f"  - {t(where, 60)}: {t(line, 400)}" for where, line in m.usage.items()]
    return out


def _errors(comp: Comparison, t: Text) -> list[str]:
    out = ["| error class | base runs | this change | kinds (base/this change) |", "|---|---:|---:|---|"]
    out += [f"| {t(cls, 60)} | {b} | {c} | {t(note, 200)} |" for cls, b, c, note in comp.error_rows]
    return out


def _slices(comp: Comparison, t: Text) -> list[str]:
    out = ["| tag | groups | base | this change | Δ (CI) | sign test | better / worse |",
           "|---|---:|---:|---:|---|---|---|"]  # fmt: skip
    for s in comp.slices:
        p = s.paired
        out.append(f"| {t(s.tag, 60)} | {s.groups} | {fmt.score(p.baseline, comp.top)} | {fmt.score(p.candidate, comp.top)} | "
                   f"{fmt.score_delta(p.delta, comp.top)} {fmt.interval(p.ci_low, p.ci_high, comp.top)} | "
                   f"{fmt.pvalue(p.p_better)} | {p.wins} / {p.losses} |")  # fmt: skip
    return out


def comment(
    comp: Comparison,
    *,
    scrub: Scrub | None = None,
    limit: int = GITHUB_LIMIT,
    details_url: str | None = None,
    report_name: str = "report.html",
) -> str:
    """The pull-request comment: verdict, statistics, the regressions table, the rest folded."""
    t = Text(scrub)
    more = f"in {report_name}"
    head = [MARKER, f"### {ICON.get(comp.verdict, '')} fiden gate: {verdict_text(comp, t).lower().replace('_', ' ')}", "",
            f"**{t(comp.project, 80)}**" + (f" · component {t(comp.component, 60)}" if comp.component else "")
            + f": {why(comp)}", ""]  # fmt: skip
    p = comp.primary
    if p is not None and p.n:
        head += [f"Test {t(comp.measure, 40)} **{fmt.score(p.baseline, comp.top)} → {fmt.score(p.candidate, comp.top)}**: "
                 f"{comp.score_line()}.", ""]  # fmt: skip
    head += stats_table(comp, t) + [""]
    head += callouts(comp, t)
    for w in comp.warnings[:5]:
        head += [f"> ⚠️ {t(w, 300)}", ""]
    footer = [f"[Full gate output]({details_url})", ""] if details_url else []
    footer.append(f"<sub>Cases are matched by id. With <code>--out</code>, {report_name} (a local file, with each "
                  "case's input, outputs and diff) and gate.json have every row.</sub>")  # fmt: skip

    body = head
    reserve = 1500 + sum(length(x) + 1 for x in footer)  # room for the folded sections' summaries
    bad = worse(comp)
    if comp.cases:
        if bad:
            body += [f"#### ▼ Regressions ({len(bad)})", ""]
            if any(c.klass != "regression" for c in bad):
                body += [
                    "Every regression, and every case whose score dropped even where it got faster or cheaper.",
                    "",
                ]
            budget = max(2000, (limit - reserve - _len(body)) // 2)
            body += _table(_case_head(comp), [_case_cells(c, comp, t) for c in bad], budget, more) + [""]
        else:
            body += ["#### ▼ Regressions (0)", "", "No case got worse on score, latency or cost.", ""]
        body += [f"Cases: {_counts(comp)}.", ""]
    shown = {c.case for c in bad}
    sections: list[tuple[str, list[str]]] = []
    for klass in ("tradeoff", "improvement", "replay_miss", "unscored", "tie"):
        rows = [c for c in comp.select("regressions") if c.klass == klass and c.case not in shown]
        if rows:
            sections.append((f"{rows[0].symbol} {LABELS[klass]}s ({len(rows)})" if klass not in ("replay_miss", "unscored")
                             else f"{rows[0].symbol} {LABELS[klass]} ({len(rows)})", ["TABLE", *[c.case for c in rows]]))  # fmt: skip
    if comp.coverage.not_run and comp.coverage.started:
        sections.append((f"· Groups not run ({len(comp.coverage.not_run)})", _groups_not_run(comp, t)))
    if comp.slices:
        sections.append((f"By tag ({len(comp.slices)})", _slices(comp, t)))
    if comp.error_rows:
        sections.append((f"Errors ({comp.error_brief})", _errors(comp, t)))
    if comp.checks:
        sections.append((f"Checks ({len(comp.checks)}, {comp.checks_phrase})", _checks(comp, t)))
    if comp.models:
        sections.append((f"Models in this change ({len(comp.models)})", _models(comp, t)))
    sections.append(("What changed", _change(comp, t)))
    if comp.timing:
        sections.append(("Time", [f"- {t(x, 300)}" for x in comp.timing]))
    by_id = {c.case: c for c in comp.cases}
    for i, (title, lines) in enumerate(sections):
        left = limit - _len(body) - sum(length(x) + 1 for x in footer) - 200 * (len(sections) - i - 1)
        if lines and lines[0] == "TABLE":
            rows = [_case_cells(by_id[cid], comp, t) for cid in lines[1:]]
            lines = _table(_case_head(comp), rows, max(0, left - 200), more)
        block = _details(title, lines)
        if _len(body) + _len(block) > limit - sum(length(x) + 1 for x in footer) - 200 * (
            len(sections) - i - 1
        ):
            block = _details(
                title, [f"_Left out to fit GitHub's comment limit: see {report_name} and gate.json._"]
            )
        body += block
    body += footer
    text = "\n".join(body) + "\n"
    if length(text) > limit:  # a last resort the budgets above should never reach
        text = (
            "\n".join([*head[:6], f"_The full comparison is in {report_name}; it did not fit in a comment._"])
            + "\n"
        )
    return text


def _len(lines: list[str]) -> int:
    return sum(length(x) + 1 for x in lines)


def report(comp: Comparison, *, scrub: Scrub | None = None, sort: str = "regressions") -> str:
    """report.md: everything the comment has, unfolded and uncut, ids and numbers only."""
    t = Text(scrub)
    out = [f"# fiden gate: {t(comp.project, 80)}" + (f" · component {t(comp.component, 60)}" if comp.component else ""),
           "", f"{ICON.get(comp.verdict, '')} **{verdict_text(comp, t)}**: {why(comp)}", ""]  # fmt: skip
    p = comp.primary
    if p is not None and p.n:
        out += [f"Test {t(comp.measure, 40)} {fmt.score(p.baseline, comp.top)} → {fmt.score(p.candidate, comp.top)}: "
                f"{comp.score_line()}.", ""]  # fmt: skip
    out += stats_table(comp, t) + [""]
    out += callouts(comp, t)
    for w in comp.warnings:
        out += [f"> ⚠️ {t(w, 600)}", ""]
    if comp.cases:
        out += ["## Cases", "", f"{_counts(comp)}. Sorted by {sort}.", ""]
        rows = comp.select(sort)
        out += _table(_case_head(comp), [_case_cells(c, comp, t) for c in rows], 10**9, "") + [""]
        th = comp.thresholds
        out += [f"▲ better, ▼ worse, whichever way the number moved (lower latency and cost are better). A case is better or worse on score by any difference (the mean over its trials), on latency "
                f"past ±{th.latency_rel:.0%} and {fmt.seconds(th.latency_abs_s)}, on cost past ±{th.cost_rel:.0%}. "
                "Regression: the score dropped; Improvement: the score rose; Tradeoff: the same score at a different latency or cost; Tie: no difference. The intervals are over case groups, the unit the gate resamples.", ""]  # fmt: skip
    if comp.groups and any(len(g.cases) > 1 for g in comp.groups):
        out += [
            "## Groups",
            "",
            "| group | cases | base | this change | Δ | |",
            "|---|---:|---:|---:|---:|---|",
        ]
        for g in comp.groups:
            out.append(f"| {t(g.group, 80)} | {len(g.cases)} | {fmt.score(g.baseline, comp.top)} | "
                       f"{fmt.score(g.candidate, comp.top)} | {fmt.score_delta(g.delta, comp.top)} | {g.direction} |")  # fmt: skip
        out.append("")
    if comp.coverage.not_run and comp.coverage.started:
        out += [f"## Groups not run ({len(comp.coverage.not_run)})", "", *_groups_not_run(comp, t, 10**6), ""]
    if comp.slices:
        out += ["## By tag", "", *_slices(comp, t), ""]
    if comp.error_rows:
        out += ["## Errors", "", f"Where failures came from, {comp.error_scope}: {comp.error_brief}. Infra runs were "
                "not run and are left out of the scores.", "", *_errors(comp, t), ""]  # fmt: skip
    if comp.checks:
        out += ["## Checks", "", *_checks(comp, t), ""]
    if comp.models:
        out += ["## Models in this change", "", *_models(comp, t), ""]
    out += ["## What changed", "", *_change(comp, t), ""]
    if comp.design:
        out += ["## Design", "", *[f"- {t(x, 2000)}" for x in comp.design], ""]
    if comp.timing:
        out += ["## Time", "", *[f"- {t(x, 400)}" for x in comp.timing], ""]
    if comp.fingerprint:
        test = (
            "stratified permutation test"
            if comp.perm is not None or comp.design_name == "paired-v2"
            else "sign test"
        )
        harm = (f" (worse at {comp.perm.harm_level:.3g})"
                if comp.perm is not None and abs(comp.perm.harm_level - comp.alpha) > 1e-12 else "")  # fmt: skip
        out += [f"Test fingerprint `{t(comp.fingerprint, 40)}` · {comp.confidence:.0%} confidence · {test} at "
                f"alpha {comp.alpha:.3g}{harm}"]  # fmt: skip
    return "\n".join(out).rstrip() + "\n"
