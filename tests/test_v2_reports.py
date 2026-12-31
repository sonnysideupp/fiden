"""paired-v2's own statistic, end to end: its harm rule (the permutation test mirrored), the reports'
headlines, score card and footer, the gate's "what would settle it" and `fiden power` quoting one plan,
the design's budget and trials, and the report nits a second production audit found (latency marked
worse below the threshold it states, number formatting, repeated power lines, the HTML layout)."""

from __future__ import annotations

import dataclasses
import random
import re
from pathlib import Path

import pytest

import fiden as fd
from fiden.compare import build, fmt
from fiden.compare.html import render, rich
from fiden.compare.markdown import report
from fiden.compare.text import render as text_render
from fiden.evals.design import PairedV2, allocate, design_lines
from fiden.evals.gate import GatePolicy, detectable_gain, gate
from fiden.evals.paired import group_nulls, relabel_test
from fiden.evals.runner import RunResult
from fiden.tracing.span import Trace

CSS = Path(__file__).resolve().parents[1] / "src" / "fiden" / "compare" / "assets" / "report.css"


def _runs(trials: dict[str, list[float]], tag: str) -> RunResult:
    traces = [Trace(f"{tag}-{cid}-{k}", "run", case_id=cid, outcome={"score": v, "passed": v >= 1.0},
                    meta={"trial": k})
              for cid, vs in trials.items() for k, v in enumerate(vs)]  # fmt: skip
    return RunResult({}, traces)


def _cases(n: int):
    return [fd.Case(f"c{i}", {"i": i}) for i in range(n)]


def _v2_gate(base: dict, cand: dict, n: int, **design):
    cases = _cases(n)
    paired = {
        "design": PairedV2(draws=4000, **design),
        "plan": {"name": "paired-v2"},
        "tags": {},
        "sequential": None,
    }
    return gate(_runs(base, "b"), _runs(cand, "c"), cases, paired=paired)


# -- S2: the harm rule under paired-v2 is its permutation test, mirrored ------------------------------------
def test_p_worse_is_the_mirrored_test_the_upper_bound_inverts():
    rng = random.Random(7)
    for _ in range(40):
        n = rng.randint(3, 25)
        base = {f"c{i}": [float(rng.random() < 0.6) for _ in range(2)] for i in range(n)}
        cand = {
            f"c{i}": [float(rng.random() < rng.choice((0.2, 0.5, 0.8))) for _ in range(2)] for i in range(n)
        }
        nulls = group_nulls(base, cand, {c: c for c in base}, 2000, 0)
        t = relabel_test([nulls[g] for g in sorted(nulls)])
        assert (t.p_worse <= t.alpha + 1e-12) == (t.high < 0), (t.p_worse, t.high)
        # the harm rule is that test at half of alpha by default, or at the level set
        assert t.shows_worse == (t.p_worse <= t.alpha / 2 + 1e-12) and t.harm_level == t.alpha / 2
        assert dataclasses.replace(t, harm_alpha=t.alpha).shows_worse == (t.high < 0)
        assert t.to_dict()["p_worse"] == t.p_worse and t.to_dict()["harm_alpha"] == t.alpha / 2


def test_a_paired_v2_gate_rejects_on_its_permutation_test_and_says_so():
    n = 30
    base = {f"c{i}": [1.0, 1.0] for i in range(n)}
    cand = {f"c{i}": ([0.0, 0.0] if i < 12 else [1.0, 1.0]) for i in range(n)}
    r = _v2_gate(base, cand, n)
    assert r.verdict == "REJECTED" and r.harm
    # its own statistic, not paired-v1's bootstrap CI and sign test ("reported, not decided on")
    assert "stratified permutation p=" in r.harm[0] and "(<= 0.025, the harm level)" in r.harm[0]
    assert "sign-test" not in r.harm[0] and "CI upper bound" not in r.harm[0]


def test_paired_v2_shows_harm_at_half_of_alpha_unless_harm_alpha_says_otherwise():
    """A candidate whose mirrored p is 0.03: worse at alpha 0.05, not at the default harm level 0.025.
    A false "worse" kills a change that may be fine; INCONCLUSIVE already fails a CI gate."""
    n = 40  # the last 10 fail on both sides: room for a gain, so the gate could have accepted
    base = {f"c{i}": [float(i < 30)] * 2 for i in range(n)}
    cand = {f"c{i}": ([0.0, 1.0] if i < 5 else [float(i < 30)] * 2) for i in range(n)}
    r = _v2_gate(base, cand, n)
    assert 0.025 < r.design["statistics"]["test"]["p_worse"] <= 0.05
    assert r.verdict == "INCONCLUSIVE" and not r.harm
    assert (
        "that it is worse is above the harm level 0.025 that REJECTED needs"
        in r.to_dict()["inconclusive"]["why"]
    )
    loose = _v2_gate(base, cand, n, harm_alpha=0.05)
    assert loose.verdict == "REJECTED" and "(<= 0.05, the harm level)" in loose.harm[0]
    with pytest.raises(ValueError, match="harm_alpha"):
        PairedV2(harm_alpha=1.5)
    assert PairedV2.from_dict({"harm_alpha": 0.01}).harm_level(0.05) == 0.01


def test_a_paired_v2_gate_shown_neither_way_is_not_rejected_by_paired_v1_s_rule():
    n = 30
    base = {f"c{i}": [1.0, 0.0] for i in range(n)}
    cand = {f"c{i}": ([0.0, 0.0] if i < 3 else [1.0, 0.0]) for i in range(n)}
    r = _v2_gate(base, cand, n)
    assert not r.harm and r.verdict == "INCONCLUSIVE"
    why = r.to_dict()["inconclusive"]["why"]
    # the undecided head quotes the bounds the design decided on, and the plan `fiden power --plan` makes
    assert "one-sided 95% bounds" in why and "a gate on these 30 test groups detects a gain" in why


def test_the_gate_and_fiden_power_quote_one_detectable_gain():
    from fiden.evals.plan import Rule, _mde_fix, profile

    groups = {f"c{i}": f"c{i}" for i in range(47)}
    scores = {c: float(i % 3 != 0) for i, c in enumerate(groups)}
    d = detectable_gain(scores, {}, groups, GatePolicy(), (0.0, 1.0), "paired-v2", 1)
    prof = profile(scores, groups, 1)
    fix = _mde_fix(Rule.of(GatePolicy(), Rule.for_design(GatePolicy(), "paired-v2").kind), prof, 47, 0.8)
    assert d is not None and abs(d["steady"] - fix * prof.headroom()) < 1e-12
    assert not d["measured"] and d["flaky"] is not None and f"+{d['steady'] * 100:.1f} points" in d["line"]


# -- S1: reports headline the design's statistic ---------------------------------------------------------
def _v2_payload(verdict: str, harm: list[str], improved: bool, mean: float, low: float, high: float,
                p: float, p_worse: float) -> dict:  # fmt: skip
    test = {"test": "stratified permutation", "groups": 47, "mean": mean, "p": p, "ci_low": low, "ci_high": high,
            "alpha": 0.05, "p_worse": p_worse, "draws": 20000, "seed": 0}  # fmt: skip
    primary = {"n": 47, "baseline": 0.70, "candidate": 0.70 + mean, "delta": mean, "ci_low": mean - 0.15,
               "ci_high": mean + 0.15, "wins": 1, "losses": 23, "p_value": 1.0, "p_better": 1.0}  # fmt: skip
    return {"accepted": verdict == "ACCEPTED", "verdict": verdict, "primary": primary, "guards": {}, "harm": harm,
            "checks": [{"name": "test improvement", "passed": improved, "detail": "Δ"}], "cases": [],
            "design": {"name": "paired-v2", "statistics": {"test": test}}, "fingerprint": "fp"}  # fmt: skip


def test_a_report_judges_a_worse_p_at_the_harm_level_and_says_so():
    """p=0.032 that it is worse: below alpha, above the harm level. The card and footers must not read
    "p=0.032 at α = 0.05" beside "not shown better or worse"."""
    gate = _v2_payload("INCONCLUSIVE", [], False, -0.062, -0.108, -0.023, 1.0, 0.032)
    gate["design"]["statistics"]["test"]["harm_alpha"] = 0.025
    comp = build(gate, {"fingerprint": "fp"})
    assert comp.score_state() == ("muted", "not shown better or worse")
    page = render(comp)
    assert "p=0.032</span> at α = 0.025" in page and "at α = 0.05 (worse at 0.025)" in page
    assert "alpha 0.05 (worse at 0.025)" in report(comp)


def test_a_rejected_paired_v2_report_shows_the_permutation_test_and_a_shown_worse_card():
    harm = ["worse on the test split: Δ -0.468 over 47 groups; stratified permutation p<0.0001 that it is worse "
            "(<= 0.025, the harm level); 23 worse / 1 better"]  # fmt: skip
    gate = _v2_payload("REJECTED", harm, False, -0.468, -0.600, -0.333, 1.0, 1.49e-06)
    gate["checks"][0]["detail"] = "Δ -0.468 over 47 groups ... (reported, not decided on)"
    comp = build(gate, {"fingerprint": "fp"})
    assert comp.score_state() == ("bad", "✗ shown worse")
    line = comp.score_line()
    assert "[-60.0, -33.3] one-sided 95% bounds" in line and "permutation p<0.0001 (one-sided, worse)" in line
    assert "sign test" not in line
    page = render(comp)
    assert "✗ shown worse" in page and "not significant" not in page
    assert "stratified permutation test at α = 0.05" in page and "sign test at α" not in page
    assert "sign test" not in text_render(comp).split("CASE")[0]
    md = report(comp)
    assert "one-sided p" in md and "sign test (one-sided)" not in md
    # the harm line says it; the failed improvement test would only restate it the other way
    assert comp.why == harm


def test_paired_v2_card_states_follow_the_verdict_s_rules():
    accepted = build(_v2_payload("ACCEPTED", [], True, 0.17, 0.08, 0.26, 0.004, 1.0), {})
    assert accepted.score_state() == ("good", "✓ shown better")
    assert "permutation p=0.004 (one-sided, better)" in accepted.score_line()
    neither = build(_v2_payload("INCONCLUSIVE", [], False, 0.04, -0.05, 0.14, 0.37, 0.8), {})
    assert neither.score_state() == ("muted", "not shown better or worse")


def test_paired_v1_reports_are_unchanged():
    gate = _v2_payload("ACCEPTED", [], True, 0.17, 0.08, 0.26, 0.004, 1.0)
    gate.pop("design")
    gate["primary"]["p_better"] = 0.01
    comp = build(gate, {"fingerprint": "fp"})
    assert comp.perm is None and comp.score_state() == ("good", "✓ significant")
    assert "95% CI, sign test p=0.010 (one-sided)" in comp.score_line()
    page = render(comp)
    assert "sign test (one-sided)" in page and "sign test at α = 0.05" in page


# -- nits ----------------------------------------------------------------------------------------------------
def _with_latency(base_s: float, delta_s: float, lo: float, hi: float) -> dict:
    gate = _v2_payload("ACCEPTED", [], True, 0.17, 0.08, 0.26, 0.004, 1.0)
    gate["costs"] = {"latency_s": {"n": 47, "baseline": base_s, "candidate": base_s + delta_s, "delta": delta_s,
                                   "ci_low": lo, "ci_high": hi, "wins": 0, "losses": 0}}  # fmt: skip
    return gate


def test_latency_is_not_marked_worse_below_the_threshold_the_legend_states():
    tiny = build(_with_latency(0.00002, 0.00001, 0.000005, 0.000015), {})  # +0.01 ms, CI excludes 0
    assert tiny.cost_state(tiny.costs[0]) == (0, "under ±25% and 50 ms")
    assert "▼ higher" not in text_render(tiny) and "▼ higher" not in render(tiny)
    slow = build(_with_latency(1.0, 0.5, 0.4, 0.6), {})  # +500 ms on 1 s: past both
    assert slow.cost_state(slow.costs[0]) == (1, "▼ higher, CI excludes 0")


def test_a_latency_line_shares_its_digits_and_a_column_never_mixes_0_ms_with_0_00_ms():
    d = fmt.seconds_digits(0.000046, 0.000094, 0.000048)
    assert [fmt.seconds(x, digits=d) for x in (0.000046, 0.000094)] == ["0.046 ms", "0.094 ms"]
    assert fmt.seconds(0.000048, sign=True, digits=d) == "+0.048 ms"
    col = fmt.seconds_digits(0.0, 0.00001, -0.00003)
    assert {fmt.seconds(x, digits=col).split(".")[-1] for x in (0.0, 0.00001)} == {"000 ms", "010 ms"}
    assert fmt.seconds(0.0) == "0 ms" and fmt.seconds(0.23) == "230 ms"


def test_error_brief_counts_classes_not_kinds():
    side = {"classes": {"quality": 3}, "kinds": {"quality": {"failed": 3}}}
    comp = build(_v2_payload("ACCEPTED", [], True, 0.1, 0.0, 0.2, 0.01, 1.0) | {"errors": {
        "base": side, "candidate": {"classes": {"quality": 1}, "kinds": {"quality": {"failed": 1}}}}}, {})  # fmt: skip
    assert len(comp.error_rows) == 1 and comp.error_brief == "1 class"  # was "1 kinds"


def test_the_design_says_its_budget_and_trials_and_names_its_classes():
    cases = [fd.Case(f"c{i}", {"i": i}) for i in range(13)]
    alloc = allocate(cases, {}, {}, PairedV2(), trials=1)
    assert alloc.budget_text == "26 (the default: 13 cases x 1 trial x 2 arms)"
    assert alloc.summary().startswith("13 cases, all unclassified (no stored base run to say how flaky)")
    assert "(1 trial each)" in alloc.summary() and "unknown)" not in alloc.summary()
    assert alloc.notes[-1].startswith("the plan's 52 runs cut to the budget of 26 (the default")
    lines = design_lines({"name": "paired-v2", "settings": PairedV2().to_dict(), "allocation": alloc.to_dict(),
                          "base": {"stored": 0, "fresh": 13, "reused": 13, "compared": 13, "pooled": False,
                                   "sentinels": 0}})  # fmt: skip
    assert any("budget 26 (the default" in x and "budget None" not in x for x in lines)
    assert any("looks 3 (--sequential stages)" in x for x in lines)
    assert (
        "base: 0 stored + 0 fresh + 13 reused from the cache runs, 13 compared (not pooled; 0 sentinels)"
        in lines
    )
    assert allocate([], {}, {}, PairedV2()).summary() == "no test case to plan runs for"


def test_power_says_a_number_once_when_flakiness_would_not_move_it():
    from fiden.evals.plan import make_plan, profile

    groups = {f"c{i}": f"c{i}" for i in range(13)}
    plan = make_plan(profile(dict.fromkeys(groups, 0.0), groups, 1), GatePolicy())
    text = "\n".join(plan.summary())
    assert "steady cases or as flaky as a real agent's" in text
    assert not re.search(r"\+(\d+\.\d) points.*if the cases are steady, \+\1 if", text)
    assert "nothing to add" in text and "new targeted cases" not in text
    assert "power now: 87% on 13 groups;" in text


# -- HTML layout -----------------------------------------------------------------------------------------------
def test_commands_in_notes_are_code_and_never_break_inside_a_flag():
    html = rich(
        "next: add test cases: fiden tests generate --to-power --gate DIR), then fiden gate --continue DIR"
    )
    assert (
        '<code class="cmd">fiden tests generate <span class="nw">--to-power</span> <span class="nw">--gate</span> DIR</code>'
        in html
    )
    assert '<code class="cmd">fiden gate <span class="nw">--continue</span> DIR</code>' in html
    assert (
        rich("fiden power --plan reads it")
        == '<code class="cmd">fiden power <span class="nw">--plan</span></code> reads it'
    )
    assert rich("a <b> & --max-runs 3") == 'a &lt;b&gt; &amp; <code class="cmd nw">--max-runs</code> 3'


def test_the_stylesheet_aligns_numeric_headers_change_values_and_clips_scrolled_tables():
    css = CSS.read_text()
    # a right-aligned header's sort mark sits before its label: the label ends where the numbers do
    assert ".cases th.r .sort { flex-direction: row-reverse; }" in css
    # an absolutely placed screen-reader label in a scrolled table must not widen the page (500 px: +16 px)
    assert ".table-wrap, .scroll-x { position: relative; }" in css
    # a setting's value starts where its column label does, level with the setting's name
    assert ".plain.change pre.text { padding: 0; border: 0;" in css
