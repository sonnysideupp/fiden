"""The gate's comparison report (fiden.compare): the model, its terminal, markdown, comment and HTML
renderers, sorting and filtering, escaping, the comment's size cap, and early-stopped and inconclusive
gates."""

from __future__ import annotations

import json
import random
import re
import shutil
import subprocess
from pathlib import Path

import pytest

from fiden.compare import Thresholds, build, filter_cases, load, sort_cases
from fiden.compare import fmt as F
from fiden.compare.html import CONTRAST, THEMES, render, script_json
from fiden.compare.markdown import comment, length, report
from fiden.compare.text import render as text_render

JS = Path(__file__).resolve().parents[1] / "src" / "fiden" / "compare" / "assets" / "report.js"


# -- fixtures ---------------------------------------------------------------------------------------
def row(case, score, trial=0, latency=1.0, tokens=100.0, misses=0, hits=0, output="answer", unscored=False):
    return {
        "trace": f"{case}-{trial}-{score}", "case": case, "trial": trial, "score": score, "passed": score >= 1,
        "unscored": unscored, "detail": "why", "error": None, "start": 10.0, "end": 10.0 + latency,
        "latency_s": latency, "llm_calls": 2.0, "tokens": tokens, "usd": None,
        "replay": {"hits": hits, "misses": misses}, "tags": [], "spans": [], "input": '{"q": 1}',
        "output": json.dumps(output),
    }  # fmt: skip


def paired(n=4, delta=0.5, lo=0.25, hi=0.75, wins=3, losses=0, p=0.125, base=0.25):
    return {"n": n, "baseline": base, "candidate": base + delta, "delta": delta, "ci_low": lo, "ci_high": hi,
            "wins": wins, "losses": losses, "p_value": 2 * p, "p_better": p}  # fmt: skip


def gate_of(cases, verdict="ACCEPTED", **kw):
    return {"accepted": verdict == "ACCEPTED", "verdict": verdict, "primary": paired(), "guards": {},
            "checks": [{"name": "test improvement", "passed": verdict == "ACCEPTED", "detail": "Δ +0.500"}],
            "cases": cases, **kw}  # fmt: skip


def scenario():
    """Six cases, two trials each, one of every class the score, latency and cost can give."""
    base = {
        "up": [1.0, 0.0], "down": [1.0, 1.0], "slow": [1.0, 1.0], "trade": [0.0, 0.0],
        "same": [1.0, 0.0], "live": [0.0, 0.0],
    }  # fmt: skip
    cand = {
        "up": ([1.0, 1.0], 1.0, 100), "down": ([0.0, 1.0], 1.0, 100), "slow": ([1.0, 1.0], 3.0, 100),
        "trade": ([1.0, 1.0], 1.0, 500), "same": ([1.0, 0.0], 1.1, 105), "live": ([1.0, 1.0], 1.0, 100),
    }  # fmt: skip
    runs = {"baseline": [], "candidate": []}
    for cid, scores in base.items():
        runs["baseline"] += [row(cid, s, k, misses=0, hits=2) for k, s in enumerate(scores)]
    for cid, (scores, lat, tok) in cand.items():
        runs["candidate"] += [row(cid, s, k, latency=lat, tokens=tok, misses=1 if cid == "live" else 0, hits=2)
                              for k, s in enumerate(scores)]  # fmt: skip
    record = {"project": "toy", "confidence": 0.95, "runs": runs, "change": {"prompt": "new"},
              "base_values": {"prompt": "old"}, "fingerprint": "abc123"}  # fmt: skip
    gate = gate_of([{"case": c, "group": c} for c in base])
    return gate, record


# -- the model -------------------------------------------------------------------------------------
def test_each_case_is_classed_by_its_score_first_then_latency_and_cost():
    comp = build(*scenario())
    by = {c.case: c for c in comp.cases}
    assert by["up"].klass == "improvement" and by["up"].score_delta == 0.5
    assert (by["up"].base.passed, by["up"].base.scored, by["up"].candidate.passed) == (1, 2, 2)
    assert by["down"].klass == "regression" and by["down"].dims["score"] == -1
    # the same score, slower (1 s -> 3 s): a tradeoff, never counted as a regression
    assert by["slow"].klass == "tradeoff" and by["slow"].worse_on == ["latency"]
    # a better score at a higher cost: the score decides
    assert (
        by["trade"].klass == "improvement"
        and by["trade"].better_on == ["score"]
        and by["trade"].worse_on == ["cost"]
    )
    assert by["same"].klass == "tie"  # +10% latency, +5% tokens: under the thresholds
    assert by["live"].klass == "replay_miss" and by["live"].replay_misses == 2
    assert comp.cost_unit == "tokens" and comp.measure == "pass rate"
    assert comp.counts_phrase() == "1 regression · 1 tradeoff · 1 replay miss · 2 improvements · 1 tie"
    strict = build(*scenario(), thresholds=Thresholds(latency_rel=0.05, cost_rel=0.01))
    assert {c.case: c.klass for c in strict.cases}["same"] == "tradeoff"


def test_not_run_and_unscored_cases_are_their_own_classes():
    gate, record = scenario()
    record["runs"]["candidate"] = [r for r in record["runs"]["candidate"] if r["case"] != "up"]
    for r in record["runs"]["baseline"]:
        if r["case"] == "same":
            r["unscored"] = True
    by = {c.case: c for c in build(gate, record).cases}
    assert by["up"].klass == "not_run" and not by["up"].ran
    assert by["same"].klass == "unscored"


def test_the_model_is_deterministic_and_plain_data():
    gate, record = scenario()
    first = build(gate, record).to_dict()
    shuffled = json.loads(json.dumps(record))
    for side in shuffled["runs"].values():
        random.Random(3).shuffle(side)
    assert build(gate, shuffled).to_dict() == first
    assert json.loads(json.dumps(first)) == first  # every field is JSON


def test_the_aggregate_keeps_the_gates_interval_and_sign_test():
    gate, record = scenario()
    gate["primary"] = paired(37, 0.311, 0.182, 0.440, 23, 2, 0.0002)
    comp = build(gate, record)
    assert comp.score_line() == (
        "+31.1 pts [18.2, 44.0] 95% CI, sign test p=0.0002 (one-sided), 23 better / 2 worse of 37 groups"
    )
    assert comp.primary.ties == 12


def test_groups_and_tag_slices_use_the_gates_statistics():
    gate, record = scenario()
    for r in record["runs"]["baseline"] + record["runs"]["candidate"]:
        r["tags"] = ["easy"] if r["case"] in ("up", "down", "same") else ["hard"]
    comp = build(gate, record)
    tags = {s.tag: s for s in comp.slices}
    assert set(tags) == {"easy", "hard"} and tags["easy"].groups == 3
    easy = tags["easy"].paired
    assert easy.wins == 1 and easy.losses == 1 and easy.ci_low <= easy.delta <= easy.ci_high
    assert {g.group: g.direction for g in comp.groups}["down"] == "worse"


def test_guards_costs_and_checks_are_carried():
    gate, record = scenario()
    gate["guards"] = {"e2e": paired(10, -0.01, -0.05, 0.02, 1, 2, 0.9)}
    gate["checks"].append({"name": "guard: e2e", "passed": True, "detail": "Δ -0.010"})
    gate["costs"] = {
        "latency_s": paired(6, -4.0, -5.0, -3.0, 5, 0, 0.03, base=10.0)
    }  # -40%: past ±25% and 50 ms
    comp = build(gate, record, component="router")
    assert comp.guards[0].name == "e2e" and comp.guards[0].passed is True
    assert comp.costs[0].unit == "s" and comp.costs[0].paired.excludes_zero == -1
    out = text_render(comp, width=120)
    assert (
        "guard e2e" in out and "PASS" in out and "▲ lower, CI excludes 0" in out and "component router" in out
    )


# -- sorting and filtering ----------------------------------------------------------------------------
def test_sorting_and_filtering():
    comp = build(*scenario())
    order = [c.case for c in comp.select("regressions")]
    assert order[0] == "down" and order[1] == "slow"  # the score drop first, then the tradeoff
    assert [c.case for c in sort_cases(comp.cases, "case")] == ["down", "live", "same", "slow", "trade", "up"]
    assert [c.case for c in sort_cases(comp.cases, "delta")][:3] == ["live", "trade", "down"]
    assert [c.case for c in filter_cases(comp.cases, "regressions")] == ["down"]
    assert [c.case for c in comp.select("case", "tradeoffs")] == ["slow"]
    assert [c.case for c in comp.select("case", "improvements")] == ["trade", "up"]
    with pytest.raises(ValueError):
        comp.select("worst")
    with pytest.raises(ValueError):
        comp.select("case", "ties")


def test_natural_case_order():
    gate = gate_of([{"case": f"c{i}", "group": f"c{i}", "base": 0.0, "candidate": 1.0} for i in (10, 2, 1)])
    assert [c.case for c in build(gate).select("case")] == ["c1", "c2", "c10"]
    # a digit that is not a decimal one (a superscript) sorts as text instead of crashing every renderer
    odd = gate_of([{"case": c, "group": c, "base": 1.0, "candidate": 0.0} for c in ("5²", "²", "c1")])
    assert [c.case for c in build(odd).select("case")] == ["5²", "c1", "²"] and report(build(odd))


# -- early stopping and missing verdicts ------------------------------------------------------------
def early_gate():
    cases = [{"case": c, "group": c} for c in ("a", "b", "c", "d")]
    gate = gate_of(cases, primary=paired(2, 1.0, 1.0, 1.0, 2, 0, 0.25))
    gate["early_stop"] = {"mode": "exact", "total_groups": 4, "groups_run": 2, "decision": "accept",
                          "order": ["b", "d", "a", "c"], "reason": "they pass even if every remaining group scored zero"}  # fmt: skip
    runs = {"baseline": [row(c, 0.0) for c in "abcd"], "candidate": [row(c, 1.0) for c in "bd"]}
    return gate, {"project": "toy", "runs": runs}


def test_an_early_stopped_gate_says_which_groups_ran_and_what_the_interval_covers():
    comp = build(*early_gate())
    cov = comp.coverage
    assert cov.stopped and cov.ran == ["b", "d"] and cov.not_run == ["a", "c"]
    assert {c.case: c.klass for c in comp.cases} == {
        "a": "not_run",
        "b": "improvement",
        "c": "not_run",
        "d": "improvement",
    }
    say = "Δ, CI and sign test cover only the 2 of 4 test groups the candidate ran; the other 2 were not run"
    assert cov.sentence() == say
    assert say in text_render(comp, width=200)
    assert say in report(comp)
    md = comment(comp)
    assert (
        "**Stopped early** (exact)" in md
        and "Groups not run (2)" in md
        and "so the verdict is the one the full gate" in md
    )
    page = render(comp)
    assert "Stopped early (exact)." in page and "Early stop: 2 of 4" in page and "Not run (2): a, c" in page


def test_an_old_gate_json_without_the_order_still_knows_what_ran():
    gate, record = early_gate()
    del gate["early_stop"]["order"]
    assert build(gate, record).coverage.not_run == ["a", "c"]


def test_an_inconclusive_gate_says_why():
    gate, record = scenario()
    gate.update(verdict="INCONCLUSIVE", accepted=False, reason="replay fidelity: candidate 40% ran live")
    gate["checks"] = [{"name": "replay fidelity", "passed": False, "detail": "candidate 40% ran live"}]
    comp = build(gate, record)
    assert comp.why[0] == "replay fidelity: candidate 40% ran live"
    assert (
        "why" in text_render(comp)
        and "Why there is no verdict" in comment(comp)
        and "Why there is no verdict" in render(comp)
    )


def test_a_gate_that_never_ran_the_candidate():
    gate = {"accepted": False, "verdict": "INSUFFICIENT_EVIDENCE",
            "power": {"summary": "at most 2 of 10 test groups can improve; 5 are needed"}}  # fmt: skip
    record = {"project": "toy", "headline": "no change could be accepted; the candidate was not run",
              "runs": {"baseline": [row("a", 1.0), row("b", 0.0)]}}  # fmt: skip
    comp = build(gate, record)
    assert not comp.coverage.started and comp.primary is None
    assert comp.why[0].startswith("at most 2 of 10")
    assert {c.klass for c in comp.cases} == {"not_run"}
    assert "the candidate was not run" in comment(comp) and "The candidate was not run." in render(comp)
    assert "INSUFFICIENT_EVIDENCE" in text_render(comp)


# -- the renderers ------------------------------------------------------------------------------------
def test_terminal_table():
    comp = build(*scenario())
    out = text_render(comp, width=100, limit=3, more_hint="fiden compare g")
    lines = out.splitlines()
    assert lines[0] == "✓ ACCEPTED  toy"
    head = next(i for i, x in enumerate(lines) if x.strip().startswith("CASE"))
    assert lines[head].split() == [
        "CASE",
        "BASE",
        "CAND",
        "Δ",
        "SCORE",
        "Δ",
        "LATENCY",
        "Δ",
        "TOKENS",
        "LIVE",
        "CLASS",
    ]
    assert lines[head + 1].split()[:3] == ["down", "2/2", "1/2"] and "▼ -50.0 pts" in lines[head + 1]
    assert "… 3 more (fiden compare g)" in out and "\x1b[" not in out
    assert "\x1b[31m" in text_render(comp, color=True)
    assert "  no improvements" not in text_render(comp, only="improvements")


@pytest.mark.parametrize("columns", ["1", "40", "80", "0", "x", ""])
def test_the_terminal_table_fits_any_terminal(monkeypatch, columns):
    """However narrow (or nonsensical) COLUMNS is, the output keeps its layout: never under 80
    columns, every summary and footer line wrapped to the width, nothing lost."""
    from fiden.compare.text import MIN_WIDTH, terminal_width

    monkeypatch.setenv("COLUMNS", columns)
    gate, record = scenario()
    width = terminal_width()
    text = text_render(build(gate, record))
    assert width >= MIN_WIDTH and all(len(line) <= width for line in text.splitlines())
    assert "that ran live" in text and "Regression" in text
    assert text_render(build(gate, record), width=200) == text_render(build(gate, record), width=200)


def test_report_md_snapshot():
    md = report(build(*scenario()))
    assert md.splitlines()[:3] == [
        "# fiden gate: toy",
        "",
        "✅ **ACCEPTED**: better on held-out test cases, with no guard regressions.",
    ]
    table = [x for x in md.splitlines() if x.startswith("| ")]
    assert table[1] == "| test pass rate | 25.0% | 75.0% | **+50.0 pts** [25.0, 75.0] | p=0.12 | 3 / 0 of 4 |"
    assert "| case | base | this change | Δ score | Δ latency | Δ tokens | ran live | class |" in table
    assert "| down | 2/2 | 1/2 | ▼ -50.0 pts | 0 ms | 0 tok | – | ▼ Regression |" in table
    assert "| `prompt` | old | new |" in table
    assert "answer" not in md and '{"q": 1}' not in md  # ids and numbers only, never content


def test_comment_puts_regressions_first_and_folds_the_rest():
    md = comment(build(*scenario()))
    assert md.startswith("<!-- fiden-gate -->\n### ✅ fiden gate: accepted")
    assert md.index("#### ▼ Regressions (1)") < md.index("<details>")
    assert "<summary>▲ Improvements (2)</summary>" in md and "<summary>Checks (1, all passed)</summary>" in md
    assert md.count("<details>") == md.count("</details>")
    assert "answer" not in md


def test_comment_stays_under_githubs_limit():
    n = 4000
    cases = [{"case": f"case-{i:05d}-" + "x" * 60, "group": f"g{i}"} for i in range(n)]
    runs = {
        "baseline": [row(c["case"], 1.0) for c in cases],
        "candidate": [row(c["case"], 0.0) for c in cases],
    }
    comp = build(gate_of(cases, verdict="REJECTED"), {"project": "big", "runs": runs})
    md = comment(comp)
    assert length(md) <= 65_536 and md.count("<details>") == md.count("</details>")
    assert f"#### ▼ Regressions ({n})" in md and re.search(r"_… \d+ more rows in report.html_", md)
    assert length(comment(comp, limit=10_000)) <= 10_000


def test_everything_outside_is_escaped_and_emails_are_scrubbed():
    evil = "</script><script>alert(1)</script>"
    gate, record = scenario()
    for r in record["runs"]["candidate"]:
        if r["case"] == "down":
            r["output"] = json.dumps(evil + " <img src=x onerror=alert(2)>")
            r["detail"] = evil
    for side in record["runs"].values():
        for r in side:
            if r["case"] == "up":
                r["case"] = "<script>alert(3)</script> jane.doe@example.com"
    gate["checks"].append(
        {"name": "note", "passed": True, "detail": "mail ops@example.com @octocat <b>x</b>"}
    )
    comp = build(gate, record)
    page = render(comp)
    assert page.count("<script") == 2  # the data block and the page's own script
    assert "alert(1)" not in page.split('id="fiden-data">')[0]  # nothing before the data block runs it
    data = page.split('<script type="application/json" id="fiden-data">')[1].split("</script>")[0]
    assert "<" not in data and json.loads(data)["cases"]  # parses as JSON, holds no markup
    assert "&lt;script&gt;alert(3)&lt;/script&gt;" in page and "<img" not in page
    md = comment(comp)
    assert "<script" not in md and "&lt;script&gt;" in md and "<b>" not in md
    assert "example.com" not in md and "&lt;email_1&gt;" in md and "@octocat" not in md
    assert "example.com" not in report(comp)
    assert script_json({"x": "</script>&\u2028"}) == '{"x":"\\u003c/script\\u003e\\u0026\\u2028"}'


def test_the_code_change_table_is_scrubbed_before_it_is_escaped():
    """Escaping puts a zero-width space after `@`, so an email no longer matches the [privacy] filter
    after it: the code-change table (fiden gate --base/--head) is scrubbed first, like every field."""
    email, key = "jane.doe.private@customer-corp.example", "sk-live-ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"
    gate, record = scenario()
    gate["diff"] = {"base": {"ref": "main", "commit": "a" * 40}, "head": {"ref": "ops@example.com", "commit": "b" * 40},
                    "files": [{"status": "M", "path": "prompts/ana@example.com.txt"}], "models": [], "params": [],
                    "prompts": [{"where": "prompts.py:SYSTEM", "base": f"Escalate to {email} when asked.",
                                 "head": f"use key {key}"}]}  # fmt: skip
    for md in (comment(build(gate, record)), report(build(gate, record))):
        assert "customer-corp" not in md and "example.com" not in md and "sk-live" not in md
        assert re.search(r"Escalate to &lt;email_\d&gt; when asked\.", md)


def test_every_field_from_gate_json_is_escaped():
    """Fields a hand-edited gate.json can hold that are not case data: the early-stop mode, a cost
    metric's name, the verdict."""
    gate, record = early_gate()
    gate["early_stop"]["mode"] = "<img src=x onerror=alert(1)> @team"
    gate["costs"] = {"<b>usd</b> @team": paired()}
    gate["verdict"] = "<script>x</script>"
    comp = build(gate, record)
    for md in (comment(comp), report(comp)):
        assert "<img" not in md and "<b>" not in md and "<script" not in md and "@team" not in md


def test_html_is_self_contained_and_never_relies_on_color_alone():
    page = render(build(*scenario()))
    assert page.startswith("<!doctype html>") and "prefers-color-scheme: dark" in page
    assert not re.search(r"""(src|href)=["']?(https?:)?//""", page)  # no external asset
    assert "@import" not in page and "url(" not in page
    for mark in ("▼", "▲", "◆", "↯"):
        assert mark in page
    assert 'class="sr"> (worse' in page and 'class="sr"> (better' in page  # and words for screen readers
    assert (
        'aria-sort="none"' in page and 'aria-expanded="false"' in page and 'data-filter="regression"' in page
    )


def _luminance(hex_color: str) -> float:
    rgb = [int(hex_color[i : i + 2], 16) / 255 for i in (1, 3, 5)]
    lin = [c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4 for c in rgb]
    return 0.2126 * lin[0] + 0.7152 * lin[1] + 0.0722 * lin[2]


@pytest.mark.parametrize("theme", sorted(THEMES))
def test_colors_meet_wcag_aa(theme):
    t = THEMES[theme]
    for fg, bg, need in CONTRAST:
        a, b = sorted((_luminance(t[fg]), _luminance(t[bg])), reverse=True)
        assert (a + 0.05) / (b + 0.05) >= need, f"{theme}: {fg} on {bg}"


def test_number_formats():
    assert F.score_delta(0.311) == "+31.1 pts" and F.score_delta(-0.0001) == "0.0 pts"
    assert (
        F.interval(-0.05, 0.1) == "[-5.0, 10.0]"
        and F.interval(-0.05, 0.1, minus=F.MINUS) == "[\u22125.0, 10.0]"
    )
    assert [F.pvalue(p) for p in (0.41, 0.031, 0.0002, 0.00001)] == [
        "p=0.41",
        "p=0.031",
        "p=0.0002",
        "p<0.0001",
    ]
    assert F.seconds(0.23) == "230 ms" and F.seconds(-2.5, sign=True) == "-2.50 s"
    assert F.metric(-0.012, "usd", sign=True) == "-$0.0120" and F.metric(1234, "tokens") == "1,234 tok"


@pytest.mark.skipif(shutil.which("node") is None, reason="needs node to run the page's diff")
def test_the_pages_diff_rebuilds_both_texts():
    rng = random.Random(0)
    words = ["the", "agent", "said", "no", " ", "\n", ",", "é", "日本", "fail-open"]
    pairs = []
    for _ in range(60):
        a = "".join(rng.choice(words) + rng.choice([" ", ""]) for _ in range(rng.randrange(0, 40)))
        b = list(a)
        for _ in range(rng.randrange(0, 8)):
            if b:
                b[rng.randrange(len(b))] = rng.choice("xyz ")
        pairs.append([a, "".join(b) + rng.choice(["", "tail"])])
    script = (
        f"const d = require({json.dumps(str(JS))}); const pairs = {json.dumps(pairs)};"
        "for (const g of ['word', 'char']) for (const [a, b] of pairs) { const r = d.diff(a, b, g);"
        "  const A = r.ops.filter(o => o[0] <= 0).map(o => o[1]).join('');"
        "  const B = r.ops.filter(o => o[0] >= 0).map(o => o[1]).join('');"
        "  if (A !== a || B !== b) { console.log(JSON.stringify([g, a, b, r.ops])); process.exit(1); } }"
        "console.log(JSON.stringify(d.diff('the quick brown fox', 'the quick red fox', 'word').ops));"
    )
    out = subprocess.run(["node", "-e", script], capture_output=True, text=True, timeout=60)
    assert out.returncode == 0, out.stdout + out.stderr
    assert json.loads(out.stdout) == [[0, "the quick "], [-1, "brown"], [1, "red"], [0, " fox"]]


# -- end to end: fiden gate --out, then fiden compare ----------------------------------------------
def _project(tmp_path):
    (tmp_path / "cmp_proj.py").write_text(
        "import fiden as fd\n"
        "def build(config):\n"
        "    return lambda i, q: 'right' if config['good'] and i % 5 else ('right' if i % 3 == 0 else 'wrong')\n"
        "def project():\n"
        "    cases = [fd.Case(f'c{i}', {'i': i, 'q': f'question {i} on topic {i * 7}'}, 'right',\n"
        "                     tags=['odd' if i % 2 else 'even']) for i in range(30)]\n"
        "    return fd.Project('cmp', build, {'good': False}, cases, lambda c, o, t=None: o == c.expected,\n"
        "                      fd.SearchSpace([fd.Param('good', [False, True])]), fractions=(0.0, 0.0, 1.0),\n"
        "                      code_version='v1')\n"
    )
    (tmp_path / "cand.json").write_text('{"good": true}')


def test_gate_writes_the_reports_and_compare_reads_them_back(tmp_path, monkeypatch, capsys):
    from fiden import cli

    monkeypatch.chdir(tmp_path)
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.setenv("NO_COLOR", "1")
    _project(tmp_path)
    args = ["gate", "cmp_proj.py:project", "--candidate", "cand.json", "--quiet", "--out", "g", "--comment", "c.md",
            "--no-early-stop"]  # fmt: skip
    assert cli.main(args) == 0
    out = capsys.readouterr().out
    # paired-v2, the default: the headline is its permutation test's, the statistic it decided on
    assert "✓ ACCEPTED  cmp" in out and "permutation p<0.0001 (one-sided, better)" in out
    assert "sign test" not in out.split("✓ ACCEPTED")[1]
    for name in ("gate.json", "gate_run.json", "report.md", "report.html"):
        assert (tmp_path / "g" / name).is_file(), name
    page = (tmp_path / "g" / "report.html").read_text()
    assert '"expected":"right"' in page and "c10" in page  # content is in the local page
    md = (tmp_path / "c.md").read_text()
    assert md.startswith("<!-- fiden-gate -->") and "wrong" not in md

    assert cli.main(["compare", "g", "--sort", "case", "--only", "improvements"]) == 0
    better = capsys.readouterr().out
    rows = [x for x in better.splitlines() if re.match(r"\s+c\d+\s", x)]
    assert len(rows) == 16 and all("Improvement" in x for x in rows)
    assert cli.main(["compare", "g", "--only", "regressions"]) == 0
    assert "  no regressions" in capsys.readouterr().out
    assert [x.split()[0] for x in rows] == sorted((x.split()[0] for x in rows), key=lambda c: int(c[1:]))
    assert cli.main(["compare", "g", "--html", "again.html", "--md", "again.md"]) == 0
    capsys.readouterr()
    assert (tmp_path / "again.html").read_text() == page  # the saved gate renders the same page
    (tmp_path / "g" / "gate_run.json").unlink()  # gate.json alone: per case scores, no trials
    assert cli.main(["compare", "g"]) == 0
    assert "c10" in capsys.readouterr().out
    with pytest.raises(SystemExit):
        cli.main(["compare", "nowhere"])


def test_an_early_stopped_gate_end_to_end(tmp_path, monkeypatch, capsys):
    from fiden import cli

    monkeypatch.chdir(tmp_path)
    monkeypatch.syspath_prepend(str(tmp_path))
    _project(tmp_path)
    args = ["gate", "cmp_proj.py:project", "--candidate", "cand.json", "--quiet", "--out", "g"]
    assert cli.main([*args, "--design", "paired-v1"]) == 0  # the design that stops early
    capsys.readouterr()
    comp = load(tmp_path / "g")
    assert comp.coverage.stopped and comp.coverage.not_run
    assert len(comp.coverage.ran) == comp.primary.n
    assert sum(c.klass == "not_run" for c in comp.cases) == len(comp.coverage.not_run)
    rec = json.loads((tmp_path / "g" / "gate_run.json").read_text())
    first = rec["runs"]["candidate"][0]
    assert {"latency_s", "tokens", "llm_calls", "replay", "spans", "tags"} <= set(first)
    assert rec["cases"]["c1"] == {"group": "c1", "tags": ["odd"], "expected": '"right"'}


# -- the error classes (fiden.attribution) ------------------------------------------------------------
def _breakdown(**classes):
    kinds = {"tool": {"raised": classes.get("tool", 0)}, "infra": {"rate_limit": classes.get("infra", 0)}}
    return {"runs": 12, "classes": {"ok": 12 - sum(classes.values()), **classes},
            "kinds": {k: v for k, v in kinds.items() if classes.get(k)}, "tool_outage_failures": classes.get("tool", 0)}  # fmt: skip


def test_the_error_breakdown_is_a_small_section_in_every_renderer():
    gate, record = scenario()
    gate["errors"] = {"base": _breakdown(tool=3, infra=1), "candidate": _breakdown(tool=1)}
    comp = build(gate, record)
    assert (
        comp.error_rows[0] == ("tool", 3, 1, "raised 3 → 1")
        and comp.error_brief == "tool 3 → 1 · infra 1 → 0"
    )
    out = text_render(comp, width=110)
    assert "  errors            tool          3 → 1    raised 3 → 1\n" in out
    assert "                    infra         1 → 0    rate_limit 1 → 0; not run\n" in out
    md = report(comp)
    assert "## Errors" in md and "| tool | 3 | 1 | raised 3 → 1 |" in md
    assert "<summary>Errors (tool 3 → 1 · infra 1 → 0)</summary>" in comment(comp)
    html = render(comp)
    assert '<summary>Errors <span class="count">tool 3 → 1 · infra 1 → 0</span>' in html
    assert '<td class="mono">infra</td><td class="r num">1</td><td class="r num">0</td>' in html
    # a gate without the breakdown (older gate.json) shows none of it
    plain = build(*scenario())
    assert not plain.error_rows and "errors " not in text_render(plain) and "Errors" not in report(plain)


def test_the_marks_are_explained_where_a_worse_cost_goes_up():
    """▼ +400 tok is worse, not down: the case table says what the marks mean, in text and markdown."""
    from fiden.compare import markdown

    comp = build(*scenario())
    legend = "▲ better, ▼ worse, whichever way the number moved (lower latency and cost are better)"
    out = " ".join(text_render(comp, width=200).split())
    assert "▼ +400 tok" in out and legend in out
    assert legend in markdown.report(comp)
