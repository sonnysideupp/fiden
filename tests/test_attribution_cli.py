"""Error classes on every surface: fiden eval, show, gate (gate.json and history), clusters, blame, MCP."""

import json

from fiden import cli, history

PROJECT_PY = """
import fiden as fd


class RateLimitError(Exception):
    pass


@fd.tool
def lookup(i):
    if i % 10 == 1:
        raise ConnectionError("inventory service refused the connection")
    return "stock"


@fd.llm
def model(i):
    if i == 29:
        raise RateLimitError("Error code: 429 - rate_limit_error")
    return "ok"


def build(config):
    def run(i):
        model(i)
        try:
            lookup(i)
        except ConnectionError:
            return "Sorry, I couldn't load the inventory. Please try again."
        return "right" if config["good"] or i % 3 == 0 else "wrong"
    return run


def project():
    cases = [fd.Case(f"c{i}", {"i": i}) for i in range(30)]
    return fd.Project("shop", build, {"good": False}, cases, lambda c, o, t=None: o == "right",
                      fd.SearchSpace([fd.Param("good", [False, True])]), fractions=(0.0, 0.0, 1.0),
                      code_version="v1", errors=fd.ErrorRules(backoff=0, retries=1))
"""


def _setup(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.syspath_prepend(str(tmp_path))
    (tmp_path / "shop_proj.py").write_text(PROJECT_PY)


def test_eval_and_show_print_each_runs_error_class(tmp_path, monkeypatch, capsys):
    _setup(tmp_path, monkeypatch)
    assert (
        cli.main(
            [
                "eval",
                "shop_proj.py:project",
                "--split",
                "all",
                "--spend-test-look",
                "--traces",
                "t.jsonl",
                "--quiet",
                "--no-cache",
            ]
        )
        == 0
    )
    out = capsys.readouterr().out
    # 30 runs: 3 tool outages (1, 11, 21), 1 rate limit left out (29), the rest right or wrong
    assert "shop [all]: 9/29 passed" in out and "; 1 not run" in out
    lines = [line for line in out.splitlines() if line.startswith("  errors  ")]
    assert lines[0] == "  errors  quality      17  57%  failed 17"
    assert lines[1] == "  errors  tool          3  10%  raised 3"
    assert lines[2] == "  errors  infra         1   3%  rate_limit 1; not run, 1 retried"
    assert "  errors  outages       3  15%  of failures: a tool raised or timed out" in lines
    rec = history.load(tmp_path / ".fiden")[-1]
    assert rec["errors"]["classes"] == {"ok": 9, "quality": 17, "tool": 3, "infra": 1}
    assert rec["errors"]["tool_outage_failures"] == 3

    assert cli.main(["show", "t.jsonl", "--error-class", "tool", "--limit", "1"]) == 0
    shown = capsys.readouterr().out
    assert "error: tool/raised at tool:lookup [" in shown and "ConnectionError: inventory service" in shown
    assert "(propagated)" in shown and shown.count("trace ") == 1
    assert cli.main(["show", "t.jsonl", "--error-class", "infra"]) == 0
    assert "error: infra/rate_limit at llm:model [" in capsys.readouterr().out


def test_gate_reports_error_classes_per_side_in_its_output_gate_json_and_history(
    tmp_path, monkeypatch, capsys
):
    _setup(tmp_path, monkeypatch)
    waits: list[float] = []  # the rate-limited runs' backoff, on a stand-in clock
    monkeypatch.setattr("fiden.concurrency.backoff_sleep", waits.append)
    (tmp_path / "cand.json").write_text('{"good": true}')
    code = cli.main(["gate", "shop_proj.py:project", "--candidate", "cand.json", "--quiet", "--out", "g",
                     "--no-early-stop"])  # fmt: skip
    out = capsys.readouterr().out
    assert code == 0, out
    assert (
        "PASS  infra noise: cases kept out by a typed infra error (a provider's, a replay miss, the scorer unavailable): base 3% (1 of 30: rate_limit 1), candidate 3% (1 of 30: rate_limit 1) (limit 10% of a suite's cases, a side)"
        in out
    )
    assert "  errors            quality      17 → 0    failed 17 → 0\n" in out
    assert "                    tool          3 → 3    raised 3 → 3\n" in out
    assert "                    infra         1 → 1    rate_limit 1 → 1; not run\n" in out
    assert "                    outages       3 → 3    failures where a tool raised or timed out\n" in out
    saved = json.loads((tmp_path / "g" / "gate.json").read_text())
    assert saved["errors"]["candidate"]["classes"] == {"ok": 26, "tool": 3, "infra": 1}
    md = (tmp_path / "g" / "report.md").read_text()
    assert "## Errors" in md and "| tool | 3 | 3 | raised 3 → 3 |" in md and "tool 3 → 3 · infra 1 → 1" in md
    html = (tmp_path / "g" / "report.html").read_text()
    assert '<summary>Errors <span class="count">tool 3 → 3 · infra 1 → 1</span>' in html
    runs = json.loads((tmp_path / "g" / "gate_run.json").read_text())
    classes = {r.get("error_class") for side in ("baseline", "candidate") for r in runs["runs"][side]}
    assert {"tool/raised", "infra/rate_limit", None} <= classes
    rec = [r for r in history.load(tmp_path / ".fiden") if r["kind"] == "gate"][-1]
    assert rec["errors"]["base"]["classes"]["quality"] == 17
    # each side's rate-limited run was made again 4 times by the schedule (2, 4, 8, 16 s) before it was
    # kept out (the project's own error rules retry it in place with no backoff)
    assert sorted(w for w in waits if w) == [2.0, 2.0, 4.0, 4.0, 8.0, 8.0, 16.0, 16.0]


def test_clusters_and_blame_by_error_class(tmp_path, monkeypatch, capsys):
    _setup(tmp_path, monkeypatch)
    assert (
        cli.main(
            [
                "eval",
                "shop_proj.py:project",
                "--split",
                "all",
                "--spend-test-look",
                "--traces",
                "t.jsonl",
                "--quiet",
                "--no-cache",
            ]
        )
        == 0
    )
    capsys.readouterr()
    assert cli.main(["clusters", "t.jsonl"]) == 0
    out = capsys.readouterr().out
    assert "left out: 1 run an infra error spoiled (rate_limit 1)" in out
    assert "   3  [tool] tool:lookup ConnectionError" in out and "  17  [quality] wrong:" in out
    assert cli.main(["blame", "shop_proj.py:project", "--traces", "t.jsonl", "--split", "all", "--allow-test", "--plan",
                     "--error-class", "tool"]) == 0  # fmt: skip
    assert capsys.readouterr().out.startswith("3 failing all runs")
    assert (
        cli.main(
            [
                "blame",
                "shop_proj.py:project",
                "--traces",
                "t.jsonl",
                "--split",
                "all",
                "--allow-test",
                "--plan",
            ]
        )
        == 0
    )
    assert capsys.readouterr().out.startswith("20 failing all runs")
