"""Regression tests for the findings of an outside code review (Codex, 2026-12-26)."""

import gzip
import json
import threading
import urllib.error
import urllib.request

import pytest

import fiden as fd
from fiden.evals.cases import Case
from fiden.evals.gate import fingerprint, gate
from fiden.evals.runner import RunResult
from fiden.groundtruth.spec import Architecture, ToolSpec, tool_specs
from fiden.tracing.collector import Collector, serve
from fiden.tracing.span import Trace

CALLS = []


def cancel_order(order_id: str) -> dict:
    """Cancel an order (pretend this hits a live API)."""
    CALLS.append(order_id)
    return {"cancelled": order_id}


# 1. a write tool must never run against the real system
def test_new_world_without_a_call_is_refused():
    with pytest.raises(ValueError, match="call"):
        Architecture.from_tools("p", [cancel_order], new_world=lambda: {})


def test_run_enforces_sandboxed_false_for_any_architecture():
    arch = Architecture(
        "p",
        [ToolSpec("cancel_order", writes=True)],
        lambda: None,
        lambda w, n, a: cancel_order(**a),
        sandboxed=False,
    )
    ex = arch.run([{"name": "cancel_order", "args": {"order_id": "o1"}}])
    assert CALLS == [] and "not_run" in ex.steps[0]["result"]


# 7. a one-shot iterator for writes
def test_writes_iterator_is_read_once():
    specs = tool_specs(
        [cancel_order, ToolSpec("refund"), ToolSpec("get_x")], writes=iter(["cancel_order", "refund"])
    )
    assert [t.writes for t in specs] == [True, True, False]


def _run(scores: dict) -> RunResult:
    traces = [
        Trace(cid, "run", case_id=cid, outcome={"score": s, "passed": s >= 0.5}) for cid, s in scores.items()
    ]
    return RunResult(traces)


# 2. a guard must be scored on every case, both sides
def test_guard_with_unscored_cases_fails_the_gate():
    cases = [Case(f"c{i}", {}) for i in range(12)]
    base = _run({c.id: 0.0 for c in cases})
    cand = _run({c.id: 1.0 for c in cases})
    g_cases = [Case(f"g{i}", {}) for i in range(20)]
    g_base = _run({c.id: 1.0 for c in g_cases})
    g_cand = _run({"g0": 1.0})  # crashed on 19 of 20 safety cases
    res = gate(base, cand, cases, guards={"safety": (g_base, g_cand, g_cases)})
    assert not res.accepted
    assert any("guard: safety" in c.name and not c.passed and "unscored" in c.detail for c in res.checks)


# 5. the scorer's fingerprint covers the data it reads
GOLD = {"a": 1}


def scorer_reading_a_global(case, output, trace):
    return fd.Score(float(output == GOLD), output == GOLD)


def test_fingerprint_changes_when_a_global_the_scorer_reads_changes(monkeypatch):
    cases = [Case("a", {})]
    before = fingerprint(cases, scorer_reading_a_global)
    monkeypatch.setitem(GOLD, "a", 2)
    assert fingerprint(cases, scorer_reading_a_global) != before


# 4 + 6. the collector bounds what it accepts and drops retried duplicates
def _serve(c, **kw):
    stop, ready = threading.Event(), []
    th = threading.Thread(
        target=serve, args=(c, "127.0.0.1", 0), kwargs={"on_ready": ready.append, "stop": stop, **kw}
    )
    th.start()
    for _ in range(500):  # a server that died on startup fails the test instead of hanging it
        if ready or not th.is_alive():
            break
        stop.wait(0.01)
    assert ready, "the collector did not start"
    return ready[0], stop, th


def _post(url, body, headers):
    req = urllib.request.Request(url, data=body, headers=headers, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=5) as r:
            return r.status
    except urllib.error.HTTPError as e:
        return e.code


def test_collector_rejects_malformed_and_oversized_bodies():
    c = Collector(lambda t: None, grace=0)
    url, stop, th = _serve(c, max_body=1000)
    js = {"content-type": "application/json"}
    assert _post(url, b'{"resourceSpans": null}', js) == 400
    assert _post(url, b"[1, 2]", js) == 400
    assert _post(url, b'{"resourceSpans": [{"scopeSpans": [{"spans": "x"}]}]}', js) == 400
    assert _post(url, b"x" * 2000, js) == 413
    bomb = gzip.compress(b"{" + b" " * 100_000 + b"}")  # small on the wire, large unpacked
    assert len(bomb) < 1000 and _post(url, bomb, {**js, "content-encoding": "gzip"}) == 413
    assert _post(url, b"not gzip", {**js, "content-encoding": "gzip"}) == 400
    stop.set()
    th.join(5)


def test_collector_caps_buffered_spans():
    c = Collector(lambda t: None, max_spans=3)
    doc = {
        "resourceSpans": [
            {
                "scopeSpans": [
                    {"spans": [{"traceId": f"t{i}", "spanId": "s", "parentSpanId": "p"} for i in range(5)]}
                ]
            }
        ]
    }
    assert c.add(doc) == 3 and c.dropped == 2


def test_retried_batches_do_not_duplicate_spans():
    got = []
    c = Collector(got.append, grace=0)
    batch = {"resourceSpans": [{"scopeSpans": [{"spans": [
        {"traceId": "t", "spanId": "r", "name": "run", "startTimeUnixNano": "1", "endTimeUnixNano": "3"},
        {"traceId": "t", "spanId": "k", "parentSpanId": "r", "name": "tool", "startTimeUnixNano": "1", "endTimeUnixNano": "2"},
    ]}]}]}  # fmt: skip
    c.add(batch)
    c.add(json.loads(json.dumps(batch)))  # the exporter retried after a lost response
    c.flush(force=True)
    assert len(got) == 1 and len(got[0].spans) == 1


# 3. the CLI gate checks that the tests, scorer and guards are the ones the verdict is about
PROJECT_PY = """
import fiden as fd

GOLD = "a"

def build(cfg):
    return lambda q: {"answer": GOLD if cfg["good"] else "wrong"}

def exact(case, out, trace):
    ok = out["answer"] == case.expected
    return fd.Score(float(ok), ok)

def project():
    cases = [fd.Case(f"c{i}", {"q": f"question {i} of {i * 7}"}, GOLD) for i in range(30)]
    space = fd.SearchSpace([fd.Param("good", [False, True])])
    return fd.Project("tamper", build, {"good": False}, cases, exact, space, fractions=(0.0, 0.0, 1.0))
"""


def test_cli_gate_tamper_check(tmp_path, monkeypatch, capsys):
    import sys

    from fiden import cli

    monkeypatch.chdir(tmp_path)
    monkeypatch.syspath_prepend(str(tmp_path))
    (tmp_path / "tamper_proj.py").write_text(PROJECT_PY)
    (tmp_path / "cand.json").write_text('{"good": true}')
    assert cli.main(["fingerprint", "tamper_proj.py:project"]) == 0
    fp = capsys.readouterr().out.strip()
    assert len(fp) == 16
    # the gate's record goes outside the project's directory: a file written inside it is a code change
    out = str(tmp_path.parent / f"{tmp_path.name}-gate")
    args = ["gate", "tamper_proj.py:project", "--candidate", "cand.json", "--out", out]
    assert cli.main([*args, "--expect-fingerprint", fp]) == 0
    assert "PASS  tests untouched" in capsys.readouterr().out
    assert cli.main(args) == 0
    assert "NOTE  tests untouched: not checked" in capsys.readouterr().out
    # the pull request also edits the scorer's data: the verdict would be about different tests
    (tmp_path / "tamper_proj.py").write_text(
        PROJECT_PY.replace('GOLD = "a"', 'GOLD = "changed"')
    )  # new length: no stale .pyc
    sys.modules.pop("tamper_proj", None)
    assert cli.main([*args, "--expect-fingerprint", fp]) == 1
    assert "FAIL  tests untouched" in capsys.readouterr().out


def test_a_text_input_is_titled_by_its_first_line_not_the_context_after_it():
    from fiden.review import _title

    assert (
        _title("Best NFL bets today\n\n---\n\n#### Earlier in this chat\n\n**User:** hi")
        == "Best NFL bets today"
    )
    assert _title("\n  \nwhat changed?") == "what changed?"


def test_the_page_renders_markdown_as_dom_nodes_never_as_html():
    from importlib.resources import files

    page = files("fiden.review").joinpath("app.html").read_text()
    start = page.index("function mdInline")
    md = page[start : page.index("function textView", start)]
    assert "innerHTML" not in md and "insertAdjacentHTML" not in md  # trace text never becomes markup
