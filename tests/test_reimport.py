"""Importing traces again refreshes the ones already stored with feedback and scores that arrived
since (TraceStore.merge), and the rewrite that takes loses no record appended meanwhile."""

import json
import multiprocessing as mp

from fiden import cli, jsonl
from fiden.tracing.span import Trace
from fiden.tracing.store import TraceStore, refreshed


def _langfuse_export(scores: list[dict]) -> dict:
    t = {"id": "t1", "timestamp": "2026-07-01T12:00:00Z", "name": "x", "input": "q", "output": "a",
         "latency": 1.0, "observations": [], "scores": scores}  # fmt: skip
    return {"data": [t]}


def _score(name: str, value: float, sid: str) -> dict:
    return {"id": sid, "traceId": "t1", "name": name, "value": value, "dataType": "NUMERIC",
            "timestamp": "2026-07-02T12:00:00Z"}  # fmt: skip


def test_late_feedback_reaches_traces_already_imported(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    export, out = tmp_path / "export.json", tmp_path / "traces.jsonl"
    args = ["import", str(export), "--out", str(out), "--feedback", "thumbs"]

    export.write_text(json.dumps(_langfuse_export([])))  # no feedback yet
    assert cli.main(args) == 0
    assert [t.outcome for t in TraceStore(out)] == [{}]
    capsys.readouterr()

    export.write_text(json.dumps(_langfuse_export([_score("thumbs", 0, "s1")])))  # a thumbs-down came
    assert cli.main(args) == 0
    assert "imported 0 traces" in (o := capsys.readouterr().out) and "1 with new feedback or scores" in o
    (t,) = TraceStore(out).load()
    assert t.passed is False and t.outcome["feedback"] == {"thumbs": 0.0}

    export.write_text(json.dumps(_langfuse_export([_score("thumbs", 1, "s1"), _score("stars", 0.8, "s2")])))
    assert cli.main(args) == 0  # the thumbs changed its mind, and a second score came
    (t,) = TraceStore(out).load()
    assert t.passed is True and t.outcome["feedback"] == {"thumbs": 1.0, "stars": 0.8}
    capsys.readouterr()

    assert cli.main(args) == 0  # nothing new: the file is not rewritten
    assert "new feedback" not in capsys.readouterr().out and len(TraceStore(out).load()) == 1


def test_a_refresh_keeps_everything_else_and_fidens_own_verdict():
    old = Trace(
        "t", "run", inputs={"q": 1}, output="a", outcome={"feedback": {"thumbs": 1.0}, "passed": True}
    )
    new = Trace("t", "run", outcome={"feedback": {"thumbs": 0.0}, "passed": False, "score": 0.0})
    r = refreshed(old, new)
    assert r.outcome == {"feedback": {"thumbs": 0.0}, "passed": False, "score": 0.0}
    assert r.inputs == {"q": 1} and r.output == "a" and old.outcome["passed"] is True  # old untouched
    assert refreshed(r, new) is None  # nothing new
    # rescored by fiden: the scorer's verdict stands, the platform's feedback is still recorded
    scored = Trace("t", "run", outcome={"passed": True, "score": 1.0, "scorer": "v1"})
    assert refreshed(scored, new).outcome == {"passed": True, "score": 1.0, "scorer": "v1",
                                               "feedback": {"thumbs": 0.0}}  # fmt: skip
    # an import without feedback adds nothing and takes nothing away
    assert refreshed(old, Trace("t", "run")) is None


def test_merge_keeps_lines_that_are_not_traces_and_the_order(tmp_path):
    path = tmp_path / "s.jsonl"
    path.write_text(json.dumps({"config": {"a": 1}}) + "\n")
    store = TraceStore(path)
    store.save_all([Trace("a", "run"), Trace("b", "run")])
    added, upd = store.merge([Trace("b", "run", outcome={"feedback": {"x": 1.0}}), Trace("c", "run")])
    assert [t.trace_id for t in added] == ["c"] and [t.trace_id for t in upd] == ["b"]
    lines = path.read_text().splitlines()
    assert json.loads(lines[0]) == {"config": {"a": 1}}
    assert [t.trace_id for t in store] == ["a", "b", "c"]
    assert next(t for t in store if t.trace_id == "b").outcome == {"feedback": {"x": 1.0}}


def _append(path: str, k: int) -> None:
    for i in range(200):
        jsonl.append(path, {"trace_id": f"w{k}-{i}", "name": "run"})


def test_appends_during_a_rewrite_are_not_lost(tmp_path):
    """A writer waiting for the lock while the file is replaced appends to the new file, not to the
    old one that no longer has a name."""
    path = tmp_path / "s.jsonl"
    store = TraceStore(path)
    store.save_all([Trace("t", "run")])
    ctx = mp.get_context("spawn")
    procs = [ctx.Process(target=_append, args=(str(path), k)) for k in range(4)]
    for p in procs:
        p.start()
    i = 0
    while any(p.is_alive() for p in procs) or i < 20:  # rewrite again and again while they append
        i += 1
        store.merge([Trace("t", "run", outcome={"feedback": {"n": float(i)}})])
    for p in procs:
        p.join(60)
        assert p.exitcode == 0
    ids = [t.trace_id for t in store]
    assert len(ids) == len(set(ids)) == 1 + 4 * 200
    assert not list(tmp_path.glob(".*.tmp"))  # no temporary file left behind
