"""ATIF 2.0 in and out (`fiden.tracing.atif`), against the spec's own examples and JSON Schemas
(tests/fixtures/atif, from github.com/harbor-framework/atif; see its NOTICE)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from fiden.cli import main
from fiden.tracing import atif
from fiden.tracing.codec import plain
from fiden.tracing.production import production
from fiden.tracing.sources import detect, import_file
from fiden.tracing.span import Span, Trace
from fiden.tracing.store import TraceStore

FIX = Path(__file__).parent / "fixtures" / "atif"
DOCS = sorted(FIX.glob("*.atif.jsonl"))
DEMO = Path(__file__).parents[1] / "src" / "fiden" / "onboard" / "demo" / "traces.jsonl"
OTHER = Path(__file__).parent / "fixtures"


def records(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def validator():
    jsonschema = pytest.importorskip("jsonschema")
    referencing = pytest.importorskip("referencing")
    schemas = [json.loads(p.read_text()) for p in sorted((FIX / "schema").glob("*.json"))]
    names = {p.name: json.loads(p.read_text()) for p in (FIX / "schema").glob("*.json")}
    registry = referencing.Registry().with_resources(
        [(k, referencing.Resource.from_contents(v)) for k, v in names.items()]
        + [(s["$id"], referencing.Resource.from_contents(s)) for s in schemas if "$id" in s]
    )
    return jsonschema.Draft202012Validator(names["atif-record.schema.json"], registry=registry)


def semantic_errors(recs: list[dict]) -> list[str]:
    """The conformance rules a schema cannot check (conformance/rules.json): line 1 is the one meta
    record; ids are unique; steps follow their trajectory, are contiguous from first_step_id and match
    step_count; action markers resolve; tokens are inclusive; times run forward."""
    out = []
    if recs[0].get("type") != "meta" or any(r.get("type") == "meta" for r in recs[1:]):
        out.append("meta record")
    trajs: dict[str, dict] = {}
    steps: dict[str, list[dict]] = {}
    for r in recs[1:]:
        if r["type"] == "trajectory":
            if r["trajectory_id"] in trajs:
                out.append(f"duplicate trajectory {r['trajectory_id']}")
            trajs[r["trajectory_id"]] = r["trajectory"]
        elif r["type"] == "step":
            if r["trajectory_id"] not in trajs:
                out.append(f"step before its trajectory {r['trajectory_id']}")
            steps.setdefault(r["trajectory_id"], []).append(r["step"])
    for tid, tr in trajs.items():
        ss = steps.get(tid, [])
        ids = [s["step_id"] for s in ss]
        first = tr.get("first_step_id", 1)
        if ids != list(range(first, first + len(ids))):
            out.append(f"{tid}: step ids {ids} from {first}")
        if tr.get("step_count", len(ss)) != len(ss):
            out.append(f"{tid}: step_count {tr.get('step_count')} of {len(ss)}")
        actions = [a["action_id"] for s in ss for a in s.get("actions") or []]
        if len(set(actions)) < len(actions):
            out.append(f"{tid}: duplicate action ids")
        for s in ss:
            here = {a["action_id"] for a in s.get("actions") or []}
            for p in s.get("content") or []:
                if p.get("type") == "action" and p["action_id"] not in here:
                    out.append(f"{tid} step {s['step_id']}: marker {p['action_id']} resolves to nothing")
            for holder in [s, *(s.get("actions") or [])]:
                m = holder.get("metrics") or {}
                cache = m.get("cache_read_tokens", 0) + m.get("cache_write_tokens", 0)
                if cache and m.get("input_tokens", -1) < cache:
                    out.append(f"{tid} step {s['step_id']}: input tokens not inclusive of cache")
                if m.get("reasoning_tokens") and m.get("output_tokens", -1) < m["reasoning_tokens"]:
                    out.append(f"{tid} step {s['step_id']}: output tokens not inclusive of reasoning")
                start, end = atif._time(holder.get("start_time")), atif._time(holder.get("end_time"))
                if start and end and start > end + 1e-6:
                    out.append(f"{tid} step {s['step_id']}: ends before it starts")
    return out


def assert_valid(recs: list[dict]) -> None:
    v = validator()
    errors = [
        f"line {i + 1} {e.json_path}: {e.message[:200]}" for i, r in enumerate(recs) for e in v.iter_errors(r)
    ]
    assert not errors, errors[:5]
    assert not semantic_errors(recs), semantic_errors(recs)[:5]
    json.loads(atif.dumps(recs).splitlines()[0])  # NDJSON: one compact record per line


def same(a: Trace, b: Trace) -> bool:
    """Equal traces, times to the microsecond (ATIF's timestamps)."""

    def norm(t: Trace) -> dict:
        d = {k: v for k, v in t.__dict__.items() if k != "spans"}
        d["spans"] = [s.to_dict() for s in t.spans]

        def r(o):
            if isinstance(o, float):
                return round(o, 5)
            if isinstance(o, dict):
                return {k: r(v) for k, v in o.items()}
            if isinstance(o, list):
                return [r(v) for v in o]
            return o

        return json.loads(json.dumps(r(d), sort_keys=True, default=str))

    return norm(a) == norm(b)


# -- ATIF -> fiden -> ATIF --------------------------------------------------------------------------


@pytest.mark.parametrize("path", DOCS, ids=lambda p: p.name)
def test_the_spec_examples_are_valid_atif(path):
    """The fixtures themselves pass the checks the exports must (else the checks are wrong)."""
    assert_valid(records(path))


@pytest.mark.parametrize("path", DOCS, ids=lambda p: p.name)
def test_an_atif_document_round_trips_record_for_record(path):
    original = records(path)
    traces = atif.from_atif(original)
    assert traces and detect(original) == "atif"
    again = atif.to_atif(traces)

    def key(r):
        return r["type"], r.get("trajectory_id") or r.get("session_id"), (r.get("step") or {}).get("step_id")

    want = {key(r): r for r in original[1:]}
    got = {key(r): r for r in again[1:]}
    assert set(got) == set(want)
    for k, r in want.items():
        assert atif._eq(r, got[k]), k  # what fiden has no field for came back, and nothing was added
    assert_valid(again)
    back = atif.from_atif(again)
    assert [t.trace_id for t in back] == [t.trace_id for t in traces]
    assert all(same(a, b) for a, b in zip(traces, back, strict=True))


def test_what_a_trajectory_becomes():
    traj, retry = atif.from_atif(records(FIX / "session.atif.jsonl"))
    assert (traj.trace_id, traj.name, traj.inputs, traj.output) == ("traj-1", "claude-code", "Run pytest on auth.",
                                                                    "All auth tests pass.")  # fmt: skip
    first, tool, second = traj.spans
    assert (first.kind, first.model, first.finish_reason, first.attrs["cost_usd"]) == ("llm", "claude-sonnet-4-5",
                                                                                       "tools", 0.0015)  # fmt: skip
    assert plain(first.usage) == {"input_tokens": 1200, "output_tokens": 45, "cache_read_input_tokens": 1000}
    assert (tool.kind, tool.name, tool.output) == ("tool", "Bash", "1 passed in 0.12s")
    assert traj.meta["session"] == "sess-1" and traj.meta["group"] == "atif-session:sess-1"
    assert production(traj).session == "sess-1"
    # a retry is its own trace, in the same session; cancelled, not crashed
    assert retry.trace_id == "traj-1#retry-1" and retry.meta["cancelled"] and retry.error is None
    assert retry.meta["session"] == "sess-1"


def test_subagents_are_agent_spans_under_the_action_that_started_them():
    (t,) = atif.from_atif(records(FIX / "subagents.atif.jsonl"))
    agents = {s.span_id: s for s in t.spans if s.kind == "agent"}
    assert set(agents) == {"worker-a", "worker-b", "shared-leaf", "worker-b:shared-leaf"}
    by = {s.span_id: s for s in t.spans}
    leaf = agents["shared-leaf"]
    assert by[leaf.parent_id].span_id.startswith("worker-a/")  # under worker-a's action
    assert all(by[s.parent_id] for s in t.spans if s.parent_id)  # one tree, no dangling parents


def test_multimodal_parts_and_vcs_are_kept():
    (t,) = atif.from_atif(records(FIX / "multimodal.atif.jsonl"))
    p = production(t)
    assert p.commit and p.session == t.meta["session"]


def test_failed_and_errored_actions():
    doc = [{"type": "meta", "meta": {"schema_version": "ATIF-v2.0", "document_type": "trajectories"}},
           {"type": "trajectory", "trajectory_id": "t", "trajectory": {
               "agent": {"name": "bot", "tools": [{"name": "search", "description": "Find docs",
                                                   "input_schema": {"type": "object"}}]},
               "status": "failed", "error": {"code": "E", "message": "boom"},
               "principal": {"identifier": "alice@example.com"},
               "environments": [{"vcs": {"system": "git", "commit": "abc123", "branch": "main", "dirty": True}}]}},
           {"type": "step", "trajectory_id": "t", "step": {"step_id": 1, "source": "user",
                                                          "content": [{"type": "text", "text": "hi"}]}},
           {"type": "step", "trajectory_id": "t", "step": {
               "step_id": 2, "source": "agent", "stop_reason": "tools",
               "content": [{"type": "action", "action_id": "a1"}],
               "metrics": {"input_tokens": "500", "output_tokens": 7},
               "actions": [{"action_id": "a1", "type": "tool", "name": "search", "arguments": {"q": "x"},
                            "errored": True, "error": {"code": "Timeout", "message": "took too long"}}]}}]  # fmt: skip
    (t,) = atif.from_atif(doc)
    assert t.error == "boom" and t.inputs == "hi"
    llm, tool = t.spans
    assert plain(llm.usage)["input_tokens"] == 500  # integer strings are read (protojson)
    assert (tool.error, tool.error_type, tool.status, plain(tool.inputs)) == (
        "took too long",
        "Timeout",
        "error",
        {"q": "x"},
    )
    assert (
        plain(llm.attrs["tools"])[0]["name"] == "search" and llm.attrs["tools_source"] == atif.CATALOG_SOURCE
    )
    p = production(t)
    assert (p.user, p.user_id, p.commit, p.branch, p.dirty) == (
        "alice@example.com",
        "raw",
        "abc123",
        "main",
        True,
    )
    again = atif.to_atif([t])
    assert_valid(again)
    assert atif._eq(again[1], doc[1])


def test_other_documents_say_what_to_do():
    events = records(FIX / "session.atif-e.jsonl")
    assert detect(events) == "atif"
    with pytest.raises(atif.ATIFError, match="atif convert"):
        atif.from_atif(events)
    with pytest.raises(atif.ATIFError, match="atif convert"):
        atif.from_atif([{"schema_version": "ATIF-v1.6", "session_id": "s", "agent": {}, "steps": []}])
    with pytest.raises(atif.ATIFError, match="line 1"):
        atif.from_atif([{"type": "trajectory", "trajectory_id": "t", "trajectory": {}}])
    assert not atif.is_atif({"trace_id": "t", "spans": []})


def test_unknown_record_types_are_skipped():
    doc = records(FIX / "session.atif.jsonl")
    doc.insert(2, {"type": "checkpoint", "anything": 1})
    assert [t.trace_id for t in atif.from_atif(doc)] == ["traj-1", "traj-1#retry-1"]


def test_raindrop_downloads_are_raindrop_traces():
    doc = [{"type": "meta", "meta": {"schema_version": "ATIF-v2.0", "document_type": "trajectories"}},
           {"type": "trajectory", "session_id": "convo-1", "trajectory_id": "rt-1", "trajectory": {
               "agent": {"name": "chat_message"}, "principal": {"identifier": "user-9"},
               "extensions": {"ai.raindrop": {"trace_id": "rt-1", "event_ids": ["ev-1", "ev-2"]}}}},
           {"type": "step", "session_id": "convo-1", "trajectory_id": "rt-1",
            "step": {"step_id": 1, "source": "user", "content": [{"type": "text", "text": "hello"}]}}]  # fmt: skip
    (t,) = atif.from_atif(doc)
    assert t.meta["source"] == "raindrop" and t.meta["raindrop"]["event_ids"] == ["ev-1", "ev-2"]
    assert production(t).session == "convo-1" and production(t).user == "user-9"


# -- fiden -> ATIF -> fiden -------------------------------------------------------------------------


def fiden_traces() -> list[Trace]:
    traces = TraceStore(DEMO).load()
    for f in ("openinference/otlp_export.jsonl", "langsmith/runs_page1.json", "langfuse/observations_page1.json",
              "phoenix/spans.json"):  # fmt: skip
        traces += import_file(OTHER / f)[1]
    return traces


def test_fiden_traces_round_trip_through_atif():
    for group in (TraceStore(DEMO).load(), *(import_file(OTHER / f)[1] for f in (
            "openinference/otlp_export.jsonl", "langsmith/runs_page1.json", "langsmith/runs_page3.json",
            "langfuse/observations_page1.json", "phoenix/spans.json"))):  # fmt: skip
        recs = atif.to_atif(group)
        assert_valid(recs)
        back = {t.trace_id: t for t in atif.from_atif(recs)}
        assert all(same(t, back[t.trace_id]) for t in group)


def test_an_sdk_trace_is_a_trajectory_with_steps():
    root = Span("r", None, "support", "agent", inputs="refund order 7", output="done", start=1.0, end=9.0)
    llm = Span("l", "r", "gpt-5", "llm", output="calling refund", start=2.0, end=3.0)
    llm.set({"model": "gpt-5", "usage": {"input_tokens": 100, "output_tokens": 10, "cache_read_input_tokens": 60},
             "cost_usd": 0.01, "finish_reason": "tool_calls",
             "tools": [{"name": "refund", "input_schema": {"type": "object"}}]})  # fmt: skip
    tool = Span("t", "r", "refund", "tool", inputs={"order": 7}, output={"ok": True}, start=3.0, end=4.0)
    t = Trace("tr", "support", inputs="refund order 7", output="done", start=1.0, end=9.0, spans=[root, llm, tool],
              meta={"production": {"user": "u_0123456789abcdef", "user_id": "hashed", "commit": "deadbeef"}})  # fmt: skip
    recs = atif.to_atif([t])
    assert_valid(recs)
    tr = recs[1]["trajectory"]
    assert tr["agent"] == {"name": "support", "model": {"name": "gpt-5"}} and tr["status"] == "completed"
    assert tr["principal"] == {"identifier": "u_0123456789abcdef"}
    assert tr["environments"] == [{"vcs": {"system": "git", "commit": "deadbeef"}}]
    assert (
        tr["final_metrics"]["total_cost_usd"] == 0.01 and tr["final_metrics"]["total_cache_read_tokens"] == 60
    )
    user, agent = (r["step"] for r in recs[2:])
    assert user == {"step_id": 1, "source": "user", "content": [{"type": "text", "text": "refund order 7"}]}
    assert (
        agent["content"][0] == {"type": "text", "text": "calling refund"}
        and agent["stop_reason"] == "tool_calls"
    )
    assert agent["actions"][0]["name"] == "refund" and agent["actions"][0]["arguments"] == {"order": 7}
    assert agent["metrics"]["input_tokens"] == 100  # inclusive of the 60 cached, as ATIF counts
    (back,) = atif.from_atif(recs)
    assert same(t, back)


def test_a_raw_user_id_is_not_written_twice():
    t = Trace("tr", "bot", spans=[Span("a", None, "x", "llm", start=1.0, end=2.0)], start=1.0, end=2.0,
              meta={"production": {"user": "alice@example.com", "user_id": "raw"}})  # fmt: skip
    text = atif.dumps(atif.to_atif([t]))
    assert text.count("alice@example.com") == 1


# -- the CLI ----------------------------------------------------------------------------------------


def test_fiden_import_and_export_atif(tmp_path, capsys, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("FIDEN_USER_ID_SALT", raising=False)
    src = tmp_path / "doc.atif.jsonl"
    doc = records(FIX / "session.atif.jsonl")
    doc[2]["trajectory"]["principal"] = {"identifier": "alice@example.com"}
    src.write_text(atif.dumps(doc))
    assert main(["import", str(src), "--out", str(tmp_path / "t.jsonl")]) == 0
    assert "imported 2 traces from atif" in capsys.readouterr().out
    stored = (tmp_path / "t.jsonl").read_text()
    assert "alice@example.com" not in stored  # hashed by default
    (t, _) = TraceStore(tmp_path / "t.jsonl").load()
    assert production(t).user_id == "hashed" and production(t).user.startswith("u_")
    assert main(["export", str(tmp_path / "t.jsonl"), str(tmp_path / "out.atif.jsonl")]) == 0
    assert "ATIF 2.0" in capsys.readouterr().out
    out = records(tmp_path / "out.atif.jsonl")
    assert_valid(out)
    traj = next(r for r in out if r["type"] == "trajectory" and r["trajectory_id"] == "traj-1")
    assert traj["trajectory"]["principal"]["identifier"] == production(t).user
    assert main(["export", str(tmp_path / "t.jsonl"), str(tmp_path / "out.json")]) == 0
    assert "resourceSpans" in json.loads((tmp_path / "out.json").read_text())


def test_fiden_import_says_how_to_read_an_events_stream(tmp_path, capsys):
    with pytest.raises(SystemExit, match="atif convert"):
        main(["import", str(FIX / "session.atif-e.jsonl"), "--out", str(tmp_path / "t.jsonl")])
