"""Importing traces from OpenTelemetry, LangSmith and Langfuse, and collecting OTLP over HTTP."""

import gzip
import json
import threading
import urllib.error
import urllib.request

from fiden import cli
from fiden.tracing.codec import encode, plain
from fiden.tracing.collector import Collector, serve
from fiden.tracing.importers import detect, from_langfuse, from_langsmith, from_otlp, import_file
from fiden.tracing.otel import to_otlp
from fiden.tracing.span import Span, Trace
from fiden.tracing.store import TraceStore


def _a(key, value):
    if isinstance(value, int):
        return {"key": key, "value": {"intValue": str(value)}}
    return {"key": key, "value": {"stringValue": value if isinstance(value, str) else json.dumps(value)}}


def _span(sid, parent, name, attrs, start, end, error=None, tid="t1", events=None):
    return {
        "traceId": tid,
        "spanId": sid,
        "parentSpanId": parent or "",
        "name": name,
        "startTimeUnixNano": str(int(start * 1e9)),
        "endTimeUnixNano": str(int(end * 1e9)),
        "attributes": [_a(k, v) for k, v in attrs.items()],
        "events": events or [],
        "status": {"code": 2, "message": error} if error else {"code": 1},
    }


def _doc(*spans, service="support-bot"):
    return {
        "resourceSpans": [
            {
                "resource": {"attributes": [_a("service.name", service)]},
                "scopeSpans": [{"scope": {"name": "x"}, "spans": list(spans)}],
            }
        ]
    }


GENAI = _doc(  # the current OpenTelemetry GenAI conventions, as a TypeScript agent would export them
    _span("r", None, "invoke_agent support", {"gen_ai.operation.name": "invoke_agent",
          "gen_ai.input.messages": [{"role": "user", "parts": [{"type": "text", "content": "refund order 7"}]}],
          "gen_ai.output.messages": [{"role": "assistant", "parts": [{"type": "text", "content": "Done"}]}]}, 10, 14),
    _span("c", "r", "chat gpt-x", {"gen_ai.operation.name": "chat", "gen_ai.request.model": "gpt-x",
          "gen_ai.input.messages": [{"role": "user", "content": "refund order 7"}]}, 10.1, 11),
    _span("k", "r", "execute_tool refund", {"gen_ai.operation.name": "execute_tool", "gen_ai.tool.name": "refund",
          "gen_ai.tool.call.arguments": {"order": 7}}, 11, 12, error="order 7 already refunded"),
)  # fmt: skip


def test_otlp_genai_conventions_become_a_trace():
    (t,) = from_otlp(GENAI)
    assert t.trace_id == "t1" and t.name == "invoke_agent support" and t.meta["service"] == "support-bot"
    assert plain(t.inputs)[0]["parts"][0]["content"] == "refund order 7"
    assert [(s.kind, s.name) for s in t.spans] == [("llm", "chat gpt-x"), ("tool", "refund")]
    llm, tool = t.spans
    assert llm.parent_id is None  # children of the run are top level
    assert llm.model == "gpt-x" and llm.attrs == {"semconv": "genai", "gen_ai.operation.name": "chat"}
    assert plain(tool.inputs) == {"order": 7} and tool.error == "order 7 already refunded"
    assert t.start == 10 and t.end == 14 and t.passed is None  # no crash, no feedback: unscored


def test_otlp_openinference_openllmetry_and_legacy_events():
    doc = _doc(
        _span("r", None, "agent", {"openinference.span.kind": "AGENT", "input.value": "hi", "output.value": "yo"}, 1, 5),
        _span("a", "r", "lookup", {"openinference.span.kind": "TOOL", "tool.name": "lookup", "input.value": '{"q": 1}'}, 1, 2),
        _span("b", "r", "openai.chat", {"gen_ai.system": "openai", "gen_ai.prompt.0.role": "user",
              "gen_ai.prompt.0.content": "hi", "gen_ai.completion.0.content": "yo"}, 2, 3),
        _span("c", "r", "llm", {"gen_ai.operation.name": "chat"}, 3, 4,
              events=[{"name": "gen_ai.content.prompt", "attributes": [_a("gen_ai.prompt", '[{"role": "user"}]')]}]),
    )  # fmt: skip
    (t,) = from_otlp(doc)
    assert plain(t.inputs) == "hi" and plain(t.output) == "yo"
    lookup, chat, legacy = t.spans
    assert (lookup.kind, plain(lookup.inputs)) == ("tool", {"q": 1})
    assert chat.kind == "llm" and plain(chat.inputs) == [{"role": "user", "content": "hi"}]
    assert plain(chat.output) == [{"content": "yo"}] and plain(legacy.inputs) == [{"role": "user"}]


def test_otlp_round_trips_fidens_own_export_exactly():
    t = Trace("abc", "run", encode({"q": 1}), encode({"a": 2}), start=1, end=3)
    t.spans = [
        Span("s1", None, "agent", "agent", encode({"q": 1}), encode({"a": 2}), start=1, end=3),
        Span(
            "s2",
            "s1",
            "search",
            "tool",
            encode({"k": "x"}),
            encode([1, 2]),
            start=1.5,
            end=2,
            attrs={"model": "m"},
        ),
    ]
    (back,) = from_otlp(to_otlp(t))
    tool = back.find(kind="tool")[0]
    assert plain(tool.inputs) == {"k": "x"} and plain(tool.output) == [1, 2]
    assert plain(back.inputs) == {"q": 1} and plain(back.output) == {"a": 2}


def test_feedback_marks_failures_and_crashes_always_fail():
    bad = _doc(_span("r", None, "run", {"fiden.feedback.thumbs": 0}, 1, 2, tid="a"))
    good = _doc(_span("r", None, "run", {"fiden.feedback.thumbs": 1}, 1, 2, tid="b"))
    crash = _doc(_span("r", None, "run", {}, 1, 2, error="boom", tid="c"))
    a, b, c = from_otlp([bad, good, crash], feedback="thumbs")
    assert (a.passed, b.passed, c.passed) == (False, True, False)
    assert a.outcome["detail"] == "thumbs = 0" and c.outcome["detail"] == "crashed: boom"


LANGSMITH = [  # as from Client.list_runs, children before parents on purpose
    {"id": "l1", "trace_id": "T", "parent_run_id": "root", "name": "ChatOpenAI", "run_type": "llm",
     "inputs": {"messages": ["refund 7"]}, "outputs": {"generations": ["call refund"]},
     "start_time": "2026-12-01T10:00:01Z", "end_time": "2026-12-01T10:00:02Z",
     "extra": {"invocation_params": {"model": "gpt-x"}}},
    {"id": "k1", "trace_id": "T", "parent_run_id": "l1", "name": "refund", "run_type": "tool",
     "inputs": {"order": 7}, "outputs": None, "error": "already refunded",
     "start_time": "2026-12-01T10:00:02Z", "end_time": "2026-12-01T10:00:03Z"},
    {"id": "root", "trace_id": "T", "parent_run_id": None, "name": "support", "run_type": "chain",
     "inputs": {"q": "refund 7"}, "outputs": {"a": "Done"}, "tags": ["prod"],
     "start_time": "2026-12-01T10:00:00Z", "end_time": "2026-12-01T10:00:04Z",
     "feedback_stats": {"user_score": {"n": 1, "avg": 0.0}}},
]  # fmt: skip


def test_langsmith_runs_become_a_trace_with_feedback():
    (t,) = from_langsmith(LANGSMITH, feedback="user_score")
    assert t.name == "support" and plain(t.inputs) == {"q": "refund 7"} and t.meta["tags"] == ["prod"]
    llm, tool = t.spans
    assert (llm.kind, llm.model, llm.attrs, llm.parent_id) == (
        "llm",
        "gpt-x",
        {"langsmith_type": "llm"},
        None,
    )
    assert (tool.kind, tool.parent_id, tool.error) == ("tool", "l1", "already refunded")
    assert t.passed is False and t.outcome["feedback"] == {"user_score": 0.0}
    assert t.end - t.start == 4


LANGFUSE = {
    "id": "F", "name": "support", "timestamp": "2026-12-01T10:00:00.000Z", "input": "refund 7",
    "output": "Done", "sessionId": "s9", "scores": [{"name": "correct", "value": 1}],
    "observations": [
        {"id": "g", "traceId": "F", "type": "GENERATION", "name": "chat", "model": "claude-x",
         "input": [{"role": "user"}], "output": "call refund",
         "startTime": "2026-12-01T10:00:00.100Z", "endTime": "2026-12-01T10:00:01Z"},
    ],
}  # fmt: skip
LANGFUSE_OBS = [
    {"id": "k", "traceId": "F", "parentObservationId": "g", "type": "TOOL", "name": "refund", "input": {"o": 7},
     "level": "ERROR", "statusMessage": "already refunded",
     "startTime": "2026-12-01T10:00:01Z", "endTime": "2026-12-01T10:00:02Z"},
]  # fmt: skip


def test_langfuse_traces_with_nested_and_separate_observations():
    (t,) = from_langfuse([LANGFUSE], LANGFUSE_OBS, feedback="correct")
    gen, tool = t.spans
    assert (gen.kind, gen.model, tool.kind, tool.parent_id) == ("llm", "claude-x", "tool", "g")
    assert tool.error == "already refunded" and t.error is None  # a nested error is not a crash
    assert t.passed is True and t.meta["session"] == "s9" and plain(t.output) == "Done"


def test_detect_and_cli_import_skip_traces_already_there(tmp_path, capsys):
    (tmp_path / "ls.jsonl").write_text("\n".join(json.dumps(r) for r in LANGSMITH))
    (tmp_path / "lf.json").write_text(json.dumps({"data": [LANGFUSE], "meta": {}}))
    (tmp_path / "otel.json").write_text(json.dumps(GENAI))
    assert detect([GENAI]) == "otlp" and detect(LANGSMITH) == "langsmith" and detect([LANGFUSE]) == "langfuse"
    assert import_file(tmp_path / "lf.json")[0] == "langfuse"
    out = str(tmp_path / "traces.jsonl")
    assert cli.main(["import", str(tmp_path / "ls.jsonl"), "--out", out, "--feedback", "user_score"]) == 0
    text = capsys.readouterr().out
    assert "imported 1 traces from langsmith" in text and "1 failed of 1 scored" in text
    assert "fiden clusters" in text
    assert cli.main(["import", str(tmp_path / "otel.json"), "--out", out]) == 0
    assert cli.main(["import", str(tmp_path / "ls.jsonl"), "--out", out]) == 0
    assert "imported 0 traces from langsmith" in capsys.readouterr().out.splitlines()[-2]
    assert sorted(t.trace_id for t in TraceStore(out).load()) == ["T", "t1"]


def test_collector_waits_for_the_root_and_late_spans():
    now = [0.0]
    got = []
    c = Collector(got.append, grace=2, idle=30, clock=lambda: now[0])
    child, root = (
        GENAI["resourceSpans"][0]["scopeSpans"][0]["spans"][1:],
        GENAI["resourceSpans"][0]["scopeSpans"][0]["spans"][0],
    )
    c.add(_doc(*child))
    now[0] = 5
    assert c.flush() == 0  # no root yet, not idle
    c.add(_doc(root))
    now[0] = 6
    assert c.flush() == 0  # root just arrived: give late spans a moment
    now[0] = 7.5
    assert c.flush() == 1 and len(got[0].spans) == 2 and c.pending == 0
    c.add(_doc(_span("x", "missing-parent", "orphan", {}, 1, 2, tid="o")))
    now[0] = 40
    assert c.flush() == 1 and got[1].trace_id == "o"  # never got a root: written after idle


def test_collect_serves_otlp_json_over_http(tmp_path):
    got = []
    c = Collector(got.append, grace=0)
    stop, ready = threading.Event(), []
    th = threading.Thread(
        target=serve, args=(c, "127.0.0.1", 0), kwargs={"on_ready": ready.append, "stop": stop}
    )
    th.start()
    for _ in range(500):  # a server that died on startup fails the test instead of hanging it
        if ready or not th.is_alive():
            break
        stop.wait(0.01)
    assert ready, "the collector did not start"
    url = ready[0]

    def post(path, body, headers):
        req = urllib.request.Request(
            url.replace("/v1/traces", path), data=body, headers=headers, method="POST"
        )
        try:
            with urllib.request.urlopen(req, timeout=5) as r:
                return r.status
        except urllib.error.HTTPError as e:
            return e.code

    assert post("/v1/traces", gzip.compress(json.dumps(GENAI).encode()),
                {"content-type": "application/json", "content-encoding": "gzip"}) == 200  # fmt: skip
    assert post("/v1/metrics", b"{}", {"content-type": "application/json"}) == 404
    assert post("/v1/traces", b"not json", {"content-type": "application/json"}) == 400
    stop.set()
    th.join(5)
    assert [t.trace_id for t in got] == ["t1"] and len(got[0].spans) == 2


def test_collector_reads_otlp_protobuf():
    import pytest

    pb = pytest.importorskip("opentelemetry.proto.collector.trace.v1.trace_service_pb2")
    from opentelemetry.proto.common.v1.common_pb2 import AnyValue, KeyValue
    from opentelemetry.proto.trace.v1.trace_pb2 import ResourceSpans, ScopeSpans
    from opentelemetry.proto.trace.v1.trace_pb2 import Span as PbSpan

    from fiden.tracing.collector import parse_protobuf

    def kv(k, v):
        return KeyValue(key=k, value=AnyValue(string_value=v))

    root = PbSpan(trace_id=bytes.fromhex("ab" * 16), span_id=bytes.fromhex("01" * 8), name="run",
                  start_time_unix_nano=1_000_000_000, end_time_unix_nano=3_000_000_000)  # fmt: skip
    tool = PbSpan(trace_id=bytes.fromhex("ab" * 16), span_id=bytes.fromhex("02" * 8), parent_span_id=bytes.fromhex("01" * 8),
                  name="t", attributes=[kv("gen_ai.operation.name", "execute_tool"), kv("gen_ai.tool.name", "search")],
                  start_time_unix_nano=1_500_000_000, end_time_unix_nano=2_000_000_000)  # fmt: skip
    req = pb.ExportTraceServiceRequest(
        resource_spans=[ResourceSpans(scope_spans=[ScopeSpans(spans=[root, tool])])]
    )
    (t,) = from_otlp(parse_protobuf(req.SerializeToString()))
    assert t.trace_id == "ab" * 16 and t.start == 1 and t.end == 3
    assert [(s.kind, s.name, s.parent_id) for s in t.spans] == [("tool", "search", None)]
