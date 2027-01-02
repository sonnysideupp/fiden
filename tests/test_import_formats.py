"""Importing other tools' traces and test suites: the OpenAI Agents SDK, OpenLLMetry (Traceloop),
LangSmith run trees, Langfuse blob-storage exports and promptfoo; the import report; `fiden import
FORMAT PATH|URL` and `fiden export --format promptfoo`. Each fixture was written by the tool itself
(see the generate.py next to it) or, for Langfuse's blob export, from the columns its source defines."""

import asyncio
import gzip
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from fiden import cli
from fiden.evals.cases import Case, load_cases, save_cases
from fiden.groundtruth import expectation_scorer
from fiden.tracing.codec import encode, plain
from fiden.tracing.sources import SourceError, detect, import_cases, import_file, read_records, report
from fiden.tracing.sources.openai_agents import from_openai_agents
from fiden.tracing.sources.promptfoo import (
    assertion_from_string,
    expected_of,
    from_promptfoo,
    to_promptfoo,
)
from fiden.tracing.sources.promptfoo import test_case as pf_case
from fiden.tracing.span import Span, Trace
from fiden.tracing.store import TraceStore

FIX = Path(__file__).parent / "fixtures"
AGENTS = FIX / "openai_agents"
PF = FIX / "promptfoo"


def _only(traces):
    assert len(traces) == 1
    return traces[0]


# -- OpenAI Agents SDK -----------------------------------------------------------------------------------


def test_openai_agents_sdk_export_rebuilds_the_run():
    with report.collecting() as rep:
        fmt, traces = import_file(AGENTS / "sdk_export.jsonl")
    rep.finish(traces)
    t = _only(traces)
    assert fmt == "openai-agents" and t.name == "support" and plain(t.inputs) == "Please refund order 7"
    kinds = [(s.kind, s.name) for s in t.spans]
    assert ("agent", "triage") in kinds and ("agent", "refunds") in kinds
    assert ("component", "handoff:triage->refunds") in kinds and ("component", "guardrail:no_pii") in kinds
    assert not any(
        s.name == "turn" for s in t.spans
    )  # the SDK's turn grouping is left out, its children kept
    gen = next(s for s in t.spans if s.model == "gpt-4.1-mini")
    assert gen.component == "triage"
    assert plain(gen.usage) == {"input_tokens": 91, "output_tokens": 12, "total_tokens": 103,
                                "cache_read_input_tokens": 64, "cache_write_input_tokens": 0,
                                "reasoning_tokens": 0}  # fmt: skip
    lookup = next(s for s in t.spans if s.name == "lookup_order")
    assert lookup.kind == "tool" and plain(lookup.output)["status"] == "refunded"  # a Python repr, parsed
    refund = next(s for s in t.spans if s.name == "issue_refund")
    assert refund.error and "Error running tool" in refund.error
    assert t.meta["session"] == "conv-42" and t.meta["user"] == "cust-981"
    assert t.meta["production"]["environment"] == "production" and t.meta["production"]["version"] == "v2.3.1"
    assert (
        rep.dropped_records["turn spans (the SDK's per-turn grouping; their model and tool calls are kept)"]
        == 4
    )
    assert any("response spans" in n for n in rep.notes)  # what the SDK's own export leaves out is said


def test_openai_agents_writer_rows_carry_the_responses_model_calls():
    t = _only(import_file(AGENTS / "writer_rows.jsonl")[1])
    llms = t.find(kind="llm")
    assert len(llms) == 4 and all(s.model for s in llms) and all(s.inputs is not None for s in llms)
    assert [c["name"] for s in llms for c in plain(s.attrs.get("tool_calls") or [])][-2:] == [
        "lookup_order",
        "issue_refund",
    ]
    assert plain(t.output) == "Order 7 was already refunded on Dec 3, so there is nothing more to refund."


def test_openai_agents_backend_batch_is_detected():
    rows = [json.loads(line) for line in (AGENTS / "sdk_export.jsonl").read_text().splitlines()]
    batch = {"data": rows}  # what BackendSpanExporter posts to /v1/traces/ingest
    assert detect([batch]) == "openai-agents"
    assert len(from_openai_agents([batch])[0].spans) == 10


def test_openai_agents_cli_hashes_the_user(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("FIDEN_USER_ID_SALT", "test-salt")
    out = tmp_path / "t.jsonl"
    assert cli.main(["import", "openai-agents", str(AGENTS / "writer_rows.jsonl"), "--out", str(out)]) == 0
    (t,) = TraceStore(out).load()
    assert t.meta["production"]["user"].startswith("u_") and "cust-981" not in out.read_text()
    assert "imported 1 traces from openai-agents" in capsys.readouterr().out


def test_fiden_trace_writer_with_the_sdk(tmp_path, monkeypatch):
    pytest.importorskip("agents")
    from agents import Agent, RunConfig, Runner, function_tool, set_trace_processors, trace

    from fiden.integrations.openai_agents import FidenModelProvider, FidenTraceWriter
    from fiden.llm import ScriptedChat

    monkeypatch.setenv("FIDEN_USER_ID_SALT", "test-salt")

    @function_tool
    def lookup_order(order_id: str) -> dict:
        """Look up an order."""
        return {"order_id": order_id, "status": "refunded"}

    agent = Agent(name="refunds", instructions="Handle refunds.", tools=[lookup_order])
    chat = ScriptedChat(['<tool_call>{"name": "lookup_order", "arguments": {"order_id": "7"}}</tool_call>',
                         "Order 7 was already refunded."])  # fmt: skip
    path = tmp_path / "prod.jsonl"
    set_trace_processors([FidenTraceWriter(path)])
    try:
        with trace("support", group_id="conv-42", metadata={"user_id": "cust-981"}):
            asyncio.run(
                Runner.run(
                    agent, "refund order 7", run_config=RunConfig(model_provider=FidenModelProvider(chat))
                )
            )
    finally:
        set_trace_processors([])
    t = _only(TraceStore(path).load())
    assert t.meta["source"] == "openai-agents" and t.meta["session"] == "conv-42"
    assert t.meta["production"]["user"].startswith("u_") and "cust-981" not in path.read_text()
    assert plain(t.find(kind="tool")[0].output) == {"order_id": "7", "status": "refunded"}


# -- OpenLLMetry (Traceloop) -----------------------------------------------------------------------------


@pytest.mark.parametrize("name", ["openllmetry_0.64.json", "openllmetry_0.40.json"])
def test_openllmetry_traces(name):
    with report.collecting() as rep:
        t = _only(import_file(FIX / "traceloop" / name, "traceloop")[1])
    rep.finish([t])
    assert t.name == "support" and plain(t.inputs) == "Please refund order 7"
    assert plain(t.output) == {"answer": "Order 7 was already refunded on Dec 3."}
    by_name = {s.name: s for s in t.spans}
    assert by_name["refunds"].kind == "agent"  # traceloop.span.kind, not the propagated gen_ai.agent.name
    assert (
        by_name["refund_policy"].kind == "component"
        and by_name["refund_policy"].error == "no policy for status refunded"
    )
    tool = by_name["lookup_order"]
    assert (
        tool.kind == "tool"
        and plain(tool.inputs) == {"order_id": "7"}
        and plain(tool.output)["status"] == "refunded"
    )
    llms = t.find(kind="llm")
    assert [s.model for s in llms] == ["gpt-4o-mini", "gpt-4o-mini"]
    assert [plain(s.usage)["input_tokens"] for s in llms] == [82, 120]
    assert plain(llms[0].attrs["tool_calls"])[0]["name"] == "lookup_order"
    assert t.meta["session"] == "conv-42" and t.meta["user"] == "cust-981"
    assert t.meta["production"] == {"session": "conv-42", "environment": "production", "service": "support-bot",
                                    "version": "2.3.1"}  # fmt: skip
    assert "gen_ai.response.id" in rep.unmapped_fields  # what fiden has no field for is named


def test_openllmetry_is_read_by_the_generic_otlp_importer_too():
    assert import_file(FIX / "traceloop" / "openllmetry_0.64.json")[0] == "otlp"


# -- LangSmith run trees ---------------------------------------------------------------------------------


def test_langsmith_run_tree():
    t = _only(import_file(FIX / "langsmith" / "run_tree.json")[1])
    assert t.name == "support" and plain(t.output) == {"answer": "Already refunded."}
    assert t.meta["thread"] == "conv-42" and t.outcome["feedback"] == {"thumbs": 0.0}
    llm = t.find(kind="llm")[0]
    assert llm.model == "gpt-4o-mini" and plain(llm.usage)["input_tokens"] == 82
    assert [s.name for s in t.find(kind="tool")] == ["lookup_order", "issue_refund"]
    assert t.find(kind="tool")[1].error == "RefundError: order 7 already refunded"


# -- Langfuse blob-storage export ------------------------------------------------------------------------


def test_langfuse_blob_export_directory():
    fmt, traces = import_file(
        FIX / "langfuse" / "blob"
    )  # traces/*.jsonl, observations/*.jsonl.gz, scores/*.json
    assert fmt == "langfuse"
    t1, t2 = sorted(traces, key=lambda t: t.trace_id)
    assert plain(t1.inputs) == {"question": "refund order 7"} and t1.meta["session"] == "conv-42"
    assert (
        t1.meta["release"] == "v2.3.1"
        and t1.meta["environment"] == "production"
        and t1.meta["user"] == "cust-981"
    )
    gen = t1.find(kind="llm")[0]
    assert gen.model == "gpt-4o-mini" and plain(gen.usage) == {
        "input_tokens": 82,
        "output_tokens": 17,
        "total_tokens": 99,
    }
    assert gen.attrs["prompt"] == {"name": "refunds", "version": 3} and gen.attrs["ttft_s"] == 0.3
    assert t1.find(name="issue_refund")[0].error == "RefundError: order 7 already refunded"
    assert t1.outcome["feedback"] == {"resolved": 1.0, "thumbs": 0.0} and t1.outcome["feedback_labels"] == {
        "tone": "curt"
    }
    assert t2.outcome["feedback"] == {"resolved": 1.0}  # a session score reaches every turn


def test_langfuse_blob_events_experiment_item():
    t = _only(import_file(FIX / "langfuse" / "blob_events")[1])
    assert t.meta["experiment"] == {"id": "exp-1", "name": "prompt-v4", "item": "item-9"}
    assert t.outcome["expected"] == {"answer": "Refunded."} and t.meta["release"] == "v2.4.0"


def test_langsmith_v2_rows_are_not_taken_for_langfuse_blob_rows():
    row = {"id": "r1", "trace_id": "r1", "project_id": "p", "start_time": "2026-01-01T00:00:00Z", "run_type": "chain",
           "name": "x", "is_root": True, "dotted_order": "20260101T000000000000Zr1"}  # fmt: skip
    assert detect([row]) == "langsmith"


# -- promptfoo -------------------------------------------------------------------------------------------


def test_promptfoo_config_csv_and_results_give_the_same_cases():
    config = import_cases(PF / "promptfooconfig.yaml")[1]
    results = import_cases(PF / "results.json")[1]
    lines = import_cases(PF / "results.jsonl")[1]
    assert [c.id for c in config] == [c.id for c in results] == [c.id for c in lines]
    first, exact, regex, csv1, csv2 = config
    assert first.inputs == {"question": "Please refund order 7", "order_id": "7"}
    assert first.expected == {"facts": ["already refunded", "Order 7", "Dec 3"]}
    assert first.meta["source"] == "promptfoo" and first.meta["description"] == "refund already issued"
    assert exact.expected == {"answer": "wrong on purpose"}
    assert regex.expected is None and regex.meta["promptfoo"]["unmapped"] == [0, 1, 2]  # kept, not dropped
    assert csv1.expected == {"facts": ["refunded"]} and csv1.meta["promptfoo"]["test"]["metadata"] == {
        "intent": "refund"
    }
    assert csv2.expected == {"answer": "Nov 1"}


def test_promptfoo_results_as_traces():
    traces = from_promptfoo(read_records(PF / "results.json"))
    assert [t.passed for t in traces] == [True, False, True, True, False]
    failed = traces[1]
    assert failed.outcome["score"] == 0.5 and "Expected output" in failed.outcome["detail"]
    assert failed.case_id and failed.meta["group"] == f"promptfoo-case:{failed.case_id}"
    assert failed.outcome["expected"] == {"answer": "wrong on purpose"}
    (call,) = failed.spans
    assert call.kind == "llm" and call.name == "refund-bot" and "What is the status?" in plain(call.inputs)


def test_promptfoo_errored_result_is_a_crash():
    res = json.loads((PF / "results.jsonl").read_text().splitlines()[0])
    res.update(success=False, score=0, failureReason=2, error="Provider timed out", response={})
    (t,) = from_promptfoo([res])
    assert t.passed is False and t.error == "Provider timed out" and t.outcome["detail"].startswith("crashed")


@pytest.mark.parametrize(
    ("cell", "want"),
    [
        ("icontains:refunded", {"type": "icontains", "value": "refunded"}),
        ("not-contains:sorry", {"type": "not-contains", "value": "sorry"}),
        ('contains-any:Dec 3, "a, b"', {"type": "contains-any", "value": ["Dec 3", "a, b"]}),
        ("similar(0.9):hello", {"type": "similar", "value": "hello", "threshold": 0.9}),
        ("similar:hello", {"type": "similar", "value": "hello", "threshold": 0.8}),
        ("llm-rubric(0.5):is polite", {"type": "llm-rubric", "value": "is polite", "threshold": 0.5}),
        ("grade:is polite", {"type": "llm-rubric", "value": "is polite"}),
        ("fn:output.length < 9", {"type": "javascript", "value": "output.length < 9"}),
        ("file://check.py", {"type": "python", "value": "file://check.py"}),
        ("Nov 1", {"type": "equals", "value": "Nov 1"}),
    ],
)
def test_promptfoo_csv_assertions(cell, want):
    assert assertion_from_string(cell) == want


def test_promptfoo_csv_columns(tmp_path):
    (tmp_path / "t.csv").write_text(
        "q,__expected,__expected2,__metric,__threshold,__metadata:tags[],__config:__expected2:threshold,__prefix\n"
        'hi,icontains:hello,similar:hey,greeting,0.5,"a\\,b,c",0.6,> \n'
    )
    (tmp_path / "c.yaml").write_text("providers: [echo]\nprompts: ['{{q}}']\ntests: file://t.csv\n")
    (case,) = import_cases(tmp_path / "c.yaml")[1]
    test = case.meta["promptfoo"]["test"]
    assert test["vars"] == {"q": "hi"} and test["threshold"] == 0.5 and test["options"] == {"prefix": "> "}
    assert test["assert"] == [{"type": "icontains", "value": "hello", "metric": "greeting"},
                              {"type": "similar", "value": "hey", "threshold": 0.6, "metric": "greeting"}]  # fmt: skip
    assert test["metadata"] == {"tags": ["a,b", "c"], "threshold": 0.6}
    assert case.expected == {"facts": ["hello"]}


def test_promptfoo_default_test_and_var_expansion(tmp_path):
    (tmp_path / "c.yaml").write_text(
        "providers: [echo]\nprompts: ['{{q}}']\n"
        "defaultTest: {vars: {lang: en}, assert: [{type: icontains, value: hi}]}\n"
        "tests:\n  - vars: {q: [a, b]}\n    assert: [{type: equals, value: x}]\n"
        "  - vars: {q: c}\n    options: {disableDefaultAsserts: true}\n"
    )
    cases = import_cases(tmp_path / "c.yaml")[1]
    assert [c.inputs for c in cases] == [
        {"lang": "en", "q": "a"},
        {"lang": "en", "q": "b"},
        {"lang": "en", "q": "c"},
    ]
    assert cases[0].expected == {"answer": "x", "facts": ["hi"]} and cases[2].expected is None


def test_promptfoo_trajectory_assertions_map_to_tool_expectations():
    exp, unmapped = expected_of([
        {"type": "trajectory:tool-used", "value": "lookup_order"},
        {"type": "trajectory:tool-args-match", "value": {"name": "issue_refund", "args": {"order_id": "7"}}},
        {"type": "not-trajectory:tool-used", "value": "delete_account"},
        {"type": "trajectory:tool-args-match", "value": {"name": "x", "args": {}, "mode": "exact"}},
        {"type": "trajectory:tool-used", "value": "search_*"},
        {"type": "llm-rubric", "value": "polite"},
    ])  # fmt: skip
    assert exp == {"tool_calls": [{"name": "lookup_order"}, {"name": "issue_refund", "args": {"order_id": "7"}}],
                   "forbidden_tools": ["delete_account"]}  # fmt: skip
    assert unmapped == [3, 4, 5]
    seq, _ = expected_of([{"type": "trajectory:tool-sequence", "value": {"steps": ["a", "b"]}}])
    assert seq == {"tool_calls": [{"name": "a"}, {"name": "b"}], "tool_calls_ordered": True}


def test_promptfoo_expectations_score_with_fiden():
    case = pf_case({"vars": {"q": "refund 7"}, "assert": [
        {"type": "icontains", "value": "ALREADY refunded"},
        {"type": "trajectory:tool-args-match", "value": {"name": "lookup_order", "args": {"order_id": "7"}}}]})  # fmt: skip
    trace = Trace(trace_id="t", name="run", inputs=None, output="Order 7 was already   refunded.", start=0, end=1,
                  spans=[Span(span_id="s", parent_id=None, name="lookup_order", kind="tool", start=0, end=1,
                              inputs=encode({"order_id": "7"}))])  # fmt: skip
    case.meta["source"] = "groundtruth"  # as fiden's expectation store marks confirmed cases
    assert expectation_scorer()(case, plain(trace.output), trace).passed


def test_promptfoo_export_round_trip_and_changes():
    cases = import_cases(PF / "promptfooconfig.yaml")[1]
    tests, left = to_promptfoo(cases)
    assert tests == [c.meta["promptfoo"]["test"] for c in cases] and left == {}  # unchanged: as read
    changed = Case(**{**cases[2].__dict__})
    changed.expected = {"answer": {"value": "42", "match": "number"}, "facts": ["x"], "state": {"k": 1}}
    (test,), left = to_promptfoo([changed])
    types = [a["type"] for a in test["assert"]]
    assert types[:2] == ["javascript", "icontains"] and {"regex", "starts-with"} <= set(
        types
    )  # unmapped kept
    assert left == {"state": 1} and test["metadata"]["fiden_case_id"] == changed.id
    fresh = Case(id="c1", inputs="just text", expected={"tool_calls": [{"name": "a"}, {"name": "b", "args": {"x": 1}}],
                                                        "tool_calls_ordered": True, "forbidden_tools": ["rm"]})  # fmt: skip
    (test,), _ = to_promptfoo([fresh])
    assert test["vars"] == {"input": "just text"}
    assert test["assert"] == [
        {"type": "trajectory:tool-used", "value": "a"},
        {"type": "trajectory:tool-args-match", "value": {"name": "b", "args": {"x": 1}}},
        {"type": "trajectory:tool-sequence", "value": {"mode": "in_order", "steps": ["a", "b"]}},
        {"type": "not-trajectory:tool-used", "value": "rm"},
    ]
    assert pf_case(test).expected == fresh.expected  # and back again


def test_promptfoo_remote_and_code_tests_are_reported_not_fetched(tmp_path):
    (tmp_path / "c.yaml").write_text(
        "providers: [echo]\nprompts: ['{{q}}']\ntests: [https://example.com/t.csv, file://gen.py, missing.yaml]\n"
    )
    with report.collecting() as rep:
        assert import_cases(tmp_path / "c.yaml")[1] == []
    assert len(rep.dropped_records) == 3


# -- the CLI ---------------------------------------------------------------------------------------------


def test_cli_dry_run_and_report(tmp_path, capsys):
    out, rep = tmp_path / "t.jsonl", tmp_path / "rep.json"
    args = ["import", str(FIX / "traceloop" / "openllmetry_0.64.json"), "--out", str(out), "--dry-run"]
    assert cli.main([*args, "--report", str(rep)]) == 0
    text = capsys.readouterr().out
    assert "--dry-run: nothing written" in text and "not mapped:" in text and not out.exists()
    doc = json.loads(rep.read_text())
    assert (
        doc["format"] == "otlp"
        and doc["mapped"]["spans"] == 5
        and "gen_ai.response.id" in doc["unmapped_fields"]
    )


def test_cli_format_positional(tmp_path, capsys):
    with pytest.raises(SystemExit, match="unknown format 'nosuch'"):
        cli.main(["import", "nosuch", str(AGENTS / "sdk_export.jsonl")])
    with pytest.raises(SystemExit, match="--format says"):
        cli.main(["import", "promptfoo", str(AGENTS / "sdk_export.jsonl"), "--format", "otlp"])
    with pytest.raises(SystemExit, match="--header goes with a URL"):
        cli.main(["import", str(AGENTS / "sdk_export.jsonl"), "--header", "X: y"])


def test_cli_promptfoo_cases_and_export(tmp_path, capsys, monkeypatch):
    monkeypatch.chdir(tmp_path)
    assert cli.main(["import", str(PF / "promptfooconfig.yaml")]) == 0  # cases, no runs
    assert len(load_cases(tmp_path / "fiden" / "cases.jsonl")) == 5
    assert (
        cli.main(["import", str(PF / "results.json"), "--out", "pf.jsonl", "--cases", "fiden/cases.jsonl"])
        == 0
    )
    text = capsys.readouterr().out
    assert (
        "wrote 0 test cases" in text
        and "(5 already there)" in text
        and "imported 5 traces from promptfoo" in text
    )
    assert cli.main(["export", "fiden/cases.jsonl", "tests.json", "--format", "promptfoo"]) == 0
    tests = json.loads((tmp_path / "tests.json").read_text())
    assert len(tests) == 5 and tests[0]["description"] == "refund already issued"


def test_cli_export_refuses_a_traces_file(tmp_path):
    save_cases([Case(id="c", inputs={"q": 1}, expected={"answer": "a"})], tmp_path / "cases.jsonl")
    assert (
        cli.main(["export", str(tmp_path / "cases.jsonl"), str(tmp_path / "o.json"), "--format", "promptfoo"])
        == 0
    )
    with pytest.raises(SystemExit, match="not a cases file"):
        cli.main(
            ["export", str(AGENTS / "sdk_export.jsonl"), str(tmp_path / "o.json"), "--format", "promptfoo"]
        )


class _Serve(BaseHTTPRequestHandler):
    body = b""
    seen: list = []

    def do_GET(self):  # noqa: N802
        type(self).seen.append((self.path, self.headers.get("Authorization")))
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Encoding", "gzip")
        self.end_headers()
        self.wfile.write(gzip.compress(self.body))

    def log_message(self, *args):
        pass


def test_cli_import_from_a_url_with_a_header(tmp_path, capsys, monkeypatch):
    monkeypatch.setenv("FIDEN_USER_ID_SALT", "test-salt")
    _Serve.body, _Serve.seen = (AGENTS / "sdk_export.jsonl").read_bytes(), []
    srv = ThreadingHTTPServer(("127.0.0.1", 0), _Serve)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        url = f"http://127.0.0.1:{srv.server_port}/export/traces?token=sekrit"
        out = tmp_path / "t.jsonl"
        assert (
            cli.main(["import", url, "--header", "Authorization: Bearer sekrit-key", "--out", str(out)]) == 0
        )
    finally:
        srv.shutdown()
    assert _Serve.seen == [("/export/traces?token=sekrit", "Bearer sekrit-key")]
    assert "sekrit" not in capsys.readouterr().out
    assert len(TraceStore(out).load()) == 1


def test_url_errors_never_show_credentials():
    from fiden.tracing.sources import fetch_url

    with pytest.raises(SourceError) as exc:
        fetch_url("http://user:pw@127.0.0.1:9/x?key=sekrit", timeout=2)
    assert "sekrit" not in str(exc.value) and "pw" not in str(exc.value)
    with pytest.raises(SourceError, match="not an http"):
        fetch_url("file:///etc/passwd")


def test_read_records_directory_with_gzip(tmp_path):
    (tmp_path / "a").mkdir()
    (tmp_path / "a" / "1.jsonl.gz").write_bytes(gzip.compress(b'{"x": 1}\n{"x": 2}\n'))
    (tmp_path / "2.json").write_text('[{"x": 3}]')
    (tmp_path / "notes.txt").write_text("ignored")
    assert sorted(r["x"] for r in read_records(tmp_path)) == [1, 2, 3]
