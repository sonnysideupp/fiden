"""OpenInference as a first-class input: every span kind of the current spec, sessions as the grouping
unit, the execution graph, model and tool details, inline and post-hoc feedback, and the OpenTelemetry
GenAI conventions read the same way, detected per span.

fixtures/openinference/otlp_export.jsonl holds two OTLP/JSON export batches built from the documented
attributes (spec/ in https://github.com/Arize-ai/openinference, and model/gen-ai/registry.yaml in
https://github.com/open-telemetry/semantic-conventions-genai):

- T1, one agent turn in session sess-1 using every OpenInference span kind;
- T2, the session's next turn, carrying the session's thumbs-up;
- T3, a reviewer's post-hoc thumbs-down on T1: an EVALUATOR span linked to T1's root;
- T4, an agent traced with the GenAI conventions only (conversation conv-9);
- T5, one span in both vocabularies."""

import json
import random
from pathlib import Path

from fiden.evals.cases import cases_from_traces, split
from fiden.tracing.codec import plain
from fiden.tracing.importers import (
    GENAI_OPERATIONS,
    OPENINFERENCE_KINDS,
    detect,
    from_otlp,
    import_file,
    otel_kind,
    read_json_records,
    semconv,
)

FIX = Path(__file__).parent / "fixtures" / "openinference"
DOCS = read_json_records(FIX / "otlp_export.jsonl")

# spec/general/span-kinds.md and OpenInferenceSpanKindValues (openinference-semantic-conventions),
# Arize-ai/openinference at 2bd706c (2026-12-23): 11 kinds, plus UNKNOWN, an SDK's fallback.
SPEC_KINDS = {"LLM", "CHAIN", "TOOL", "RETRIEVER", "RERANKER", "EMBEDDING", "AGENT", "GUARDRAIL",
              "EVALUATOR", "PROMPT", "DECISION"}  # fmt: skip


def _traces(**kw):
    return {t.trace_id: t for t in from_otlp(DOCS, **kw)}


def _spans(t):
    return {s.span_id: s for s in t.spans}


def test_every_span_kind_in_the_spec_is_mapped_and_kept():
    assert set(OPENINFERENCE_KINDS) == SPEC_KINDS
    t1 = _traces()["T1"]
    got = {s.name: (s.kind, s.attrs["openinference.span.kind"]) for s in t1.spans}
    assert got == {
        "render system prompt": ("component", "PROMPT"),
        "input guard": ("component", "GUARDRAIL"),
        "embed query": ("retriever", "EMBEDDING"),
        "kb search": ("retriever", "RETRIEVER"),
        "rerank": ("retriever", "RERANKER"),
        "route": ("llm", "DECISION"),
        "ChatAnthropic": ("llm", "LLM"),
        "refund": ("tool", "TOOL"),
        "format answer": ("component", "CHAIN"),
        "judge": ("component", "EVALUATOR"),
        "misc step": ("component", "UNKNOWN"),  # no attribute says more
    }
    # the agent root is the run itself: its kind and graph node move to the trace
    assert "r1" not in _spans(t1) and t1.meta["openinference.span.kind"] == "AGENT"
    assert otel_kind({"openinference.span.kind": "UNKNOWN", "llm.model_name": "m"}) == "llm"
    assert otel_kind({"openinference.span.kind": "guardrail"}) == "component"  # case-insensitive
    assert {otel_kind({"gen_ai.operation.name": op}) for op in ("update_memory", "user_speech")} == {
        "component"
    }
    assert set(GENAI_OPERATIONS.values()) <= {"llm", "retriever", "tool", "agent", "component"}


def test_session_is_the_grouping_unit_for_splits_and_the_bootstrap():
    traces = _traces()
    assert traces["T1"].meta["group"] == traces["T2"].meta["group"] == "session:sess-1"
    assert traces["T4"].meta["group"] == "session:conv-9"  # gen_ai.conversation.id
    assert (traces["T1"].meta["user"], traces["T1"].meta["tags"]) == ("u-7", ["prod"])
    assert "group" not in traces["T5"].meta
    cases = {c.meta["source_trace"]: c for c in cases_from_traces(list(traces.values()), only_failed=False)}
    assert cases["T1"].group == cases["T2"].group == "session:sess-1"
    assert cases["T5"].group == cases["T5"].id  # no session: the trace is its own unit
    for salt in map(str, range(20)):  # whatever the salt, a session never straddles splits
        s = split(list(cases.values()), salt=salt, text=None)
        sides = {name for name in ("train", "val", "test") for c in s[name] if c.group == "session:sess-1"}
        assert len(sides) == 1


def test_graph_nodes_are_kept_for_the_system_graph():
    t1 = _traces()["T1"]
    spans = _spans(t1)
    assert {k: v for k, v in spans["l1"].attrs.items() if k.startswith("graph.")} == {
        "graph.node.id": "llm",
        "graph.node.parent_id": "support",
    }
    assert spans["t1"].attrs["graph.node.name"] == "Refund tool"
    assert (t1.meta["graph.node.id"], t1.meta["graph.node.name"]) == ("support", "Support agent")


def test_model_tokens_cost_tools_documents_and_errors():
    t1, t2 = _traces()["T1"], _traces()["T2"]
    s = _spans(t1)
    llm = s["l1"]
    assert (llm.attrs["model"], llm.attrs["provider"], llm.attrs["cost_usd"]) == (
        "claude-x",
        "anthropic",
        0.0021,
    )
    assert plain(llm.attrs["usage"]) == {
        "input_tokens": 120, "output_tokens": 30, "total_tokens": 150, "cache_read_input_tokens": 100,
    }  # fmt: skip
    assert plain(llm.inputs) == [  # flattened messages, rebuilt
        {"role": "system", "content": "You help with refunds."},
        {"role": "user", "content": "refund order 7"},
    ]
    call = {"id": "call_1", "name": "refund", "arguments": {"order": 7}}
    assert plain(llm.attrs["tool_calls"]) == [call] and plain(llm.output)[0]["tool_calls"] == [call]
    tool = s["t1"]
    assert (tool.name, plain(tool.inputs), tool.attrs["tool_call_id"]) == ("refund", {"order": 7}, "call_1")
    assert tool.error == "RefundError: order 7 already refunded"  # from the exception event
    assert t1.error is None and t1.errored_spans() == [tool]  # a failed tool is not a crashed run
    docs = plain(s["q1"].attrs["documents"])
    assert docs[0] == {
        "id": "kb-1",
        "content": "Refunds within 30 days.",
        "score": 0.91,
        "metadata": {"source": "kb"},
    }
    assert plain(s["q1"].output) == docs and plain(s["q1"].inputs) == "refund policy"
    assert (
        plain(s["k1"].output) == [{"id": "kb-1", "score": 0.97}] and plain(s["k1"].inputs) == "refund policy"
    )
    emb = s["e1"]  # the texts embedded, never the vectors
    assert plain(emb.inputs) == ["refund policy"] and plain(emb.attrs["usage"])["input_tokens"] == 3
    decision = s["d1"]
    assert (decision.attrs["model"], plain(decision.attrs["usage"])) == (
        "jev-1.13.0",
        {"input_tokens": 412, "output_tokens": 2},
    )
    assert plain(decision.output)["answers"]["route"]["answer"] == "refunds"
    prompt = plain(s["p1"].attrs["prompt"])
    assert prompt == {"id": "support/system", "version": "v4", "template": "You help with {topic}.",
                      "variables": {"topic": "refunds"}, "vendor": "phoenix"}  # fmt: skip
    assert plain(s["p1"].inputs) == {"topic": "refunds"}
    assert t1.meta["cost_usd"] == 0.0021 and t2.meta["cost_usd"] == 0.0015  # prompt + completion
    assert (t1.name, plain(t1.inputs), plain(t1.output)) == (
        "support",
        {"question": "refund order 7"},
        "Refund issued.",
    )


def test_inline_and_post_hoc_feedback_most_specific_first():
    traces = _traces(feedback="thumbs")
    t1, t2 = traces["T1"], traces["T2"]
    assert "T3" not in traces  # only an evaluation of T1: no trace of its own
    # T1: the reviewer's span-level thumbs-down (posted later, linked to T1) beats the session's thumbs-up
    assert t1.outcome["feedback"] == {"thumbs": 0.0, "hallucination": 0.0, "correct": 1.0}
    assert t1.outcome["feedback_labels"] == {"thumbs": "down", "hallucination": "factual"}
    assert t1.passed is False and t1.outcome["detail"] == "thumbs = 0"
    assert t1.meta["annotators"] == {"thumbs": "HUMAN", "hallucination": "LLM", "correct": "CODE"}
    assert t2.outcome["feedback"] == {"thumbs": 1.0} and t2.passed is True  # the session's
    t4 = traces["T4"]  # a gen_ai.evaluation.result event
    assert t4.outcome["feedback"] == {"relevance": 0.8} and t4.outcome["feedback_labels"] == {
        "relevance": "relevant"
    }
    assert t4.passed is None  # no thumbs: unscored, not passed


def test_genai_conventions_are_read_the_same_way():
    t4 = _traces()["T4"]
    s = _spans(t4)
    assert t4.name == "invoke_agent planner" and t4.meta["gen_ai.operation.name"] == "invoke_agent"
    assert [(x.kind, x.attrs["gen_ai.operation.name"]) for x in t4.spans] == [
        ("llm", "chat"), ("tool", "execute_tool"), ("retriever", "retrieval"), ("component", "update_memory"),
        ("llm", "chat"),
    ]  # fmt: skip
    chat = s["c4"]
    assert chat.attrs["semconv"] == "genai" and chat.attrs["model"] == "gpt-x"  # what was requested
    assert chat.attrs["provider"] == "openai"
    assert plain(chat.attrs["usage"]) == {
        "input_tokens": 50, "output_tokens": 10, "cache_read_input_tokens": 20, "reasoning_tokens": 4,
    }  # fmt: skip
    assert plain(chat.inputs)[0] == {
        "role": "system",
        "parts": [{"type": "text", "content": "You plan trips."}],
    }
    assert plain(chat.attrs["tool_calls"]) == [{"id": "c9", "name": "search", "arguments": {"q": "BOS-SFO"}}]
    tool = s["x4"]
    assert (tool.name, plain(tool.inputs), plain(tool.output)) == ("search", {"q": "BOS-SFO"}, {"flights": 2})
    assert tool.attrs["tool_call_id"] == "c9"
    ret = s["s4"]
    assert plain(ret.inputs) == "BOS-SFO fares" and [d["id"] for d in plain(ret.attrs["documents"])] == [
        "f-1",
        "f-2",
    ]
    assert s["m4"].error == "timeout"  # error.type when the status has no message


def test_a_span_in_both_vocabularies_reads_openinference_first():
    (b5,) = _traces()["T5"].spans  # a bare model call is its own run
    assert b5.attrs["semconv"] == "openinference+genai"
    assert (b5.attrs["model"], plain(b5.inputs), plain(b5.output)) == ("oi-model", "oi input", "oi output")
    assert plain(b5.attrs["usage"]) == {"input_tokens": 9, "output_tokens": 1}
    assert semconv({"gen_ai.request.model": "m"}) == "genai" and semconv({"service.name": "x"}) is None
    assert semconv({"llm.usage.prompt_tokens": 1}) is None  # OpenLLMetry's own names are not OpenInference


def test_span_order_and_batching_do_not_matter(tmp_path):
    want = {t.trace_id: t.to_dict() for t in from_otlp(DOCS)}
    spans = [s for d in DOCS for rs in d["resourceSpans"] for ss in rs["scopeSpans"] for s in ss["spans"]]
    resource = DOCS[0]["resourceSpans"][0]["resource"]
    for seed in range(5):
        random.Random(seed).shuffle(spans)
        docs = [{"resourceSpans": [{"resource": resource, "scopeSpans": [{"spans": [s]}]}]} for s in spans]
        assert {t.trace_id: t.to_dict() for t in from_otlp(docs)} == want
    path = tmp_path / "export.json"
    path.write_text(json.dumps(DOCS))
    assert detect(read_json_records(path)) == "otlp"
    fmt, traces = import_file(FIX / "otlp_export.jsonl")
    assert fmt == "otlp" and {t.trace_id: t.to_dict() for t in traces} == want


def test_live_openinference_spans_keep_the_same_details():
    from types import SimpleNamespace as NS

    import fiden as fd
    from fiden.integrations.otel import FidenSpanProcessor

    def otel_span(sid, name, parent, attrs):
        return NS(name=name, context=NS(span_id=sid), parent=NS(span_id=parent) if parent else None,
                  attributes=attrs, status=NS(status_code=NS(name="OK"), description=None), events=[])  # fmt: skip

    proc = FidenSpanProcessor()
    guard = otel_span(1, "input guard", None, {"openinference.span.kind": "GUARDRAIL", "input.value": "hi",
                                                "graph.node.id": "guard", "graph.node.parent_id": "support"})  # fmt: skip
    route = otel_span(2, "route", None, {"openinference.span.kind": "DECISION", "decision.model_name": "jev-1",
                                          "decision.token_count.input": 40, "decision.token_count.output": 1})  # fmt: skip
    chat = otel_span(3, "chat", None, {"openinference.span.kind": "LLM", "llm.model_name": "claude-x",
                                        "llm.token_count.prompt": 10, "llm.token_count.completion": 2,
                                        "llm.cost.total": 0.001, "llm.provider": "anthropic"})  # fmt: skip
    with fd.trace("run", {"q": 1}) as t:
        for s in (guard, route, chat):
            proc.on_start(s)
            proc.on_end(s)
    by = {s.name: s for s in t.spans}
    assert by["input guard"].kind == "component" and by["input guard"].attrs["graph.node.id"] == "guard"
    assert by["input guard"].attrs["openinference.span.kind"] == "GUARDRAIL"
    assert by["route"].kind == "llm" and plain(by["route"].attrs["usage"]) == {
        "input_tokens": 40,
        "output_tokens": 1,
    }
    assert (by["chat"].attrs["cost_usd"], by["chat"].attrs["provider"]) == (0.001, "anthropic")
