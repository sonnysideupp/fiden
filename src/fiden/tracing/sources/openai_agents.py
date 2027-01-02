"""The OpenAI Agents SDK's own traces: what its tracing processors receive, as `Trace.export()` and
`Span.export()` dicts (openai-agents 0.30, `agents/tracing/traces.py`, `spans.py`, `span_data.py`).

A file is those dicts one per line (what a processor that writes `span.export()` to disk produces),
or the batches the SDK's `BackendSpanExporter` posts (`{"data": [...]}`), in any order. A trace is
`{"object": "trace", "id", "workflow_name", "group_id", "metadata"}`; a span is `{"object":
"trace.span", "id", "trace_id", "parent_id", "started_at", "ended_at", "span_data", "error"}` with
`span_data.type` one of:

- `agent` (name, handoffs, tools, output_type): an agent span, named after the agent;
- `generation` (input and output messages, model, model_config, usage, tools): a Chat Completions
  model call, with its messages, the tool calls it asked for, the tools it was given and its tokens;
- `response` (response_id, usage): a Responses API model call. The SDK's export carries no input,
  output or model for it (they stay on the live span); `FidenTraceWriter` writes them as
  `response` (the `Response`, as `model_dump`) and `input`, and they are read when present;
- `function` (name, input, output, mcp_data): a tool call, its JSON arguments and its result (which
  the SDK exports as `str(output)`: a Python dict's repr is read back as the dict);
- `handoff` (from_agent, to_agent), `guardrail` (name, triggered), `mcp_tools` (server, result),
  `custom` (name, data), `speech_group`: components;
- `transcription` and `speech`: model calls (their audio is left out: it is bulk, not behavior);
- `custom` spans named `task` and `turn` (`data.sdk_span_type`): the SDK's run and turn grouping.
  The task span is the run; a turn span is left out and its model and tool calls hang off its
  agent, with the turn number kept on each (`attrs.turn`).

A span's `error` (`{"message", "data"}`) is its error; an errored root is a crashed run. The
trace's `group_id` (the SDK's "link multiple traces from the same conversation") is the session, so
a conversation's turns share a split and a bootstrap draw. Its `metadata` is the run's properties,
except the end user (`user_id`, `user`, `userId`: stored hashed by `fiden import`, as
`[privacy] user_ids` says) and the build (`environment`, `release` or `version`, `commit`,
`branch`, `deploy`), which are the production context."""

from __future__ import annotations

import ast
import json
from collections import defaultdict
from typing import Any

from fiden.tracing.codec import encode
from fiden.tracing.production import Production, tool_definitions
from fiden.tracing.sources import TraceSource, report
from fiden.tracing.sources._common import finish_trace, maybe_json, parse_time, run_outcome
from fiden.tracing.span import Span, Trace
from fiden.tracing.tree import detach_root, pick_root

_USER_KEYS = ("user_id", "user", "userId", "end_user_id")
_BUILD_KEYS = {"environment": "environment", "release": "version", "version": "version", "commit": "commit",
               "branch": "branch", "deploy": "deploy"}  # fmt: skip
_COMPONENT_TYPES = ("handoff", "guardrail", "custom", "mcp_tools", "speech_group")


def _obj(v: Any) -> dict[str, Any]:
    """`v` if it is a JSON object, else an empty one: a field read from a file may hold anything."""
    return v if isinstance(v, dict) else {}


def _obj_or_none(v: Any) -> dict[str, Any] | None:
    return v if isinstance(v, dict) else None


def is_agents_record(r: Any) -> bool:
    return isinstance(r, dict) and r.get("object") in ("trace", "trace.span")


def _detect(first: dict) -> bool:
    if is_agents_record(first):
        return True
    data = first.get("data")  # a BackendSpanExporter batch
    return "id" not in first and isinstance(data, list) and bool(data) and is_agents_record(data[0])


def agents_records(doc: Any) -> list[dict]:
    """The trace and span dicts in one record: a batch (`{"data": [...]}`) or one dict."""
    if isinstance(doc, list):
        return [x for d in doc for x in agents_records(d)]
    if not isinstance(doc, dict):
        return []
    if "object" not in doc and isinstance(doc.get("data"), list):
        return [x for x in doc["data"] if isinstance(x, dict)]
    return [doc]


def _usage(u: Any) -> dict | None:
    """The SDK's usage (`model_usage_to_span_usage`: input/output/total tokens with
    `input_tokens_details.cached_tokens` / `cache_write_tokens` and
    `output_tokens_details.reasoning_tokens`) in fiden's names; a Chat Completions usage
    (prompt/completion tokens) too."""
    if not isinstance(u, dict):
        return None
    i = u.get("input_tokens", u.get("prompt_tokens"))
    o = u.get("output_tokens", u.get("completion_tokens"))
    if not isinstance(i, int) and not isinstance(o, int):
        return None
    out: dict[str, int] = {"input_tokens": i if isinstance(i, int) else 0,
                           "output_tokens": o if isinstance(o, int) else 0}  # fmt: skip
    if isinstance(u.get("total_tokens"), int):
        out["total_tokens"] = u["total_tokens"]
    ind = u.get("input_tokens_details") or u.get("prompt_tokens_details") or {}
    outd = u.get("output_tokens_details") or u.get("completion_tokens_details") or {}
    for key, src, field in (("cache_read_input_tokens", ind, "cached_tokens"),
                            ("cache_write_input_tokens", ind, "cache_write_tokens"),
                            ("reasoning_tokens", outd, "reasoning_tokens")):  # fmt: skip
        if isinstance(src, dict) and isinstance(src.get(field), int):
            out[key] = src[field]
    return out


def _tool_output(v: Any) -> Any:
    """A function span's output: the SDK exports `str(output)`, so JSON is read as JSON and a Python
    literal (a dict's repr) as that literal; anything else stays text."""
    if not isinstance(v, str):
        return v
    parsed = maybe_json(v)
    if parsed is not v:
        return parsed
    if v[:1] in "[{(" and len(v) <= 1_000_000:
        try:
            return ast.literal_eval(v)  # literals only: never runs code
        except (ValueError, SyntaxError, MemoryError, RecursionError):
            return v
    return v


def _chat_tool_calls(messages: Any) -> list[dict] | None:
    """The tool calls in Chat Completions output messages, as `{"id", "name", "arguments"}`."""
    calls = []
    for m in messages if isinstance(messages, list) else []:
        for c in (m.get("tool_calls") or []) if isinstance(m, dict) else []:
            c = _obj(c)
            fn = _obj(c.get("function"))
            call = {"id": c.get("id"), "name": fn.get("name"), "arguments": maybe_json(fn.get("arguments"))}
            calls.append({k: v for k, v in call.items() if v is not None})
    return calls or None


def _response_tool_calls(output: Any) -> list[dict] | None:
    """The function calls in a Responses API output, as `{"id", "name", "arguments"}`."""
    calls = []
    for item in output if isinstance(output, list) else []:
        if isinstance(item, dict) and item.get("type") == "function_call":
            call = {
                "id": item.get("call_id"),
                "name": item.get("name"),
                "arguments": maybe_json(item.get("arguments")),
            }
            calls.append({k: v for k, v in call.items() if v is not None})
    return calls or None


def _error(e: Any) -> str | None:
    if not isinstance(e, dict):
        return str(e) if e else None
    msg = str(e.get("message") or "error")
    data = e.get("data")
    detail = data.get("error") if isinstance(data, dict) and data.get("error") else data
    if detail in (None, "", {}):
        return msg
    return f"{msg}: {detail if isinstance(detail, str) else json.dumps(detail, default=str)}"


def _span(r: dict, parent: str | None) -> Span | None:
    """One span export as a fiden span, or None for the SDK's turn grouping."""
    d = _obj(r.get("span_data"))
    kind_raw = str(d.get("type") or "custom")
    attrs: dict[str, Any] = {"source": "openai-agents", "sdk_type": kind_raw}
    inputs: Any = None
    output: Any = None
    if kind_raw == "agent":
        kind, name = "agent", str(d.get("name") or "agent")
        for k in ("handoffs", "tools", "output_type"):
            if d.get(k) not in (None, []):
                attrs[k] = d[k]
    elif kind_raw == "generation":
        kind, name = "llm", str(d.get("model") or "llm")
        inputs, output = d.get("input"), d.get("output")
        attrs["model"] = d.get("model")
        attrs["usage"] = encode(_usage(d.get("usage")))
        if calls := _chat_tool_calls(output):
            attrs["tool_calls"] = encode(calls)
        if (tools := tool_definitions(d.get("tools"))) is not None:
            attrs["tools"] = encode(tools)
        if isinstance(d.get("model_config"), dict) and (
            cfg := {k: v for k, v in d["model_config"].items() if v is not None}
        ):
            attrs["model_config"] = encode(cfg)
    elif kind_raw == "response":
        resp = _obj_or_none(d.get("response"))
        kind = "llm"
        attrs["response_id"] = d.get("response_id") or (resp or {}).get("id")
        attrs["usage"] = encode(_usage(d.get("usage") or (resp or {}).get("usage")))
        if resp is None:
            name = "llm"
            report.note("response spans in the SDK's own export carry only the response id and token counts, not "
                        "the model, messages or tool calls; FidenTraceWriter records those")  # fmt: skip
        else:
            name = str(resp.get("model") or "llm")
            attrs["model"] = resp.get("model")
            inputs = d.get("input")
            if resp.get("instructions"):
                inputs = [{"role": "system", "content": resp["instructions"]},
                          *(inputs if isinstance(inputs, list) else [{"role": "user", "content": inputs}])]  # fmt: skip
            output = resp.get("output")
            if calls := _response_tool_calls(output):
                attrs["tool_calls"] = encode(calls)
            if (tools := tool_definitions(resp.get("tools"))) is not None:
                attrs["tools"] = encode(tools)
            why = (
                (resp.get("incomplete_details") or {}).get("reason")
                if isinstance(resp.get("incomplete_details"), dict)
                else None
            )
            if why or resp.get("status"):
                attrs["finish_reason"] = why or resp.get("status")
    elif kind_raw == "function":
        kind, name = "tool", str(d.get("name") or "tool")
        inputs, output = maybe_json(d.get("input")), _tool_output(d.get("output"))
        if d.get("mcp_data"):
            attrs["mcp"] = encode(d["mcp_data"])
    elif kind_raw == "handoff":
        kind, name = "component", f"handoff:{d.get('from_agent')}->{d.get('to_agent')}"
        inputs, output = {"from_agent": d.get("from_agent")}, {"to_agent": d.get("to_agent")}
    elif kind_raw == "guardrail":
        kind, name = "component", f"guardrail:{d.get('name')}"
        output = {"triggered": bool(d.get("triggered"))}
        attrs["triggered"] = bool(d.get("triggered"))
    elif kind_raw == "mcp_tools":
        kind, name = "component", f"mcp_tools:{d.get('server')}"
        output = d.get("result")
    elif kind_raw == "transcription":
        kind, name = "llm", str(d.get("model") or "transcription")
        attrs["model"] = d.get("model")
        fmt = d.get("input", {}).get("format") if isinstance(d.get("input"), dict) else None
        inputs, output = {"audio_format": fmt}, d.get("output")
        report.note("transcription and speech spans are kept without their audio")
    elif kind_raw == "speech":
        kind, name = "llm", str(d.get("model") or "speech")
        attrs["model"] = d.get("model")
        fmt = d.get("output", {}).get("format") if isinstance(d.get("output"), dict) else None
        inputs, output = d.get("input"), {"audio_format": fmt}
        report.note("transcription and speech spans are kept without their audio")
    elif kind_raw == "custom":
        data = _obj(d.get("data"))
        if data.get("sdk_span_type") == "turn":
            return None
        kind, name = "component", str(d.get("name") or "custom")
        output = data if data.get("sdk_span_type") != "task" else None
        if data.get("sdk_span_type") == "task":
            attrs["name"] = data.get("name")
            if (u := _usage(data.get("usage"))) is not None:
                attrs["run_usage"] = u  # the run's total: its model calls carry their own, so not `usage`
    elif kind_raw == "speech_group":
        kind, name = "component", "speech_group"
        inputs = d.get("input")
    else:
        kind, name = "component", kind_raw
        output = {k: v for k, v in d.items() if k != "type"}
        report.unmapped(f"span_data.type={kind_raw}")
    start = parse_time(r.get("started_at"))
    return Span(
        span_id=str(r.get("id")),
        parent_id=parent,
        name=name,
        kind=kind,
        inputs=encode(inputs),
        output=encode(output),
        error=_error(r.get("error")),
        start=start,
        end=max(parse_time(r.get("ended_at")) or start, start),
        attrs={k: v for k, v in attrs.items() if v is not None},
    )


def _production(meta: dict) -> tuple[Production, Any, dict]:
    """(the build context, the raw user id, the rest as the run's properties) of a trace's metadata."""
    build = Production.from_dict(
        {f: meta[k] for k, f in _BUILD_KEYS.items() if meta.get(k) not in (None, "")}
    )
    user = next((meta[k] for k in _USER_KEYS if meta.get(k) not in (None, "")), None)
    rest = {k: v for k, v in meta.items() if k not in _USER_KEYS and k not in _BUILD_KEYS}
    return build, user, rest


def from_openai_agents(
    records: list[Any], feedback: str | None = None, threshold: float = 0.5
) -> list[Trace]:
    """Traces from the SDK's trace and span exports, in any order and mix of files and batches."""
    heads: dict[str, dict] = {}
    rows: dict[str, list[dict]] = defaultdict(list)
    for r in agents_records(list(records)):
        if r.get("object") == "trace" and r.get("id"):
            heads[str(r["id"])] = r
        elif r.get("object") == "trace.span" and r.get("trace_id") and r.get("id"):
            rows[str(r["trace_id"])].append(r)
        else:
            report.dropped("records that are neither a trace nor a span export")
    if empty := len(set(heads) - set(rows)):
        report.dropped(
            "trace exports without any span (tracing was disabled, or the spans were not written)", empty
        )
    traces = []
    for tid, group in rows.items():
        by_id = {str(r["id"]): r for r in group}  # a span written twice keeps its last copy
        turns = {sid: r for sid, r in by_id.items()
                 if isinstance((r.get("span_data") or {}).get("data"), dict)
                 and r["span_data"]["data"].get("sdk_span_type") == "turn"}  # fmt: skip
        if turns:
            report.dropped(
                "turn spans (the SDK's per-turn grouping; their model and tool calls are kept)", len(turns)
            )

        def parent_of(r: dict, turns: dict = turns, by_id: dict = by_id) -> str | None:
            p = r.get("parent_id")
            while p and p in turns:  # a turn is left out: its children hang off its parent
                p = turns[p].get("parent_id")
            return str(p) if p and p in by_id else None

        spans, orphans = [], 0
        for sid, r in by_id.items():
            if sid in turns:
                continue
            if r.get("parent_id") and r["parent_id"] not in by_id:
                orphans += 1
            s = _span(r, parent_of(r))
            if s is None:
                continue
            turn = turns.get(str(r.get("parent_id") or ""))
            if turn is not None and isinstance(n := turn["span_data"]["data"].get("turn"), int):
                s.attrs["turn"] = n
            spans.append(s)
        if not spans:
            continue
        _place_in_agents(spans)
        root = pick_root(([s for s in spans if s.parent_id is None and not by_id[s.span_id].get("parent_id")],
                          [s for s in spans if s.parent_id is None], spans), key=lambda s: s.start)  # fmt: skip
        body = detach_root(spans, root)
        head = heads.get(tid) or {}
        meta_in = _obj(head.get("metadata"))
        build, user, props = _production(meta_in)
        meta: dict[str, Any] = {"source": "openai-agents"}
        if head.get("group_id"):
            meta["session"] = str(head["group_id"])
            meta["group"] = f"session:{head['group_id']}"
            build.session = str(head["group_id"])
        if user is not None:
            meta["user"] = str(user)  # stored as `[privacy] user_ids` says by `fiden import`
        if build.to_dict():
            meta["production"] = build.to_dict()
        if props:
            meta["properties"] = props
        if orphans:
            meta["orphan_spans"] = orphans
        root_row = by_id[root.span_id]
        task = (root_row.get("span_data") or {}).get("data") if root.kind == "component" else None
        name = head.get("workflow_name") or (task or {}).get("name") or root.name
        trace = Trace(trace_id=tid, name=str(name), inputs=root.inputs, output=root.output, error=root.error,
                      start=root.start, end=max(s.end for s in spans), spans=body, meta=meta)  # fmt: skip
        if trace.inputs is None or trace.output is None:
            _io_from_spans(trace)
        trace.outcome = run_outcome(trace.error, {}, feedback, threshold)
        traces.append(finish_trace(trace))
    return sorted(traces, key=lambda t: t.start)


def _place_in_agents(spans: list[Span]) -> None:
    """Each span's component: the agent it ran in (its nearest agent ancestor), so a handoff, a
    guardrail or an MCP listing belongs to the agent that made it, as its model and tool calls do."""
    by_id = {s.span_id: s for s in spans}
    for s in spans:
        if s.kind == "agent" or s.component is not None:
            continue
        p = by_id.get(s.parent_id or "")
        while p is not None and p.kind != "agent":
            p = by_id.get(p.parent_id or "")
        if p is not None:
            s.component = p.name


def _io_from_spans(trace: Trace) -> None:
    """The run's input and output where the root span has none (the SDK's task span records
    neither): the first model call's last user message, and the last model call's reply text."""
    from fiden.tracing.codec import plain

    calls = [s for s in trace.spans if s.kind == "llm"]
    if trace.inputs is None and calls:
        msgs = plain(calls[0].inputs)
        users = (
            [m for m in msgs if isinstance(m, dict) and m.get("role") == "user"]
            if isinstance(msgs, list)
            else []
        )
        if users:
            trace.inputs = encode(users[-1].get("content"))
    if trace.output is None and calls:
        text = _reply_text(plain(calls[-1].output))
        if text:
            trace.output = encode(text)


def _reply_text(output: Any) -> str | None:
    """The assistant text in Chat Completions messages or Responses API output items."""
    parts: list[str] = []
    for m in output if isinstance(output, list) else []:
        if not isinstance(m, dict):
            continue
        content = m.get("content")
        if isinstance(content, str):
            parts.append(content)
        for c in content if isinstance(content, list) else []:
            if isinstance(c, dict) and c.get("type") in ("output_text", "text") and c.get("text"):
                parts.append(str(c["text"]))
    return "\n".join(parts) or None


def _to_traces(
    records: list[Any], feedback: str | None = None, threshold: float = 0.5, **_: Any
) -> list[Trace]:
    return from_openai_agents(records, feedback, threshold)


SOURCE = TraceSource("openai-agents", "an OpenAI Agents SDK export", _detect, _to_traces, order=25)
