"""Raindrop events as fiden traces: `fiden import raindrop` (the Query API, `fiden.tracing.raindrop_api`)
and `fiden import FILE` for what Raindrop exports.

What it reads:

- a bundle `fiden import raindrop --save-raw` wrote (events, each event's spans, signal definitions);
- Query API pages (`GET /v1/events`, `{"data": [...], "meta": {...}}`) or their rows, and
  `GET /v1/traces` pages or rows (span rows carry no event id: they go with `--observations` only
  inside a bundle);
- Raindrop's Parquet exports (Enterprise) as JSON Lines or Parquet (`pip install pyarrow`): event
  files (`event_id`, `event_name`, `ai_input`, `ai_output`, `tool_calls`, `errors`, `signals`, ...)
  and span files (`event_id`, `span_id`, `span_type`, `timestamp`, ...), a span file given with
  `--observations` or mixed into the same file;
- Raindrop's trace downloads, which are ATIF (`fiden.tracing.atif` reads them; each is marked
  `source: raindrop` so `fiden push raindrop` writes back to its events).

How an event maps: one event is one trace, its id the event id (`fiden push raindrop` writes signals
to it), `event_name` the trace's name, `user_input` / `assistant_output` its input and output,
`convo_id` its session (one statistical unit), `user_id` its user (hashed on import unless
`[privacy] user_ids` says otherwise; user traits are not read), `feature_flags` and the
`raindrop.app.*` git properties its production context. With spans, each span is a fiden span
(`LLM_GENERATION` an `llm`, `TOOL_CALL` a `tool`, `INTERNAL` a `component`; `ERROR` an error; tokens,
model, the tool catalog in `ai.prompt.tools`); without, the event is one model call with its tool
calls under it. Signals are feedback: a NEGATIVE signal scores 0, a POSITIVE one 1, any other its
score (else 1: it matched), so `--feedback thumbs_down` fails the events thumbed down. Signals fiden
wrote (`fiden_*`) are never read back as feedback.
"""

from __future__ import annotations

import datetime as dt
from collections import defaultdict
from collections.abc import Callable, Iterable, Mapping
from pathlib import Path
from typing import Any

from fiden.tracing.codec import encode
from fiden.tracing.production import KEY, Production, normalize_flags, otel_tools
from fiden.tracing.raindrop_api import FIDEN_SIGNAL_PREFIX
from fiden.tracing.sources import SourceError, TraceSource
from fiden.tracing.sources._common import finish_trace, maybe_json, number, run_outcome
from fiden.tracing.span import Span, Trace

_KINDS = {
    "LLM_GENERATION": "llm",
    "LLM_GENERATION_STREAM": "llm",
    "TOOL_CALL": "tool",
    "INTERNAL": "component",
}
# event properties that name the build (Raindrop's SDKs, Vercel's trace drain) or the environment
_PROPS = {"commit": ("raindrop.app.commit_sha",), "branch": ("raindrop.app.branch",),
          "dirty": ("raindrop.app.commit_dirty",), "deploy": ("vercel.deployment_id", "deployment_id"),
          "environment": ("environment", "vercel.environment", "env")}  # fmt: skip


def _seconds(v: Any) -> float:
    """A time as Raindrop writes it: ISO 8601, a datetime (Parquet), or epoch seconds, milliseconds,
    microseconds (export `timestamp`) or nanoseconds (Query API `*_ns`)."""
    if isinstance(v, dt.datetime):
        return (v if v.tzinfo else v.replace(tzinfo=dt.UTC)).timestamp()
    x = number(v)  # a number, or its text
    if x is not None:
        return x / 1e9 if x > 1e17 else x / 1e6 if x > 1e14 else x / 1e3 if x > 1e11 else x
    if isinstance(v, str) and v.strip():
        try:
            when = dt.datetime.fromisoformat(v.strip().replace("Z", "+00:00"))
        except ValueError:
            return 0.0
        return (when if when.tzinfo else when.replace(tzinfo=dt.UTC)).timestamp()
    return 0.0


def _obj(v: Any) -> dict:
    v = maybe_json(v)
    return dict(v) if isinstance(v, Mapping) else {}


def _list(v: Any) -> list:
    v = maybe_json(v)
    return list(v) if isinstance(v, list) else []


# -- detection -------------------------------------------------------------------------------------


def _is_event(r: Any) -> bool:
    return isinstance(r, Mapping) and "event_name" in r and ("id" in r or "event_id" in r) and (
        "convo_id" in r or "user_input" in r or "ai_input" in r)  # fmt: skip


def _is_span(r: Any) -> bool:
    return isinstance(r, Mapping) and "span_type" in r and "span_id" in r and (
        "start_time_ns" in r or "event_id" in r)  # fmt: skip


def is_raindrop(first: Any) -> bool:
    if not isinstance(first, Mapping):
        return False
    if first.get("source") == "raindrop" and isinstance(first.get("events"), list):
        return True
    data = first.get("data")
    if isinstance(data, list) and isinstance(first.get("meta"), Mapping) and "has_more" in first["meta"]:
        return bool(data) and (_is_event(data[0]) or _is_span(data[0]))
    return _is_event(first) or _is_span(first)


# -- reading ---------------------------------------------------------------------------------------


def _collect(records: Iterable[Any]) -> tuple[list[dict], dict[str, list[dict]], dict[str, str]]:
    """(events, spans by event id, sentiment by signal name) from bundles, pages and rows."""
    events: list[dict] = []
    spans: dict[str, list[dict]] = defaultdict(list)
    sentiment: dict[str, str] = {}
    loose: list[dict] = []  # Query API span rows: no event id of their own
    for r in records:
        if not isinstance(r, Mapping):
            continue
        if r.get("source") == "raindrop" and isinstance(r.get("events"), list):
            events += [dict(e) for e in r["events"] if isinstance(e, Mapping)]
            for eid, rows in (r.get("spans") or {}).items():
                spans[str(eid)] += [dict(s) for s in rows or [] if isinstance(s, Mapping)]
            for s in r.get("signals") or []:
                if isinstance(s, Mapping) and s.get("name") and s.get("sentiment"):
                    sentiment[str(s["name"])] = str(s["sentiment"]).upper()
            continue
        rows = r["data"] if isinstance(r.get("data"), list) else [r]
        for row in rows:
            if _is_event(row):
                events.append(dict(row))
            elif _is_span(row):
                if row.get("event_id"):
                    spans[str(row["event_id"])].append(dict(row))
                else:
                    loose.append(dict(row))
    if loose:
        raise SourceError("Query API span rows (GET /v1/traces) do not say which event they belong to: read "
                          "them with `fiden import raindrop`, which keeps each event's spans with it")  # fmt: skip
    return events, spans, sentiment


def _event_id(e: Mapping) -> str:
    return str(e.get("id") or e.get("event_id") or "")


def _signals(e: Mapping, sentiment: Mapping[str, str]) -> tuple[dict[str, float], dict[str, str]]:
    """Feedback from an event's signals: {name: score}, and the signals' ids."""
    scores: dict[str, float] = {}
    ids: dict[str, str] = {}
    for s in _list(e.get("signals")):
        name = s.get("name") if isinstance(s, Mapping) else s if isinstance(s, str) else None
        if not name or str(name).startswith(FIDEN_SIGNAL_PREFIX):
            continue
        name = str(name)
        how = sentiment.get(name)
        score = number(s.get("score")) if isinstance(s, Mapping) else None
        scores[name] = (
            0.0 if how == "NEGATIVE" else 1.0 if how == "POSITIVE" else score if score is not None else 1.0
        )
        if isinstance(s, Mapping) and s.get("id"):
            ids[name] = str(s["id"])
    return scores, ids


def _context(e: Mapping) -> Production:
    props = _obj(e.get("properties"))
    found: dict[str, Any] = {"session": e.get("convo_id")}
    for field_, keys in _PROPS.items():
        v = next((props[k] for k in keys if props.get(k) not in (None, "")), None)
        if v is not None:
            found[field_] = v
    p = Production.from_dict(found)
    p.flags = normalize_flags(e.get("feature_flags") or props.get("feature_flags") or {})
    return p


def _span(row: Mapping, fallback_start: float) -> Span:
    start = _seconds(
        row.get("start_time_ns") if row.get("start_time_ns") is not None else row.get("timestamp")
    )
    end = _seconds(row.get("end_time_ns") if row.get("end_time_ns") is not None else row.get("end_timestamp"))
    if not end and number(row.get("duration_ns")) is not None:
        end = (start or fallback_start) + float(row["duration_ns"]) / 1e9
    start = start or fallback_start
    kind = _KINDS.get(str(row.get("span_type") or "").upper(), "component")
    attrs = {**_obj(row.get("attributes")), **_obj(row.get("numeric_attributes"))}
    error = None
    if str(row.get("status") or "").upper() == "ERROR":
        error = str(attrs.get("error.message") or attrs.get("exception.message") or "error")
    s = Span(span_id=str(row.get("span_id")), parent_id=str(row["parent_span_id"]) if row.get("parent_span_id") else None,
             name=str(row.get("span_name") or kind), kind=kind, inputs=encode(maybe_json(row.get("input"))),
             output=encode(maybe_json(row.get("output"))), error=error, start=start, end=max(end or start, start))  # fmt: skip
    put: dict[str, Any] = {"raindrop.span_type": row.get("span_type")}
    if row.get("model"):
        put["model"] = str(row["model"])
    if row.get("provider"):
        put["provider"] = str(row["provider"])
    usage = {k: int(n) for k in ("input_tokens", "output_tokens") if (n := number(row.get(k))) is not None}
    if usage:
        put["usage"] = encode(usage)
    if error:
        put["status"] = "error"
    if row.get("truncated"):
        put["truncated"] = True
    tools, source = otel_tools(attrs)
    if tools is not None and kind == "llm":
        put["tools"] = encode(tools)
        if source:
            put["tools_source"] = source
    put.update({k: v for k, v in attrs.items() if k.startswith(("gen_ai.", "ai.", "raindrop.")) and k not in (
        "ai.prompt.tools", "ai.prompt.tools.source", "gen_ai.tool.definitions")})  # fmt: skip
    s.set(put)
    return s


def _event_spans(e: Mapping, start: float) -> list[Span]:
    """An event without its trace: one model call, its tool calls and error spans under it."""
    eid = _event_id(e)
    model = e.get("model") or e.get("ai_model")
    llm = Span(span_id=f"{eid}:model", parent_id=None, name=str(model or e.get("event_name") or "model"),
               kind="llm", inputs=encode(e.get("user_input") if "user_input" in e else e.get("ai_input")),
               output=encode(e.get("assistant_output") if "assistant_output" in e else e.get("ai_output")),
               start=start, end=start)  # fmt: skip
    put: dict[str, Any] = {}
    if model:
        put["model"] = str(model)
    usage = {k: int(n) for k in ("input_tokens", "output_tokens") if (n := number(e.get(k))) is not None}
    if usage:
        put["usage"] = encode(usage)
    llm.set(put)
    out = [llm]
    errors = {
        str(x.get("span_id")): x
        for x in _list(e.get("error_spans") or e.get("errors"))
        if isinstance(x, Mapping)
    }
    for i, c in enumerate(_list(e.get("tool_calls"))):
        if not isinstance(c, Mapping):
            continue
        at = _seconds(c.get("started_at")) or start
        dur = (number(c.get("duration_ms")) or 0.0) / 1000
        sid = str(c.get("span_id") or f"{eid}:tool-{i}")
        failed = str(c.get("status") or "").upper() == "ERROR"
        err = errors.pop(sid, None)
        t = Span(span_id=sid, parent_id=llm.span_id, name=str(c.get("tool_name") or c.get("name") or "tool"),
                 kind="tool", output=encode(maybe_json(err.get("output_payload"))) if err else None,
                 error=("error" if failed or err else None), start=at, end=at + dur)  # fmt: skip
        if t.error:
            t.set({"status": "error"})
        out.append(t)
    for sid, x in errors.items():
        at = _seconds(x.get("started_at")) or start
        kind = _KINDS.get(str(x.get("span_type") or "").upper(), "component")
        out.append(Span(span_id=sid or f"{eid}:error", parent_id=llm.span_id, name=str(x.get("span_name") or kind),
                        kind=kind, output=encode(maybe_json(x.get("output_payload"))), error="error", start=at,
                        end=at + (number(x.get("duration_ms")) or 0.0) / 1000, attrs={"status": "error"}))  # fmt: skip
    llm.end = max([llm.end, *(s.end for s in out)])
    return out


def _trace(
    e: Mapping, rows: list[dict], sentiment: Mapping[str, str], feedback: str | None, threshold: float
) -> Trace:
    eid = _event_id(e)
    start = _seconds(e.get("timestamp"))
    spans = [_span(r, start) for r in rows] if rows else _event_spans(e, start)
    ids = {s.span_id for s in spans}
    for s in spans:
        if s.parent_id and s.parent_id not in ids:
            s.parent_id = None  # a span whose parent Raindrop did not keep
    scores, signal_ids = _signals(e, sentiment)
    ctx = _context(e)
    meta: dict[str, Any] = {"source": "raindrop", "raindrop": {
        k: v for k, v in {"event_ids": [eid], "trace_id": next((r.get("trace_id") for r in rows if r.get("trace_id")), None),
                          "project_id": e.get("project_id"), "topics": _list(e.get("topics")) or None,
                          "signals": signal_ids or None, "received_at": e.get("received_at"),
                          "custom_event_id": e.get("custom_event_id"),
                          "attachments": (_list(e.get("input_attachments")) + _list(e.get("output_attachments"))) or None,
                          }.items() if v}}  # fmt: skip
    props = {k: v for k, v in _obj(e.get("properties")).items()
             if not any(k in keys for keys in _PROPS.values()) and k != "feature_flags"}  # fmt: skip
    if props:
        meta["raindrop"]["properties"] = props
    if e.get("user_id"):
        meta["user"] = str(e["user_id"])  # raw here: `fiden import` stores it as [privacy] user_ids says
    if ctx.session:
        meta["session"] = ctx.session
        meta["group"] = f"raindrop-convo:{ctx.session}"
    if ctx.to_dict():
        meta[KEY] = ctx.to_dict()
    t = Trace(trace_id=eid, name=str(e.get("event_name") or "event"),
              inputs=encode(e.get("user_input") if "user_input" in e else e.get("ai_input")),
              output=encode(e.get("assistant_output") if "assistant_output" in e else e.get("ai_output")),
              start=start, spans=spans, meta=meta)  # fmt: skip
    t.outcome = run_outcome(None, scores, feedback, threshold)
    return finish_trace(t)


def from_raindrop(records: list[Any], feedback: str | None = None, threshold: float = 0.5,
                  observations: str | Path | None = None) -> list[Trace]:  # fmt: skip
    """Traces from Raindrop bundles, Query API pages or rows, or export rows (see the module doc);
    `observations`: a span export file to join by event id."""
    if observations:
        from fiden.tracing.sources import read_records

        records = [*records, *read_records(observations)]
    events, spans, sentiment = _collect(records)
    seen: dict[str, dict] = {}
    for e in events:
        if _event_id(e):
            seen.setdefault(_event_id(e), e)
    for eid in spans:  # a span file without its event file: a trace per event, from its spans alone
        if eid not in seen:
            seen[eid] = {"event_id": eid, "event_name": next((r.get("span_name") for r in spans[eid]
                                                              if not r.get("parent_span_id")), "event")}  # fmt: skip
    return sorted((_trace(e, spans.get(eid, []), sentiment, feedback, threshold) for eid, e in seen.items()),
                  key=lambda t: t.start)  # fmt: skip


def _to_traces(
    records: list[Any], feedback: str | None = None, threshold: float = 0.5, **options: Any
) -> list[Trace]:
    return from_raindrop(records, feedback, threshold, options.get("observations"))


def _fetch(o: Any, say: Callable[[str], None]) -> dict:
    """`fiden import raindrop`: events since --since, each event's spans and the signal definitions."""
    from fiden.tracing.raindrop_api import DEFAULT_RATE, RaindropError, RaindropQueryAPI, fetch

    try:
        api = RaindropQueryAPI.from_env(
            project=o.project, per_minute=DEFAULT_RATE if o.rate is None else o.rate
        )
        say(f"reading {api.host} (project {api.project})")
        return fetch(api, o.since, o.until, trace=o.trace, user=getattr(o, "user", None), convo=o.session,
                     max_events=getattr(o, "max_events", None), progress=lambda m: say("  " + m))  # fmt: skip
    except RaindropError as exc:
        raise SourceError(str(exc)) from None


# before Braintrust and ATIF: a Raindrop bundle has `events`, as a Braintrust page does
SOURCE = TraceSource("raindrop", "a Raindrop export", is_raindrop, _to_traces, _fetch, order=15)
