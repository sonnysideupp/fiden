"""Langfuse: v4 observation rows (`/api/public/v2/observations`) with v3 scores, each trace's tree
rebuilt and its turns grouped by session; exports of the removed v3 API (traces with nested or
separate observations) still import, and so do Langfuse's blob-storage exports (snake_case rows of
its traces, observations, events and scores tables). `fiden.tracing.langfuse_api` fetches them."""

from __future__ import annotations

import json
from collections import defaultdict
from collections.abc import Callable
from pathlib import Path
from typing import Any

from fiden.tracing.codec import encode
from fiden.tracing.langfuse_api import FIDEN_ENVIRONMENT
from fiden.tracing.sources import SourceError, TraceSource
from fiden.tracing.sources._common import (
    Scores,
    amount,
    finish_trace,
    maybe_json,
    number,
    parse_time,
    placement,
    run_outcome,
)
from fiden.tracing.sources.langsmith import is_langsmith_page, langsmith_row_kind
from fiden.tracing.span import Span, Trace
from fiden.tracing.tree import detach_root, pick_root

# -- Langfuse --------------------------------------------------------------------------------------------
#
# Langfuse v4 (Cloud since 2026-11-16) has no trace or session objects: one flat, append-only table of
# observations, each row carrying its trace's attributes (session, user, tags, release, trace name).
# Rows come from GET /api/public/v2/observations (cursor pages, newest first) and scores from
# GET /api/public/v3/scores, where a score names what it is about in `subject`. Traces are rebuilt
# here: rows grouped by `traceId`, the tree from `parentObservationId`, the trace's input and output
# from its root observation (https://langfuse.com/faq/all/deprecated-api-migration).
# Exports of the removed v3 API (trace objects with nested or separately listed observations and
# scores) still import: every row is classified on its own, so a file may mix the two.

_LANGFUSE_KIND = {
    "GENERATION": "llm",
    "TOOL": "tool",
    "AGENT": "agent",
    "RETRIEVER": "retriever",
    "EMBEDDING": "retriever",
    "SPAN": "component",
    "CHAIN": "component",
    "EVENT": "component",
    "EVALUATOR": "component",
    "GUARDRAIL": "component",
}


# Langfuse's blob-storage export (Settings > Integrations > Blob Storage: S3, GCS or Azure; JSON, JSONL,
# CSV or Parquet files, optionally gzipped) writes ClickHouse rows with the tables' snake_case column
# names, one folder per table. The columns, as langfuse/langfuse e83606d defines them:
# - traces (packages/shared/src/domain/export-field-groups.ts, TRACE_EXPORT_FIELDS): id, timestamp,
#   name, environment, project_id, metadata, user_id, session_id, release, version, public,
#   bookmarked, tags, input, output, created_at, updated_at;
# - observations (observation-field-groups.ts, LEGACY_OBSERVATION_EXPORT_FIELDS): id, trace_id,
#   project_id, environment, type, parent_observation_id, start_time, end_time, name, metadata, level,
#   status_message, version, input, output, provided_model_name, model_parameters, usage_details,
#   cost_details, completion_start_time, prompt_name, prompt_version, total_cost, latency and
#   time_to_first_token (seconds), model_id, created_at, updated_at, prompt_id, tool_calls,
#   tool_call_names, tool_definitions, usage_pricing_tier_name;
# - observations_v2, the v4 events table (repositories/events-selects.ts): the same, with the trace's
#   user_id, session_id, trace_name, tags and release on every row;
# - scores (SCORE_EXPORT_CORE_FIELDS): id, timestamp, project_id, environment, trace_id,
#   observation_id, session_id, dataset_run_id, name, value, source, comment, data_type,
#   string_value, created_at, updated_at (and metadata, author_user_id, ... when asked for).
# Each row is renamed to the public API's camelCase and read as the API's rows are.
_BLOB_NAMES = {
    "trace_id": "traceId", "parent_observation_id": "parentObservationId", "start_time": "startTime",
    "end_time": "endTime", "status_message": "statusMessage", "provided_model_name": "model",
    "model_parameters": "modelParameters", "usage_details": "usageDetails", "cost_details": "costDetails",
    "total_cost": "totalCost", "completion_start_time": "completionStartTime", "prompt_name": "promptName",
    "prompt_version": "promptVersion", "prompt_id": "promptId", "time_to_first_token": "timeToFirstToken",
    "model_id": "modelId", "user_id": "userId", "session_id": "sessionId", "trace_name": "traceName",
    "observation_id": "observationId", "data_type": "dataType", "string_value": "stringValue",
    "dataset_run_id": "datasetRunId", "created_at": "createdAt", "updated_at": "updatedAt",
    "project_id": "projectId", "tool_definitions": "toolDefinitions", "tool_calls": "toolCalls",
    "tool_call_names": "toolCallNames", "is_app_root": "isRootObservation",
    "experiment_id": "experimentId", "experiment_name": "experimentName",
    "experiment_item_id": "experimentItemId",
    "experiment_item_expected_output": "expectedOutput",
}  # fmt: skip
_BLOB_MARKS = (
    "parent_observation_id",
    "observation_id",
    "start_time",
    "data_type",
    "bookmarked",
    "session_id",
)


# a LangSmith v2 run row also has snake_case project_id and start_time, and always one of these
_LANGSMITH_MARKS = ("run_type", "dotted_order", "parent_run_id", "parent_run_ids", "run_id")


def is_blob_row(r: Any) -> bool:
    """A row of Langfuse's blob-storage export: the tables' snake_case columns, with `project_id`."""
    return (
        isinstance(r, dict)
        and "project_id" in r
        and "projectId" not in r
        and any(k in r for k in _BLOB_MARKS)
        and not any(k in r for k in _LANGSMITH_MARKS)
    )


def from_blob_rows(r: dict) -> list[dict]:
    """A blob-storage export row with the public API's names. A row of the events table that is an
    experiment item's root (`experiment_item_root_span_id` is its id) also gives the item, with its
    expected output, as `/experiment-items` would."""
    out = {_BLOB_NAMES.get(k, k): v for k, v in r.items()}
    item_id = out.pop("experimentItemId", None)  # an observation's column here, not an experiment-item record
    if "traceId" not in out and "timestamp" in out and "type" not in out and "dataType" not in out:
        out.setdefault("observations", [])  # a trace row: the observations come in their own table
        for k in ("input", "output"):  # stored JSON text, which the v3 API returned parsed
            if k in out:
                out[k] = _lf_value(out[k])
    rows = [out]
    if item_id and r.get("experiment_item_root_span_id") == r.get("id") and out.get("traceId"):
        item = {"experimentItemId": item_id, "traceId": out["traceId"], "experimentId": out.get("experimentId"),
                "experimentName": out.get("experimentName"), "expectedOutput": out.get("expectedOutput")}  # fmt: skip
        rows.append({k: v for k, v in item.items() if v is not None})
    return rows


def langfuse_row_kind(r: Any) -> str | None:
    """What one Langfuse record is: "observation" (a v2/v4 observation row), "score", "experiment_item",
    "trace" (a v3 trace object), or None."""
    if not isinstance(r, dict):
        return None
    if "experimentItemId" in r:
        return "experiment_item"
    if "dataType" in r or ("value" in r and "name" in r and "source" in r and "startTime" not in r):
        return "score"
    if "observations" in r or "timestamp" in r:
        return "trace"
    if "traceId" in r and "startTime" in r:
        return "observation"
    return None


def langfuse_records(doc: Any) -> list[dict]:
    """The rows in one record of a Langfuse file: an API page (`{"data": [...], "meta": ...}`), a
    `fiden import langfuse --save-raw` bundle, or a row itself."""
    if isinstance(doc, list):
        return [x for d in doc for x in langfuse_records(d)]
    if not isinstance(doc, dict):
        return []
    if isinstance(doc.get("data"), list) and "id" not in doc:
        return [x for x in doc["data"] if isinstance(x, dict)]
    if "id" not in doc and any(isinstance(doc.get(k), list) for k in _BUNDLE_KEYS):
        return [x for k in _BUNDLE_KEYS for x in doc.get(k) or [] if isinstance(x, dict)]
    if is_blob_row(doc):
        return from_blob_rows(doc)
    return [doc]


_BUNDLE_KEYS = ("observations", "scores", "experimentItems")


def _merge_rows(rows: list[dict]) -> list[dict]:
    """One row per observation id. Pages can repeat a row (the API is read while ingestion updates
    it): copies are applied oldest `updatedAt` first, each filling in or replacing fields, so the
    newest, most complete version is kept."""
    by_id: dict[str, dict] = {}
    for r in sorted(rows, key=lambda r: parse_time(r.get("updatedAt"))):  # stable: file order among equals
        key = str(r.get("id"))
        by_id[key] = {**by_id[key], **{k: v for k, v in r.items() if v is not None}} if key in by_id else r
    return list(by_id.values())


def _lf_usage(o: dict) -> dict | None:
    """Token counts: `usageDetails` (keys `input`/`output`, as Langfuse's model-usage docs and SDKs
    write them, or OpenAI-style names), the flat `inputUsage`/`outputUsage`, or v3's `usage`."""
    d = o.get("usageDetails") or o.get("usage") or {}
    if not isinstance(d, dict):
        d = {}

    def first(*vals: Any) -> int | None:
        return next((int(v) for v in vals if isinstance(v, (int, float)) and not isinstance(v, bool)), None)

    i = first(d.get("input"), d.get("input_tokens"), d.get("prompt_tokens"), d.get("promptTokens"),
              o.get("inputUsage"), o.get("promptTokens"))  # fmt: skip
    out = first(d.get("output"), d.get("output_tokens"), d.get("completion_tokens"),
                d.get("completionTokens"), o.get("outputUsage"), o.get("completionTokens"))  # fmt: skip
    total = first(d.get("total"), d.get("total_tokens"), d.get("totalTokens"), o.get("totalUsage"))
    if i is None and out is None and total is None:
        return None
    usage = {"input_tokens": i or 0, "output_tokens": out or 0}
    if total is not None:
        usage["total_tokens"] = total
    return usage


def _lf_value(value: Any) -> Any:
    """An input, output or expected output. The v2 observations API returns them as the raw stored
    strings, JSON-serialized, so a string value arrives quoted; plain text that is not JSON is kept."""
    if isinstance(value, str) and value[:1] == '"':
        try:
            return json.loads(value)
        except ValueError:
            return value
    return maybe_json(value)


def _lf_span(o: dict, parent: str | None) -> Span:
    kind_raw = str(o.get("type") or "SPAN").upper()
    level = str(o.get("level") or "DEFAULT").upper()
    error = (o.get("statusMessage") or "error") if level == "ERROR" else None
    start = parse_time(o.get("startTime"))
    end = parse_time(o.get("endTime"))
    latency = amount(o.get("latency"))
    if not end:  # still running when read, or a point event: use the reported latency if any
        end = start + (latency or 0.0)
    model = o.get("model") or o.get("providedModelName")
    usage = _lf_usage(o)
    cost = amount(o.get("totalCost") if o.get("totalCost") is not None else o.get("calculatedTotalCost"))
    ttft = amount(o.get("timeToFirstToken"))
    attrs: dict[str, Any] = {"langfuse_type": kind_raw.lower()}
    if model:
        attrs["model"] = model
    if usage:
        attrs["usage"] = encode(usage)
    if cost is not None:
        attrs["cost_usd"] = cost
    if ttft is not None:
        attrs["ttft_s"] = ttft
    if level == "WARNING":
        attrs["warning"] = o.get("statusMessage") or "warning"
    if o.get("promptName"):
        attrs["prompt"] = {"name": o["promptName"], "version": o.get("promptVersion")}
    attrs.update(placement(o.get("metadata")))
    return Span(
        span_id=str(o.get("id")),
        parent_id=parent,
        name=str(o.get("name") or kind_raw.lower()).strip(),
        kind=_LANGFUSE_KIND.get(kind_raw, "component"),
        inputs=encode(_lf_value(o.get("input"))),
        output=encode(_lf_value(o.get("output"))),
        error=error,
        start=start,
        end=max(end, start),
        attrs=attrs,
    )


def _lf_trace(
    tid: str,
    rows: list[dict],
    head: dict | None,
    scores: Scores,
    experiments: dict[str, dict],
    feedback: str | None,
    threshold: float,
) -> Trace:
    """One trace from its observation rows. `head` is a v3 trace object (name, input, output,
    session); without one (v4) those come from the root observation and the rows' trace attributes."""
    ids = {str(o.get("id")) for o in rows}

    def parent_of(o: dict) -> str | None:
        p = o.get("parentObservationId")
        return str(p) if p else None

    # The root: the SDK's logical root (which may keep an external parent), else a row without a
    # parent, else the earliest row. A trace with several roots is an integration issue (Langfuse docs);
    # the earliest is the run and the others stay top-level spans.
    tiers = (
        [o for o in rows if o.get("isRootObservation") is True],
        [o for o in rows if parent_of(o) is None],
        rows,
    )
    root = pick_root(tiers, key=lambda o: parse_time(o.get("startTime"))) if rows and head is None else None
    orphans = 0
    spans = []
    for o in rows:
        p = parent_of(o)
        if p is not None and p not in ids:
            orphans += o is not root  # its parent was not exported (another service, outside the window)
            p = None
        spans.append(_lf_span(o, p))
    root_span = next((s for s in spans if root is not None and s.span_id == str(root.get("id"))), None)

    if head is not None:
        name, inputs, output = head.get("name"), head.get("input"), head.get("output")
        start = parse_time(head.get("timestamp"))
        # v3 had no trace error field: an ERROR-level top-level observation is the trace's crash
        top_errors = [s.error for s in spans if s.error and s.parent_id is None]
        error = top_errors[0] if top_errors else None
        attrs_src = head
        # the run ends with its last observation; without any, at start + the trace's `latency` (s)
        latency = number(head.get("latency"))
        end = max((s.end for s in spans), default=start + (latency if latency and latency > 0 else 0.0))
        end = max(end, start)
    else:
        if root is None or root_span is None:
            raise ValueError("a Langfuse trace with neither a head row nor observations")
        name = root.get("traceName") or root.get("name")
        inputs, output = _lf_value(root.get("input")), _lf_value(root.get("output"))
        start, error = root_span.start, root_span.error
        end = max(s.end for s in spans)  # a child can outlive the root (a detached tool call)
        attrs_src = next((o for o in rows if o.get("sessionId")), root)
        spans = detach_root(spans, root_span)
    session = attrs_src.get("sessionId")
    meta: dict[str, Any] = {"source": "langfuse", "langfuse_api": "v3" if head is not None else "v4"}
    for key, field_ in (("user", "userId"), ("environment", "environment"), ("release", "release"),
                        ("version", "version")):  # fmt: skip
        if attrs_src.get(field_):
            meta[key] = attrs_src[field_]
    if attrs_src.get("tags"):
        meta["tags"] = attrs_src["tags"]
    if session:  # one conversation is one statistical unit: its turns share a split and a bootstrap draw
        meta["session"] = str(session)
        meta["group"] = f"langfuse-session:{session}"
    costs = [s.attrs["cost_usd"] for s in spans if "cost_usd" in s.attrs]
    if root_span is not None and root_span not in spans and "cost_usd" in root_span.attrs:
        costs.append(root_span.attrs["cost_usd"])
    if costs:
        meta["cost_usd"] = sum(costs)
    if orphans:
        meta["orphan_spans"] = orphans
    trace = Trace(
        trace_id=tid,
        name=str(name or "trace"),
        inputs=encode(inputs),
        output=encode(output),
        error=error,
        start=start,
        end=end,
        spans=spans,
        meta=meta,
    )
    if head is not None:
        for s in head.get("scores") or []:
            if isinstance(s, dict):
                scores.add(s, tid)
    numeric, labels, correction = scores.for_trace(tid, meta.get("session"))
    trace.outcome = run_outcome(trace.error, numeric, feedback, threshold)
    if labels:
        trace.outcome["feedback_labels"] = labels
    if reasons := scores.reasons(tid, meta.get("session")):
        trace.outcome["feedback_reasons"] = reasons
    item = experiments.get(tid)
    if item is not None:
        meta["experiment"] = {k: item[f] for k, f in (("id", "experimentId"), ("name", "experimentName"),
                              ("item", "experimentItemId")) if item.get(f)}  # fmt: skip
        if item.get("expectedOutput") is not None:
            trace.outcome["expected"] = _lf_value(item["expectedOutput"])
    if correction is not None and "expected" not in trace.outcome:
        trace.outcome["expected"] = _lf_value(correction)  # a reviewer's corrected output
    return finish_trace(trace)


def from_langfuse(
    records: list[dict],
    observations: list[dict] | None = None,
    feedback: str | None = None,
    threshold: float = 0.5,
) -> list[Trace]:
    """Traces from Langfuse records in any mix: v4 observation rows (`/v2/observations`), scores
    (`/v3/scores` or older), experiment items (`/experiment-items`), and v3 trace objects with their
    observations nested or in `observations`. API pages and saved bundles are unpacked first."""
    rows: list[dict] = []
    heads: dict[str, dict] = {}
    scores = Scores()
    experiments: dict[str, dict] = {}
    for r in langfuse_records(list(records) + list(observations or [])):
        kind = langfuse_row_kind(r)
        if kind == "observation" and r.get("environment") == FIDEN_ENVIRONMENT:
            continue  # a gate's experiment trace that `fiden push` wrote, not the agent's traffic
        if kind == "observation":
            rows.append(r)
        elif kind == "score":
            scores.add(r)
        elif kind == "experiment_item" and r.get("traceId"):
            experiments[str(r["traceId"])] = r
        elif kind == "trace" and r.get("id") is not None:
            heads[str(r["id"])] = r
            rows += [{**o, "traceId": o.get("traceId") or r["id"]}
                     for o in r.get("observations") or [] if isinstance(o, dict)]  # fmt: skip
    by_trace: dict[str, list[dict]] = defaultdict(list)
    for o in _merge_rows(rows):
        if o.get("traceId"):
            by_trace[str(o["traceId"])].append(o)
    scores.resolve({str(o.get("id")): tid for tid, obs in by_trace.items() for o in obs})
    out = []
    for tid in dict.fromkeys([*heads, *by_trace]):
        if tid in heads or by_trace[tid]:
            out.append(_lf_trace(tid, by_trace.get(tid, []), heads.get(tid), scores, experiments,
                                 feedback, threshold))  # fmt: skip
    read = {t.trace_id for t in out}
    for tid, item in experiments.items():  # an item whose trace was not read: the item is the trace
        if tid not in read:
            out.append(_lf_item_trace(tid, item, scores, feedback, threshold))
    return sorted(out, key=lambda t: t.start)


def _lf_item_trace(
    tid: str,
    item: dict,
    scores: Scores,
    feedback: str | None,
    threshold: float,
) -> Trace:
    """An experiment item as a trace of its own, when its trace's observations were not read (only
    the experiment's items and scores were, as `fiden verify` does): its input, output and expected
    output, its experiment, and the scores given on its trace. It has no spans."""
    level = str(item.get("level") or "").upper()
    trace = Trace(
        trace_id=tid,
        name=str(item.get("experimentName") or "experiment item"),
        inputs=encode(_lf_value(item.get("input"))),
        output=encode(_lf_value(item.get("output"))),
        error=(item.get("statusMessage") or "ERROR") if level == "ERROR" else None,
        start=parse_time(item.get("startTime")),
        end=parse_time(item.get("endTime")),
        meta={"source": "langfuse", "langfuse_api": "v4"},
    )
    if item.get("environment"):
        trace.meta["environment"] = item["environment"]
    numeric, labels, correction = scores.for_trace(tid, None)
    trace.outcome = run_outcome(trace.error, numeric, feedback, threshold)
    if labels:
        trace.outcome["feedback_labels"] = labels
    if reasons := scores.reasons(tid, None):
        trace.outcome["feedback_reasons"] = reasons
    trace.meta["experiment"] = {k: item[f] for k, f in (("id", "experimentId"), ("name", "experimentName"),
                                ("item", "experimentItemId")) if item.get(f)}  # fmt: skip
    if item.get("expectedOutput") is not None:
        trace.outcome["expected"] = _lf_value(item["expectedOutput"])
    elif correction is not None:
        trace.outcome["expected"] = _lf_value(correction)
    return trace


def _detect(first: dict) -> bool:
    """An API page, a saved bundle, or a row; a LangSmith page or row is LangSmith's even when it
    looks like a Langfuse row too."""
    if isinstance(first.get("data"), list):  # an API page
        return True
    if is_langsmith_page(first):
        return False
    if "id" not in first and any(isinstance(first.get(k), list) for k in _BUNDLE_KEYS):  # a saved bundle
        return True
    if is_blob_row(first):  # a blob-storage export row (LangSmith's rows look alike but have no project_id)
        return True
    return langsmith_row_kind(first) is None and "spans" not in first and langfuse_row_kind(first) is not None


def _to_traces(
    records: list[Any],
    feedback: str | None = None,
    threshold: float = 0.5,
    observations: str | Path | None = None,
    **_: Any,
) -> list[Trace]:
    """`observations`: a file of observations exported separately from the traces."""
    from fiden.tracing.sources import read_json_records

    obs = read_json_records(observations) if observations else None
    return from_langfuse(records, obs, feedback, threshold)


def _fetch(o: Any, say: Callable[[str], None]) -> dict:
    """`fiden import langfuse`: observations, scores and, with --experiments, experiment items."""
    from fiden.tracing.langfuse_api import LangfuseAPI, LangfuseError, fetch

    try:
        api = LangfuseAPI.from_env(per_minute=30 if o.rate is None else o.rate)
        say(f"reading {api.host} (v4 API)")
        return fetch(
            api,
            o.since,
            o.until,
            session=o.session,
            trace=o.trace,
            environment=o.environment,
            max_observations=o.max_observations,
            experiments=o.experiments,
            progress=lambda m: say("  " + m),
        )
    except LangfuseError as exc:
        raise SourceError(str(exc)) from None


SOURCE = TraceSource("langfuse", "a Langfuse export", _detect, _to_traces, _fetch, order=40)
