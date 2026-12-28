"""Braintrust: span rows of project logs and experiments, with their scores and expected outputs, and
dataset records. `fiden.tracing.braintrust_api` fetches them."""

from __future__ import annotations

import json
from collections import defaultdict
from collections.abc import Callable
from typing import Any

from fiden.tracing.braintrust_api import FIDEN_SCORE_PREFIX as BRAINTRUST_FIDEN_PREFIX
from fiden.tracing.braintrust_api import is_fiden_experiment, latest
from fiden.tracing.codec import encode
from fiden.tracing.langfuse_api import FIDEN_SCORE_PREFIX
from fiden.tracing.sources import SourceError, TraceSource
from fiden.tracing.sources._common import Scores, amount, finish_trace, parse_time, placement, run_outcome
from fiden.tracing.span import Span, Trace
from fiden.tracing.tree import detach_root, pick_root

# -- Braintrust ------------------------------------------------------------------------------------------
#
# Braintrust keeps one row per span, in project logs, experiments and datasets alike
# (ProjectLogsEvent, ExperimentEvent and DatasetEvent in the OpenAPI spec): `span_id`, `root_span_id`
# (the trace) and `span_parents` (the parent span ids) place it in its trace; `span_attributes` say
# what it is (`type` llm, tool, function, task, eval, score, ...); `metrics.start`/`end` are Unix
# seconds and `metrics.prompt_tokens`/`completion_tokens`/`tokens` its usage; `scores` maps a name to a
# number in [0, 1] (or null); `expected` is the reference output. Every write is a new version of its
# row (`_xact_id`), so a row read twice keeps its newest version.
#
# A fiden span id is the row's `id` and a trace's id is its root row's `id`: those are what Braintrust
# addresses a score to, so `fiden push braintrust --scores` can write back to them. The Braintrust
# `root_span_id` stays in `meta.braintrust.root_span_id`.

_BRAINTRUST_KIND = {
    "llm": "llm",
    "decision": "llm",
    "tool": "tool",
    "task": "agent",
    "eval": "agent",
    "function": "component",
    "score": "component",
    "classifier": "component",
    "facet": "component",
    "preprocessor": "component",
    "automation": "component",
    "review": "component",
    "question": "component",
    "log": "component",
}
_BRAINTRUST_BUNDLE_KEYS = ("logs", "experiments", "datasets")
_BRAINTRUST_SESSION_KEYS = (
    "thread_id",
    "session_id",
    "conversation_id",
)  # metadata a conversation is grouped by


def braintrust_row_kind(r: Any) -> str | None:
    """What one Braintrust record is: "event" (a span row of logs or an experiment), "record" (a
    dataset row), or None."""
    if not isinstance(r, dict) or not r.get("id"):
        return None
    if "dataset_id" in r and "span_id" in r and "experiment_id" not in r:
        return "record"
    if (
        "span_id" in r
        and "root_span_id" in r
        and any(k in r for k in ("_xact_id", "log_id", "span_attributes"))
    ):
        return "event"
    return None


def is_braintrust(doc: Any) -> bool:
    """A Braintrust bundle (`fiden import braintrust --save-raw`), a /fetch page, or a row."""
    if not isinstance(doc, dict):
        return False
    if doc.get("source") == "braintrust":
        return True
    if isinstance(doc.get("events"), list) and "id" not in doc:
        return not doc["events"] or braintrust_row_kind(doc["events"][0]) is not None
    return braintrust_row_kind(doc) is not None


def _bt_object(r: dict) -> dict:
    """Which Braintrust object a row is in: {type, id[, name]}."""
    if isinstance(r.get("_object"), dict):
        return r["_object"]
    if r.get("experiment_id"):
        return {"type": "experiment", "id": str(r["experiment_id"])}
    if r.get("dataset_id"):
        return {"type": "dataset", "id": str(r["dataset_id"])}
    return {"type": "project_logs", "id": str(r.get("project_id") or "")}


def braintrust_records(doc: Any) -> list[dict]:
    """The rows in one record of a Braintrust file, each tagged with the object it is in (`_object`)."""
    if isinstance(doc, list):
        return [x for d in doc for x in braintrust_records(d)]
    if not isinstance(doc, dict):
        return []
    if "id" not in doc and isinstance(doc.get("events"), list):  # a /fetch page
        return [x for x in doc["events"] if isinstance(x, dict)]
    if doc.get("source") == "braintrust" or (
        "id" not in doc and any(isinstance(doc.get(k), list) for k in _BRAINTRUST_BUNDLE_KEYS)
    ):
        pid = str((doc.get("project") or {}).get("id") or "")
        rows = [{**r, "_object": {"type": "project_logs", "id": str(r.get("project_id") or pid)}}
                for r in doc.get("logs") or [] if isinstance(r, dict)]  # fmt: skip
        for e in doc.get("experiments") or []:
            exp = e.get("experiment") or {}
            if is_fiden_experiment(exp):
                continue
            tag = {"type": "experiment", "id": str(exp.get("id") or ""), "name": exp.get("name")}
            rows += [{**r, "_object": tag} for r in e.get("events") or [] if isinstance(r, dict)]
        for d in doc.get("datasets") or []:
            ds = d.get("dataset") or {}
            tag = {"type": "dataset", "id": str(ds.get("id") or ""), "name": ds.get("name")}
            rows += [{**r, "_object": tag} for r in d.get("events") or [] if isinstance(r, dict)]
        return rows
    return [doc]


def _bt_span(r: dict, parent: str | None) -> Span:
    sa = r.get("span_attributes") if isinstance(r.get("span_attributes"), dict) else {}
    m = r.get("metrics") if isinstance(r.get("metrics"), dict) else {}
    meta = r.get("metadata") if isinstance(r.get("metadata"), dict) else {}
    btype = str(sa.get("type") or "").lower()
    kind = _BRAINTRUST_KIND.get(btype, "component")
    start = amount(m.get("start")) or parse_time(r.get("created"))
    end = amount(m.get("end")) or start
    attrs: dict[str, Any] = {"braintrust_type": btype or None, **placement(meta)}
    if meta.get("model"):
        attrs["model"] = str(meta["model"])
    if kind == "llm":
        i, o, total = (m.get(k) for k in ("prompt_tokens", "completion_tokens", "tokens"))
        if any(isinstance(x, (int, float)) for x in (i, o, total)):
            usage = {"input_tokens": int(i or 0), "output_tokens": int(o or 0)}
            if isinstance(total, (int, float)):
                usage["total_tokens"] = int(total)
            if isinstance(m.get("prompt_cached_tokens"), (int, float)):
                usage["input_details"] = {"cache_read": int(m["prompt_cached_tokens"])}
            attrs["usage"] = encode(usage)
        cost = amount(m.get("estimated_cost"))
        if cost is not None:
            attrs["cost_usd"] = cost
        ttft = amount(m.get("time_to_first_token"))
        if ttft is not None:
            attrs["ttft_s"] = ttft
    error = r.get("error")
    if error is not None and not isinstance(error, str):
        error = json.dumps(error, default=str)
    return Span(
        span_id=str(r["id"]),
        parent_id=parent,
        name=str(sa.get("name") or btype or "span"),
        kind=kind,
        inputs=encode(r.get("input")),
        output=encode(r.get("output")),
        error=str(error)[:2000] if error else None,
        start=start,
        end=max(end, start),
        attrs={k: v for k, v in attrs.items() if v is not None},
    )


def _bt_scores(r: dict, subject: dict) -> list[dict]:
    """A row's scores as the scores `Scores` files by subject; fiden's own (fiden_*) are left out."""
    out = []
    for name, value in (r.get("scores") or {}).items():
        if str(name).startswith((BRAINTRUST_FIDEN_PREFIX, FIDEN_SCORE_PREFIX)):
            continue  # what `fiden push braintrust` wrote: never feedback
        if isinstance(value, (int, float)):
            out.append({"name": str(name), "value": value, "dataType": "NUMERIC", "subject": subject,
                        "timestamp": r.get("created")})  # fmt: skip
    return out


def from_braintrust(records: list[Any], feedback: str | None = None, threshold: float = 0.5) -> list[Trace]:
    """Traces from Braintrust records in any mix: log and experiment rows (BTQL or /fetch pages, or
    rows), dataset records, and `fiden import braintrust --save-raw` bundles. Scores on a trace's root
    row are its own feedback, then its other spans' (a scorer's span), then its conversation's. A
    dataset record gives the trace it was curated from (its `origin`), or the experiment rows that ran
    it, their expected output."""
    events: list[dict] = []
    dataset: dict[str, dict] = {}
    for r in braintrust_records(list(records)):
        kind = braintrust_row_kind(r)
        if kind == "event":
            sa = r.get("span_attributes") if isinstance(r.get("span_attributes"), dict) else {}
            if sa.get("purpose") == "scorer":
                continue  # an online scoring automation's own work, not the agent's
            events.append(r)
        elif kind == "record":
            dataset[str(r["id"])] = r
    by_trace: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for r in latest(events):
        obj = _bt_object(r)
        by_trace[(f"{obj['type']}:{obj['id']}", str(r.get("root_span_id")))].append(r)
    curated = {}  # a log row's id -> the dataset record curated from it
    for rec in dataset.values():
        origin = rec.get("origin") if isinstance(rec.get("origin"), dict) else {}
        if origin.get("id") and origin.get("object_type") in ("project_logs", "experiment"):
            curated[str(origin["id"])] = rec

    scores = Scores()
    built = []
    for (container, root_sid), rows in by_trace.items():
        row_of = {str(r.get("span_id")): str(r["id"]) for r in rows}
        named = [r for r in rows if str(r.get("span_id")) == root_sid]
        root_read = bool(named)
        root = pick_root(
            (named, [r for r in rows if not r.get("span_parents")], rows),
            key=lambda r: (amount((r.get("metrics") or {}).get("start")) or 0, str(r["id"])),
        )
        tid = str(root["id"])
        for r in rows:
            subject = (
                {"kind": "trace", "id": tid}
                if r is root
                else {"kind": "observation", "id": str(r["id"]), "traceId": tid}
            )
            for s in _bt_scores(r, subject):
                scores.add(s)
        built.append((container, root_sid, rows, root, root_read, row_of))

    traces = []
    for container, root_sid, rows, root, root_read, row_of in built:
        tid, orphans, spans = str(root["id"]), 0, []
        for r in rows:
            parents = [row_of[p] for p in (r.get("span_parents") or []) if p in row_of]
            if r is not root and (r.get("span_parents") or []) and not parents:
                orphans += 1  # its parent was not read
            spans.append(_bt_span(r, None if r is root else (parents[-1] if parents else None)))
        root_span = next(s for s in spans if s.span_id == tid)
        spans = detach_root(spans, root_span)
        obj = _bt_object(root)
        rmeta = root.get("metadata") if isinstance(root.get("metadata"), dict) else {}
        meta: dict[str, Any] = {
            "source": "braintrust",
            "braintrust": {"root_span_id": root_sid, "object": obj["type"]},
        }
        if root_read:  # where `fiden push braintrust --scores` writes this trace's scores
            meta["container"] = container
        if obj["type"] == "experiment":
            meta["experiment"] = {k: v for k, v in (("id", obj.get("id")), ("name", obj.get("name"))) if v}
        if obj.get("id") and obj["type"] == "project_logs":
            meta["project"] = obj["id"]
        if root.get("tags"):
            meta["tags"] = list(root["tags"])
        session = next(
            (str(rmeta[k]) for k in _BRAINTRUST_SESSION_KEYS if rmeta.get(k) not in (None, "")), None
        )
        if session:  # one conversation is one statistical unit: its turns share a split and a bootstrap draw
            meta["session"] = session
            meta["group"] = f"braintrust-session:{session}"
        costs = [s.attrs["cost_usd"] for s in spans if "cost_usd" in s.attrs]
        if costs:
            meta["cost_usd"] = sum(costs)
        if orphans:
            meta["orphan_spans"] = orphans
        trace = Trace(
            trace_id=tid,
            name=str((root.get("span_attributes") or {}).get("name") or obj.get("name") or "trace"),
            inputs=encode(root.get("input")),
            output=encode(root.get("output")),
            error=root_span.error,
            start=root_span.start,
            end=max([root_span.end, *(s.end for s in spans)]),
            spans=spans,
            meta=meta,
        )
        numeric, labels, _ = scores.for_trace(tid, None)
        trace.outcome = run_outcome(trace.error, numeric, feedback, threshold)
        if labels:
            trace.outcome["feedback_labels"] = labels
        origin = root.get("origin") if isinstance(root.get("origin"), dict) else {}
        rec = curated.get(tid) or (
            dataset.get(str(origin.get("id"))) if origin.get("object_type") == "dataset" else None
        )
        if rec is not None:
            meta["dataset"] = {"id": str(rec.get("dataset_id") or ""), "record": str(rec["id"]),
                               **({"name": rec["_object"]["name"]} if (rec.get("_object") or {}).get("name") else {})}  # fmt: skip
        elif origin.get("object_type") == "dataset" and origin.get("id"):  # the record it ran, not read
            meta["dataset"] = {"id": str(origin.get("object_id") or ""), "record": str(origin["id"])}
        if root.get("expected") is not None:
            trace.outcome["expected"] = root["expected"]
        elif rec is not None and rec.get("expected") is not None:
            trace.outcome["expected"] = rec["expected"]
        traces.append(finish_trace(trace))
    return sorted(traces, key=lambda t: t.start)


def _to_traces(
    records: list[Any], feedback: str | None = None, threshold: float = 0.5, **_: Any
) -> list[Trace]:
    return from_braintrust(records, feedback, threshold)


def _fetch(o: Any, say: Callable[[str], None]) -> dict:
    """`fiden import braintrust`: a project's logs, and the experiments and dataset asked for."""
    from fiden.tracing.braintrust_api import (
        ENV_PROJECT,
        BraintrustAPI,
        BraintrustError,
        fetch,
        project_from_env,
    )

    project = o.project or project_from_env()
    if not project:
        raise SourceError(f"pass --project NAME (or set {ENV_PROJECT})")
    try:
        api = BraintrustAPI.from_env(per_minute=20 if o.rate is None else o.rate)
        say(f"reading {api.host}, project {project}")
        return fetch(
            api,
            project,
            o.since,
            o.until,
            trace=o.trace,
            max_spans=o.max_spans,
            logs=not o.no_logs,
            experiments=o.experiment,
            all_experiments=o.experiments,
            dataset=o.dataset,
            progress=lambda m: say("  " + m),
        )
    except BraintrustError as exc:
        raise SourceError(str(exc)) from None


# before Phoenix and Langfuse: a bundle has `datasets` too
SOURCE = TraceSource("braintrust", "a Braintrust export", is_braintrust, _to_traces, _fetch, order=20)
