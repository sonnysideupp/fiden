"""Phoenix: the spans, annotations, dataset examples and experiment runs of Phoenix's REST API
(OpenInference underneath, read by `fiden.tracing.sources.otlp`). `fiden.tracing.phoenix_api`
fetches them."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from fiden.tracing.codec import encode
from fiden.tracing.own import FIDEN_EXPERIMENT_PREFIX
from fiden.tracing.sources import SourceError, TraceSource
from fiden.tracing.sources._common import parse_time
from fiden.tracing.sources.otlp import Feedback, apply_feedback, otel_traces
from fiden.tracing.span import Trace

# -- Phoenix ---------------------------------------------------------------------------------------------
#
# Spans as Phoenix's REST API returns them (GET /v1/projects/{project}/spans): OpenInference spans
# with the attributes flattened and the kind in `span_kind`; span, trace and session annotations
# (GET /v1/projects/{project}/{span,trace,session}_annotations); and, from a dataset, its examples
# (GET /v1/datasets/{id}/examples) and experiment runs (GET /v1/experiments/{id}/json).
# `fiden.tracing.phoenix_api` fetches them; a saved bundle or the API pages import offline.

_PHOENIX_BUNDLE_KEYS = ("spans", "span_annotations", "trace_annotations", "session_annotations", "datasets")


def phoenix_row_kind(r: Any) -> str | None:
    """What one Phoenix record is: "span", "span_annotation", "trace_annotation",
    "session_annotation", "example", "experiment_run", or None."""
    if not isinstance(r, dict):
        return None
    if isinstance(r.get("context"), dict) and "span_kind" in r:
        return "span"
    if "annotator_kind" in r and ("result" in r or "name" in r):
        for key in ("span_id", "trace_id", "session_id"):
            if r.get(key):
                return key.removesuffix("_id") + "_annotation"
    if "example_id" in r and "repetition_number" in r:
        return "experiment_run"
    if "_dataset" in r:
        return "example"
    return None


def is_phoenix(doc: Any) -> bool:
    """A Phoenix record, API page (`{"data": [...], "next_cursor": ...}`) or saved bundle."""
    if not isinstance(doc, dict):
        return False
    if doc.get("source") == "phoenix":
        return True
    if "next_cursor" in doc and isinstance(doc.get("data"), list):
        return not doc["data"] or phoenix_row_kind(doc["data"][0]) is not None
    return phoenix_row_kind(doc) is not None


def phoenix_records(doc: Any) -> list[dict]:
    """The rows in a Phoenix file record: an API page, a `fiden import phoenix --save-raw` bundle
    (its datasets' examples and runs tagged with their dataset and experiment), or a row itself."""
    if isinstance(doc, list):
        return [x for d in doc for x in phoenix_records(d)]
    if not isinstance(doc, dict):
        return []
    if "next_cursor" in doc and isinstance(doc.get("data"), list):
        return [x for x in doc["data"] if isinstance(x, dict)]
    if doc.get("source") == "phoenix" or any(isinstance(doc.get(k), list) for k in _PHOENIX_BUNDLE_KEYS):
        rows = [x for k in _PHOENIX_BUNDLE_KEYS[:4] for x in doc.get(k) or [] if isinstance(x, dict)]
        for d in doc.get("datasets") or []:
            ds = d.get("dataset") or {}
            tag = {"id": ds.get("id"), "name": ds.get("name")}
            rows += [{**ex, "_dataset": tag} for ex in d.get("examples") or [] if isinstance(ex, dict)]
            rows += [x for x in d.get("spans") or [] if isinstance(x, dict)]  # the runs' spans
            for e in d.get("experiments") or []:
                exp = e.get("experiment") or {}
                info = {"id": exp.get("id"), "name": exp.get("name"), "dataset": ds.get("name")}
                rows += [{**run, "_experiment": info} for run in e.get("runs") or [] if isinstance(run, dict)]
        return rows
    return [doc]


def _phoenix_row(s: dict) -> dict:
    """One Phoenix REST span in the form `otel_traces` reads."""
    ctx = s.get("context") or {}
    attrs = dict(s.get("attributes") or {})
    if s.get("span_kind") and str(s["span_kind"]).upper() != "UNKNOWN":
        # Phoenix lifts the kind out of the attributes, and says UNKNOWN for a span that had none
        attrs["openinference.span.kind"] = s["span_kind"]
    return {
        "trace_id": str(ctx.get("trace_id") or ""),
        "span_id": str(ctx.get("span_id") or ""),
        "parent_id": s.get("parent_id") or None,
        "name": s.get("name") or "span",
        "start": parse_time(s.get("start_time")),
        "end": parse_time(s.get("end_time")),
        "status": {"code": s.get("status_code"), "message": s.get("status_message")},
        "attrs": attrs,
        "events": [
            {"name": e.get("name"), "attributes": e.get("attributes") or {}} for e in s.get("events") or []
        ],
        "links": [],
        "resource": {},
    }


def _phoenix_result(a: dict) -> dict:
    res = a.get("result") if isinstance(a.get("result"), dict) else a
    f = {"name": a.get("name"), "score": res.get("score"), "label": res.get("label"),
         "explanation": res.get("explanation"), "annotator_kind": a.get("annotator_kind")}  # fmt: skip
    return {k: v for k, v in f.items() if v is not None}


def from_phoenix(records: list[Any], feedback: str | None = None, threshold: float = 0.5) -> list[Trace]:
    """Traces from Phoenix records in any mix: spans, annotations, dataset examples and experiment
    runs, as API pages, saved bundles or rows. Annotations are the traces' feedback (`Feedback`
    says which wins). A dataset example made from a span gives that span's trace its expected output;
    an experiment run gives its trace the experiment and the reference output, and a run whose trace
    was not read becomes a trace of its own."""
    spans: dict[str, dict] = {}
    notes: list[tuple[str, dict]] = []
    examples: list[dict] = []
    runs: list[dict] = []
    for r in phoenix_records(list(records)):
        kind = phoenix_row_kind(r)
        if kind == "span":
            row = _phoenix_row(r)
            spans[row["span_id"]] = row  # pages may repeat a span: the last copy read wins
        elif kind and kind.endswith("_annotation"):
            notes.append((kind, r))
        elif kind == "example":
            examples.append(r)
        elif kind == "experiment_run" and not str((r.get("_experiment") or {}).get("name") or "").startswith(
            FIDEN_EXPERIMENT_PREFIX
        ):  # a gate run `fiden push phoenix` wrote is not an experiment of the agent's
            runs.append(r)
    trace_of = {sid: row["trace_id"] for sid, row in spans.items()}
    results = Feedback()
    for kind, a in notes:
        at = parse_time(a.get("updated_at") or a.get("created_at"))
        if kind == "span_annotation":
            results.add("span", trace_of.get(str(a["span_id"])), _phoenix_result(a), at)
        elif kind == "trace_annotation":
            results.add("trace", str(a["trace_id"]), _phoenix_result(a), at)
        else:
            results.add("session", str(a["session_id"]), _phoenix_result(a), at)

    def run_trace_id(run: dict) -> str:  # its trace, or the run itself when no trace was recorded
        exp_id = (run.get("_experiment") or {}).get("id")
        return str(
            run.get("trace_id")
            or f"phoenix-run:{exp_id}:{run.get('example_id')}:{run.get('repetition_number')}"
        )

    for run in runs:  # an experiment's evaluations are about its run's trace
        for a in run.get("annotations") or []:
            if isinstance(a, dict):
                results.add("trace", run_trace_id(run), _phoenix_result(a), parse_time(a.get("end_time")))
    traces = otel_traces(list(spans.values()), "phoenix", feedback, threshold, results=results)
    by_id = {t.trace_id: t for t in traces}
    for ex in examples:  # an example curated from a production span: its trace's expected output
        source = ex.get("source") if isinstance(ex.get("source"), dict) else {}
        t = by_id.get(trace_of.get(str(source.get("span_id")), ""))
        if t is not None:
            t.meta["dataset"] = {"id": ex["_dataset"].get("id"), "name": ex["_dataset"].get("name"),
                                 "example": ex.get("id")}  # fmt: skip
            t.outcome.setdefault("expected", ex.get("output"))
    for run in runs:
        info = {**{k: v for k, v in (run.get("_experiment") or {}).items() if v},
                "example": run.get("example_id"), "repetition": run.get("repetition_number")}  # fmt: skip
        t = by_id.get(str(run.get("trace_id")))
        if t is None:  # the run's trace was not read: the run is the trace
            tid = run_trace_id(run)
            t = Trace(trace_id=tid, name=str(info.get("name") or "experiment run"), inputs=encode(run.get("input")),
                      output=encode(run.get("output")), error=run.get("error") or None,
                      start=parse_time(run.get("start_time")), end=parse_time(run.get("end_time")),
                      meta={"source": "phoenix"})  # fmt: skip
            apply_feedback(t, results, feedback, threshold)
            by_id[tid] = t
            traces.append(t)
        t.meta["experiment"] = info
        if run.get("reference_output") is not None:
            t.outcome["expected"] = run["reference_output"]
    return sorted(traces, key=lambda t: t.start)


def _to_traces(
    records: list[Any], feedback: str | None = None, threshold: float = 0.5, **_: Any
) -> list[Trace]:
    return from_phoenix(records, feedback, threshold)


def _fetch(o: Any, say: Callable[[str], None]) -> dict:
    """`fiden import phoenix`: spans, annotations and, with --dataset, its examples and experiments."""
    from fiden.tracing.phoenix_api import PhoenixAPI, PhoenixError, fetch, project_from_env

    if o.experiments and not o.dataset:
        raise SourceError("--experiments reads a dataset's experiments: add --dataset NAME")
    try:
        api = PhoenixAPI.from_env(per_minute=60 if o.rate is None else o.rate)
        project = o.project or project_from_env()
        say(f"reading {api.host} (project {project})")
        return fetch(
            api,
            project,
            o.since,
            o.until,
            session=o.session,
            trace=o.trace,
            max_spans=o.max_spans,
            annotations=not o.no_annotations,
            dataset=o.dataset,
            experiments=o.experiments,
            progress=lambda m: say("  " + m),
        )
    except PhoenixError as exc:
        raise SourceError(str(exc)) from None


# before Langfuse: both APIs page as {"data": [...]}
SOURCE = TraceSource("phoenix", "a Phoenix export", is_phoenix, _to_traces, _fetch, order=30)
