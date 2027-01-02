"""LangSmith: v2 run rows (`POST /api/v2/runs/query`, what `client.runs.query_v2` returns) and
feedback, each trace's tree rebuilt and its turns grouped by thread; dumps of the deprecated
`Client.list_runs` still import. `fiden.tracing.langsmith_api` fetches them."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable
from typing import Any

from fiden.tracing.codec import encode
from fiden.tracing.own import FIDEN_RUN_KEY
from fiden.tracing.sources import SourceError, TraceSource
from fiden.tracing.sources._common import Scores, amount, finish_trace, parse_time, placement, run_outcome
from fiden.tracing.span import Span, Trace
from fiden.tracing.tree import detach_root, pick_root

# -- LangSmith -------------------------------------------------------------------------------------------
#
# Runs come from POST /api/v2/runs/query (`client.runs.query_v2`; cursor pages of `items`, newest
# first) or from dumps of the deprecated `Client.list_runs` (removed after 2027-02-15). Every record
# is read on its own, so a file may mix the two:
# - v2 writes enums in upper case (run_type LLM, TOOL, ...; status SUCCESS, ERROR, PENDING,
#   CANCELLED, INTERRUPTED), names a run's ancestors root-first in `parent_run_ids`, keeps user
#   metadata in `metadata`, the project in `project_id` and the conversation in `thread_id`.
# - list_runs wrote lower case, the direct parent in `parent_run_id`, metadata in `extra.metadata` and
#   the project in `session_id` (which is not a conversation).
# - Both carry `dotted_order`: one `<%Y%m%dT%H%M%S%fZ><run id>` segment per ancestor, joined by dots.
# - A run tree (`Client.read_run(id, load_child_runs=True)`, a `RunTree` from `@traceable`: the
#   `child_runs` field of `langsmith.schemas.Run`) nests each run's children in `child_runs`; it is
#   flattened, a child without `parent_run_id` or `trace_id` taking them from where it is nested.
# The tree is rebuilt from whichever of these a row has. Feedback is the runs' `feedback_stats`, plus
# feedback rows (GET /api/v1/feedback, or a dump's `feedback` lists), attached most specific first as
# Langfuse scores are.

_LANGSMITH_KIND = {
    "llm": "llm",
    "chat_model": "llm",
    "tool": "tool",
    "retriever": "retriever",
    "embedding": "retriever",
    "chain": "component",
    "prompt": "component",
    "parser": "component",
}
# Stopped on purpose (a user's cancel, a graph's human-in-the-loop interrupt) or still running: the run
# did not finish, which says nothing about whether the agent gets it right.
_LANGSMITH_NOT_RUN = ("cancelled", "interrupted", "pending")
# Metadata keys LangSmith groups a conversation's traces by (https://docs.langchain.com/langsmith/threads);
# conversation_id is accepted as older LangSmith docs listed it.
_LANGSMITH_THREAD_KEYS = ("thread_id", "session_id", "conversation_id")
_LANGSMITH_BUNDLE_KEYS = ("runs", "feedback")


def langsmith_row_kind(r: Any) -> str | None:
    """What one LangSmith record is: "run" (v2 or list_runs), "feedback", or None."""
    if not isinstance(r, dict) or "spans" in r:
        return None
    if "parent_observation_id" in r or "observation_id" in r:  # a Langfuse blob-storage export row
        return None
    if any(k in r for k in ("run_type", "dotted_order", "parent_run_ids", "parent_run_id")):
        return "run"
    if (
        "key" in r
        and any(k in r for k in ("score", "value", "correction"))
        and any(k in r for k in ("run_id", "trace_id", "feedback_thread_id", "feedback_source"))
    ):
        return "feedback"
    if "id" in r and "trace_id" in r and ("start_time" in r or "name" in r):
        return "run"
    return None


def langsmith_records(doc: Any) -> list[dict]:
    """The rows in one record of a LangSmith file: a v2 query page (`{"items": [...], "next_cursor"}`),
    a `fiden import langsmith --save-raw` bundle, or a row itself."""
    if isinstance(doc, list):
        return [x for d in doc for x in langsmith_records(d)]
    if not isinstance(doc, dict):
        return []
    if "id" not in doc and isinstance(doc.get("items"), list):
        return [x for x in doc["items"] if isinstance(x, dict)]
    if "id" not in doc and any(isinstance(doc.get(k), list) for k in _LANGSMITH_BUNDLE_KEYS):
        return [x for k in _LANGSMITH_BUNDLE_KEYS for x in doc.get(k) or [] if isinstance(x, dict)]
    if isinstance(doc.get("child_runs"), list):
        return _ls_flatten(doc)
    return [doc]


def _ls_flatten(run: dict, parent: dict | None = None) -> list[dict]:
    """A run tree as rows: the run, then its `child_runs` depth first, each child given the parent
    and trace it is nested under when it does not name them itself."""
    row = {k: v for k, v in run.items() if k != "child_runs"}
    if parent is not None:
        row.setdefault("parent_run_id", parent.get("id"))
        if not row.get("parent_run_id"):
            row["parent_run_id"] = parent.get("id")
        if not row.get("trace_id"):
            row["trace_id"] = parent.get("trace_id") or parent.get("id")
    out = [row]
    for child in run.get("child_runs") or []:
        if isinstance(child, dict):
            out += _ls_flatten(child, row)
    return out


def is_langsmith_page(r: dict) -> bool:
    return "id" not in r and (
        (isinstance(r.get("items"), list) and "next_cursor" in r) or r.get("source") == "langsmith"
    )


def _ls_lower(v: Any) -> str:
    return str(v).strip().lower() if v is not None else ""


def _ls_dotted(r: dict) -> list[str]:
    """Run ids along `dotted_order`, root first, ending with the run itself."""
    d = r.get("dotted_order")
    if not isinstance(d, str) or not d:
        return []
    return [seg.partition("Z")[2] for seg in d.split(".") if "Z" in seg]


def _ls_ancestors(r: dict) -> list[str]:
    """The run's ancestors, root first: `parent_run_ids` (v2), else `dotted_order`, else the one
    `parent_run_id` (list_runs)."""
    ids = r.get("parent_run_ids")
    if isinstance(ids, list) and ids:
        return [str(x) for x in ids]
    path = _ls_dotted(r)
    if len(path) > 1:
        return path[:-1]
    return [str(r["parent_run_id"])] if r.get("parent_run_id") else []


def _ls_trace_id(r: dict) -> str:
    if r.get("trace_id"):
        return str(r["trace_id"])
    up = _ls_ancestors(r)
    return up[0] if up else str(r.get("id"))


def _ls_metadata(r: dict) -> dict:
    extra = r.get("extra") if isinstance(r.get("extra"), dict) else {}
    old = extra.get("metadata") if isinstance(extra.get("metadata"), dict) else {}
    new = r.get("metadata") if isinstance(r.get("metadata"), dict) else {}
    return {**old, **new}


def _ls_thread(r: dict) -> str | None:
    """The conversation a run belongs to: v2's `thread_id`, else the thread metadata LangSmith groups
    by. Never a list_runs row's top-level `session_id`: that is the project."""
    if r.get("thread_id"):
        return str(r["thread_id"])
    meta = _ls_metadata(r)
    return next((str(meta[k]) for k in _LANGSMITH_THREAD_KEYS if meta.get(k) not in (None, "")), None)


def _ls_is_v2(r: dict) -> bool:
    return any(str(r.get(k) or "").isupper() for k in ("run_type", "status")) or "project_id" in r


def _langsmith_model(run: dict) -> str | None:
    extra = run.get("extra") or {}
    params = extra.get("invocation_params") or {}
    meta = _ls_metadata(run)
    return params.get("model") or params.get("model_name") or meta.get("ls_model_name")


def _ls_usage(r: dict) -> dict | None:
    def num(k: str) -> int | None:
        v = r.get(k)
        return int(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else None

    i, o, total = num("prompt_tokens"), num("completion_tokens"), num("total_tokens")
    if i is None and o is None and total is None:
        return None
    usage = {"input_tokens": i or 0, "output_tokens": o or 0}
    if total is not None:
        usage["total_tokens"] = total
    for side, key in (("input", "prompt_token_details"), ("output", "completion_token_details")):
        d = r.get(key)
        d = d.get("raw") if isinstance(d, dict) and isinstance(d.get("raw"), dict) else d
        if isinstance(d, dict) and d:
            usage[f"{side}_details"] = d
    return usage


def _ls_cost(r: dict) -> float | None:
    total = amount(r.get("total_cost"))
    if total is not None:
        return total
    parts = [x for x in (amount(r.get("prompt_cost")), amount(r.get("completion_cost"))) if x is not None]
    return sum(parts) if parts else None


def _ls_merge(rows: list[dict]) -> list[dict]:
    """One row per run id. A run read twice (once pending, once finished) keeps the finished copy's
    fields: copies are applied unfinished first, then by `inserted_at`."""

    def order(r: dict) -> tuple:
        return (r.get("end_time") is not None, parse_time(r.get("inserted_at")))

    by_id: dict[str, dict] = {}
    for r in sorted(rows, key=order):
        key = str(r.get("id"))
        by_id[key] = {**by_id[key], **{k: v for k, v in r.items() if v is not None}} if key in by_id else r
    return list(by_id.values())


def _ls_span(r: dict, parent: str | None) -> Span:
    run_type = _ls_lower(r.get("run_type")) or "chain"
    kind = _LANGSMITH_KIND.get(run_type, "component")
    status = _ls_lower(r.get("status"))
    stopped = status in _LANGSMITH_NOT_RUN
    error = (
        None
        if stopped
        else (r.get("error") or r.get("error_preview") or ("error" if status == "error" else None))
    )
    start = parse_time(r.get("start_time"))
    end = parse_time(r.get("end_time"))
    latency = amount(r.get("latency_seconds"))
    if not end:
        end = start + (latency or 0.0)
    attrs: dict[str, Any] = {"langsmith_type": run_type}
    if status and status not in ("success", "error"):
        attrs["status"] = status
        if r.get("error"):
            attrs["status_detail"] = str(r["error"])[:500]
    model = _langsmith_model(r)
    if model:
        attrs["model"] = model
    if kind == "llm":  # chains may carry their subtree's totals: counting them again would double them
        usage, cost = _ls_usage(r), _ls_cost(r)
        if usage:
            attrs["usage"] = encode(usage)
        if cost is not None:
            attrs["cost_usd"] = cost
        first = parse_time(r.get("first_token_time"))
        if first and start and first >= start:
            attrs["ttft_s"] = first - start
    attrs.update(placement(_ls_metadata(r)))
    return Span(
        span_id=str(r.get("id")),
        parent_id=parent,
        name=str(r.get("name") or run_type),
        kind=kind,
        inputs=encode(r.get("inputs")),
        output=encode(r.get("outputs")),
        error=str(error) if error else None,
        start=start,
        end=max(end, start),
        attrs=attrs,
    )


def _ls_stat_scores(run: dict, subject: dict) -> list[dict]:
    """A run's `feedback_stats` as scores about `subject`: the mean of each numeric key, the most
    common label of a categorical one. Undated, so a feedback row on the same subject overrides them."""
    out = []
    for name, stats in (run.get("feedback_stats") or {}).items():
        avg = stats.get("avg") if isinstance(stats, dict) else stats
        values = stats.get("values") if isinstance(stats, dict) else None
        if isinstance(avg, (int, float)):
            out.append({"name": name, "value": avg, "dataType": "NUMERIC", "subject": subject})
        elif isinstance(values, dict) and values:
            label = min(values, key=lambda v: (-(values[v] or 0), v))
            out.append({"name": name, "value": label, "dataType": "CATEGORICAL", "subject": subject})
    return out


def _ls_score_rows(f: dict, run_trace: dict[str, str], roots: set[str]) -> list[dict]:
    """A LangSmith feedback row as the scores `Scores` files by subject: on the trace (its root run
    or the trace), on one of its runs, or on the thread."""
    run_id = str(f["run_id"]) if f.get("run_id") else None
    tid = str(f["trace_id"]) if f.get("trace_id") else run_trace.get(run_id or "")
    if run_id and tid and run_id not in roots and run_id != tid:
        subject = {"kind": "observation", "id": run_id, "traceId": tid}  # one of the trace's runs
    elif tid:
        subject = {"kind": "trace", "id": tid}
    elif f.get("feedback_thread_id"):
        subject = {"kind": "session", "id": str(f["feedback_thread_id"])}
    else:
        return []  # feedback on a run not read, or on the whole project
    name = str(f.get("key") or "feedback")
    when = f.get("modified_at") or f.get("created_at")
    base = {"name": name, "subject": subject, "timestamp": when, "comment": f.get("comment")}
    out = []
    score, value = f.get("score"), f.get("value")
    if isinstance(score, (int, float)):  # bools too
        out.append({**base, "value": score, "dataType": "NUMERIC"})
    elif isinstance(value, str) and value:
        out.append({**base, "value": value, "dataType": "CATEGORICAL"})
    elif isinstance(value, (int, float)):
        out.append({**base, "value": value, "dataType": "NUMERIC"})
    if f.get("correction") not in (None, "", {}):
        out.append({**base, "value": f["correction"], "dataType": "CORRECTION"})
    return out


def from_langsmith(records: list[dict], feedback: str | None = None, threshold: float = 0.5) -> list[Trace]:
    """Traces from LangSmith records in any mix and order: v2 run rows (`/api/v2/runs/query`, pages or
    rows), `Client.list_runs` dumps, feedback rows, and `fiden import langsmith --save-raw` bundles."""
    runs: list[dict] = []
    fb_rows: list[dict] = []
    for r in langsmith_records(list(records)):
        kind = langsmith_row_kind(r)
        if kind == "run" and r.get("id") is not None:
            runs.append(r)
            for f in r.get("feedback") or []:  # explicitly attached to a dumped run
                if isinstance(f, dict):
                    fb_rows.append({"run_id": r["id"], "trace_id": _ls_trace_id(r), **f})
        elif kind == "feedback":
            fb_rows.append(r)
    by_trace: dict[str, list[dict]] = defaultdict(list)
    for r in _ls_merge(runs):
        by_trace[_ls_trace_id(r)].append(r)
    for tid in [t for t, rows in by_trace.items() if any(FIDEN_RUN_KEY in _ls_metadata(r) for r in rows)]:
        del by_trace[tid]  # a gate run's item that `fiden push langsmith` uploaded, not the agent's traffic
    run_trace = {str(r.get("id")): tid for tid, rows in by_trace.items() for r in rows}

    built = []
    for tid, rows in by_trace.items():
        ids = {str(r.get("id")) for r in rows}

        def parent_of(r: dict, ids: set[str] = ids) -> tuple[str | None, bool]:
            """(nearest exported ancestor, whether the direct parent was missing)."""
            up = _ls_ancestors(r)
            for i, a in enumerate(reversed(up)):
                if a in ids:
                    return a, i > 0
            return None, bool(up)

        tops = [r for r in rows if parent_of(r)[0] is None]
        root = pick_root(
            (tops, rows),
            key=lambda r: (str(r.get("id")) != tid, parse_time(r.get("start_time")), str(r.get("id"))),
        )
        built.append((tid, rows, root, parent_of))
    roots = {str(root.get("id")) for _, _, root, _ in built}

    # feedback, most specific first (as Langfuse scores): the trace's own (its root run's stats and
    # rows), then its other runs', then its thread's
    scores = Scores()
    for tid, rows, root, _ in built:
        for r in rows:
            subject = (
                {"kind": "trace", "id": tid}
                if r is root
                else {"kind": "observation", "id": str(r.get("id")), "traceId": tid}
            )
            for sc in _ls_stat_scores(r, subject):
                scores.add(sc)
    for f in fb_rows:
        for s in _ls_score_rows(f, run_trace, roots):
            scores.add(s)

    traces = []
    for tid, rows, root, parent_of in built:
        orphans, spans = 0, []
        for r in rows:
            p, missing = parent_of(r)
            orphans += missing and r is not root  # its parent was not read (outside the window)
            spans.append(_ls_span(r, None if r is root else p))
        root_span = next(s for s in spans if s.span_id == str(root.get("id")))
        status = _ls_lower(root.get("status"))
        spans = detach_root(spans, root_span)
        thread = _ls_thread(root) or next((t for t in map(_ls_thread, rows) if t), None)
        meta: dict[str, Any] = {"source": "langsmith", "langsmith_api": "v2" if _ls_is_v2(root) else "v1"}
        if root.get("tags"):
            meta["tags"] = root["tags"]
        project = root.get("project_id") or root.get("session_id")
        if project:
            meta["project"] = str(project)
            meta["container"] = str(project)  # where `fiden push langsmith` files feedback on this trace
        if root.get("reference_example_id"):
            meta["reference_example"] = str(root["reference_example_id"])
        if status:
            meta["status"] = status
        if thread:  # one conversation is one statistical unit: its turns share a split and a bootstrap draw
            meta["thread"] = thread
            meta["group"] = f"langsmith-thread:{thread}"
        # what the model calls cost; else what LangSmith totalled on the root (subtree usage)
        costs = [s.attrs["cost_usd"] for s in spans if "cost_usd" in s.attrs]
        cost = sum(costs) if costs else _ls_cost(root)
        if cost is not None:
            meta["cost_usd"] = cost
        if orphans:
            meta["orphan_spans"] = orphans
        trace = Trace(
            trace_id=tid,
            name=str(root.get("name") or "run"),
            inputs=encode(root.get("inputs")),
            output=encode(root.get("outputs")),
            error=root_span.error,
            start=root_span.start,
            end=max([root_span.end, *(s.end for s in spans)]),
            spans=spans,
            meta=meta,
        )
        numeric, labels, correction = scores.for_trace(tid, thread)
        if status in _LANGSMITH_NOT_RUN:  # stopped or still running: unscored, never a failure
            trace.outcome = run_outcome(None, numeric, None, threshold)
            what = "still running when read" if status == "pending" else f"{status}, did not finish"
            detail = what + (f": {root.get('error')}" if root.get("error") else "")
            trace.outcome.update(score=None, passed=None, unavailable=True, detail=detail[:500])
        else:
            trace.outcome = run_outcome(trace.error, numeric, feedback, threshold)
        if labels:
            trace.outcome["feedback_labels"] = labels
        if reasons := scores.reasons(tid, thread):
            trace.outcome["feedback_reasons"] = reasons
        if correction is not None:
            trace.outcome["expected"] = correction  # a reviewer's corrected output
        traces.append(finish_trace(trace))
    return sorted(traces, key=lambda t: t.start)


def _detect(first: dict) -> bool:
    return is_langsmith_page(first) or langsmith_row_kind(first) is not None


def _to_traces(
    records: list[Any], feedback: str | None = None, threshold: float = 0.5, **_: Any
) -> list[Trace]:
    return from_langsmith(records, feedback, threshold)


def _fetch(o: Any, say: Callable[[str], None]) -> dict:
    """`fiden import langsmith`: a project's runs and their feedback."""
    import os

    from fiden.tracing.langsmith_api import (
        DEFAULT_PROJECT,
        ENV_PROJECT,
        ENV_PROJECT_FALLBACK,
        LangSmithAPI,
        LangSmithError,
        fetch,
    )

    project = (
        o.project or os.environ.get(ENV_PROJECT) or os.environ.get(ENV_PROJECT_FALLBACK) or DEFAULT_PROJECT
    )
    try:
        api = LangSmithAPI.from_env(per_minute=60 if o.rate is None else o.rate)
        say(f"reading {api.host} (v2 API), project {project}")
        return fetch(
            api,
            o.since,
            o.until,
            project=project,
            thread=o.thread,
            trace=o.trace,
            max_runs=o.max_runs,
            progress=lambda m: say("  " + m),
        )
    except LangSmithError as exc:
        raise SourceError(str(exc)) from None


# after Langfuse's pages and bundles, before its rows (see langfuse._detect)
SOURCE = TraceSource("langsmith", "a LangSmith export", _detect, _to_traces, _fetch, order=50)
