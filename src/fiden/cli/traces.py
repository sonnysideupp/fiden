"""Trace files: `fiden rescore`, `show`, `import`, `push`, `collect`, `export` and `otlp`."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

from fiden.attribution import CLASSES as ERROR_CLASSES
from fiden.cli._common import _path, _project, _settings, _when, existing_file
from fiden.tracing.otel import to_otlp
from fiden.tracing.store import TraceStore


def cmd_rescore(a) -> int:
    from fiden.evals.rescore import rescore

    project = _project(a)
    src = Path(a.traces)
    if not src.is_file():
        raise SystemExit(f"no traces file at {src}")
    out = src if a.in_place else Path(a.out or src.with_name(src.stem + ".rescored.jsonl"))
    if out.exists() and not a.in_place:
        raise SystemExit(f"{out} exists: pass another --out, or --in-place to rewrite {src}")
    r = rescore(TraceStore(src).load(), list(project.cases), project.scorer)
    tmp = out.with_name(out.name + ".part.jsonl")
    tmp.unlink(missing_ok=True)
    TraceStore(tmp).save_all(r.traces)
    tmp.replace(out)
    print(f"rescored {len(r.traces) - sum(r.skipped.values())} of {len(r.traces)} runs -> {out}")
    if r.stale:
        print(f"  {r.stale} outcomes had been scored by another scorer version")
    for reason, n in sorted(r.skipped.items()):
        print(f"  kept as they were: {n} {reason}")
    pct = lambda v: "n/a" if v is None else f"{v:.1%}"  # noqa: E731
    print(
        f"pass rate {pct(r.pass_rate(before=True))} -> {pct(r.pass_rate())}, {len(r.changed)} verdicts changed"
    )
    verdict = {True: "pass", False: "fail", None: "unscored"}
    for t, before, after in r.changed[: a.limit]:
        print(
            f"  {t.case_id or t.trace_id}: {verdict[before]} -> {verdict[after]}  {str(t.outcome.get('detail') or '')[:100]}"
        )
    if len(r.changed) > a.limit:
        print(f"  … {len(r.changed) - a.limit} more")
    return 0


def cmd_show(a) -> int:
    from fiden import attribution

    traces = TraceStore(a.traces).load()
    rules = _settings(a).errors
    total, scored_by = len(traces), None
    if a.failed:
        if not any(t.passed is not None and not t.error for t in traces):
            from fiden.onboard.start import _pick_feedback, apply_feedback

            # no verdicts recorded (fiden collect without --feedback): as fiden start, the 0-1 score
            # most traces carry decides, below 0.5 failing
            if (scored_by := _pick_feedback(traces)) is not None:
                apply_feedback(traces, scored_by, 0.5)
        traces = [t for t in traces if t.error or t.passed is False]
    if a.error_class:
        traces = [t for t in traces if (attribution.of(t, rules).cls or "ok") in a.error_class]
    if not traces and total:
        why = (
            f" (by score {scored_by!r}, below 0.5 fails)"
            if scored_by
            else (" (no verdicts recorded: only crashed runs count)" if a.failed else "")
        )
        print(f"none of the {total} traces in {a.traces} match{why}", file=sys.stderr)
    for t in traces[: a.limit]:
        found = attribution.of(t, rules)
        notes = [f"error: {found.line()}"]
        notes += [f"  also: {f.line()}" + (" (recovered)" if f.recovered else "")
                  for f in found.findings if f != found.evidence][:5]  # fmt: skip
        print(t.summary(4000, notes=notes), end="\n\n")
    return 0


def cmd_otlp(a) -> int:
    traces = TraceStore(a.traces).load()
    merged = {"resourceSpans": [rs for t in traces for rs in to_otlp(t)["resourceSpans"]]}
    Path(a.out).write_text(json.dumps(merged))
    print(f"wrote {sum(len(t.spans) for t in traces)} spans from {len(traces)} traces to {a.out}")
    return 0


def cmd_export(a) -> int:
    from fiden.tracing import atif

    traces = TraceStore(a.traces).load()
    fmt = a.format or ("atif" if ".atif" in Path(a.out).name else "otlp")
    if fmt == "atif":
        first: dict[str, object] = {}
        for t in traces:  # ATIF: a trajectory id once per document
            first.setdefault(t.trace_id, t)
        if len(first) < len(traces):
            print(f"  {len(traces) - len(first)} traces repeat an id; the first of each is written")
            traces = [t for t in traces if first[t.trace_id] is t]
        Path(a.out).write_text(atif.dumps(atif.to_atif(traces)))
    else:
        merged = {"resourceSpans": [rs for t in traces for rs in to_otlp(t)["resourceSpans"]]}
        Path(a.out).write_text(json.dumps(merged))
    what = "an ATIF 2.0 trajectories document" if fmt == "atif" else "OTLP/JSON"
    print(f"wrote {sum(len(t.spans) for t in traces)} spans from {len(traces)} traces to {a.out} ({what})")
    return 0


def _traces_out(a) -> Path:
    if a.out:
        return Path(a.out)
    st = _settings(a)
    return Path(_path(None, st.traces, "traces file (--out)"))


def _fetch(source, a) -> tuple[str, list]:
    """`fiden import NAME`: read the service's API through its source's `fetch`."""
    import argparse

    from fiden.tracing.sources import SourceError

    now = time.time()
    since, until = _when(a.since, now), (_when(a.until, now) if a.until else None)
    options = argparse.Namespace(**{**vars(a), "since": since, "until": until})
    try:
        raw = source.fetch(options, lambda m: print(m, flush=True))
    except SourceError as exc:
        raise SystemExit(f"fiden import {source.name}: {exc}") from None
    if a.save_raw:
        Path(a.save_raw).write_text(json.dumps(raw))
        print(f"  saved the raw rows to {a.save_raw} (fiden import {a.save_raw} reads them again)")
    return f"{source.name} API", source.to_traces([raw], a.feedback, a.threshold)


def _user_ids(a, traces) -> None:
    """End-user ids are stored as `[privacy] user_ids` says (hashed by default) before any is written."""
    from fiden.tracing.production import UserIds, apply_user_ids

    apply_user_ids(traces, UserIds.from_settings(_settings(a)))


def cmd_import(a) -> int:
    from fiden.plugins import SOURCES
    from fiden.tracing.sources import import_file

    source = SOURCES.find(a.file)
    api = source is not None and source.fetch is not None  # the API; a file of that name is ./langfuse
    if not api and not Path(a.file).is_file():
        raise SystemExit(f"fiden: no such file: {a.file}")
    if api:  # where the traces go is known before the API is read
        out = _traces_out(a)
        fmt, traces = _fetch(source, a)
    else:  # what is wrong with the file is said before what is missing from the command
        try:
            fmt, traces = import_file(a.file, a.format, a.feedback, a.threshold, a.observations)
        except json.JSONDecodeError as exc:
            raise SystemExit(
                f"fiden import {a.file}: not valid JSON or JSON Lines (line {exc.lineno}, column {exc.colno})"
            ) from None
        except ValueError as exc:  # JSON, but not a format fiden reads
            raise SystemExit(f"fiden import {a.file}: {exc}") from None
        if not traces:
            raise SystemExit(f"fiden import {a.file}: no traces in it ({fmt}); nothing was written")
        out = _traces_out(a)
    _user_ids(a, traces)
    new, refreshed = TraceStore(out).merge(traces)  # traces already there get feedback that came later
    failed = sum(t.passed is False for t in new)
    scored = sum(t.passed is not None for t in new)
    print(
        f"imported {len(new)} traces from {fmt} into {out}"
        + (f" ({len(traces) - len(new)} already there" if len(new) < len(traces) else "")
        + (f", {len(refreshed)} with new feedback or scores" if refreshed else "")
        + (")" if len(new) < len(traces) else "")
    )
    print(f"  {sum(len(t.spans) for t in new)} spans; {failed} failed of {scored} scored"
          + ("" if a.feedback else "; pass --feedback NAME to score them from production feedback"))  # fmt: skip
    if failed:
        print("next: fiden clusters " + str(out))
    return 0


def cmd_push(a) -> int:
    """Write fiden's results back to the tool the traces came from."""
    from fiden.sinks.cli import cmd_push as push

    return push(a, _settings(a))


def cmd_collect(a) -> int:
    from fiden.tracing.collector import Collector, serve

    out = _traces_out(a)
    store = TraceStore(out)

    from fiden.tracing.production import UserIds, apply_user_ids

    policy = UserIds.from_settings(_settings(a))

    def sink(t):
        apply_user_ids([t], policy)
        store.save(t)
        print(
            f"  trace {t.trace_id[:16]}  {t.name}  {len(t.spans)} spans" + ("  CRASHED" if t.error else ""),
            flush=True,
        )

    c = Collector(sink, grace=a.grace, feedback=a.feedback, threshold=a.threshold)
    serve(
        c,
        a.host,
        a.port,
        on_ready=lambda url: print(
            f"collecting OTLP traces at {url} into {out}  (Ctrl-C to stop)", flush=True
        ),
    )
    print(f"wrote {c.written} traces to {out}", flush=True)
    return 0


def register(sub) -> None:
    from fiden.plugins import SOURCES
    from fiden.sinks.cli import add_push_parser

    p = sub.add_parser("rescore", help="apply the current scorer to recorded runs (no agent runs)")
    p.add_argument(
        "project",
        nargs="?",
        help="the project, as file.py:attr or module:attr (default: project in fiden.toml)",
    )
    p.add_argument("traces", type=existing_file, help="traces file to rescore")
    p.add_argument("--out", help="default: TRACES.rescored.jsonl")
    p.add_argument("--in-place", action="store_true", help="rewrite TRACES")
    p.add_argument("--limit", type=int, default=20, help="changed verdicts to list")
    p.set_defaults(fn=cmd_rescore)

    p = sub.add_parser("show", help="print readable trace summaries")
    p.add_argument("traces", type=existing_file, help="traces file to show")
    p.add_argument("--failed", action="store_true", help="only failed or crashed traces")
    p.add_argument("--limit", type=int, default=20, help="traces to show at most")
    p.add_argument("--error-class", action="append", choices=("ok", *ERROR_CLASSES), metavar="CLASS",
                   help="only runs of this error class (repeat): ok, " + ", ".join(ERROR_CLASSES))  # fmt: skip
    p.set_defaults(fn=cmd_show)

    p = sub.add_parser(
        "import",
        help="import traces from OTLP/JSON, ATIF, Phoenix, LangSmith, Langfuse, Braintrust or Raindrop",
    )
    p.add_argument(
        "file",
        help="an export (JSON, JSON Lines or Raindrop's Parquet), or `langfuse` / `langsmith` / `phoenix` / "
        "`braintrust` / `raindrop` to read that service's API",
    )
    SOURCES.offer(p.add_argument("--format", help="default: detected"))
    p.add_argument("--out", help="traces file to add to (default: `traces` in fiden.toml)")
    p.add_argument(
        "--feedback", metavar="NAME", help="score name that marks a trace failed when below --threshold"
    )
    p.add_argument(
        "--threshold",
        type=float,
        default=0.5,
        help="with --feedback: a score below this marks the trace failed (default 0.5)",
    )
    p.add_argument("--observations", help="Langfuse observations, or Raindrop spans, exported separately from the "
                   "traces (events)")  # fmt: skip
    g = p.add_argument_group(
        "fiden import langfuse | langsmith | phoenix | braintrust | raindrop", "read the service's API"
    )
    g.add_argument("--since", default="7d", help="runs started since: 7d, 36h or a date (default 7d)")
    g.add_argument("--until", help="and before: a duration ago or a date (default now)")
    g.add_argument("--trace", help="one trace id")
    g.add_argument(
        "--project",
        help="LangSmith: project name or id (default LANGSMITH_PROJECT); "
        "Phoenix: the project (default PHOENIX_PROJECT); else `default`; "
        "Braintrust: project name or id (default BRAINTRUST_PROJECT; required); "
        "Raindrop: the project's slug (default RAINDROP_PROJECT_ID, else the Production project)",
    )
    g.add_argument(
        "--session", help="Langfuse or Phoenix: one session id; Raindrop: one conversation (convo_id)"
    )
    g.add_argument(
        "--experiments",
        action="store_true",
        help="also read experiments: Langfuse's experiment items, the Phoenix --dataset's experiment runs, "
        "or every Braintrust experiment created since --since",
    )
    g.add_argument(
        "--rate",
        type=float,
        help="requests per minute (default 30 for Langfuse, its Hobby limit; 60 for LangSmith and Phoenix; "
        "20 for Braintrust, its query limit; 300 for Raindrop, of its 400)",
    )
    g.add_argument("--save-raw", metavar="PATH", help="also write the rows as read, to import again later")
    g = p.add_argument_group(
        "fiden import langfuse",
        "Langfuse's v4 API; keys from LANGFUSE_PUBLIC_KEY, LANGFUSE_SECRET_KEY and LANGFUSE_HOST",
    )
    g.add_argument("--environment", action="append", help="only this environment (repeatable)")
    g.add_argument("--max-observations", type=int, help="stop after this many observation rows")
    g = p.add_argument_group(
        "fiden import langsmith",
        "LangSmith's v2 API; key from LANGSMITH_API_KEY (or LANGCHAIN_API_KEY), host from LANGSMITH_ENDPOINT",
    )
    g.add_argument("--thread", help="one thread (conversation) id")
    g.add_argument("--max-runs", type=int, help="stop after this many runs")
    g = p.add_argument_group(
        "fiden import phoenix",
        "Phoenix's REST API; key from PHOENIX_API_KEY, server from PHOENIX_ENDPOINT, "
        "PHOENIX_COLLECTOR_ENDPOINT or PHOENIX_BASE_URL (default http://localhost:6006)",
    )
    g.add_argument("--max-spans", type=int, help="stop after this many spans (Phoenix and Braintrust)")
    g.add_argument(
        "--dataset",
        help="also read this dataset's examples (Phoenix) or records (Braintrust): expected outputs",
    )
    g.add_argument("--no-annotations", action="store_true", help="skip span, trace and session annotations")
    g = p.add_argument_group(
        "fiden import braintrust",
        "Braintrust's REST API; key from BRAINTRUST_API_KEY, data plane from BRAINTRUST_API_URL "
        "(default https://api.braintrust.dev)",
    )
    g.add_argument(
        "--experiment", action="append", metavar="NAME", help="also read this experiment's rows (repeatable)"
    )
    g.add_argument("--no-logs", action="store_true", help="read only --experiment/--dataset, not the logs")
    g = p.add_argument_group(
        "fiden import raindrop",
        "Raindrop's Query API (beta); key from RAINDROP_QUERY_API_KEY (an Organization API key, not the write key)",
    )
    g.add_argument("--user", help="one user's events (their user_id)")
    g.add_argument("--max-events", type=int, help="stop after this many events")
    p.set_defaults(fn=cmd_import)

    add_push_parser(sub)
    sub.choices["push"].set_defaults(fn=cmd_push)

    p = sub.add_parser("collect", help="receive traces from any OpenTelemetry exporter (OTLP/HTTP)")
    p.add_argument("--out", help="traces file to add to (default: `traces` in fiden.toml)")
    p.add_argument(
        "--host", default="127.0.0.1", help="address to listen on (default 127.0.0.1: this machine only)"
    )
    p.add_argument("--port", type=int, default=4318, help="port to listen on (default 4318, OTLP/HTTP's)")
    p.add_argument("--grace", type=float, default=2.0, help="seconds to wait for late spans after the root")
    p.add_argument(
        "--feedback", metavar="NAME", help="span attribute fiden.feedback.NAME that scores a trace"
    )
    p.add_argument(
        "--threshold",
        type=float,
        default=0.5,
        help="with --feedback: a score below this marks the trace failed (default 0.5)",
    )
    p.set_defaults(fn=cmd_collect)

    p = sub.add_parser("export", help="export traces as ATIF 2.0 or OTLP/JSON")
    p.add_argument("traces", type=existing_file, help="traces file to export")
    p.add_argument("out", help="file to write (FILE.atif.jsonl is written as ATIF)")
    p.add_argument("--format", choices=("atif", "otlp"),
                   help="atif: an ATIF 2.0 trajectories document; otlp: OTLP/JSON "
                        "(default: atif when OUT is named *.atif.jsonl, else otlp)")  # fmt: skip
    p.set_defaults(fn=cmd_export)

    p = sub.add_parser("otlp", help="export traces as OTLP/JSON")
    p.add_argument("traces", type=existing_file, help="traces file to export")
    p.add_argument("out", help="OTLP/JSON file to write")
    p.set_defaults(fn=cmd_otlp)
