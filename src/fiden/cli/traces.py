"""Trace files: `fiden rescore`, `show`, `import`, `push`, `collect` and `otlp`."""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

from fiden.attribution import CLASSES as ERROR_CLASSES
from fiden.cli._common import _path, _project, _settings, _when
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
    if a.failed:
        traces = [t for t in traces if t.error or t.passed is False]
    if a.error_class:
        traces = [t for t in traces if (attribution.of(t, rules).cls or "ok") in a.error_class]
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


def _traces_out(a) -> Path:
    if a.out:
        return Path(a.out)
    st = _settings(a)
    return Path(_path(None, st.traces, "traces file (--out)"))


def _fetch_langfuse(a) -> tuple[str, list]:
    from fiden.tracing.importers import from_langfuse
    from fiden.tracing.langfuse_api import LangfuseAPI, LangfuseError, fetch

    now = time.time()
    try:
        api = LangfuseAPI.from_env(per_minute=30 if a.rate is None else a.rate)
        print(f"reading {api.host} (v4 API)", flush=True)
        bundle = fetch(
            api,
            _when(a.since, now),
            _when(a.until, now) if a.until else None,
            session=a.session,
            trace=a.trace,
            environment=a.environment,
            max_observations=a.max_observations,
            experiments=a.experiments,
            progress=lambda m: print("  " + m, flush=True),
        )
    except LangfuseError as exc:
        raise SystemExit(f"fiden import langfuse: {exc}") from None
    if a.save_raw:
        Path(a.save_raw).write_text(json.dumps(bundle))
        print(f"  saved the raw rows to {a.save_raw} (fiden import {a.save_raw} reads them again)")
    return "langfuse API", from_langfuse([bundle], feedback=a.feedback, threshold=a.threshold)


def _fetch_langsmith(a) -> tuple[str, list]:
    from fiden.tracing.importers import from_langsmith
    from fiden.tracing.langsmith_api import (
        DEFAULT_PROJECT,
        ENV_PROJECT,
        ENV_PROJECT_FALLBACK,
        LangSmithAPI,
        LangSmithError,
        fetch,
    )

    now = time.time()
    project = (
        a.project or os.environ.get(ENV_PROJECT) or os.environ.get(ENV_PROJECT_FALLBACK) or DEFAULT_PROJECT
    )
    try:
        api = LangSmithAPI.from_env(per_minute=60 if a.rate is None else a.rate)
        print(f"reading {api.host} (v2 API), project {project}", flush=True)
        bundle = fetch(
            api,
            _when(a.since, now),
            _when(a.until, now) if a.until else None,
            project=project,
            thread=a.thread,
            trace=a.trace,
            max_runs=a.max_runs,
            progress=lambda m: print("  " + m, flush=True),
        )
    except LangSmithError as exc:
        raise SystemExit(f"fiden import langsmith: {exc}") from None
    if a.save_raw:
        Path(a.save_raw).write_text(json.dumps(bundle))
        print(f"  saved the raw rows to {a.save_raw} (fiden import {a.save_raw} reads them again)")
    return "langsmith API", from_langsmith([bundle], feedback=a.feedback, threshold=a.threshold)


def _fetch_phoenix(a) -> tuple[str, list]:
    from fiden.tracing.importers import from_phoenix
    from fiden.tracing.phoenix_api import PhoenixAPI, PhoenixError, fetch, project_from_env

    if a.experiments and not a.dataset:
        raise SystemExit(
            "fiden import phoenix: --experiments reads a dataset's experiments: add --dataset NAME"
        )
    now = time.time()
    try:
        api = PhoenixAPI.from_env(per_minute=60 if a.rate is None else a.rate)
        project = a.project or project_from_env()
        print(f"reading {api.host} (project {project})", flush=True)
        bundle = fetch(
            api,
            project,
            _when(a.since, now),
            _when(a.until, now) if a.until else None,
            session=a.session,
            trace=a.trace,
            max_spans=a.max_spans,
            annotations=not a.no_annotations,
            dataset=a.dataset,
            experiments=a.experiments,
            progress=lambda m: print("  " + m, flush=True),
        )
    except PhoenixError as exc:
        raise SystemExit(f"fiden import phoenix: {exc}") from None
    if a.save_raw:
        Path(a.save_raw).write_text(json.dumps(bundle))
        print(f"  saved the raw rows to {a.save_raw} (fiden import {a.save_raw} reads them again)")
    return "phoenix API", from_phoenix([bundle], feedback=a.feedback, threshold=a.threshold)


def _fetch_braintrust(a) -> tuple[str, list]:
    from fiden.tracing.braintrust_api import (
        ENV_PROJECT,
        BraintrustAPI,
        BraintrustError,
        fetch,
        project_from_env,
    )
    from fiden.tracing.importers import from_braintrust

    project = a.project or project_from_env()
    if not project:
        raise SystemExit(f"fiden import braintrust: pass --project NAME (or set {ENV_PROJECT})")
    now = time.time()
    try:
        api = BraintrustAPI.from_env(per_minute=20 if a.rate is None else a.rate)
        print(f"reading {api.host}, project {project}", flush=True)
        bundle = fetch(
            api,
            project,
            _when(a.since, now),
            _when(a.until, now) if a.until else None,
            trace=a.trace,
            max_spans=a.max_spans,
            logs=not a.no_logs,
            experiments=a.experiment,
            all_experiments=a.experiments,
            dataset=a.dataset,
            progress=lambda m: print("  " + m, flush=True),
        )
    except BraintrustError as exc:
        raise SystemExit(f"fiden import braintrust: {exc}") from None
    if a.save_raw:
        Path(a.save_raw).write_text(json.dumps(bundle))
        print(f"  saved the raw rows to {a.save_raw} (fiden import {a.save_raw} reads them again)")
    return "braintrust API", from_braintrust([bundle], feedback=a.feedback, threshold=a.threshold)


def cmd_import(a) -> int:
    from fiden.tracing.importers import import_file

    out = _traces_out(a)
    if a.file == "langfuse":  # the API; a file of that name is ./langfuse
        fmt, traces = _fetch_langfuse(a)
    elif a.file == "langsmith":  # likewise
        fmt, traces = _fetch_langsmith(a)
    elif a.file == "phoenix":  # likewise
        fmt, traces = _fetch_phoenix(a)
    elif a.file == "braintrust":  # likewise
        fmt, traces = _fetch_braintrust(a)
    else:
        fmt, traces = import_file(a.file, a.format, a.feedback, a.threshold, a.observations)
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
    return 0 if traces else 1


def cmd_push(a) -> int:
    """Write fiden's results back to the tool the traces came from."""
    from fiden.sinks.cli import cmd_push as push

    return push(a, _settings(a))


def cmd_collect(a) -> int:
    from fiden.tracing.collector import Collector, serve

    out = _traces_out(a)
    store = TraceStore(out)

    def sink(t):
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
    from fiden.sinks.cli import add_push_parser

    p = sub.add_parser("rescore", help="apply the current scorer to recorded runs (no agent runs)")
    p.add_argument("project", nargs="?")
    p.add_argument("traces")
    p.add_argument("--out", help="default: TRACES.rescored.jsonl")
    p.add_argument("--in-place", action="store_true", help="rewrite TRACES")
    p.add_argument("--limit", type=int, default=20, help="changed verdicts to list")
    p.set_defaults(fn=cmd_rescore)

    p = sub.add_parser("show", help="print readable trace summaries")
    p.add_argument("traces")
    p.add_argument("--failed", action="store_true")
    p.add_argument("--limit", type=int, default=20)
    p.add_argument("--error-class", action="append", choices=("ok", *ERROR_CLASSES), metavar="CLASS",
                   help="only runs of this error class (repeat): ok, " + ", ".join(ERROR_CLASSES))  # fmt: skip
    p.set_defaults(fn=cmd_show)

    p = sub.add_parser(
        "import", help="import traces from OTLP/JSON, Phoenix, LangSmith, Langfuse or Braintrust"
    )
    p.add_argument(
        "file",
        help="an export (JSON or JSON Lines), or `langfuse` / `langsmith` / `phoenix` / `braintrust` to read "
        "that service's API",
    )
    p.add_argument(
        "--format",
        choices=["otlp", "phoenix", "langsmith", "langfuse", "braintrust", "fiden"],
        help="default: detected",
    )
    p.add_argument("--out", help="traces file to add to (default: `traces` in fiden.toml)")
    p.add_argument(
        "--feedback", metavar="NAME", help="score name that marks a trace failed when below --threshold"
    )
    p.add_argument("--threshold", type=float, default=0.5)
    p.add_argument("--observations", help="Langfuse observations exported separately from the traces")
    g = p.add_argument_group(
        "fiden import langfuse | langsmith | phoenix | braintrust", "read the service's API"
    )
    g.add_argument("--since", default="7d", help="runs started since: 7d, 36h or a date (default 7d)")
    g.add_argument("--until", help="and before: a duration ago or a date (default now)")
    g.add_argument("--trace", help="one trace id")
    g.add_argument(
        "--project",
        help="LangSmith: project name or id (default LANGSMITH_PROJECT); "
        "Phoenix: the project (default PHOENIX_PROJECT); else `default`; "
        "Braintrust: project name or id (default BRAINTRUST_PROJECT; required)",
    )
    g.add_argument("--session", help="Langfuse or Phoenix: one session id")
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
        "20 for Braintrust, its query limit)",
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
    p.set_defaults(fn=cmd_import)

    add_push_parser(sub)
    sub.choices["push"].set_defaults(fn=cmd_push)

    p = sub.add_parser("collect", help="receive traces from any OpenTelemetry exporter (OTLP/HTTP)")
    p.add_argument("--out", help="traces file to add to (default: `traces` in fiden.toml)")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=4318)
    p.add_argument("--grace", type=float, default=2.0, help="seconds to wait for late spans after the root")
    p.add_argument(
        "--feedback", metavar="NAME", help="span attribute fiden.feedback.NAME that scores a trace"
    )
    p.add_argument("--threshold", type=float, default=0.5)
    p.set_defaults(fn=cmd_collect)

    p = sub.add_parser("otlp", help="export traces as OTLP/JSON")
    p.add_argument("traces")
    p.add_argument("out")
    p.set_defaults(fn=cmd_otlp)
