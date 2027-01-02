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

    fmt = a.format or ("atif" if ".atif" in Path(a.out).name else "otlp")
    if fmt == "promptfoo":
        return _export_promptfoo(a)
    traces = TraceStore(a.traces).load()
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


def _export_promptfoo(a) -> int:
    """`fiden export CASES OUT --format promptfoo`: test cases as promptfoo tests."""
    from fiden.evals.cases import load_cases
    from fiden.tracing.sources.promptfoo import dumps, to_promptfoo

    try:
        cases = load_cases(a.traces)
    except (KeyError, TypeError, json.JSONDecodeError):
        raise SystemExit(f"fiden export {a.traces}: not a cases file (one fiden Case per line, as "
                         "fiden.evals.save_cases writes)") from None  # fmt: skip
    tests, left = to_promptfoo(cases)
    try:
        Path(a.out).write_text(dumps(tests, a.out))
    except ValueError as exc:
        raise SystemExit(f"fiden export: {exc}") from None
    print(f"wrote {len(tests)} promptfoo tests to {a.out} (in a config: tests: file://{Path(a.out).name})")
    for key, n in sorted(left.items()):
        print(f"  not exported: {n} × expected {key!r} (promptfoo has no assertion for it)")
    if any(
        str(x.get("type", "")).lstrip("not-").startswith("trajectory:")
        for t in tests
        for x in t.get("assert") or []
    ):
        print(
            "  note: trajectory assertions read promptfoo's traces: turn on tracing in the config (tracing.enabled)"
        )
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


def _headers(values: list[str] | None) -> dict[str, str]:
    """`--header "Name: value"` flags as a dict (the values are never printed)."""
    out: dict[str, str] = {}
    for h in values or []:
        name, sep, value = h.partition(":")
        if not sep or not name.strip():
            raise SystemExit(f"fiden import: --header wants NAME: VALUE, not {name.strip() or '(empty)'!r}")
        out[name.strip()] = value.strip()
    return out


def _target(a) -> tuple[str, str | None]:
    """(what to read, the format named): `fiden import FORMAT PATH`, or `fiden import PATH` with an
    optional --format."""
    from fiden.plugins import SOURCES

    if a.path is None:
        return a.file, a.format
    if SOURCES.find(a.file) is None:
        names = ", ".join(s.name for s in SOURCES.load_all())
        raise SystemExit(f"fiden import: unknown format {a.file!r} (formats: {names})")
    if a.format and a.format != a.file:
        raise SystemExit(f"fiden import: the format is {a.file!r}, and --format says {a.format!r}; give one")
    return a.path, a.file


def _write_cases(cases: list, path: Path) -> tuple[int, int]:
    """Add `cases` to a cases file (`fiden.evals.load_cases` reads it); a case already there by id is
    kept as it is. Returns (added, already there)."""
    from fiden.evals.cases import Case, load_cases, save_cases

    old: list[Case] = load_cases(path) if path.exists() else []
    have = {c.id for c in old}
    new = [c for c in cases if c.id not in have]
    if new:
        save_cases(old + new, path)
    return len(new), len(cases) - len(new)


def cmd_import(a) -> int:
    from fiden.plugins import SOURCES
    from fiden.tracing.sources import SourceError, is_url, load, report

    target, fmt = _target(a)
    headers = _headers(a.header)
    url = is_url(target)
    if headers and not url:
        raise SystemExit("fiden import: --header goes with a URL (fiden import FORMAT https://...)")
    source = SOURCES.find(target) if a.path is None and not url else None
    api = source is not None and source.fetch is not None  # the API; a file of that name is ./langfuse
    if not api and not url and not Path(target).exists():
        raise SystemExit(f"fiden: no such file: {target}")
    shown = _shown(target)
    cases = None
    with report.collecting() as rep:
        if api:  # where the traces go is known before the API is read
            out = _traces_out(a) if not a.dry_run else None
            fmt, traces = _fetch(source, a)
        else:  # what is wrong with the file is said before what is missing from the command
            try:
                loaded = load(target, fmt, a.observations, headers)
                traces = loaded.traces(a.feedback, a.threshold)
                if loaded.source.to_cases is not None and (a.cases or not traces):
                    cases = loaded.cases()
            except SourceError as exc:
                raise SystemExit(f"fiden import {shown}: {exc}") from None
            except json.JSONDecodeError as exc:
                raise SystemExit(
                    f"fiden import {shown}: not valid JSON or JSON Lines (line {exc.lineno}, column {exc.colno})"
                ) from None
            except ValueError as exc:  # JSON, but not a format fiden reads
                raise SystemExit(f"fiden import {shown}: {exc}") from None
            fmt = loaded.fmt
            if not traces and not cases:
                raise SystemExit(f"fiden import {shown}: no traces in it ({fmt}); nothing was written")
            out = _traces_out(a) if traces and not a.dry_run else None
    rep.finish(traces, cases)
    if a.report:
        Path(a.report).write_text(json.dumps(rep.to_dict(), indent=2) + "\n")
    if a.dry_run:
        print(f"read {len(traces)} traces" + (f" and {len(cases)} test cases" if cases is not None else "")
              + f" from {fmt} (--dry-run: nothing written)")  # fmt: skip
        print("\n".join(rep.lines()))
        return 0
    print("\n".join(rep.lines()))  # the detail first: the last lines say what was written where
    if cases:
        path = Path(a.cases or "fiden/cases.jsonl")
        added, had = _write_cases(cases, path)
        print(f"wrote {added} test cases from {fmt} to {path}" + (f" ({had} already there)" if had else "")
              + "; load them with fiden.evals.load_cases")  # fmt: skip
    if traces:
        _user_ids(a, traces)
        out = out or _traces_out(a)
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
              + ("" if a.feedback or scored else "; pass --feedback NAME to score them from production feedback"))  # fmt: skip
        if any(t.passed is False for t in traces):
            print(f"next: fiden clusters {out}")
    return 0


def _shown(target: str) -> str:
    """What a message calls the file: a URL without its query or credentials."""
    from fiden.tracing.sources import _safe_url, is_url

    return _safe_url(target) if is_url(target) else target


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
        help="import traces (and test cases) from OTLP/JSON, OpenInference, OpenLLMetry, ATIF, Phoenix, "
        "LangSmith, Langfuse, Braintrust, Raindrop, the OpenAI Agents SDK or promptfoo",
        description="fiden import PATH | URL (the format detected), fiden import FORMAT PATH | URL, or "
        "fiden import SERVICE to read a service's API. Prints what was mapped and what was left out. "
        "Nothing is fetched over the network unless a URL or a SERVICE is named.",
    )
    p.add_argument(
        "file",
        metavar="FORMAT|PATH",
        help="an export (JSON, JSON Lines, YAML, gzipped or not, Parquet, or a directory of them), an "
        "http(s) URL, a format followed by PATH, or `langfuse` / `langsmith` / `phoenix` / `braintrust` / "
        "`raindrop` to read that service's API",
    )
    p.add_argument(
        "path", nargs="?", metavar="PATH|URL", help="with a FORMAT first: the file, directory or URL"
    )
    SOURCES.offer(p.add_argument("--format", help="default: detected"))
    p.add_argument("--header", action="append", metavar="'NAME: VALUE'",
                   help="with a URL: a request header (repeatable), e.g. an Authorization the URL needs; never printed")  # fmt: skip
    p.add_argument("--cases", metavar="PATH",
                   help="also write the file's test cases (promptfoo) to this cases file; a file with cases and "
                        "no runs writes them to fiden/cases.jsonl without it")  # fmt: skip
    p.add_argument("--dry-run", action="store_true", help="read and map, print the report, write nothing")
    p.add_argument(
        "--report", metavar="FILE", help="also write the import report (what mapped, what did not) as JSON"
    )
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

    p = sub.add_parser(
        "export", help="export traces as ATIF 2.0 or OTLP/JSON, or test cases as promptfoo tests"
    )
    p.add_argument(
        "traces", type=existing_file, help="traces file to export (with --format promptfoo: a cases file)"
    )
    p.add_argument(
        "out", help="file to write (FILE.atif.jsonl is written as ATIF; promptfoo: .yaml or .json)"
    )
    p.add_argument("--format", choices=("atif", "otlp", "promptfoo"),
                   help="atif: an ATIF 2.0 trajectories document; otlp: OTLP/JSON; promptfoo: a list of promptfoo "
                        "tests from fiden test cases (default: atif when OUT is named *.atif.jsonl, else otlp)")  # fmt: skip
    p.set_defaults(fn=cmd_export)

    p = sub.add_parser("otlp", help="export traces as OTLP/JSON")
    p.add_argument("traces", type=existing_file, help="traces file to export")
    p.add_argument("out", help="OTLP/JSON file to write")
    p.set_defaults(fn=cmd_otlp)
