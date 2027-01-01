"""`fiden ui`."""

from __future__ import annotations

import errno
import threading
from pathlib import Path

from fiden.cli._common import _settings, existing_dir, existing_file


def _prepare(feedback: str | None, threshold: float):
    """Pass/fail from a feedback score for traces that carry no verdict, as `fiden start` and
    `fiden import --feedback` read them: `--feedback NAME`, or the 0..1 score most traces carry."""
    from fiden.onboard.start import _pick_feedback, apply_feedback

    chosen: list[str | None] = [feedback]

    def prepare(traces) -> None:
        todo = [t for t in traces if t.outcome.get("passed") is None and t.outcome.get("feedback")]
        if not todo:
            return
        if chosen[0] is None:
            chosen[0] = _pick_feedback(todo)
        if chosen[0] is not None:
            apply_feedback(todo, chosen[0], threshold)

    return prepare


def cmd_ui(a) -> int:
    import webbrowser

    from fiden.tracing.collector import Collector
    from fiden.tracing.store import TraceStore
    from fiden.ui import App, Gates, Issues, make_server, run
    from fiden.ui.hub import Events, Runs
    from fiden.ui.views import Privacy

    st = _settings(a)
    workdir = Path(st.workdir)
    demo_dir: Path | None = None
    demo_workdir: Path | None = None
    if a.demo:
        import tempfile

        from fiden.onboard.start import DEMO
        from fiden.ui.demo_issues import build

        demo_dir = Path(tempfile.mkdtemp(prefix="fiden-ui-demo-"))
        print("building the demo: two weeks of production traffic through fiden monitor ...", flush=True)
        traces, demo_workdir = build(demo_dir, DEMO)
        writable = False
    else:
        traces = Path(a.traces) if a.traces else Path(st.traces or workdir / "traces.jsonl")
        writable = not a.read_only
    events = Events()
    runs = Runs(traces, Privacy.from_settings(st), events, _prepare(a.feedback, a.threshold))
    store = TraceStore(traces) if writable else None

    def sink(t) -> None:
        if store is not None:
            store.save(t)  # the file follower shows it as stored on its next look
        runs.ingest_partial([t], done=True)
        print(f"  trace {t.trace_id[:16]}  {t.name}  {len(t.spans)} spans" + ("  CRASHED" if t.error else ""),
              flush=True)  # fmt: skip

    collector = Collector(sink, grace=a.grace, feedback=a.feedback, threshold=a.threshold)
    blame = Path(a.blame) if a.blame else None if a.demo else workdir / "blame.json"
    # the demo's traces are not this project's: only a blame or gate named on the command line is shown
    gates = Gates([Path(d) for d in a.gate or []], None if a.demo else workdir,
                  [] if a.demo else [Path.cwd(), workdir])  # fmt: skip
    info = {"traces": str(traces), "writes": writable, "blame": str(blame) if blame else None, "workdir": str(workdir),
            "demo": bool(a.demo)}  # fmt: skip
    issues = Issues(demo_workdir if demo_dir else workdir, writable=not a.read_only)
    app = App(runs, events, blame=blame, gates=gates, errors=st.errors, collector=collector, info=info,
              issues=issues, by=st.review_by if st.review_by != "human" else "fiden ui")  # fmt: skip
    try:
        server = make_server(app, a.host, a.port)
    except OSError as exc:
        if exc.errno != errno.EADDRINUSE:
            raise
        server = make_server(app, a.host, 0)
        print(f"port {a.port} is in use (fiden collect, or another fiden ui?); using "
              f"{server.server_address[1]} instead: point exporters at the address below", flush=True)  # fmt: skip
    shown = f"[{a.host}]" if ":" in a.host else a.host
    base = f"http://{shown}:{server.server_address[1]}"
    info |= {"url": base + "/", "otlp": base + "/v1/traces", "live": base}
    stop = threading.Event()

    def ready(url: str) -> None:
        print(f"fiden ui at {url}  (Ctrl-C to stop)", flush=True)
        print(f"  runs from   {traces}" + ("" if writable else "  (read only)"), flush=True)
        print(f"  live        FIDEN_LIVE={base}   (fiden's SDK: spans as they start and end)", flush=True)
        print(f"  OTLP        {base}/v1/traces   (any OpenTelemetry exporter)", flush=True)
        if a.demo:
            from fiden.ui.demo import play

            threading.Thread(target=play, args=(base, stop), name="fiden-ui-demo", daemon=True).start()
            print("  demo        a support agent runs every few seconds (no model, no network)", flush=True)
        if not a.no_browser:
            webbrowser.open(url)

    try:
        run(server, app, stop=stop, on_ready=ready)
    finally:
        if demo_dir is not None:
            import shutil

            shutil.rmtree(demo_dir, ignore_errors=True)
    if collector.written:
        print(f"wrote {collector.written} traces to {traces}", flush=True)
    return 0


def register(sub) -> None:
    p = sub.add_parser(
        "ui", help="watch runs live in a local page: spans, graph, blame, failure types, gates"
    )
    p.add_argument("--traces", help="traces file to show and add to (default: `traces` in fiden.toml)")
    p.add_argument(
        "--port",
        type=int,
        default=4318,
        help="port (default 4318: OTLP/HTTP's, so exporters need no setting)",
    )
    p.add_argument("--host", default="127.0.0.1", choices=["127.0.0.1", "localhost", "::1"],
                   help="loopback address to listen on (default 127.0.0.1); fiden ui never listens beyond this machine")  # fmt: skip
    p.add_argument("--blame", metavar="FILE", type=existing_file,
                   help="a blame.json from fiden blame (default: blame.json in the work dir)")  # fmt: skip
    p.add_argument("--gate", action="append", metavar="DIR", type=existing_dir,
                   help="a fiden gate --out directory to show (repeatable; gates near here are found anyway)")  # fmt: skip
    p.add_argument(
        "--read-only",
        action="store_true",
        help="show traces an exporter sends, but do not add them to the file",
    )
    p.add_argument(
        "--demo", action="store_true", help="the bundled demo traces, and a demo agent running live"
    )
    p.add_argument(
        "--feedback",
        metavar="NAME",
        help="score NAME marks a run failed below --threshold (default: the 0..1 score most runs carry)",
    )
    p.add_argument(
        "--threshold", type=float, default=0.5, help="with a feedback score: below this fails (default 0.5)"
    )
    p.add_argument(
        "--grace", type=float, default=2.0, help="OTLP: seconds to wait for late spans after the root"
    )
    p.add_argument("--no-browser", action="store_true", help="print the address, do not open a browser")
    p.set_defaults(fn=cmd_ui)
