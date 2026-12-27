"""A local OTLP/HTTP endpoint: point any OpenTelemetry exporter at it and traces land in a fiden
traces file. This is how agents in other languages (TypeScript, Go, ...) send traces to fiden.

    fiden collect --out traces.jsonl          # listens on 127.0.0.1:4318/v1/traces
    OTEL_EXPORTER_OTLP_ENDPOINT=http://127.0.0.1:4318 node agent.js

OTLP/JSON always works. OTLP/protobuf (the default of most Python and Go exporters) needs the
`opentelemetry-proto` package. Spans arrive in batches; a trace is written once its root span has
arrived and no span has come for `grace` seconds, or after `idle` seconds without a root.
"""

from __future__ import annotations

import base64
import contextlib
import json
import signal
import threading
import time
import zlib
from collections.abc import Callable
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

from fiden.tracing.importers import from_otlp
from fiden.tracing.span import Trace


def _hex_ids(doc: Any) -> Any:
    """protobuf -> JSON conversion writes ids as base64; OTLP/JSON uses hex."""
    for rs in doc.get("resourceSpans", []):
        for ss in rs.get("scopeSpans", []):
            for s in ss.get("spans", []):
                for k in ("traceId", "spanId", "parentSpanId"):
                    if s.get(k):
                        with contextlib.suppress(ValueError):
                            s[k] = base64.b64decode(s[k]).hex()
    return doc


def validate(doc: Any) -> dict:
    """An OTLP/JSON export request, or ValueError saying what is wrong with it."""
    if not isinstance(doc, dict):
        raise ValueError("an OTLP export request is a JSON object")
    rss = doc.get("resourceSpans", [])
    if not isinstance(rss, list):
        raise ValueError("resourceSpans must be a list")
    for rs in rss:
        if not isinstance(rs, dict) or not isinstance(rs.get("scopeSpans", []), list):
            raise ValueError("each resourceSpans entry is an object with a scopeSpans list")
        for ss in rs.get("scopeSpans", []):
            if not isinstance(ss, dict) or not isinstance(ss.get("spans", []), list):
                raise ValueError("each scopeSpans entry is an object with a spans list")
            if not all(isinstance(sp, dict) for sp in ss.get("spans", [])):
                raise ValueError("each span is an object")
    return doc


def _gunzip(body: bytes, limit: int) -> bytes:
    """Decompress, refusing to produce more than `limit` bytes (a small gzip bomb can be huge)."""
    d = zlib.decompressobj(16 + zlib.MAX_WBITS)
    try:
        out = d.decompress(body, limit + 1)
    except zlib.error as exc:
        raise ValueError(f"bad gzip body: {exc}") from exc
    if len(out) > limit or d.unconsumed_tail:
        raise OverflowError
    return out


def parse_protobuf(body: bytes) -> dict:
    try:
        from google.protobuf.json_format import MessageToDict
        from opentelemetry.proto.collector.trace.v1.trace_service_pb2 import ExportTraceServiceRequest
    except ImportError as exc:
        raise ValueError(
            "OTLP/protobuf needs the opentelemetry-proto package (pip install 'fiden[otlp]'), "
            "or set the exporter to http/json"
        ) from exc
    msg = ExportTraceServiceRequest()
    msg.ParseFromString(body)
    return _hex_ids(MessageToDict(msg))


class Collector:
    """Groups OTLP spans into traces and hands each finished trace to `sink`."""

    def __init__(
        self,
        sink: Callable[[Trace], None],
        grace: float = 2.0,
        idle: float = 60.0,
        feedback: str | None = None,
        threshold: float = 0.5,
        clock: Callable[[], float] = time.monotonic,
        max_spans: int = 1_000_000,
    ):
        self.sink, self.grace, self.idle, self.max_spans = sink, grace, idle, max_spans
        self.feedback, self.threshold, self.clock = feedback, threshold, clock
        self._spans: dict[str, dict[str, dict]] = {}  # trace id -> span id -> span (retries overwrite)
        self._buffered = 0
        self.dropped = 0
        self._last: dict[str, float] = {}
        self._rooted: set[str] = set()
        self._lock = threading.Lock()
        self.written = 0

    def add(self, doc: dict) -> int:
        """Buffer one (validated) export request. Returns the number of spans accepted. A span seen
        again (an exporter retrying a batch whose response was lost) replaces the earlier copy. Past
        `max_spans` buffered spans, new ones are dropped and counted rather than exhausting memory."""
        n = 0
        now = self.clock()
        with self._lock:
            for rs in doc.get("resourceSpans") or []:
                for ss in rs.get("scopeSpans") or []:
                    for s in ss.get("spans") or []:
                        tid, sid = str(s.get("traceId", "")), str(s.get("spanId", ""))
                        spans = self._spans.setdefault(tid, {})
                        if sid not in spans:
                            if self._buffered >= self.max_spans:
                                self.dropped += 1
                                continue
                            self._buffered += 1
                        spans[sid] = {"resource": rs.get("resource"), "span": s}
                        self._last[tid] = now
                        if not s.get("parentSpanId"):
                            self._rooted.add(tid)
                        n += 1
        return n

    def flush(self, force: bool = False) -> int:
        """Write every trace that is done. `force` writes everything buffered."""
        now = self.clock()
        with self._lock:
            done = [
                t
                for t, last in self._last.items()
                if force or (t in self._rooted and now - last >= self.grace) or now - last >= self.idle
            ]
            batches = [(t, list(self._spans.pop(t, {}).values())) for t in done]
            self._buffered -= sum(len(rows) for _, rows in batches)
            for t in done:
                self._last.pop(t, None)
                self._rooted.discard(t)
        n = 0
        for _, rows in batches:
            doc = {
                "resourceSpans": [
                    {"resource": r["resource"] or {}, "scopeSpans": [{"spans": [r["span"]]}]} for r in rows
                ]
            }
            for trace in from_otlp(doc, self.feedback, self.threshold):
                self.sink(trace)
                n += 1
        self.written += n
        return n

    @property
    def pending(self) -> int:
        with self._lock:
            return len(self._spans)


def serve(
    collector: Collector,
    host: str = "127.0.0.1",
    port: int = 4318,
    on_ready: Callable[[str], None] | None = None,
    stop: threading.Event | None = None,
    max_body: int = 32 * 1024 * 1024,
) -> None:
    """Run the OTLP/HTTP endpoint until `stop` is set (or Ctrl-C). Request bodies above `max_body`
    bytes, before or after decompression, are refused with 413."""

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):  # quiet: one line per batch would drown the terminal
            pass

        def _reply(self, code: int, body: dict) -> None:
            data = json.dumps(body).encode()
            self.send_response(code)
            self.send_header("content-type", "application/json")
            self.send_header("content-length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_POST(self):  # noqa: N802 - http.server's naming
            if self.path.rstrip("/") != "/v1/traces":
                return self._reply(404, {"error": "fiden collects traces at /v1/traces"})
            try:
                length = int(self.headers.get("content-length") or 0)
            except ValueError:
                return self._reply(400, {"error": "bad content-length"})
            if length > max_body:
                self.close_connection = True  # the unread body must not be parsed as the next request
                return self._reply(413, {"error": f"body over {max_body} bytes"})
            body = self.rfile.read(length)
            kind = (self.headers.get("content-type") or "").split(";")[0].strip()
            try:
                if self.headers.get("content-encoding") == "gzip":
                    body = _gunzip(body, max_body)
                if kind == "application/x-protobuf":
                    doc = parse_protobuf(body)
                else:
                    doc = validate(json.loads(body or b"{}"))
            except OverflowError:
                return self._reply(413, {"error": f"body over {max_body} bytes once decompressed"})
            except ValueError as exc:
                missing = "opentelemetry-proto" in str(exc)
                return self._reply(415 if missing else 400, {"error": str(exc)})
            except Exception as exc:  # noqa: BLE001 - a malformed protobuf: a client error, never a crash
                return self._reply(400, {"error": f"bad OTLP body: {type(exc).__name__}"})
            accepted = collector.add(doc)
            spans = sum(
                len(ss.get("spans") or [])
                for rs in doc.get("resourceSpans") or []
                for ss in rs.get("scopeSpans") or []
            )
            if accepted < spans:  # OTLP's way to say some spans were not kept
                return self._reply(
                    200,
                    {
                        "partialSuccess": {
                            "rejectedSpans": str(spans - accepted),
                            "errorMessage": "collector buffer full",
                        }
                    },
                )
            return self._reply(200, {"partialSuccess": {}})

    server = ThreadingHTTPServer((host, port), Handler)
    stop = stop or threading.Event()
    if threading.current_thread() is threading.main_thread():  # docker stop / kill: flush, then exit
        signal.signal(signal.SIGTERM, lambda *_: stop.set())

    def flusher():
        while not stop.wait(0.5):
            collector.flush()

    threading.Thread(target=flusher, daemon=True).start()
    threading.Thread(target=server.serve_forever, daemon=True).start()
    if on_ready:
        on_ready(f"http://{host}:{server.server_address[1]}/v1/traces")
    try:
        stop.wait()
    except KeyboardInterrupt:
        pass
    finally:
        server.shutdown()
        server.server_close()
        collector.flush(force=True)
