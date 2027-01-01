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
import sys
import threading
import time
import zlib
from collections.abc import Callable
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

from fiden.httpd import BodyError, read_body, same_origin
from fiden.tracing.sources.otlp import from_otlp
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
            for sp in ss.get("spans", []):
                _check_span(sp)
    return doc


def _check_value(v: Any, where: str, depth: int = 0) -> None:
    if not isinstance(v, dict):
        raise ValueError(f"{where}: an attribute value is an object (AnyValue)")
    if depth > 16:
        raise ValueError(f"{where}: attribute values nested too deep")
    if "intValue" in v:
        x = v["intValue"]
        if isinstance(x, bool) or not (
            isinstance(x, int) or (isinstance(x, str) and x.lstrip("-").isdigit())
        ):
            raise ValueError(f"{where}: intValue must be an integer")
    if "doubleValue" in v and (
        isinstance(v["doubleValue"], bool) or not isinstance(v["doubleValue"], (int, float, str))
    ):
        raise ValueError(f"{where}: doubleValue must be a number")
    for key in ("arrayValue", "kvlistValue"):
        if key in v:
            inner = v[key]
            if not isinstance(inner, dict) or not isinstance(inner.get("values", []), list):
                raise ValueError(f"{where}: {key} holds a values list")
            for x in inner.get("values", []):
                if key == "kvlistValue":
                    _check_attrs([x], where, depth + 1)
                else:
                    _check_value(x, where, depth + 1)


def _check_attrs(items: Any, where: str, depth: int = 0) -> None:
    if not isinstance(items, list):
        raise ValueError(f"{where}: attributes are a list")
    for a in items:
        if not isinstance(a, dict) or not isinstance(a.get("key", ""), str):
            raise ValueError(f"{where}: each attribute is an object with a string key")
        _check_value(a.get("value", {}), where, depth)


def _check_span(sp: Any) -> None:
    """One span's fields have the types OTLP/JSON gives them, or ValueError (answered with 400)."""
    if not isinstance(sp, dict):
        raise ValueError("each span is an object")
    for key in ("traceId", "spanId", "parentSpanId", "name"):
        if key in sp and not isinstance(sp[key], str):
            raise ValueError(f"span {key} must be a string")
    for key in ("startTimeUnixNano", "endTimeUnixNano"):
        x = sp.get(key)
        if x is not None and (
            isinstance(x, bool) or not (isinstance(x, int) or (isinstance(x, str) and x.isdigit()))
        ):
            raise ValueError(f"span {key} must be an integer (nanoseconds)")
    if "status" in sp and not isinstance(sp["status"], dict):
        raise ValueError("span status must be an object ({code, message})")
    _check_attrs(sp.get("attributes", []), "span attributes")
    for key in ("events", "links"):
        if not isinstance(sp.get(key, []), list) or not all(isinstance(e, dict) for e in sp.get(key, [])):
            raise ValueError(f"span {key} must be a list of objects")
    for e in sp.get("events", []):
        _check_attrs(e.get("attributes", []), "event attributes")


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
        from fiden.onboard.install import install_command

        raise ValueError(
            f"OTLP/protobuf needs the opentelemetry-proto package ({install_command('otlp')}), "
            "or set the exporter to http/json"
        ) from exc
    msg = ExportTraceServiceRequest()
    msg.ParseFromString(body)
    return _hex_ids(MessageToDict(msg))


def _doc(rows: list[dict]) -> dict:
    """Buffered spans as one OTLP export request."""
    return {
        "resourceSpans": [
            {"resource": r["resource"] or {}, "scopeSpans": [{"spans": [r["span"]]}]} for r in rows
        ]
    }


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
        self._flushing = threading.Lock()
        self.written = 0
        self.bad = 0  # traces dropped because they could not be read
        self.errors: list[str] = []  # the last few, for `fiden collect` to show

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
        with self._flushing:  # one flush at a time: the flusher thread and a final forced one
            with self._lock:
                done = [
                    t
                    for t, last in self._last.items()
                    if force or (t in self._rooted and now - last >= self.grace) or now - last >= self.idle
                ]
                batches = [(t, list(self._spans.get(t, {}).values())) for t in done]
            n = 0
            for tid, rows in batches:
                try:
                    traces = from_otlp(_doc(rows), self.feedback, self.threshold)
                except Exception as exc:  # noqa: BLE001 - one malformed trace never stops the others
                    self.bad += 1
                    self.errors.append(f"trace {tid[:32]}: {type(exc).__name__}: {str(exc)[:200]}")
                    del self.errors[:-20]
                    self._drop(tid, rows)
                    continue
                try:
                    for trace in traces:
                        self.sink(trace)
                        n += 1
                except Exception as exc:  # noqa: BLE001 - the write failed: keep the trace, try again next tick
                    self.errors.append(f"writing trace {tid[:32]}: {type(exc).__name__}: {str(exc)[:200]}")
                    del self.errors[:-20]
                    if force:
                        raise
                    continue
                self._drop(tid, rows)
            self.written += n
            return n

    def _drop(self, tid: str, rows: list) -> None:
        """Forget a trace once it is written (or found unreadable): spans that arrived since stay."""
        with self._lock:
            spans = self._spans.get(tid, {})
            for r in rows:
                sid = str(r["span"].get("spanId", ""))
                if spans.get(sid) is r:
                    del spans[sid]
                    self._buffered -= 1
            if not spans:
                self._spans.pop(tid, None)
                self._last.pop(tid, None)
                self._rooted.discard(tid)

    def partial(self, tid: str) -> list[Trace]:
        """The trace `tid` as far as its spans have arrived (what `fiden ui` shows while it runs)."""
        with self._lock:
            rows = list(self._spans.get(tid, {}).values())
        return from_otlp(_doc(rows), self.feedback, self.threshold) if rows else []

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
                self.close_connection = True
                return self._reply(404, {"error": "fiden collects traces at /v1/traces"})
            refused = same_origin(self.headers, host)
            if refused:  # a web page open in the developer's browser, or DNS rebinding
                self.close_connection = True
                return self._reply(403, {"error": refused})
            kind = (self.headers.get("content-type") or "").split(";")[0].strip().lower()
            if kind not in ("application/json", "application/x-protobuf"):
                # OTLP/HTTP always says which; a browser's no-preflight text/plain POST is refused
                self.close_connection = True
                return self._reply(
                    415, {"error": "send application/json or application/x-protobuf (OTLP/HTTP)"}
                )
            try:
                body = read_body(self, max_body, required=True)
            except BodyError as exc:
                self.close_connection = True
                return self._reply(exc.status, {"error": str(exc)})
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
            try:
                collector.flush()
            except Exception as exc:  # noqa: BLE001 - the flusher must outlive any one bad tick
                print(
                    f"[fiden collect] flush failed, will retry: {type(exc).__name__}: {exc}", file=sys.stderr
                )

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
