"""`fiden ui`: a local page that shows runs as they happen, and what fiden found in them.

    fiden ui                          # http://127.0.0.1:4318/ : the page, and OTLP at /v1/traces
    FIDEN_LIVE=http://127.0.0.1:4318 python agent.py     # fiden's SDK: every span as it starts and ends

One server on 127.0.0.1 does three things:

- **Collects.** It is `fiden collect` too: any OpenTelemetry exporter can send to `/v1/traces`, and
  finished traces are added to the traces file. fiden's SDK sends live events to `/v1/live`
  (`fiden.tracing.live`): spans as they start and end, a model's streamed text as it arrives.
- **Shows runs live.** The runs list and the open run update as spans arrive (server-sent events at
  `/api/events`): nested spans, model messages, tool calls with their arguments and results, tokens,
  latency, cost and errors, searchable.
- **Shows what fiden found**, from fiden's own files: the system graph with each component's share of
  the failing runs (`fiden graph`), blame by counterfactual swap against the rerun floor (`fiden
  blame`), failure types (`fiden clusters`), gate verdicts with their intervals and per-case
  regressions (`fiden gate --out`), and the production Issues inbox (`fiden issues`).

Nothing leaves the machine: the server only listens on a loopback address, the page loads nothing
from anywhere else (no fonts, scripts or images from the web), and every value from a trace passes
the `[privacy]` filter and the hidden `redact` keys of fiden.toml before the page gets it. The
server answers only requests whose Host is a loopback name (DNS rebinding) and refuses any a page
from another origin makes, reads included. It changes two files: the traces file, only with traces
an exporter sent, and the Issues inbox that `fiden monitor` keeps (`/api/issues`), only when a
person on this page acks, resolves, ignores or reopens an issue (neither with `--read-only`).
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import threading
from collections.abc import Callable
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, unquote, urlparse

from fiden.httpd import LOOPBACK, BodyError, read_body, same_origin
from fiden.tracing.span import Trace
from fiden.ui.hub import Events, Runs
from fiden.ui.views import blame_view, clusters_view, gate_view, graph_view

STATIC = Path(__file__).with_name("static")
ASSETS = {
    "/": ("index.html", "text/html; charset=utf-8"),
    "/assets/app.js": ("app.js", "text/javascript; charset=utf-8"),
    "/assets/app.css": ("app.css", "text/css; charset=utf-8"),
    "/assets/icon.svg": ("icon.svg", "image/svg+xml"),
}
CSP = ("default-src 'none'; script-src 'self'; style-src 'self'; img-src 'self' data:; connect-src 'self'; "
       "font-src 'none'; base-uri 'none'; form-action 'none'; frame-ancestors 'none'")  # fmt: skip
MAX_BODY = 32 * 1024 * 1024
PING_S = 15.0


class Gates:
    """Gate verdicts: `fiden gate --out` directories (named, or found near the project), and the gate
    records in the work dir's history, which carry the verdict without the per-case detail."""

    def __init__(self, dirs: list[Path], workdir: Path | None, search: list[Path]):
        self.dirs, self.workdir, self.search = dirs, workdir, search

    def _found(self) -> list[Path]:
        seen: dict[Path, None] = {}
        for d in self.dirs:
            seen[d.resolve()] = None
        for root in self.search:
            for pattern in ("gate.json", "*/gate.json", "*/*/gate.json"):
                with contextlib.suppress(OSError):
                    for f in sorted(root.glob(pattern))[:200]:
                        seen[f.parent.resolve()] = None
        return [d for d in seen if (d / "gate.json").is_file()]

    @staticmethod
    def key(path: Path | str) -> str:
        return hashlib.sha256(str(path).encode()).hexdigest()[:12]

    def rows(self) -> list[dict]:
        from fiden import history

        rows: list[dict] = []
        run_ids: set[str] = set()
        for d in self._found():
            try:
                g = json.loads((d / "gate.json").read_text())
                rec = json.loads((d / "gate_run.json").read_text()) if (d / "gate_run.json").is_file() else {}
            except (OSError, ValueError):
                continue
            p = g.get("primary") or {}
            rid = rec.get("run_id")
            if rid:
                run_ids.add(rid)
            rows.append({"key": self.key(d), "source": "dir", "path": str(d), "verdict": g.get("verdict"),
                         "at": rec.get("at") or (d / "gate.json").stat().st_mtime, "change": rec.get("change") or {},
                         "project": rec.get("project"), "delta": p.get("delta"),
                         "ci": [p.get("ci_low"), p.get("ci_high")] if p else None, "groups": p.get("n"),
                         "run_id": rid})  # fmt: skip
        if self.workdir is not None:
            for rec in history.load(self.workdir, "gate"):
                if rec.get("id") in run_ids or not rec.get("verdict"):
                    continue
                rows.append({"key": "h-" + str(rec.get("id")), "source": "history", "path": None,
                             "verdict": rec.get("verdict"), "at": rec.get("at"), "change": rec.get("change") or {},
                             "project": rec.get("project"), "delta": rec.get("delta"), "ci": rec.get("ci"),
                             "groups": rec.get("groups"), "run_id": rec.get("id")})  # fmt: skip
        rows.sort(key=lambda r: -(r.get("at") or 0))
        return rows

    def detail(self, key: str, scrub) -> dict | None:
        if key.startswith("h-") and self.workdir is not None:
            from fiden import history

            for rec in history.load(self.workdir, "gate"):
                if "h-" + str(rec.get("id")) == key:
                    return {"source": "history", "verdict": rec.get("verdict"), "checks": rec.get("checks") or [],
                            "change": rec.get("change") or {}, "delta": rec.get("delta"), "ci": rec.get("ci"),
                            "groups": rec.get("groups"), "at": rec.get("at"), "project": rec.get("project"),
                            "base_mean": rec.get("base_mean"), "cand_mean": rec.get("cand_mean")}  # fmt: skip
            return None
        for d in self._found():
            if self.key(d) == key:
                return {"source": "dir", **gate_view(d, scrub)}
        return None

    def stamp(self) -> tuple:
        out = []
        for d in self._found():
            with contextlib.suppress(OSError):
                out.append((str(d), (d / "gate.json").stat().st_mtime_ns))
        if self.workdir is not None:
            with contextlib.suppress(OSError):
                out.append(("history", (self.workdir / "history.jsonl").stat().st_mtime_ns))
        return tuple(out)


class Issues:
    """The Issues inbox that `fiden monitor` keeps (`fiden.issues`): read for the page, and changed by a
    person's ack, resolve, ignore or reopen there (the only thing the page itself writes)."""

    def __init__(self, workdir: Path | None, writable: bool = True):
        self.workdir, self.writable = workdir, writable

    def _store(self):
        from fiden.issues import IssueStore

        return IssueStore(self.workdir) if self.workdir is not None else None

    def stamp(self) -> int | None:
        st = self._store()
        try:
            return st.path.stat().st_mtime_ns if st is not None else None
        except OSError:
            return None

    @staticmethod
    def _brief(iss, scrub) -> dict:
        st = iss.stats or {}
        cb, conf, det = iss.caused_by or {}, iss.confidence or {}, iss.detection or {}
        return {"id": iss.id, "kind": iss.kind, "title": scrub.text(iss.title), "severity": iss.severity,
                "status": iss.status, "verified": iss.verified, "tags": iss.all_tags, "error_class": iss.error_class,
                "first_seen": iss.first_seen, "last_seen": iss.last_seen, "trend": st.get("trend"),
                "rate": st.get("rate"), "rate_ci": st.get("rate_ci"), "runs": st.get("runs"), "events": st.get("events"),
                "users": st.get("users"), "window_days": st.get("window_days"),
                "series": [{"day": d.get("day"), "events": d.get("events"), "runs": d.get("runs"), "users": d.get("users")}
                           for d in st.get("series") or []],
                "alarm": bool(det.get("alarm")), "detection_kind": det.get("kind"),
                "caused_by": {k: cb.get(k) for k in ("state", "release", "previous", "commit", "p_adjusted", "stage")
                              if k in cb},
                "confidence": {k: conf.get(k) for k in ("state", "scope", "precision", "ci", "labels") if k in conf}}  # fmt: skip

    def rows(self, scrub) -> dict:
        from fiden.issues import IssueStoreError

        st = self._store()
        if st is None:
            return {"available": False, "issues": [], "writable": False}
        try:
            s = st.load()
        except IssueStoreError as exc:
            return {"available": False, "error": str(exc), "issues": [], "writable": False}
        return {"available": st.exists(), "issues": [self._brief(i, scrub) for i in s.ordered()],
                "updated_at": s.updated_at, "source": s.source, "writable": self.writable, "path": str(st.path)}  # fmt: skip

    def detail(self, ref: str, scrub) -> dict | None:
        st = self._store()
        if st is None:
            return None
        try:
            iss = st.load().find(ref)
        except KeyError:
            return None
        d = iss.to_dict()
        d["title"], d["description"] = scrub.text(d["title"]), scrub.text(d["description"])
        d["examples"] = [{**e, "detail": scrub.text(e.get("detail")), "input": scrub.text(e.get("input"))}
                         for e in d.get("examples") or []]  # fmt: skip
        for h in d.get("history") or []:
            h["note"] = scrub.text(h.get("note"))
        return {**d, "brief": self._brief(iss, scrub), "writable": self.writable}

    def act(self, ref: str, body: dict, by: str) -> dict:
        """A person's change from the page: {"action": ack|resolve|ignore|reopen, "note", "tags", "untag"}."""
        st = self._store()
        if st is None or not self.writable:
            raise PermissionError("this fiden ui does not change the inbox (--read-only)")
        action = body.get("action") or None
        note, tags, untag = body.get("note") or "", body.get("tags") or [], body.get("untag") or []
        if not (isinstance(note, str) and isinstance(tags, list) and isinstance(untag, list)
                and all(isinstance(t, str) for t in [*tags, *untag])):  # fmt: skip
            raise ValueError("send {action, note, tags, untag}: a note is text, tags are lists of text")
        if action is not None and not isinstance(action, str):
            raise ValueError("action is ack, resolve, ignore or reopen")
        if not (action or note or tags or untag):
            raise ValueError("nothing to change")
        return st.act(ref, action, by, note[:500], tags=tags[:20], untag=untag[:20]).to_dict()


class App:
    """What the page reads: runs (the hub), and the analyses computed from the stored ones."""

    def __init__(self, runs: Runs, events: Events, *, blame: Path | None = None, gates: Gates | None = None,
                 errors: Any = None, collector: Any = None, info: dict | None = None,
                 issues: Issues | None = None, by: str = "ui"):  # fmt: skip
        self.runs, self.events = runs, events
        self.issues, self.by = issues or Issues(None), by
        self.blame_path, self.gates = blame, gates or Gates([], None, [])
        self.errors, self.collector = errors, collector
        self.info = info or {}
        self._cache: dict[str, tuple[Any, Any]] = {}
        self._cache_lock = threading.RLock()  # a view built from another view takes it again
        self._stamps: tuple | None = None

    def _blame_stamp(self) -> int | None:
        try:
            return self.blame_path.stat().st_mtime_ns if self.blame_path else None
        except OSError:
            return None

    def _blame(self):
        if self._blame_stamp() is None:
            return None
        from fiden.blame import Blame

        try:
            return Blame.load(self.blame_path)  # type: ignore[arg-type]
        except (OSError, ValueError, KeyError, TypeError):
            return None

    def _cached(self, name: str, build: Callable[[], Any]) -> Any:
        key = (self.runs.version, self._blame_stamp())
        with self._cache_lock:  # one build at a time: a second page waits for the first's result
            hit = self._cache.get(name)
            if hit is not None and hit[0] == key:
                return hit[1]
            value = build()
            self._cache[name] = (key, value)
            return value

    def _traces(self) -> list[Trace]:
        return self._cached("traces", self.runs.all_stored)

    def _clusters(self) -> list:
        from fiden.cluster import cluster_failures

        return self._cached("clusters", lambda: cluster_failures(self._traces(), blame=self._blame(),
                                                                 errors=self.errors))  # fmt: skip

    def graph(self) -> dict:
        def build() -> dict:
            traces = self._traces()
            if not traces:
                return {"nodes": [], "edges": [], "runs": 0, "failed": 0, "scored": 0}
            d = graph_view(traces, self._blame(), self._clusters())
            scrub = self.runs.privacy.scrubber()
            for n in d["nodes"]:
                for c in n.get("clusters") or []:
                    c["label"] = scrub.text(c.get("label"))
                    c["title"] = scrub.text(c.get("title"))
            d["blame"] = self.blame_path is not None and self._blame_stamp() is not None
            return d

        return self._cached("graph", build)

    def failures(self) -> dict:
        return self._cached("failures", lambda: clusters_view(self._traces(), self._clusters(),
                                                              self.runs.privacy.scrubber()))  # fmt: skip

    def blame(self) -> dict:
        b = self._blame()
        if b is None:
            return {"available": False, "path": str(self.blame_path) if self.blame_path else None}
        return self._cached("blame", lambda: blame_view(b, self._traces(), self.blame_path))  # type: ignore[arg-type]

    def watch(self) -> None:
        """Tell open pages when a blame file, a gate or the issues inbox appeared or changed."""
        stamps = (self._blame_stamp(), self.gates.stamp(), self.issues.stamp())
        if self._stamps is not None and stamps != self._stamps:
            self.events.publish("analysis", {"version": self.runs.version})
        self._stamps = stamps


def _handler(app: App, host: str) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        server_version = "fiden-ui"
        protocol_version = "HTTP/1.1"

        def log_message(self, *args):  # quiet: the terminal says what arrived, not every request
            pass

        def _send(self, status: int, body: Any, ctype: str = "application/json; charset=utf-8",
                  cache: str = "no-store") -> None:  # fmt: skip
            data = body if isinstance(body, bytes) else json.dumps(body, default=str).encode()
            self.send_response(status)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", cache)
            self._security_headers()
            self.end_headers()
            if self.command != "HEAD":
                self.wfile.write(data)

        def _security_headers(self) -> None:
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Referrer-Policy", "no-referrer")
            self.send_header("Cross-Origin-Resource-Policy", "same-origin")
            self.send_header("Cross-Origin-Opener-Policy", "same-origin")
            self.send_header("X-Frame-Options", "DENY")
            self.send_header("Content-Security-Policy", CSP)

        def _refused(self) -> bool:
            """A request from a page on another origin, a Host that is not this machine (DNS rebinding),
            or (reads) a browser saying it came from another site."""
            why = same_origin(self.headers, host)
            site = (self.headers.get("Sec-Fetch-Site") or "").lower()
            if why is None and site == "cross-site" and not self._opening_the_page():
                why = "a request from another site"
            if why is not None:
                self.close_connection = True
                self._send(403, {"error": why})
                return True
            return False

        def _opening_the_page(self) -> bool:
            """A link to the page clicked on another site (Slack, a PR, the docs): a top-level
            navigation to the page itself, which is let through. The other site can't read what it
            gets back, the page can't be framed (X-Frame-Options, frame-ancestors), and everything the
            page then fetches is same-origin; data routes and embedded loads stay refused."""
            mode = (self.headers.get("Sec-Fetch-Mode") or "").lower()
            dest = (self.headers.get("Sec-Fetch-Dest") or "").lower()
            return (self.command in ("GET", "HEAD") and mode == "navigate" and dest == "document"
                    and urlparse(self.path).path == "/")  # fmt: skip

        # -- reads -----------------------------------------------------------------------------------
        def do_HEAD(self):  # noqa: N802
            self.do_GET()

        def do_GET(self):  # noqa: N802
            if self._refused():
                return
            url = urlparse(self.path)
            path, q = url.path, {k: v[0] for k, v in parse_qs(url.query).items()}
            try:
                if path in ASSETS:
                    name, ctype = ASSETS[path]
                    return self._send(200, (STATIC / name).read_bytes(), ctype, "no-cache")
                if path == "/api/events":
                    return self._stream()
                if path == "/api/info":
                    return self._send(200, {**app.info, "event": app.events.last,
                                            "privacy": app.runs.privacy.describe()})  # fmt: skip
                if path == "/api/runs":
                    limit = max(1, min(5000, int(q.get("limit") or 500)))
                    return self._send(200, app.runs.rows(q.get("q", ""), q.get("status", ""), limit))
                if path.startswith("/api/runs/"):
                    d = app.runs.detail(unquote(path[len("/api/runs/") :]))
                    return self._send(200, d) if d else self._send(404, {"error": "no such run"})
                if path == "/api/graph":
                    return self._send(200, app.graph())
                if path == "/api/failures":
                    return self._send(200, app.failures())
                if path == "/api/blame":
                    return self._send(200, app.blame())
                if path == "/api/gates":
                    return self._send(200, {"gates": app.gates.rows()})
                if path.startswith("/api/gates/"):
                    d = app.gates.detail(unquote(path[len("/api/gates/") :]), app.runs.privacy.scrubber())
                    return self._send(200, d) if d else self._send(404, {"error": "no such gate"})
                if path == "/api/issues":
                    return self._send(200, app.issues.rows(app.runs.privacy.scrubber()))
                if path.startswith("/api/issues/"):
                    d = app.issues.detail(unquote(path[len("/api/issues/") :]), app.runs.privacy.scrubber())
                    return self._send(200, d) if d else self._send(404, {"error": "no such issue"})
                if path == "/health":
                    return self._send(200, {"ok": True})
                return self._send(404, {"error": "not found"})
            except (BrokenPipeError, ConnectionResetError):
                self.close_connection = True
            except ValueError as exc:
                return self._send(400, {"error": str(exc)})
            except Exception as exc:  # noqa: BLE001 - one bad file never takes the page down
                return self._send(500, {"error": f"{type(exc).__name__}: {exc}"})

        def _stream(self) -> None:
            last = self.headers.get("Last-Event-ID")
            after = int(last) if last and last.isdigit() else None
            q, missed = app.events.subscribe(after)
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Connection", "keep-alive")
            self.send_header("X-Accel-Buffering", "no")
            self._security_headers()
            self.end_headers()
            self.close_connection = True
            try:
                self.wfile.write(f"retry: 1500\nid: {app.events.last}\nevent: hello\ndata: {{}}\n\n".encode()
                                 if after is None else b"retry: 1500\n\n")  # fmt: skip
                for frame in missed:
                    self.wfile.write(frame.encode())
                self.wfile.flush()
                while not stopping.is_set():
                    try:
                        frame = q.get(timeout=PING_S)
                    except Exception:  # noqa: BLE001 - queue.Empty: a comment keeps proxies and the browser connected
                        self.wfile.write(b": ping\n\n")
                        self.wfile.flush()
                        continue
                    if frame is None:  # the page fell behind, or the server is stopping
                        return
                    self.wfile.write(frame.encode())
                    self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError, OSError):
                pass
            finally:
                app.events.unsubscribe(q)

        # -- writes: an exporter's spans, the SDK's live events ------------------------------------
        def do_POST(self):  # noqa: N802
            if self._refused():
                return
            path = urlparse(self.path).path.rstrip("/")
            if path.startswith("/api/issues/"):
                return self._issue(unquote(path[len("/api/issues/") :]))
            if path not in ("/v1/traces", "/v1/live"):
                self.close_connection = True
                return self._send(
                    404, {"error": "fiden ui takes OTLP at /v1/traces and live events at /v1/live"}
                )
            kind = (self.headers.get("content-type") or "").split(";")[0].strip().lower()
            allowed = (
                ("application/json", "application/x-protobuf")
                if path == "/v1/traces"
                else ("application/json",)
            )
            if kind not in allowed:  # a browser's no-preflight form or text/plain POST is refused
                self.close_connection = True
                return self._send(415, {"error": f"send {' or '.join(allowed)}"})
            try:
                body = read_body(self, MAX_BODY, required=True)
            except BodyError as exc:
                self.close_connection = True
                return self._send(exc.status, {"error": str(exc)})
            if path == "/v1/live":
                return self._live(body)
            return self._otlp(body, kind)

        def _issue(self, ref: str) -> None:
            """A person's change to an issue, from this page only: a JSON body (so another site's page
            would need a preflight, which is refused) sent with this page's Origin."""
            site = (self.headers.get("Sec-Fetch-Site") or "same-origin").lower()
            if self.headers.get("Origin") is None or site != "same-origin":
                self.close_connection = True
                return self._send(403, {"error": "issues change from the fiden ui page only"})
            if (self.headers.get("content-type") or "").split(";")[0].strip().lower() != "application/json":
                self.close_connection = True
                return self._send(415, {"error": "send application/json"})
            try:
                body = read_body(self, 64 * 1024, required=True)
                doc = json.loads(body or b"{}")
                if not isinstance(doc, dict):
                    raise ValueError("send a JSON object")
                return self._send(200, {"issue": app.issues.act(ref, doc, app.by)})
            except BodyError as exc:
                self.close_connection = True
                return self._send(exc.status, {"error": str(exc)})
            except PermissionError as exc:
                return self._send(403, {"error": str(exc)})
            except KeyError as exc:
                return self._send(404, {"error": str(exc.args[0]) if exc.args else "no such issue"})
            except ValueError as exc:
                return self._send(400, {"error": str(exc)})
            except Exception as exc:  # noqa: BLE001 - the inbox file could not be changed
                return self._send(500, {"error": f"{type(exc).__name__}: {exc}"})

        def _live(self, body: bytes) -> None:
            try:
                doc = json.loads(body or b"{}")
            except ValueError as exc:
                return self._send(400, {"error": f"bad JSON: {exc}"})
            events = doc.get("events") if isinstance(doc, dict) else None
            if not isinstance(events, list):
                return self._send(400, {"error": 'send {"events": [...]}'})
            return self._send(200, {"accepted": app.runs.ingest(events)})

        def _otlp(self, body: bytes, kind: str) -> None:
            from fiden.tracing.collector import _gunzip, parse_protobuf, validate

            c = app.collector
            if c is None:
                return self._send(503, {"error": "this fiden ui does not collect traces"})
            try:
                if self.headers.get("content-encoding") == "gzip":
                    body = _gunzip(body, MAX_BODY)
                doc = (
                    parse_protobuf(body)
                    if kind == "application/x-protobuf"
                    else validate(json.loads(body or b"{}"))
                )
            except OverflowError:
                return self._send(413, {"error": f"body over {MAX_BODY} bytes once decompressed"})
            except ValueError as exc:
                missing = "opentelemetry-proto" in str(exc)
                return self._send(415 if missing else 400, {"error": str(exc)})
            except Exception as exc:  # noqa: BLE001 - a malformed protobuf is a client error
                return self._send(400, {"error": f"bad OTLP body: {type(exc).__name__}"})
            accepted = c.add(doc)
            tids = {str(s.get("traceId", "")) for rs in doc.get("resourceSpans") or []
                    for ss in rs.get("scopeSpans") or [] for s in ss.get("spans") or []}  # fmt: skip
            for tid in tids:
                with contextlib.suppress(Exception):  # a trace that can't be read yet shows when it can
                    app.runs.ingest_partial(c.partial(tid))
            spans = sum(len(ss.get("spans") or []) for rs in doc.get("resourceSpans") or []
                        for ss in rs.get("scopeSpans") or [])  # fmt: skip
            if accepted < spans:
                return self._send(200, {"partialSuccess": {"rejectedSpans": str(spans - accepted),
                                                           "errorMessage": "collector buffer full"}})  # fmt: skip
            return self._send(200, {"partialSuccess": {}})

        def do_OPTIONS(self):  # noqa: N802 - no cross-origin request is ever allowed
            self.close_connection = True
            self._send(403, {"error": "fiden ui answers only its own page"})

        do_PUT = do_DELETE = do_PATCH = do_OPTIONS  # noqa: N815

    stopping = threading.Event()
    Handler.stopping = stopping  # type: ignore[attr-defined]
    return Handler


class Server(ThreadingHTTPServer):
    daemon_threads = True  # an open page's event stream must not keep the process alive
    block_on_close = False


def make_server(app: App, host: str = "127.0.0.1", port: int = 4318) -> Server:
    """The `fiden ui` server on `host` (a loopback address only; port 0 picks a free one)."""
    if host not in LOOPBACK:
        raise ValueError(
            f"fiden ui shows your traces: it listens on this machine only (127.0.0.1), not {host}"
        )
    handler = _handler(app, host)
    server = Server((host, port), handler)
    server.stopping = handler.stopping  # type: ignore[attr-defined]
    return server


def run(server: Server, app: App, *, stop: threading.Event | None = None, poll: float = 0.5,
        on_ready: Callable[[str], None] | None = None) -> None:  # fmt: skip
    """Serve until `stop` is set (or Ctrl-C): follow the traces file, flush finished OTLP traces."""
    stop = stop or threading.Event()

    def background() -> None:
        while not stop.wait(poll):
            try:
                app.runs.refresh()
                if app.collector is not None:
                    app.collector.flush()
                app.watch()
                app.runs.stalled()
            except Exception as exc:  # noqa: BLE001 - the loop must outlive any one bad tick
                import sys

                print(f"[fiden ui] {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)

    app.runs.refresh()
    app.watch()
    threading.Thread(target=background, name="fiden-ui-follow", daemon=True).start()
    threading.Thread(target=server.serve_forever, name="fiden-ui-http", daemon=True).start()
    if on_ready is not None:
        h = str(server.server_address[0])
        on_ready(f"http://{f'[{h}]' if ':' in h else h}:{server.server_address[1]}/")
    try:
        while not stop.wait(0.1):
            pass
    except KeyboardInterrupt:
        pass
    finally:
        server.stopping.set()  # type: ignore[attr-defined]
        app.events.close()
        server.shutdown()
        server.server_close()
        if app.collector is not None:
            app.collector.flush(force=True)
