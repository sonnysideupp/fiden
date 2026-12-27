"""`fiden review`: a local web page for the people side of fiden.

- Tests: confirm, edit or reject drafted expected outcomes (ground truth), with the trace they came
  from shown as evidence. Low-confidence drafts and drafts whose verify check failed come first. Each
  review is timed.
- Labels: pass/fail labels on judged outputs, blind to the judge's verdict (it is never sent to the
  page), for checking the LLM judge.
- Dashboard: scores and gate verdicts over time, open failure types, how much ground truth exists
  and what it cost, and how far the judge agrees with people.

By default it is a small stdlib HTTP server bound to 127.0.0.1 for one person. Writes need a
per-session token embedded in the page, and requests must name this host, so other sites open in the
browser cannot post to it.

For a team (`--host 0.0.0.0`, or `--team` behind a proxy) everyone signs in with their own access
key (`fiden reviewers add NAME`; only a hash is stored). Every decision is recorded under the
signed-in name, whatever the page sends, and a decision on a test someone else changed since it was
opened is refused (409) instead of silently overruling them."""

from __future__ import annotations

import contextlib
import hashlib
import json
import re
import secrets
import threading
import time
from collections.abc import Callable
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

from fiden import history
from fiden.groundtruth import KEYS, ExpectationStore, ReviewConflict, redact, review_stats
from fiden.judge import Label, LabelStore, calibrate, judge_vs_labels, sample_for_labeling
from fiden.settings import Settings
from fiden.tracing.codec import plain
from fiden.tracing.span import Trace

APP = Path(__file__).with_name("app.html")
LOGIN = Path(__file__).with_name("login.html")
COOKIE = "fiden_session"
_NAME = re.compile(r"^[\w .@+-]{1,64}$")


class Reviewers:
    """Who may sign in to a shared review server. Only a SHA-256 of each access key is stored."""

    def __init__(self, path: str | Path):
        self.path = Path(path)

    def load(self) -> dict[str, dict]:
        return json.loads(self.path.read_text()) if self.path.exists() else {}

    def _save(self, users: dict) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.touch(mode=0o600)
        tmp.write_text(json.dumps(users, indent=2))
        tmp.replace(self.path)

    def add(self, name: str) -> str:
        """A new access key for `name` (replacing any old one); shown once, never stored."""
        name = name.strip()
        if not _NAME.match(name):
            raise ValueError("a reviewer name is 1-64 letters, digits, spaces or . @ + - _")
        key = "fdn_" + secrets.token_urlsafe(32)
        users = self.load()
        users[name] = {"key_sha256": hashlib.sha256(key.encode()).hexdigest(), "added": time.time()}
        self._save(users)
        return key

    def remove(self, name: str) -> bool:
        users = self.load()
        if users.pop(name, None) is None:
            return False
        self._save(users)
        return True

    def check(self, key: str) -> str | None:
        digest = hashlib.sha256(key.strip().encode()).hexdigest()
        found = None
        for name, rec in self.load().items():  # no early exit: same time for every key
            if secrets.compare_digest(rec.get("key_sha256", ""), digest):
                found = name
        return found


class Sessions:
    """Signed-in browsers: session id -> (name, write token, expiry)."""

    TTL = 12 * 3600

    def __init__(self):
        self._s: dict[str, tuple[str, str, float]] = {}
        self._lock = threading.Lock()

    def new(self, name: str) -> str:
        sid = secrets.token_urlsafe(32)
        with self._lock:
            now = time.time()
            self._s = {k: v for k, v in self._s.items() if v[2] > now}
            self._s[sid] = (name, secrets.token_urlsafe(24), now + self.TTL)
        return sid

    def get(self, sid: str) -> tuple[str, str] | None:
        with self._lock:
            v = self._s.get(sid)
        if v is None or v[2] < time.time():
            return None
        return v[0], v[1]

    def drop(self, sid: str) -> None:
        with self._lock:
            self._s.pop(sid, None)


_ID = re.compile(r'^\{"trace_id": "([^"]+)"')


class TraceIndex:
    """Trace lookup by id in a JSONL store without loading it: an offset index, rebuilt when the
    file changes. Loading every trace (for label sampling) is done once per file version."""

    def __init__(self, path: Path | None):
        self.path = path
        self._lock = threading.Lock()
        self._stamp: tuple | None = None
        self._offsets: dict[str, int] = {}
        self._all: list[Trace] | None = None

    def _fresh(self) -> None:
        if self.path is None or not self.path.exists():
            self._offsets, self._all, self._stamp = {}, [], None
            return
        st = self.path.stat()
        stamp = (st.st_size, st.st_mtime_ns)
        if stamp == self._stamp:
            return
        offsets: dict[str, int] = {}
        with self.path.open("rb") as f:
            pos = 0
            for line in f:
                m = _ID.match(line[:120].decode("utf-8", "replace"))
                if m:
                    offsets[m.group(1)] = pos
                elif line.strip():
                    with contextlib.suppress(json.JSONDecodeError, KeyError):
                        offsets[json.loads(line)["trace_id"]] = pos
                pos += len(line)
        self._offsets, self._all, self._stamp = offsets, None, stamp

    def get(self, trace_id: str | None) -> Trace | None:
        if not trace_id:
            return None
        with self._lock:
            self._fresh()
            pos = self._offsets.get(trace_id)
            if pos is None:
                return None
            with self.path.open("rb") as f:  # type: ignore[union-attr]
                f.seek(pos)
                return Trace.from_dict(json.loads(f.readline()))

    def all(self) -> list[Trace]:
        with self._lock:
            self._fresh()
            if self._all is None:
                self._all = []
                if self.path is not None and self.path.exists():
                    from fiden.tracing.store import TraceStore

                    self._all = TraceStore(self.path).load()
            return self._all


def _short(value: Any, n: int = 4000) -> Any:
    text = value if isinstance(value, str) else json.dumps(value, indent=2, default=str)
    if len(text) <= n:
        return value
    return text[:n] + f" … [{len(text) - n} more characters]"


def _clip(text: str, n: int) -> str:
    """At most n characters, cut at a word boundary when one is near."""
    if len(text) <= n:
        return text
    cut = text[: n - 1]
    space = cut.rfind(" ")
    if space >= n * 0.6:
        cut = cut[:space]
    return cut.rstrip(" ,;:.") + "…"


def _preview(value: Any, n: int = 140) -> str:
    """One line of a span's output for the collapsed row: the message text if there is one."""
    if isinstance(value, dict):
        for key in ("content", "text", "answer", "message", "result"):
            if isinstance(value.get(key), str) and value[key].strip():
                value = value[key]
                break
        else:
            if value.get("tool_calls"):
                value = "calls " + ", ".join(str(c.get("name")) for c in value["tool_calls"])
    text = value if isinstance(value, str) else json.dumps(value, default=str)
    text = " ".join(text.split())
    return _clip(text, n)


def trace_view(t: Trace, redact_keys: tuple[str, ...] = ()) -> dict:
    """A trace as the page shows it: the run, then each span as a row of a tree."""
    depth: dict[str, int] = {}
    spans = []
    for s in t.spans:
        d = depth[s.span_id] = depth.get(s.parent_id, -1) + 1 if s.parent_id else 0
        out = redact(plain(s.output), redact_keys) if s.kind in ("agent", "component") else plain(s.output)
        spans.append(
            {
                "id": s.span_id,
                "depth": d,
                "kind": s.kind,
                "name": s.name,
                "inputs": _short(plain(s.inputs)),
                "output": _short(out),
                "error": s.error,
                "preview": _preview(out) if not s.error else "",
                "ms": round(s.duration_s * 1000),
                "replay": s.replay,
            }
        )
    return {
        "trace_id": t.trace_id,
        "case_id": t.case_id,
        "inputs": _short(plain(t.inputs)),
        "output": _short(redact(plain(t.output), redact_keys), 12000),
        "error": t.error,
        "spans": spans,
        "state": {
            k: {kk: v.get(kk) for kk in ("changes", "n_changes", "restored", "error")}
            for k, v in (t.meta.get("state") or {}).items()
        },
    }


_TEXT_KEYS = (
    "intent",
    "question",
    "query",
    "q",
    "message",
    "input",
    "request",
    "prompt",
    "text",
    "task",
    "instruction",
)


def _title(inputs: Any, trace: Trace | None = None, n: int = 120) -> str:
    """A line a person can recognise a case by: the request text if the inputs carry one, otherwise the
    first thing said in the run (for a simulated-user benchmark, the user's opening message)."""
    text = None
    if isinstance(inputs, str):
        text = inputs
    elif isinstance(inputs, dict):
        text = next(
            (inputs[k] for k in _TEXT_KEYS if isinstance(inputs.get(k), str) and inputs[k].strip()), None
        )
    if text is None and trace is not None:
        for s in trace.spans:
            if s.kind in ("llm", "tool", "retriever") and not s.error:
                text = _preview(plain(s.output), n)
                if text:
                    break
    if not text:
        text = json.dumps(plain(inputs), default=str)
    text = " ".join(str(text).split())
    return _clip(text, n)


def _source(e) -> str:
    """Where a draft came from: a trace, a known intent (spec), or a generated scenario."""
    kind = (e.drafted_by or "").split(":", 1)[0]
    return kind if kind in ("spec", "scenario") else "trace"


def _priority(e) -> tuple:
    verify_failed = bool(e.verify) and not e.verify.get("ok", True)
    conf = e.confidence if e.confidence is not None else 0.5
    return (not verify_failed, conf, e.at)


class App:
    """The page's data and actions, independent of HTTP (tested directly)."""

    LOW_CONFIDENCE = 0.85  # tau-bench retail: 88% of drafts at or above were exact, 60% below

    def __init__(
        self, settings: Settings, extra_keys: list[str] | None = None, project_name: str | None = None
    ):
        self.s = settings
        self.tests = ExpectationStore(settings.tests)
        self.labels = LabelStore(settings.labels)
        self.traces = TraceIndex(settings.traces)
        self.extra_keys = list(extra_keys or [])
        self.project_name = project_name or (settings.project or settings.root.name)

    # -- tests ---------------------------------------------------------------------------------------
    def test_queue(self, status: str = "draft") -> list[dict]:
        items = sorted(self.tests.with_status(status), key=_priority)
        return [
            {
                "id": e.id,
                "title": _title(e.inputs, self.traces.get(e.source_trace) if e.source_trace else None),
                "request": _short(e.inputs, 300),
                "confidence": e.confidence,
                "low_confidence": e.confidence is not None and e.confidence < self.LOW_CONFIDENCE,
                "verify_ok": None if not e.verify else bool(e.verify.get("ok")),
                "status": e.status,
                "edited": e.edited,
                "case_id": e.case_id,
                "source": _source(e),
            }
            for e in items
        ]

    def test_detail(self, eid: str) -> dict | None:
        e = self.tests.get(eid)
        if e is None:
            return None
        t = self.traces.get(e.source_trace) if e.source_trace else None
        return {
            "expectation": e.to_dict(),
            "source": _source(e),
            "low_confidence": e.confidence is not None and e.confidence < self.LOW_CONFIDENCE,
            "trace": trace_view(t, self.s.redact) if t is not None else None,
            "keys": [*KEYS, *self.extra_keys],
        }

    def review_test(self, eid: str, body: dict) -> dict:
        seen = body.get("seen_at")
        e = self.tests.review(
            eid,
            str(body.get("action")),
            by=str(body.get("by") or self.s.review_by),
            expected=body.get("expected"),
            review_s=float(body["review_s"]) if body.get("review_s") is not None else None,
            note=str(body.get("note") or ""),
            extra_keys=self.extra_keys,
            seen_at=float(seen) if seen is not None else None,
        )
        return e.to_dict()

    # -- labels --------------------------------------------------------------------------------------
    def label_queue(self, n: int = 20, seed: int = 0) -> list[dict]:
        todo = sample_for_labeling(self.traces.all(), n, seed, self.labels.load())
        # never the judge's verdict or reasoning: labels must be blind to it
        return [
            {
                "trace_id": t.trace_id,
                "case_id": t.case_id,
                "title": _title(t.inputs, t),
                "input": _short(plain(t.inputs), 6000),
                "output": _short(redact(plain(t.output), self.s.redact), 12000),
            }
            for t in todo
        ]

    def add_label(self, body: dict) -> dict:
        t = self.traces.get(str(body.get("trace_id")))
        if t is None:
            raise KeyError(body.get("trace_id"))
        if not isinstance(body.get("passed"), bool):
            raise ValueError("passed must be true or false")
        lab = Label(
            t.case_id or t.trace_id,
            t.output,
            body["passed"],
            by=str(body.get("by") or self.s.review_by),
            note=str(body.get("note") or ""),
        )
        self.labels.add(lab)
        return {"key": lab.key}

    # -- dashboard -----------------------------------------------------------------------------------
    def dashboard(self, by: str | None = None, team: bool = False) -> dict:
        runs = history.load(self.s.workdir)
        labels = {k: v for k, v in self.labels.load().items() if v.sampled == "random"}
        judge = None
        if labels:
            judged = [t for t in self.traces.all() if t.outcome.get("passed") is not None]
            pairs = judge_vs_labels(judged, labels)
            if pairs:
                c = calibrate(pairs)
                judge = {
                    "n": c.n,
                    "agreement": c.agreement,
                    "agreement_ci": c.agreement_ci,
                    "kappa": c.kappa,
                    "false_pass_rate": c.false_pass_rate,
                    "false_fail_rate": c.false_fail_rate,
                }
        latest_eval = next((r for r in reversed(runs) if r["kind"] == "eval"), None)
        return {
            "project": self.project_name,
            "by": by or self.s.review_by,
            "team": team,
            "settings_file": str(self.s.path) if self.s.path else None,
            "groundtruth": review_stats(self.tests),
            "labels": {"total": len(self.labels.load()), "random": len(labels)},
            "judge": judge,
            "runs": runs[-200:],
            "failure_types": (latest_eval or {}).get("failure_types", []),
            "latest_eval_at": (latest_eval or {}).get("at"),
            "repeated": bool((latest_eval or {}).get("repeat_failures")),
            "flaky": (latest_eval or {}).get("flaky") or [],
        }


# -- HTTP --------------------------------------------------------------------------------------------
class _Handler(BaseHTTPRequestHandler):
    app: App
    token: str
    host_ok: Callable[[str], bool]
    reviewers: Reviewers | None = None  # set: team mode, everyone signs in
    sessions: Sessions | None = None
    secure_cookie: bool = False
    server_version = "fiden-review"
    user: tuple[str, str] | None = None  # (name, write token) of this request's signed-in reviewer

    def log_message(self, fmt, *args):  # quiet: the terminal is for the person reviewing
        pass

    def _send(
        self, status: int, body: Any, ctype: str = "application/json", headers: dict | None = None
    ) -> None:
        data = body if isinstance(body, bytes) else json.dumps(body, default=str).encode()
        self.send_response(status)
        for k, v in (headers or {}).items():
            self.send_header(k, v)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header(
            "Content-Security-Policy",
            "default-src 'self'; style-src 'self' 'unsafe-inline'; script-src 'self' 'unsafe-inline'; frame-ancestors 'none'",
        )
        self.end_headers()
        self.wfile.write(data)

    def _guard(self) -> bool:
        if not self.host_ok(self.headers.get("Host", "")):
            self._send(HTTPStatus.FORBIDDEN, {"error": "wrong host"})
            return False
        return True

    # -- team mode ---------------------------------------------------------------------------------
    def _sid(self) -> str:
        # Not SimpleCookie: it drops the whole header when any cookie is malformed, and cookies are not
        # per port, so other apps on localhost (raw JSON in a cookie is common) would sign everyone out.
        for part in self.headers.get("Cookie", "").split(";"):
            name, _, value = part.strip().partition("=")
            if name == COOKIE:
                return value.strip().strip('"')
        return ""

    def _signed_in(self) -> tuple[str, str] | None:
        if self.sessions is None or self.reviewers is None:
            return None
        sid = self._sid()
        got = self.sessions.get(sid) if sid else None
        if got is not None and got[0] not in self.reviewers.load():  # removed: access ends now
            self.sessions.drop(sid)
            return None
        return got

    def _cookie(self, value: str, max_age: int) -> str:
        https = self.secure_cookie or self.headers.get("X-Forwarded-Proto", "") == "https"
        return f"{COOKIE}={value}; Path=/; HttpOnly; SameSite=Strict; Max-Age={max_age}" + (
            "; Secure" if https else ""
        )

    def _login_page(self, status: int = 200, error: str = "") -> None:
        page = LOGIN.read_text().replace("__PROJECT__", _html(self.app.project_name))
        page = page.replace("__ERROR__", f'<p class="err" role="alert">{_html(error)}</p>' if error else "")
        self._send(status, page.encode(), "text/html; charset=utf-8")

    def _login(self) -> None:
        n = min(int(self.headers.get("Content-Length") or 0), 4096)
        raw = self.rfile.read(n).decode(errors="replace")
        key = (parse_qs(raw).get("key") or [""])[0]
        name = self.reviewers.check(key) if key and self.reviewers else None
        if name is None:
            time.sleep(0.5)  # keys are 256-bit; this only keeps a typo loop from hammering the file
            return self._login_page(
                401, "That access key is not valid. Ask whoever runs fiden review for yours."
            )
        sid = self.sessions.new(name)  # type: ignore[union-attr]
        self._send(303, b"", "text/plain", {"Location": "/", "Set-Cookie": self._cookie(sid, Sessions.TTL)})

    def do_GET(self):  # noqa: N802
        if not self._guard():
            return
        url = urlparse(self.path)
        q = {k: v[0] for k, v in parse_qs(url.query).items()}
        team = self.reviewers is not None
        if team:
            self.user = self._signed_in()
            if url.path == "/login":
                return self._login_page()
            if self.user is None:
                if url.path.startswith("/api/"):
                    return self._send(401, {"error": "signed out: reload the page to sign in"})
                return self._send(303, b"", "text/plain", {"Location": "/login"})
        try:
            if url.path == "/":
                token = self.user[1] if self.user else self.token
                page = APP.read_text().replace("__FIDEN_TOKEN__", token)
                return self._send(200, page.encode(), "text/html; charset=utf-8")
            if url.path == "/api/tests":
                return self._send(200, self.app.test_queue(q.get("status", "draft")))
            if url.path.startswith("/api/tests/"):
                d = self.app.test_detail(url.path.rsplit("/", 1)[1])
                return self._send(200, d) if d else self._send(404, {"error": "no such test"})
            if url.path == "/api/labels":
                return self._send(200, self.app.label_queue(int(q.get("n", 20)), int(q.get("seed", 0))))
            if url.path == "/api/dashboard":
                return self._send(200, self.app.dashboard(self.user[0] if self.user else None, team))
            return self._send(404, {"error": "not found"})
        except Exception as exc:
            return self._send(500, {"error": f"{type(exc).__name__}: {exc}"})

    def do_POST(self):  # noqa: N802
        if not self._guard():
            return
        url = urlparse(self.path)
        token = self.token
        if self.reviewers is not None:
            if url.path == "/login":
                return self._login()
            self.user = self._signed_in()
            if self.user is None:
                return self._send(401, {"error": "signed out: reload the page to sign in"})
            token = self.user[1]
        if not secrets.compare_digest(self.headers.get("X-Fiden-Token", ""), token):
            return self._send(HTTPStatus.FORBIDDEN, {"error": "missing or wrong token"})
        if url.path == "/logout" and self.user is not None:
            self.sessions.drop(self._sid())  # type: ignore[union-attr]
            return self._send(200, {"ok": True}, headers={"Set-Cookie": self._cookie("", 0)})
        try:
            n = int(self.headers.get("Content-Length") or 0)
            if n > 4 * 1024 * 1024:
                return self._send(413, {"error": "request too large"})
            body = json.loads(self.rfile.read(n) or b"{}")
            if not isinstance(body, dict):
                raise ValueError("send a JSON object")
            if self.user is not None:
                body["by"] = self.user[0]  # a decision is always the signed-in reviewer's
            if url.path.startswith("/api/tests/"):
                return self._send(200, self.app.review_test(url.path.rsplit("/", 1)[1], body))
            if url.path == "/api/labels":
                return self._send(200, self.app.add_label(body))
            return self._send(404, {"error": "not found"})
        except ReviewConflict as exc:
            return self._send(409, {"error": str(exc)})
        except KeyError as exc:
            return self._send(404, {"error": f"not found: {exc}"})
        except (ValueError, TypeError, json.JSONDecodeError) as exc:
            return self._send(400, {"error": str(exc)})


def _html(text: str) -> str:
    return str(text).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;").replace('"', "&quot;")


LOOPBACK = {"127.0.0.1", "localhost", "::1"}


def make_server(
    app: App,
    port: int = 8765,
    token: str | None = None,
    host: str = "127.0.0.1",
    reviewers: Reviewers | None = None,
    hosts: list[str] | None = None,
    secure_cookie: bool = False,
) -> ThreadingHTTPServer:
    """A server on `host` (port 0 picks a free one). Call `.serve_forever()`.

    With `reviewers` (team mode) everyone signs in; `hosts` limits the host names it answers to (a
    server reachable by other machines needs reviewers). Without, it is one person's local page."""
    if host not in LOOPBACK and reviewers is None:
        raise ValueError(f"a review server on {host} is reachable by others: it needs reviewers to sign in")
    token = token or secrets.token_urlsafe(24)
    server = ThreadingHTTPServer((host, port), _Handler)
    real_port = server.server_address[1]
    if hosts:
        names = {h.lower() for h in hosts}
        host_ok = lambda h: h.rsplit(":", 1)[0].strip("[]").lower() in names  # noqa: E731
    elif reviewers is None:
        allowed = {f"127.0.0.1:{real_port}", f"localhost:{real_port}"}
        host_ok = lambda h: h in allowed  # noqa: E731
    else:  # signed-in only, and the session cookie is bound to the host the browser used
        host_ok = lambda h: True  # noqa: E731
    attrs = {"app": app, "token": token, "host_ok": staticmethod(host_ok), "secure_cookie": secure_cookie}
    if reviewers is not None:
        attrs |= {"reviewers": reviewers, "sessions": Sessions()}
    handler = type("Handler", (_Handler,), attrs)
    server.RequestHandlerClass = handler
    server.token = token  # type: ignore[attr-defined]
    return server
