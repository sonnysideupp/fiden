"""Regression tests for the hardening pass: one per bug, each driven the way a user (or an attacker)
meets it: a real local HTTP server, a real git repository, the real CLI. Nothing here calls a model
provider or the network beyond 127.0.0.1."""

import http.client
import json
import math
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from email.utils import formatdate
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from fiden.tracing.http_api import JSONAPI, APIError, paginate, retry_after_seconds, safe_urlopen

# -- a local server that redirects across origins (B15) ------------------------------------------


class _Recorder(BaseHTTPRequestHandler):
    seen: list  # (port, path, headers)
    redirect_to: str | None = None

    def log_message(self, *a):
        pass

    def _handle(self):
        n = int(self.headers.get("Content-Length") or 0)
        if n:
            self.rfile.read(n)
        type(self).seen.append((self.server.server_address[1], self.path, dict(self.headers)))
        if self.path.startswith("/start") and type(self).redirect_to:
            self.send_response(302)  # urllib follows a POST only on 301-303, as a GET
            self.send_header("Location", type(self).redirect_to)
            self.send_header("Content-Length", "0")
            self.end_headers()
            return
        data = b'{"ok": true}'
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    do_GET = do_POST = _handle  # noqa: N815


@pytest.fixture
def two_origins():
    """Two servers on 127.0.0.1 (two ports: two origins); the first redirects /start to the second."""
    seen: list = []
    servers = []
    for _ in range(2):
        h = type("H", (_Recorder,), {"seen": seen})
        s = ThreadingHTTPServer(("127.0.0.1", 0), h)
        threading.Thread(target=s.serve_forever, daemon=True).start()
        servers.append((s, h))
    (a, ha), (b, _) = servers
    ha.redirect_to = f"http://127.0.0.1:{b.server_address[1]}/landed"
    yield f"http://127.0.0.1:{a.server_address[1]}", b.server_address[1], seen
    for s, _ in servers:
        s.shutdown()
        s.server_close()


def _landed(seen, port):
    return next(h for p, path, h in seen if p == port and path == "/landed")


SECRET_HEADERS = ("Authorization", "X-Api-Key", "Cookie", "Proxy-Authorization")


def test_a_cross_origin_redirect_drops_every_credential_from_the_shared_client(two_origins):
    start, other, seen = two_origins
    api = JSONAPI(
        start, {"Authorization": "Bearer sk-secret", "X-Api-Key": "k", "Cookie": "s=1"}, per_minute=0
    )
    assert api.send("GET", "/start").body == {"ok": True}
    got = {k.lower() for k in _landed(seen, other)}
    assert not got & {h.lower() for h in SECRET_HEADERS}
    assert "user-agent" in got  # portable headers survive


def test_a_cross_origin_redirect_drops_the_github_token(two_origins, monkeypatch):
    from fiden.ship import github

    start, other, seen = two_origins
    assert github._request("GET", f"{start}/start", "ghp_secret") == {"ok": True}
    assert "authorization" not in {k.lower() for k in _landed(seen, other)}


def test_a_cross_origin_redirect_drops_a_model_providers_key(two_origins):
    import importlib

    llm = importlib.import_module("fiden.llm")

    start, other, seen = two_origins
    out = llm._post(
        f"{start}/start", {"x": 1}, {"x-api-key": "sk-ant-secret", "authorization": "Bearer t"}, 5
    )
    assert out == {"ok": True}
    got = {k.lower() for k in _landed(seen, other)}
    assert "x-api-key" not in got and "authorization" not in got


def test_a_same_origin_redirect_keeps_credentials_and_other_schemes_are_refused(two_origins):
    start, _, seen = two_origins
    req = urllib.request.Request(f"{start}/landed", headers={"Authorization": "Bearer t"})
    with safe_urlopen(req, timeout=5) as r:
        assert r.status == 200
    with pytest.raises(ValueError, match="http"):
        safe_urlopen("file:///etc/passwd")


# -- Retry-After (B16) ----------------------------------------------------------------------------


def test_retry_after_parses_seconds_and_http_dates_and_ignores_nonsense():
    now = 1_800_000_000.0
    assert retry_after_seconds({"Retry-After": "12"}) == 12
    assert retry_after_seconds({"Retry-After-Ms": "1500"}) == 1.5
    assert retry_after_seconds({"Retry-After": formatdate(now + 90, usegmt=True)}, now=now) == pytest.approx(
        90
    )
    assert retry_after_seconds({"Retry-After": formatdate(now - 90, usegmt=True)}, now=now) == 0
    for bad in ("inf", "nan", "-5", "soon", "1e400"):
        assert retry_after_seconds({"Retry-After": bad}) is None, bad


def test_a_huge_retry_after_fails_fast_instead_of_sleeping_for_a_day():
    slept = []

    class Limited(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_GET(self):  # noqa: N802
            self.send_response(429)
            self.send_header("Retry-After", "86400")
            self.send_header("Content-Length", "0")
            self.end_headers()

    s = ThreadingHTTPServer(("127.0.0.1", 0), Limited)
    threading.Thread(target=s.serve_forever, daemon=True).start()
    try:
        api = JSONAPI(f"http://127.0.0.1:{s.server_address[1]}", {}, per_minute=0, sleep=slept.append)
        with pytest.raises(APIError, match="300 s"):
            api.send("GET", "/x")
        assert slept == []
    finally:
        s.shutdown()
        s.server_close()


def test_limits_retry_after_never_returns_infinity():
    from fiden import limits

    for bad in ("inf", "nan", "-1", "Infinity"):
        assert limits.retry_after(bad) is None, bad
    assert math.isfinite(limits.retry_after("30"))


# -- one paginator (B21, recommendation 7) --------------------------------------------------------


def test_paging_never_loops_on_a_repeated_cursor_or_a_server_that_ignores_offset():
    pages = {None: ([1, 2], "c1"), "c1": ([3], "c1")}
    with pytest.raises(APIError, match="cursor"):
        list(paginate(lambda c: pages[c], lambda p: p[0], lambda p, rows: p[1]))
    same = lambda off: [1, 2, 3]  # noqa: E731 - an endpoint that ignores offset
    with pytest.raises(APIError, match="same page"):
        list(paginate(same, lambda p: p, lambda p, rows: 3 if rows else None))
    ends = {None: ([1], "c1"), "c1": ([], "c1")}
    assert list(paginate(lambda c: ends[c], lambda p: p[0], lambda p, rows: p[1])) == [1]


# -- the collector (B13, B17) ---------------------------------------------------------------------


def _collector(sink, **kw):
    from fiden.tracing.collector import Collector, serve

    c = Collector(sink, grace=0, **kw)
    stop, ready = threading.Event(), []
    th = threading.Thread(target=serve, args=(c, "127.0.0.1", 0), kwargs={"on_ready": ready.append,
                          "stop": stop, "max_body": 1000}, daemon=True)  # fmt: skip
    th.start()
    for _ in range(500):
        if ready:
            break
        time.sleep(0.01)
    port = int(ready[0].rsplit(":", 1)[1].split("/")[0])
    return c, port, stop


def _raw(port, lines: list[bytes], body: bytes = b"") -> int:
    with __import__("socket").create_connection(("127.0.0.1", port), timeout=5) as s:
        s.sendall(b"\r\n".join(lines) + b"\r\n\r\n" + body)
        return int(s.recv(4096).split(b" ", 2)[1])


SPAN = {"traceId": "a" * 32, "spanId": "b" * 16, "name": "run", "startTimeUnixNano": "1",
        "endTimeUnixNano": "2"}  # fmt: skip


def test_the_collector_bounds_the_bytes_it_reads_and_reads_chunked_bodies():
    got = []
    c, port, stop = _collector(got.append)
    try:
        host = f"Host: 127.0.0.1:{port}".encode()
        post = [b"POST /v1/traces HTTP/1.1", host, b"Content-Type: application/json"]
        assert _raw(port, [*post, b"Content-Length: -1"], b"{" * 5000) == 400
        assert _raw(port, [*post, b"Content-Length: 5000"], b"{" * 5000) == 413
        assert _raw(port, [*post, "Content-Length: ²".encode()], b"{") == 400
        # more digits than int() reads (4,300) is a body over the limit, not a crash in the handler
        assert _raw(port, [*post, b"Content-Length: " + b"9" * 5000], b"{" * 5000) == 413
        assert _raw(port, [*post, b"Content-Length: " + b"0" * 5000 + b"2"], b"{}") == 200
        doc = json.dumps({"resourceSpans": [{"scopeSpans": [{"spans": [SPAN]}]}]}).encode()
        chunked = b"%x\r\n%s\r\n0\r\n\r\n" % (len(doc), doc)
        assert _raw(port, [*post, b"Transfer-Encoding: chunked"], chunked) == 200
        big = b"%x\r\n%s\r\n0\r\n\r\n" % (3000, b"x" * 3000)
        assert _raw(port, [*post, b"Transfer-Encoding: chunked"], big) == 413
        assert c.pending == 1
    finally:
        stop.set()


def test_the_collector_refuses_a_browser_page_posting_to_it():
    c, port, stop = _collector(lambda t: None)
    try:
        host = f"Host: 127.0.0.1:{port}".encode()
        body = b'{"resourceSpans": []}'
        n = b"Content-Length: %d" % len(body)
        evil = [
            b"POST /v1/traces HTTP/1.1",
            host,
            b"Origin: https://evil.example",
            b"Content-Type: application/json",
            n,
        ]
        assert _raw(port, evil, body) == 403
        rebound = [b"POST /v1/traces HTTP/1.1", b"Host: evil.example", b"Content-Type: application/json", n]
        assert _raw(port, rebound, body) == 403  # DNS rebinding: a name that is not loopback
        plain = [b"POST /v1/traces HTTP/1.1", host, b"Content-Type: text/plain", n]
        assert _raw(port, plain, body) == 415  # no-preflight form post
    finally:
        stop.set()


def test_one_unreadable_trace_never_stops_the_others():
    from fiden.tracing.collector import Collector

    got = []
    c = Collector(got.append, grace=0)
    poison = {**SPAN, "traceId": "c" * 32, "attributes": "not a list"}
    good = {**SPAN, "traceId": "d" * 32}
    c.add({"resourceSpans": [{"scopeSpans": [{"spans": [poison, good]}]}]})
    c.flush(force=True)
    assert [t.trace_id for t in got] == ["d" * 32] or len(got) == 2  # the good one is always written
    assert c.pending == 0


# -- the review server's sign-in (B17) ------------------------------------------------------------


def test_review_sign_in_reads_at_most_its_cap_whatever_content_length_says(tmp_path):
    from fiden import settings
    from fiden.review import App, Reviewers, make_server

    s = settings.Settings(root=tmp_path, workdir=tmp_path / ".fiden")
    reviewers = Reviewers(s.workdir / "reviewers.json")
    reviewers.add("ana")
    server = make_server(App(s, [], "x"), 0, reviewers=reviewers)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        port = server.server_address[1]
        head = [b"POST /login HTTP/1.1", f"Host: 127.0.0.1:{port}".encode(),
                b"Content-Type: application/x-www-form-urlencoded"]  # fmt: skip
        assert _raw(port, [*head, b"Content-Length: -1"], b"key=" + b"a" * 10_000) == 400
        assert _raw(port, [*head, b"Content-Length: 10000"], b"key=" + b"a" * 9996) == 413
    finally:
        server.shutdown()
        server.server_close()


# -- one markdown escaper (B20) -------------------------------------------------------------------


def test_text_from_a_run_cannot_add_markdown_html_or_mentions():
    from fiden.text import md_code, md_fence, md_text

    evil = "</details>\n# ✅ **Accepted** @acme/everyone [x](https://evil) | col"
    out = md_text(evil)
    assert "\n" not in out and "</details>" not in out and "@acme" not in out
    assert "\\*\\*" in out and "\\[x\\]" in out and "\\|" in out
    code = md_code("a ``` b | c")
    assert code.startswith("````") and "\\|" in code
    fence = md_fence("before\n```\n</details>\n```\nafter", "diff")
    assert fence[0] == "````diff" and fence[-1] == "````"
    assert all(not line.startswith("````") for line in fence[1:-1])


def test_the_pr_comment_and_report_share_the_one_escaper():
    import fiden.compare.markdown as cm
    import fiden.ship as ship
    from fiden import text

    assert cm.md_text is text.md_text and ship._fmt("a | b") == text.md_text("a | b")


# -- the sticky PR comment (B18) ------------------------------------------------------------------


def test_a_marker_planted_by_someone_else_is_never_taken_over(monkeypatch):
    from fiden.ship import github

    calls = []
    comments = [{"id": 1, "user": {"login": "drive-by"}, "body": f"{github.MARKER}\nlooks official"},
                {"id": 2, "user": {"login": "fiden-bot"}, "body": f"{github.MARKER}\nold verdict"}]  # fmt: skip

    def fake(method, url, token, body=None):
        calls.append((method, url))
        if url.endswith("/user"):
            return {"login": "fiden-bot"}
        if method == "GET":
            return comments if "page=1" in url else []
        return {"html_url": "u"}

    monkeypatch.setattr(github, "_request", fake)
    assert github.upsert_comment("o/r", 7, "new", "tok")["action"] == "updated"
    assert calls[-1][0] == "PATCH" and calls[-1][1].endswith("/comments/2")
    comments.pop()  # only the planted one is left: fiden posts its own
    calls.clear()
    assert github.upsert_comment("o/r", 7, "new", "tok")["action"] == "created"
    assert not any(m == "PATCH" for m, _ in calls)


def test_a_bot_comment_quoting_the_marker_is_not_fidens_and_paging_is_bounded(monkeypatch):
    from fiden.ship import github

    calls = []
    quoting = {"id": 3, "user": {"login": "github-actions[bot]"},
               "body": f"another bot quoting fiden: `{github.MARKER}`"}  # fmt: skip

    def fake(method, url, token, body=None):
        calls.append((method, url))
        if url.endswith("/user"):
            return {"login": "fiden-bot"}
        if method == "GET":
            return [quoting] * 100  # a listing that never ends
        return {"html_url": "u"}

    monkeypatch.setattr(github, "_request", fake)
    assert github.upsert_comment("o/r", 7, "new", "tok")["action"] == "created"
    assert not any(m == "PATCH" for m, _ in calls)
    assert sum(m == "GET" and "/comments?" in u for m, u in calls) == github.MAX_COMMENT_PAGES


def test_a_case_id_with_a_non_decimal_digit_sorts_without_crashing():
    from fiden.compare.model import natural

    assert sorted(["c10", "5²", "c9"], key=natural) == ["5²", "c9", "c10"]


def test_a_recordings_digest_follows_its_content():
    from fiden.provenance import cassette_digest
    from fiden.tracing.recorder import Cassette

    cas = Cassette()
    before = cassette_digest(cas)
    cas.states["db"] = {"rows": 1}  # recorded into after it was first hashed
    assert cassette_digest(cas) != before


def test_unknown_verdicts_modes_and_cost_names_reach_markdown_escaped():
    from fiden.compare.markdown import Text, verdict_text

    class C:
        verdict = "<img src=x onerror=alert(1)> **ACCEPTED**"

    out = verdict_text(C(), Text())
    assert "<img" not in out and "**" not in out


# -- commit_branch on a detached HEAD (B19) -------------------------------------------------------


def _git(repo, *a):
    return subprocess.run(["git", *a], cwd=repo, check=True, capture_output=True, text=True).stdout.strip()


def test_commit_branch_works_on_a_detached_head_and_leaves_the_checkout_alone(tmp_path, monkeypatch):
    from fiden.ship import commit_branch

    (tmp_path / "gitconfig").write_text("")
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", str(tmp_path / "gitconfig"))  # no identity but the repo's
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")
    for k in ("GIT_AUTHOR_NAME", "GIT_AUTHOR_EMAIL", "GIT_COMMITTER_NAME", "GIT_COMMITTER_EMAIL", "EMAIL"):
        monkeypatch.delenv(k, raising=False)

    repo = tmp_path / "r"
    repo.mkdir()
    _git(repo, "init", "-q", "-b", "main")
    _git(repo, "config", "user.name", "t")
    _git(repo, "config", "user.email", "t@t")
    (repo / "config.json").write_text("{}")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-qm", "base")
    _git(repo, "checkout", "-q", "--detach")  # how CI checks out a pull request
    head = _git(repo, "rev-parse", "HEAD")
    sha = commit_branch(repo, "fiden/fix", {"config.json": '{"k": 1}'}, "fiden: fix")
    assert _git(repo, "rev-parse", "HEAD") == head  # still detached, where it was
    assert _git(repo, "rev-parse", "--abbrev-ref", "HEAD") == "HEAD"
    assert _git(repo, "show", f"{sha}:config.json") == '{"k": 1}'
    assert (repo / "config.json").read_text() == "{}" and _git(repo, "status", "--porcelain") == ""
    _git(repo, "config", "--unset", "user.email")
    _git(repo, "config", "user.useConfigOnly", "true")
    with pytest.raises(RuntimeError):  # no identity: nothing is left behind
        commit_branch(repo, "fiden/fix2", {"config.json": "x"}, "m")
    assert "fiden/fix2" not in _git(repo, "branch", "--list")


# -- Ctrl-C during a concurrent evaluation (B11) --------------------------------------------------


def test_an_interrupt_cancels_queued_runs_and_stores_nothing_after_it(tmp_path):
    import fiden as fd
    from fiden.evals.runner import evaluate

    started, stored = [], []

    def build(config):
        def agent(q):
            started.append(q)
            if len(started) == 3:
                raise KeyboardInterrupt
            time.sleep(0.05)
            return q

        return agent

    cases = [fd.Case(f"c{i}", {"q": str(i)}, str(i)) for i in range(40)]
    t0 = time.monotonic()
    with pytest.raises(KeyboardInterrupt):
        evaluate(build, {}, cases, lambda c, o, t: fd.Score(1.0, True), workers=4, on_trace=stored.append)
    assert time.monotonic() - t0 < 2  # the 37 queued runs were cancelled, not run
    time.sleep(0.2)  # the runs that were in flight finish in the background ...
    assert len(started) < 20  # 4 at a time: a few more start before the interrupt reaches the pool
    n = len(stored)
    time.sleep(0.2)
    assert len(stored) == n  # ... and nothing they return is stored after the interrupt


# -- exit codes (B9) ------------------------------------------------------------------------------


def _fiden(*args, cwd):
    return subprocess.run([sys.executable, "-c", "import sys; from fiden.cli import run; sys.exit(run())", *args],
                          cwd=cwd, capture_output=True, text=True)  # fmt: skip


def test_usage_errors_and_crashes_never_exit_with_a_verdicts_code(tmp_path):
    from fiden import exit_codes

    bad_flag = _fiden("gate", "--max-runs", "many", cwd=tmp_path)
    assert bad_flag.returncode == exit_codes.USAGE == 64, bad_flag.stderr
    (tmp_path / "c.json").write_text("{}")
    missing = _fiden("gate", "nosuch.py:project", "--candidate", "c.json", cwd=tmp_path)
    assert missing.returncode == 64 and "no project" in missing.stderr
    (tmp_path / "broken.py").write_text("import fiden as fd\nraise RuntimeError('the project crashed')\n")
    crash = _fiden("gate", "broken.py:project", "--candidate", "c.json", cwd=tmp_path)
    assert crash.returncode == exit_codes.INTERNAL == 70
    assert "the project crashed" in crash.stderr and "Traceback" in crash.stderr
    assert "error importing your project broken.py" in crash.stderr and "internal error" not in crash.stderr
    assert set(exit_codes.VERDICT_EXIT.values()) == {0, 1, 2, 3}
    assert not {exit_codes.USAGE, exit_codes.INTERNAL} & set(exit_codes.VERDICT_EXIT.values())


def test_the_installed_command_maps_exit_codes():
    import tomllib

    scripts = tomllib.loads((Path(__file__).parents[1] / "pyproject.toml").read_text())["project"]["scripts"]
    assert scripts["fiden"] == "fiden.cli:run"


# -- a failed push never changes the verdict (B12) ------------------------------------------------


def test_a_push_that_crashes_does_not_change_the_gates_exit(capsys, monkeypatch):
    from types import SimpleNamespace

    from fiden.sinks import cli as sinks_cli

    monkeypatch.setattr(sinks_cli, "gate_record", lambda run, project: {"run_id": "r1"})

    def boom(*a, **k):
        raise KeyError("a field the sink expected")

    monkeypatch.setattr(sinks_cli, "push_gate", boom)
    a = SimpleNamespace(out=None, push_prompt=None, report_url=None)
    sinks_cli.gate_writeback(a, "p", object(), SimpleNamespace(name="langfuse"))  # returns, never raises
    assert "the verdict stands" in capsys.readouterr().err


# -- importers (B21) ------------------------------------------------------------------------------


def test_a_timestamp_without_a_zone_is_utc_and_the_otlp_root_is_the_true_root():
    from fiden.tracing.importers import _time, from_otlp

    assert _time("2026-03-08T09:30:00") == _time("2026-03-08T09:30:00Z")
    spans = [
        {"traceId": "e" * 32, "spanId": "1" * 16, "parentSpanId": "9" * 16, "name": "orphan",
         "startTimeUnixNano": "1000", "endTimeUnixNano": "2000"},
        {"traceId": "e" * 32, "spanId": "2" * 16, "name": "agent run",
         "startTimeUnixNano": "5000", "endTimeUnixNano": "9000"},
    ]  # fmt: skip
    (trace,) = from_otlp({"resourceSpans": [{"scopeSpans": [{"spans": spans}]}]})
    assert trace.name == "agent run"


# -- MCP (B6) -------------------------------------------------------------------------------------


def test_mcp_bearer_middleware_refuses_requests_without_the_token():
    pytest.importorskip("mcp")
    import asyncio

    from fiden.mcp.server import bearer_auth

    reached = []

    async def app(scope, receive, send):
        reached.append(scope["path"])

    guarded = bearer_auth(app, "s3cret")
    sent = []

    async def send(m):
        sent.append(m)

    async def go(headers):
        await guarded({"type": "http", "path": "/mcp", "headers": headers}, None, send)

    asyncio.run(go([]))
    asyncio.run(go([(b"authorization", b"Bearer wrong")]))
    assert reached == [] and [m["status"] for m in sent if m["type"] == "http.response.start"] == [401, 401]
    asyncio.run(go([(b"authorization", b"Bearer s3cret")]))
    assert reached == ["/mcp"]


def test_mcp_over_http_off_loopback_needs_a_token(monkeypatch):
    pytest.importorskip("mcp")
    from fiden.mcp import server as mcp_server

    monkeypatch.setattr(mcp_server, "build_server", lambda path: object())
    with pytest.raises(ValueError, match="bearer token"):
        mcp_server.serve(None, "streamable-http", host="0.0.0.0")  # noqa: S104 - what is refused


# -- the GitHub client's errors stay masked -------------------------------------------------------


def test_a_github_error_never_echoes_the_token():
    from fiden.ship.github import GitHubAPI

    class Echo(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_GET(self):  # noqa: N802
            data = json.dumps({"message": f"bad credentials {self.headers['Authorization']}"}).encode()
            self.send_response(401)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

    s = ThreadingHTTPServer(("127.0.0.1", 0), Echo)
    threading.Thread(target=s.serve_forever, daemon=True).start()
    try:
        api = GitHubAPI("ghp_topsecret", f"http://127.0.0.1:{s.server_address[1]}")
        with pytest.raises(APIError) as err:
            api.send("GET", "/user")
        assert "ghp_topsecret" not in str(err.value)
    finally:
        s.shutdown()
        s.server_close()


def test_http_client_module_is_the_one_transport():
    import importlib

    for name in ("fiden.llm", "fiden.loop", "fiden.worker", "fiden.review.supabase"):
        mod = importlib.import_module(name)
        assert mod.safe_urlopen is safe_urlopen
    assert http.client  # imported for the raw-socket helpers' sake
    assert urllib.error


def test_the_exit_code_reference_page_lists_every_code():
    import re

    from fiden import exit_codes

    page = (Path(__file__).parents[1] / "docs" / "reference" / "exit-codes.md").read_text()
    listed = {int(c) for c in re.findall(r"^\| (\d+) \|", page, flags=re.M)}
    codes = {v for k, v in vars(exit_codes).items() if k.isupper() and isinstance(v, int)}
    assert codes | {4} == listed


# -- unreachable hosts: retried once, out loud ------------------------------------------------------
def _refused_port() -> int:
    import socket

    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()  # nothing listens there now: connecting is refused
    return port


def test_a_refused_connection_is_retried_once_and_says_so():
    said, slept = [], []
    api = JSONAPI(
        f"http://127.0.0.1:{_refused_port()}", {}, per_minute=0, sleep=slept.append, notify=said.append
    )
    with pytest.raises(APIError, match="could not connect"):
        api.request("GET", "/x")
    assert api.requests == 2 and slept == [1.0]  # was 7 tries and about a minute of silence
    assert said == ["[fiden] API /x: Connection refused; retrying (1/1) in 1s…"]


def test_a_name_that_does_not_resolve_is_retried_once():
    import socket

    def no_dns(req, timeout):
        raise urllib.error.URLError(socket.gaierror(8, "nodename nor servname provided, or not known"))

    said = []
    api = JSONAPI(
        "http://example.invalid", {}, per_minute=0, urlopen=no_dns, sleep=lambda s: None, notify=said.append
    )
    with pytest.raises(APIError, match="could not resolve the host") as err:  # the final message too
        api.request("GET", "/x")
    assert api.requests == 2 and len(said) == 1 and "could not resolve the host" in said[0]
    assert "could not connect or read the response" not in str(err.value)


def test_a_dropped_connection_still_gets_every_retry_each_announced():
    def reset(req, timeout):
        raise ConnectionResetError(54, "Connection reset by peer")

    said, slept = [], []
    api = JSONAPI(
        "http://example.test", {}, per_minute=0, urlopen=reset, sleep=slept.append, notify=said.append
    )
    with pytest.raises(APIError):
        api.request("GET", "/x")
    assert api.requests == 7 and slept == [1, 2, 4, 8, 16, 32]
    assert said[0] == "[fiden] API /x: Connection reset by peer; retrying (1/6) in 1s…"
    assert said[-1].endswith("retrying (6/6) in 32s…")


SLOW_PROJECT = """
import time
import fiden as fd

def build(config):
    def answer(q):
        time.sleep(0.05)
        return "yes" if config["mode"] == "good" else "no"
    return answer

cases = [fd.Case(f"c{i}", {"q": f"question {i}"}) for i in range(40)]
project = fd.Project("slow", build, {"mode": "bad"}, cases, lambda c, o, t: o == "yes",
                     fd.SearchSpace([fd.Param("mode", choices=["bad", "good"])]), workdir=".fiden")
"""


@pytest.mark.skipif(sys.platform == "win32", reason="process groups and SIGINT")
def test_ctrl_c_during_optimize_says_what_is_cached(tmp_path):
    """Ctrl-C in `fiden optimize` keeps the finished runs in the cache, and says so: how many, where,
    and that running the same command again reuses them."""
    import os
    import signal

    from fiden.optimize.cache import ResultCache

    (tmp_path / "slow.py").write_text(SLOW_PROJECT)
    proc = subprocess.Popen([sys.executable, "-m", "fiden.cli", "optimize", "slow.py:project", "--quiet"],
                            cwd=tmp_path, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                            start_new_session=True)  # fmt: skip
    cache = ResultCache(tmp_path / ".fiden")
    deadline = time.monotonic() + 60
    while cache.count() < 3 and proc.poll() is None and time.monotonic() < deadline:
        time.sleep(0.05)
    assert proc.poll() is None, proc.communicate()
    os.killpg(proc.pid, signal.SIGINT)
    _, err = proc.communicate(timeout=60)
    assert proc.returncode == 130 and "Traceback" not in err
    made = cache.count()
    assert f"fiden: {made} agent runs finished before the interrupt are cached in .fiden/cache: " in err
    assert "run the same command again and they are reused" in err and err.rstrip().endswith(
        "fiden: interrupted"
    )
