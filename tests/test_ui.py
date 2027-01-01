"""`fiden ui`: its endpoints, live streaming (the SDK's events, OTLP spans, a growing traces file),
redaction, and the protections that keep a page on another origin (or DNS rebinding) out."""

from __future__ import annotations

import http.client
import json
import socket
import threading
import time
from pathlib import Path

import pytest

import fiden as fd
from fiden.tracing import live
from fiden.tracing.collector import Collector
from fiden.tracing.span import Span, Trace
from fiden.tracing.store import TraceStore
from fiden.ui import App, Gates, Issues, make_server, run
from fiden.ui.hub import Events, Runs
from fiden.ui.views import Privacy


def _trace(
    tid: str, passed: bool | None = True, question: str = "How many seats?", error: str | None = None
) -> Trace:
    t0 = 1_800_000_000.0
    spans = [
        Span(f"{tid}-a", None, "agent.ask", "agent", {"question": question}, "done", start=t0, end=t0 + 2),
        Span(
            f"{tid}-l",
            f"{tid}-a",
            "plan",
            "llm",
            [{"role": "user", "content": question}],
            "I'll look.",
            start=t0 + 0.1,
            end=t0 + 1,
            attrs={"cost_usd": 0.0002},
            model="m-1",
            usage={"input_tokens": 120, "output_tokens": 9},
        ),  # fmt: skip
        Span(
            f"{tid}-t",
            f"{tid}-a",
            "get_account",
            "tool",
            {"id": "acct_1"},
            None if error else {"seats": 4},
            error=error,
            start=t0 + 1,
            end=t0 + 1.5,
        ),  # fmt: skip
    ]
    outcome = {} if passed is None else {"passed": passed, "score": float(passed)}
    return Trace(tid, "support", {"question": question}, "done", error, t0, t0 + 2, spans, None, outcome)


class UI:
    """A running `fiden ui` on a free port, and a way to talk to it."""

    def __init__(
        self,
        tmp: Path,
        traces: list[Trace] = (),
        privacy: Privacy | None = None,
        gate_dirs=(),
        blame=None,
        issues=None,
    ):
        self.path = tmp / "traces.jsonl"
        TraceStore(self.path).save_all(list(traces))
        self.events = Events()
        self.runs = Runs(self.path, privacy or Privacy(), self.events)
        store = TraceStore(self.path)

        def sink(t):
            store.save(t)
            self.runs.ingest_partial([t], done=True)

        self.collector = Collector(sink, grace=0.2, idle=5)
        self.app = App(self.runs, self.events, blame=blame, gates=Gates(list(gate_dirs), None, []),
                       collector=self.collector, info={"live": "x"}, issues=issues, by="ana")  # fmt: skip
        self.server = make_server(self.app, "127.0.0.1", 0)
        self.port = self.server.server_address[1]
        self.url = f"http://127.0.0.1:{self.port}"
        self.stop = threading.Event()
        ready = threading.Event()
        self.thread = threading.Thread(target=run, args=(self.server, self.app),
                                       kwargs={"stop": self.stop, "poll": 0.1, "on_ready": lambda u: ready.set()},
                                       daemon=True)  # fmt: skip
        self.thread.start()
        assert ready.wait(5)

    def request(self, method: str, path: str, body: bytes | dict | None = None, headers: dict | None = None):
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=10)
        data = json.dumps(body).encode() if isinstance(body, dict) else body
        hdrs = {"Content-Type": "application/json"} if data is not None else {}
        c.request(method, path, data, {**hdrs, **(headers or {})})
        r = c.getresponse()
        raw = r.read()
        c.close()
        try:
            return r.status, json.loads(raw), r
        except ValueError:
            return r.status, raw, r

    def get(self, path: str, **kw):
        return self.request("GET", path, **kw)

    def close(self):
        self.stop.set()
        self.thread.join(10)


@pytest.fixture
def ui(tmp_path):
    made = []

    def make(*a, **kw):
        u = UI(tmp_path, *a, **kw)
        made.append(u)
        return u

    yield make
    for u in made:
        u.close()


class Stream:
    """An open /api/events connection, read frame by frame."""

    def __init__(self, port: int, last: int | None = None):
        self.sock = socket.create_connection(("127.0.0.1", port), timeout=10)
        extra = f"Last-Event-ID: {last}\r\n" if last is not None else ""
        self.sock.sendall(f"GET /api/events HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\n{extra}\r\n".encode())
        self.buf = b""
        head = self._until(b"\r\n\r\n")
        assert b"200" in head.split(b"\r\n")[0] and b"text/event-stream" in head

    def _until(self, sep: bytes) -> bytes:
        while sep not in self.buf:
            chunk = self.sock.recv(65536)
            if not chunk:
                raise EOFError
            self.buf += chunk
        out, self.buf = self.buf.split(sep, 1)
        return out

    def frames(self):
        while True:
            block = self._until(b"\n\n").decode()
            fields = {}
            for line in block.splitlines():
                if line.startswith(":"):
                    continue
                k, _, v = line.partition(": ")
                fields[k] = v
            if "event" in fields:
                yield fields["event"], json.loads(fields.get("data") or "null"), int(fields.get("id") or 0)

    def wait_for(self, kind: str, pred=lambda d: True, timeout: float = 10):
        deadline = time.time() + timeout
        for k, d, i in self.frames():
            if k == kind and pred(d):
                return d, i
            assert time.time() < deadline, f"no {kind} event"

    def close(self):
        self.sock.close()


# -- endpoints -----------------------------------------------------------------------------------
def test_page_and_assets_are_served_with_a_strict_policy(ui):
    u = ui([_trace("t1")])
    status, body, r = u.get("/")
    assert status == 200 and b"/assets/app.js" in body
    csp = r.getheader("Content-Security-Policy")
    assert "default-src 'none'" in csp and "script-src 'self'" in csp and "frame-ancestors 'none'" in csp
    assert "unsafe-inline" not in csp
    assert r.getheader("X-Content-Type-Options") == "nosniff"
    for path, kind in (
        ("/assets/app.js", "javascript"),
        ("/assets/app.css", "css"),
        ("/assets/icon.svg", "svg"),
    ):
        status, _, r = u.get(path)
        assert status == 200 and kind in r.getheader("Content-Type")
    page = (Path(__file__).parents[1] / "src/fiden/ui/static/index.html").read_text()
    assert "http://" not in page.replace('href="#', "") and "https://" not in page  # nothing from the web


def test_runs_list_detail_and_search(ui):
    u = ui(
        [
            _trace("t1"),
            _trace("t2", passed=False, question="refund window?"),
            _trace("t3", error="TimeoutError: slow"),
        ]
    )
    _, d, _ = u.get("/api/runs")
    assert [r["id"] for r in d["runs"]] == ["t3", "t2", "t1"]  # newest (last written) first
    assert d["counts"] == {"passed": 1, "failed": 1, "error": 1}
    by = {r["id"]: r for r in d["runs"]}
    assert by["t1"]["status"] == "passed" and by["t2"]["status"] == "failed"
    assert (
        by["t1"]["tokens_in"] == 120
        and by["t1"]["tokens_out"] == 9
        and by["t1"]["cost_usd"] == pytest.approx(0.0002)
    )
    assert by["t1"]["llm"] == 1 and by["t1"]["tools"] == 1 and by["t1"]["title"] == "How many seats?"
    _, d, _ = u.get("/api/runs?q=refund")
    assert [r["id"] for r in d["runs"]] == ["t2"]
    _, d, _ = u.get("/api/runs?status=failed")
    assert [r["id"] for r in d["runs"]] == ["t2"]
    status, t, _ = u.get("/api/runs/t1")
    assert status == 200 and [s["name"] for s in t["spans"]] == ["agent.ask", "plan", "get_account"]
    llm = t["spans"][1]
    assert llm["depth"] == 1 and llm["model"] == "m-1" and llm["inputs"][0]["content"] == "How many seats?"
    assert llm["start"] == pytest.approx(0.1) and llm["ms"] == pytest.approx(900)
    assert "cost_usd" not in llm["attrs"]  # shown once, as the cost
    _, t3, _ = u.get("/api/runs/t3")
    assert t3["spans"][2]["status"] == "error" and t3["spans"][2]["error"] == "TimeoutError: slow"
    assert u.get("/api/runs/nope")[0] == 404
    assert u.get("/api/nope")[0] == 404


def test_graph_failures_blame_and_gates(ui, tmp_path):
    from fiden.blame import Blame, SwapRun

    traces = [_trace(f"t{i}", passed=i % 3 != 0) for i in range(9)]
    failing = [t.trace_id for t in traces if not t.passed]
    b = Blame(["plan", "get_account"], failing,
              [SwapRun(tid, None, tid, c, "fixture", "", 1.0 if c == "plan" else 0.0) for tid in failing for c in ("plan", "get_account")]
              + [SwapRun(tid, None, tid, "plan", "rerun", "", 0.0) for tid in failing])  # fmt: skip
    b.save(tmp_path / "blame.json")
    gate = tmp_path / "gate"
    gate.mkdir()
    (gate / "gate.json").write_text(
        json.dumps(
            {
                "verdict": "ACCEPTED",
                "accepted": True,
                "finding": "improved",
                "primary": {
                    "n": 12,
                    "baseline": 0.5,
                    "candidate": 0.75,
                    "delta": 0.25,
                    "ci_low": 0.1,
                    "ci_high": 0.4,
                    "wins": 5,
                    "losses": 1,
                    "p_value": 0.02,
                    "p_better": 0.01,
                },
                "checks": [{"name": "test improvement", "passed": True, "detail": "ok"}],
                "cases": [],
            }
        )
    )
    u = ui(traces, gate_dirs=[gate], blame=tmp_path / "blame.json")
    _, g, _ = u.get("/api/graph")
    nodes = {n["name"]: n for n in g["nodes"]}
    assert g["runs"] == 9 and g["failed"] == 3
    assert nodes["plan"]["failure_share"] == 1.0 and nodes["plan"]["failed_through"] == 3
    assert nodes["plan"]["blame"]["rate"] == 1.0
    _, f, _ = u.get("/api/failures")
    assert f["failed"] == 3 and sum(c["size"] for c in f["clusters"]) == 3 and f["clusters"][0]["traces"]
    _, bl, _ = u.get("/api/blame")
    rows = {r["component"]: r for r in bl["components"]}
    assert bl["available"] and bl["failing"] == 3
    assert rows["plan"]["rate"]["rate"] == 1.0 and rows["plan"]["chance"]["rate"] == 0.0
    # points: blame times the failure rate (3 of 9 runs fail), with the floor beside it
    assert rows["plan"]["points"]["mid"] == pytest.approx(100 / 3) and rows["plan"]["points"]["floor"] == 0.0
    assert rows["get_account"]["rate"]["rate"] == 0.0 and "points" in rows["get_account"]
    _, gs, _ = u.get("/api/gates")
    assert [x["verdict"] for x in gs["gates"]] == ["ACCEPTED"]
    status, gd, _ = u.get(f"/api/gates/{gs['gates'][0]['key']}")
    assert status == 200 and gd["verdict"] == "ACCEPTED" and gd["primary"]["delta"] == 0.25 and gd["checks"]
    assert u.get("/api/gates/nope")[0] == 404


def test_no_blame_file_says_how_to_make_one(ui, tmp_path):
    u = ui([_trace("t1")], blame=tmp_path / "missing.json")
    _, d, _ = u.get("/api/blame")
    assert d == {"available": False, "path": str(tmp_path / "missing.json")}


# -- live ------------------------------------------------------------------------------------------
def test_sdk_events_stream_spans_and_text_as_they_happen(ui):
    u = ui()
    s = Stream(u.port)
    try:
        s.wait_for("hello")
        head = {
            "trace_id": "L1",
            "name": "agent",
            "inputs": {"question": "q"},
            "start": time.time(),
            "meta": {},
        }
        sp = Span("s1", None, "answer", "llm", [{"role": "user", "content": "q"}], start=time.time())
        assert u.request("POST", "/v1/live", {"events": [{"type": "trace", "trace": head},
                                                           {"type": "span", "trace_id": "L1", "span": sp.to_dict()}]})[0] == 200  # fmt: skip
        run_, _ = s.wait_for("run", lambda d: d["id"] == "L1")
        assert run_["status"] == "running" and run_["source"] == "sdk"
        spans, _ = s.wait_for("spans", lambda d: d["trace"] == "L1")
        assert spans["spans"][0]["status"] == "running" and spans["spans"][0]["ms"] is None
        for chunk in ("Hel", "lo"):
            u.request(
                "POST",
                "/v1/live",
                {"events": [{"type": "delta", "trace_id": "L1", "span_id": "s1", "text": chunk}]},
            )
        d, _ = s.wait_for("delta", lambda d: d["text"] == "Hello")
        assert d["span"] == "s1"
        _, detail, _ = u.get("/api/runs/L1")
        assert detail["status"] == "running" and detail["spans"][0]["streamed"] == "Hello"
        done = Trace("L1", "agent", {"question": "q"}, "Hello", None, head["start"], time.time(),
                     [Span("s1", None, "answer", "llm", None, "Hello", start=head["start"], end=time.time())],
                     outcome={"passed": True})  # fmt: skip
        u.request("POST", "/v1/live", {"events": [{"type": "end", "trace": done.to_dict()}]})
        run_, _ = s.wait_for("run", lambda d: d["id"] == "L1" and d["status"] != "running")
        assert run_["status"] == "passed"
    finally:
        s.close()


def test_a_reconnecting_page_gets_what_it_missed(ui):
    u = ui()
    s = Stream(u.port)
    _, last = s.wait_for("hello")
    s.close()
    u.request("POST", "/v1/live", {"events": [{"type": "trace", "trace": {"trace_id": "M1", "name": "x"}}]})
    s2 = Stream(u.port, last=last)
    try:
        d, _ = s2.wait_for("run", lambda d: d["id"] == "M1")
        assert d["status"] == "running"
    finally:
        s2.close()


def test_the_sdk_sends_live_events_while_the_run_is_going(ui, tmp_path):
    u = ui()
    sender = live.enable(u.url)
    try:
        started = threading.Event()
        release = threading.Event()

        @fd.llm
        def answer(q: str) -> str:
            fd.stream_text("Four ")
            fd.stream_text("seats.")
            started.set()
            release.wait(10)
            return "Four seats."

        @fd.agent
        def ask(q: str) -> str:
            return answer(q)

        def go():
            with fd.trace("support", {"question": "seats?"}, store=TraceStore(tmp_path / "sdk.jsonl")):
                ask("seats?")

        worker = threading.Thread(target=go)
        worker.start()
        assert started.wait(10)
        assert sender.flush(5)
        _, d, _ = u.get("/api/runs?status=running")
        (r,) = d["runs"]
        _, t, _ = u.get(f"/api/runs/{r['id']}")
        assert [s["name"].rsplit(".", 1)[-1] for s in t["spans"]] == ["ask", "answer"]
        assert all(s["status"] == "running" for s in t["spans"])
        assert t["spans"][1]["streamed"] == "Four seats."
        release.set()
        worker.join(10)
        assert sender.flush(5)
        _, t, _ = u.get(f"/api/runs/{r['id']}")
        assert t["status"] == "unscored" and all(s["status"] == "ok" for s in t["spans"])
        assert t["spans"][1]["output"] == "Four seats."
    finally:
        live.disable()


def test_live_sending_never_breaks_the_agent():
    with pytest.raises(ValueError, match="not this machine"):
        live.Sender("http://example.com:4318")
    with pytest.raises(ValueError):
        live.Sender("https://127.0.0.1:4318")
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()  # nothing listens there
    sender = live.enable(f"http://127.0.0.1:{port}")
    try:
        with fd.trace("x") as t:
            fd.record("tool", "lookup", {"a": 1}, {"b": 2})
            fd.stream_text("ignored outside a span")
        assert t.spans and sender.flush(5)
        assert sender.dropped >= 1 and sender.sent == 0
    finally:
        live.disable()


def test_otlp_spans_show_as_they_arrive_then_land_in_the_traces_file(ui):
    u = ui()
    s = Stream(u.port)
    try:
        s.wait_for("hello")
        now = time.time_ns()
        span = {"traceId": "ab" * 16, "spanId": "cd" * 8, "name": "chat", "startTimeUnixNano": str(now),
                "endTimeUnixNano": str(now + 5_000_000),
                "attributes": [{"key": "gen_ai.operation.name", "value": {"stringValue": "chat"}}]}  # fmt: skip
        doc = {"resourceSpans": [{"resource": {}, "scopeSpans": [{"spans": [span]}]}]}
        status, body, _ = u.request("POST", "/v1/traces", doc)
        assert status == 200 and body == {"partialSuccess": {}}
        spans, _ = s.wait_for("spans")
        assert spans["spans"][0]["name"] == "chat"
        run_, _ = s.wait_for("run")
        assert run_["source"] == "otlp"
        deadline = time.time() + 10
        while not TraceStore(u.path).load() and time.time() < deadline:
            time.sleep(0.05)
        (t,) = TraceStore(u.path).load()
        _, d, _ = u.get("/api/runs")
        deadline = time.time() + 5
        while d["runs"][0]["source"] != "file" and time.time() < deadline:
            time.sleep(0.05)
            _, d, _ = u.get("/api/runs")
        assert [r["id"] for r in d["runs"]] == [t.trace_id] and d["runs"][0]["source"] == "file"
    finally:
        s.close()


def test_a_run_appended_to_the_file_shows_without_a_reload(ui):
    u = ui([_trace("t1")])
    s = Stream(u.port)
    try:
        s.wait_for("hello")
        TraceStore(u.path).save(_trace("t2", passed=False))
        d, _ = s.wait_for("run", lambda d: d["id"] == "t2")
        assert d["status"] == "failed" and d["source"] == "file"
        s.wait_for("analysis")
        u.path.write_text(json.dumps(_trace("t9").to_dict()) + "\n")  # rewritten, shorter: read again
        s.wait_for("reset")
        _, d, _ = u.get("/api/runs")
        assert [r["id"] for r in d["runs"]] == ["t9"]
    finally:
        s.close()


# -- privacy -------------------------------------------------------------------------------------------
def test_values_are_redacted_before_the_page_gets_them(ui):
    t = _trace("t1", question="Email jane.doe@example.com about acct 4111 1111 1111 1111")
    t.output = {"answer": "ok", "gold": "the grader's key"}
    u = ui([t], privacy=Privacy(("email", "card"), {}, ("gold",)))
    _, d, _ = u.get("/api/runs")
    assert "jane.doe" not in json.dumps(d) and "<email_1>" in d["runs"][0]["title"]
    _, t, _ = u.get("/api/runs/t1")
    text = json.dumps(t)
    assert "jane.doe" not in text and "4111" not in text and "grader" not in text
    assert t["output"] == {"answer": "ok"}
    _, info, _ = u.get("/api/info")
    assert info["privacy"]["pii"] == ["email", "card"] and info["privacy"]["hidden_keys"] == ["gold"]


def test_streamed_text_is_redacted_too(ui):
    u = ui(privacy=Privacy(("email",), {}, ()))
    u.request("POST", "/v1/live", {"events": [
        {"type": "trace", "trace": {"trace_id": "R1", "name": "x"}},
        {"type": "span", "trace_id": "R1", "span": Span("s", None, "llm", "llm", start=time.time()).to_dict()},
        {"type": "delta", "trace_id": "R1", "span_id": "s", "text": "write to bob@example.com"}]})  # fmt: skip
    _, t, _ = u.get("/api/runs/R1")
    assert t["spans"][0]["streamed"] == "write to <email_1>"


# -- protections ----------------------------------------------------------------------------------------
def test_only_a_loopback_address_is_served():
    app = App(Runs(None, Privacy(), Events()), Events())
    with pytest.raises(ValueError, match="this machine only"):
        make_server(app, "0.0.0.0", 0)  # noqa: S104 - the point of the test


@pytest.mark.parametrize(("method", "path"), [("GET", "/api/runs"), ("GET", "/api/events"), ("GET", "/"),
                                             ("POST", "/v1/live"), ("POST", "/v1/traces")])  # fmt: skip
def test_a_page_on_another_origin_is_refused(ui, method, path):
    u = ui([_trace("t1")])
    body = {"events": []} if method == "POST" else None
    for headers in ({"Origin": "https://evil.example"}, {"Origin": f"http://127.0.0.1:{u.port + 1}"},
                    {"Origin": "null"}, {"Host": "evil.example"}, {"Host": f"rebind.example:{u.port}"},
                    {"Sec-Fetch-Site": "cross-site"}):  # fmt: skip
        status, d, _ = u.request(method, path, body, headers)
        assert status == 403, (headers, d)
    # the page itself, same origin: allowed
    if path == "/api/events":
        Stream(u.port).close()  # a 200 event stream (it would never end)
        return
    status, _, _ = u.request(
        method, path, body, {"Origin": u.url} if method == "POST" else {"Sec-Fetch-Site": "same-origin"}
    )
    assert status == 200


def test_a_link_to_the_page_clicked_on_another_site_opens_it(ui):
    # Slack, a PR or the docs linking to http://127.0.0.1:<port>/: the browser sends a cross-site
    # top-level navigation, and the person must get the page, not a 403
    u = ui([_trace("t1")])
    nav = {"Sec-Fetch-Site": "cross-site", "Sec-Fetch-Mode": "navigate", "Sec-Fetch-Dest": "document"}
    status, _, _ = u.request("GET", "/", None, nav)
    assert status == 200
    # only the page: data, assets and embedded loads from another site stay refused
    for path in ("/api/runs", "/api/runs/t1", "/assets/app.js"):
        assert u.request("GET", path, None, nav)[0] == 403, path
    for dest in ("iframe", "empty", "script"):
        framed = {
            **nav,
            "Sec-Fetch-Dest": dest,
            "Sec-Fetch-Mode": "navigate" if dest == "iframe" else "no-cors",
        }
        assert u.request("GET", "/", None, framed)[0] == 403, dest
    assert (
        u.request("GET", "/", None, {**nav, "Host": "evil.example"})[0] == 403
    )  # DNS rebinding still refused


def test_writes_need_a_json_body_a_plain_form_cannot_send(ui):
    u = ui()
    for path in ("/v1/live", "/v1/traces"):
        assert u.request("POST", path, b"{}", {"Content-Type": "text/plain"})[0] == 415
        assert (
            u.request("POST", path, b"a=1", {"Content-Type": "application/x-www-form-urlencoded"})[0] == 415
        )
    assert u.request("POST", "/v1/live", b"not json")[0] == 400
    assert u.request("POST", "/v1/live", {"nope": 1})[0] == 400
    assert u.request("POST", "/api/runs", {})[0] == 404
    assert u.request("OPTIONS", "/api/runs")[0] == 403
    assert u.request("DELETE", "/api/runs")[0] == 403


def test_bad_live_events_are_skipped_not_fatal(ui):
    u = ui()
    status, d, _ = u.request("POST", "/v1/live", {"events": [1, {"type": "span"}, {"type": "delta", "trace_id": "x"},
                                                                {"type": "trace", "trace": {"trace_id": "ok"}}]})  # fmt: skip
    assert status == 200 and d == {"accepted": 1}
    assert u.get("/api/runs/ok")[0] == 200


def test_cli_registers_ui():
    from fiden.cli._parser import build

    a = build().parse_args(["ui", "--no-browser", "--port", "0", "--demo"])
    assert a.fn.__name__ == "cmd_ui" and a.demo and a.port == 0
    with pytest.raises(SystemExit):
        build().parse_args(["ui", "--host", "0.0.0.0"])  # noqa: S104 - refused: loopback only


def test_a_cut_failure_label_ends_in_an_ellipsis():
    from fiden.ui.views import _cut_label

    assert _cut_label("wrong: " + "x" * 80) == "wrong: " + "x" * 80 + "…"
    assert _cut_label("wrong: short reason") == "wrong: short reason"
    assert _cut_label("tool:run ValueError: " + "y" * 80).endswith("…")


def test_runs_show_who_and_which_build():
    from fiden.tracing.production import hash_user, set_production
    from fiden.ui.views import Privacy, run_summary, trace_view

    t = Trace("p1", "run", start=1.0, end=2.0)
    set_production(t, user=hash_user("alice"), user_id="hashed", session="conv-1", deploy="dpl_1",
                   environment="production")  # fmt: skip
    scrub = Privacy().scrubber()
    r = run_summary(t, scrub)
    assert (r["user"], r["session"], r["release"], r["environment"]) == (hash_user("alice"), "conv-1", "dpl_1",
                                                                         "production")  # fmt: skip
    assert trace_view(t, scrub)["production"]["release"] == "dpl_1"
    assert "user" not in run_summary(Trace("p2", "run"), scrub)


# -- the issues inbox -----------------------------------------------------------------------------------
def _inbox(workdir: Path):
    from fiden.issues import Issue, IssueSet, IssueStore

    store = IssueStore(workdir)
    iss = Issue(id="ISS-1", kind="failure_type", keys=["labelled: x"], title="Sends the card 4111 1111 1111 1111",
                severity="critical", stats={"rate": 0.1, "rate_ci": [0.08, 0.13], "runs": 100, "events": 10,
                "users": 7, "series": [{"day": "2027-01-01", "runs": 100, "events": 10, "users": 7}]},
                examples=[{"trace_id": "t1", "detail": "card 4111 1111 1111 1111", "input": "q"}])  # fmt: skip
    store.save(IssueSet({"ISS-1": iss}, 2, None, {"runs": 100}, {}))
    return store


def test_the_page_reads_the_issues_inbox_redacted(ui, tmp_path):
    _inbox(tmp_path / "w")
    u = ui([_trace("t1")], privacy=Privacy(("card",)), issues=Issues(tmp_path / "w"))
    status, d, _ = u.get("/api/issues")
    assert status == 200 and d["available"] and [i["id"] for i in d["issues"]] == ["ISS-1"]
    assert "4111" not in json.dumps(d) and d["issues"][0]["series"][0]["users"] == 7
    status, one, _ = u.get("/api/issues/1")
    assert status == 200 and one["id"] == "ISS-1" and "4111" not in json.dumps(one) and one["writable"]
    assert u.get("/api/issues/ISS-9")[0] == 404


def test_a_person_changes_an_issue_from_the_page_only(ui, tmp_path):
    store = _inbox(tmp_path / "w")
    u = ui([_trace("t1")], issues=Issues(tmp_path / "w"))
    same = {"Origin": u.url}
    for headers in ({}, {"Origin": "https://evil.example"}, {**same, "Sec-Fetch-Site": "cross-site"}):
        assert u.request("POST", "/api/issues/ISS-1", {"action": "ack"}, headers)[0] == 403, headers
    assert (
        u.request("POST", "/api/issues/ISS-1", b"action=ack", {**same, "Content-Type": "text/plain"})[0]
        == 415
    )
    assert store.load().find("ISS-1").status == "open"
    status, d, _ = u.request("POST", "/api/issues/ISS-1", {"action": "ack", "note": "on it"}, same)
    assert status == 200 and d["issue"]["status"] == "acknowledged"
    h = store.load().find("ISS-1").history[-1]
    assert (h["by"], h["note"]) == ("ana", "on it")
    assert u.request("POST", "/api/issues/ISS-1", {"action": "ack"}, same)[0] == 200  # already: no change
    assert u.request("POST", "/api/issues/ISS-1", {"action": "explode"}, same)[0] == 400
    assert u.request("POST", "/api/issues/ISS-9", {"action": "ack"}, same)[0] == 404


def test_a_read_only_page_changes_no_issue(ui, tmp_path):
    store = _inbox(tmp_path / "w")
    u = ui([_trace("t1")], issues=Issues(tmp_path / "w", writable=False))
    assert u.request("POST", "/api/issues/ISS-1", {"action": "ack"}, {"Origin": u.url})[0] == 403
    assert store.load().find("ISS-1").status == "open" and not u.get("/api/issues")[1]["writable"]


def test_no_work_dir_means_no_inbox(ui):
    u = ui([_trace("t1")])
    status, d, _ = u.get("/api/issues")
    assert status == 200 and d == {"available": False, "issues": [], "writable": False}
