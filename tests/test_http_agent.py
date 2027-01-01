"""fd.http_agent: a project's build for an agent in any language, served over HTTP (GET /health,
POST /replay). Driven against small in-process servers; the TypeScript example's own server runs
when node is installed."""

from __future__ import annotations

import json
import shutil
import socket
import subprocess
import sys
import textwrap
import threading
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

import fiden as fd
from fiden.http_agent import HttpAgentError
from fiden.tracing import recorder

ROOT = Path(__file__).resolve().parents[1]


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class Fake:
    """A replay server whose /replay answer is `reply(body) -> (status, json)`; keeps every body."""

    def __init__(self, reply, health=None):
        self.bodies: list[dict] = []
        self.headers: list[dict] = []
        fake = self

        class H(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def _send(self, code, body):
                raw = json.dumps(body).encode()
                self.send_response(code)
                self.send_header("content-type", "application/json")
                self.send_header("content-length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def do_GET(self):  # noqa: N802
                self._send(200, health or {"ok": True, "eventName": "fake-agent"})

            def do_POST(self):  # noqa: N802
                body = json.loads(self.rfile.read(int(self.headers["content-length"])))
                fake.bodies.append(body)
                fake.headers.append(dict(self.headers))
                self._send(*reply(body))

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), H)
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def close(self):
        self.server.shutdown()
        self.server.server_close()


@pytest.fixture
def fake():
    servers = []

    def make(reply, health=None):
        servers.append(Fake(reply, health))
        return servers[-1]

    yield make
    for s in servers:
        s.close()


def test_a_run_posts_the_workshop_body_and_records_the_steps_the_server_reports(fake, monkeypatch):
    secret = "-".join(["s3", "value"])  # built at runtime, not a key-shaped literal
    monkeypatch.setenv("FIDEN_TEST_SECRET", secret)
    server = fake(lambda b: (200, {"status": "done", "output": f"ok: {b['userMessage']}", "steps": [
        {"kind": "tool", "name": "lookupOrder", "input": {"orderId": "7"}, "output": None, "error": "order 7 not found"},
        {"kind": "llm", "name": "chat", "input": "...", "output": "ok", "model": "m"},
    ]}))  # fmt: skip
    build = fd.http_agent(server.url)
    with recorder.trace("case", {"question": "Where is order 7?"}) as t:
        out = build({"instructions": "Be brief.", "model": "m-2", "temperature": 0})(
            question="Where is order 7?", tier="gold"
        )
    assert out == "ok: Where is order 7?"
    body = server.bodies[0]
    assert body["replayRunId"].startswith("fdn-")
    assert body["messages"] == [{"role": "user", "content": "Where is order 7?"}]
    assert body["systemPrompt"] == "Be brief." and body["model"] == "m-2"
    assert body["context"] == {"tier": "gold"}
    assert body["input"] == {"question": "Where is order 7?", "tier": "gold"}
    assert body["config"] == {"instructions": "Be brief.", "model": "m-2", "temperature": 0}
    assert server.headers[0]["X-Fiden-Test"] == secret
    spans = {s.name: s for s in t.spans}
    assert spans["lookupOrder"].kind == "tool" and spans["lookupOrder"].error == "order 7 not found"
    assert spans["chat"].kind == "llm" and spans["chat"].model == "m"


@pytest.mark.parametrize(
    ("reply", "message"),
    [
        ((500, {"status": "error", "message": "model timed out"}), "model timed out"),
        ((200, {"status": "error", "message": "tool crashed"}), "tool crashed"),
        ((503, {}), "HTTP 503"),
        ((200, {"replayId": "x", "status": "done"}), "without an output"),
    ],
)
def test_a_failed_run_raises_the_servers_message(fake, reply, message):
    server = fake(lambda b: reply)
    with pytest.raises(HttpAgentError, match=message):
        fd.http_agent(server.url)({})(question="q")


def test_no_server_says_how_to_start_one():
    url = f"http://127.0.0.1:{free_port()}"
    with pytest.raises(HttpAgentError, match="pass command= to start it"):
        fd.http_agent(url)({})(question="q")
    with pytest.raises(ValueError, match="http"):
        fd.http_agent("file:///etc/passwd")


def test_command_starts_the_server_when_nothing_answers_and_close_stops_it(tmp_path):
    port = free_port()
    (tmp_path / "server.py").write_text(
        textwrap.dedent(f"""
        import json
        from http.server import BaseHTTPRequestHandler, HTTPServer
        class H(BaseHTTPRequestHandler):
            def log_message(self, *a): pass
            def _send(self, body):
                raw = json.dumps(body).encode()
                self.send_response(200); self.send_header("content-length", str(len(raw))); self.end_headers()
                self.wfile.write(raw)
            def do_GET(self): self._send({{"ok": True}})
            def do_POST(self):
                b = json.loads(self.rfile.read(int(self.headers["content-length"])))
                self._send({{"status": "done", "output": b["userMessage"].upper()}})
        HTTPServer(("127.0.0.1", {port}), H).serve_forever()
    """)
    )
    agent = fd.http_agent(f"http://127.0.0.1:{port}", command=[sys.executable, "server.py"], cwd=tmp_path)
    try:
        assert agent({})(question="hi") == "HI"
        assert agent.health == {"ok": True}
    finally:
        agent.close()
    with pytest.raises(OSError):
        urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2)  # noqa: S310


def test_a_command_that_exits_is_reported_with_its_stderr(tmp_path):
    cmd = [sys.executable, "-c", "import sys; sys.exit('no such script: server.ts')"]
    with pytest.raises(HttpAgentError, match="no such script"):
        fd.http_agent(f"http://127.0.0.1:{free_port()}", command=cmd)({})(question="q")


def _otlp(trace_id: str, replay_id: str, output: str) -> dict:
    def attr(k, v):
        return {"key": k, "value": {"stringValue": v}}

    root, tool = "a" * 16, "b" * 16
    spans = [
        {"traceId": trace_id, "spanId": root, "name": "support-agent", "startTimeUnixNano": "1", "endTimeUnixNano": "9",
         "attributes": [attr("replayRunId", replay_id), attr("input.value", "q"), attr("output.value", output)]},
        {"traceId": trace_id, "spanId": tool, "parentSpanId": root, "name": "lookupOrder", "startTimeUnixNano": "2",
         "endTimeUnixNano": "3", "attributes": [attr("openinference.span.kind", "TOOL"), attr("output.value", "shipped")]},
    ]  # fmt: skip
    return {
        "resourceSpans": [
            {"resource": {"attributes": [attr("service.name", "ts")]}, "scopeSpans": [{"spans": spans}]}
        ]
    }


def test_a_workshop_server_without_an_output_is_read_from_its_trace(fake):
    """Workshop's servers answer {replayId, status: done}: the run is the trace whose spans carry the
    replayRunId, sent to the traces port."""
    traces_port = free_port()

    def reply(body):
        doc = _otlp("c" * 32, body["replayRunId"], "Order 1: shipped.")
        req = urllib.request.Request(f"http://127.0.0.1:{traces_port}/v1/traces", json.dumps(doc).encode(),
                                     {"Content-Type": "application/json"})  # fmt: skip
        urllib.request.urlopen(req, timeout=5).read()  # noqa: S310 - the test's own collector
        return 200, {"replayId": body["replayRunId"], "status": "done"}

    server = fake(reply)
    agent = fd.http_agent(server.url, traces_port=traces_port, trace_wait=10)
    try:
        with recorder.trace("case") as t:
            assert agent({})(question="Where is order 1?") == "Order 1: shipped."
    finally:
        agent._stitcher.stop.set()
    (tool,) = [s for s in t.spans if s.name == "lookupOrder"]
    assert tool.kind == "tool" and tool.attrs["observed"] and not tool.attrs["replayable"]
    assert tool.parent_id is None or tool.parent_id in {s.span_id for s in t.spans}


@pytest.mark.skipif(shutil.which("node") is None, reason="node is not installed")
def test_the_typescript_example_is_evaluated_and_its_fix_passes(tmp_path):
    """examples/http-agent end to end: fiden starts node server.ts, runs every case, and the fix in
    fixed.json makes the unknown-order cases pass."""
    version = subprocess.run(["node", "--version"], capture_output=True, text=True).stdout
    if tuple(int(x) for x in version.lstrip("v").split(".")[:2]) < (22, 18):
        pytest.skip(f"node {version.strip()} cannot run TypeScript directly")
    example = ROOT / "examples" / "http-agent"
    if not (example / "node_modules" / "fiden" / "dist").is_dir():
        pytest.skip(
            "needs the example's packages and the TypeScript SDK built (npm ci in sdks/typescript and the example)"
        )
    ex = tmp_path / "http-agent"
    shutil.copytree(example, ex, ignore=shutil.ignore_patterns(".fiden", "node_modules"))
    (ex / "node_modules").symlink_to(example / "node_modules")  # fiden, linked to sdks/typescript
    port = free_port()
    (ex / "fiden_project.py").write_text((ex / "fiden_project.py").read_text().replace("61020", str(port)))
    server = (ex / "server.ts").read_text()
    (ex / "server.ts").write_text(server.replace("process.env.PORT ?? 61020", f"process.env.PORT ?? {port}"))
    fiden = [str(Path(sys.executable).parent / "fiden")]
    for config, expected in ((None, "3/6 passed"), ("fixed.json", "6/6 passed")):
        argv = [*fiden, "eval", "fiden_project.py:project", "--split", "all", "--spend-test-look"]
        argv += ["--config", config] if config else []
        r = subprocess.run(argv, cwd=ex, capture_output=True, text=True, timeout=120)
        assert expected in r.stdout, r.stdout + r.stderr
