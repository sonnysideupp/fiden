"""What the write-back tests share: a project whose candidate prompt fixes half its test cases, a gate
run of it, and a local fake API server that checks every request body against the platform's spec.

`FakeAPI` is a threaded HTTP server on 127.0.0.1. A subclass routes requests (`route`) and names, for
each one it validates, the spec operation it is (`operation`); a body that breaks that operation's
request schema (strictly: a field the spec does not name is an error) is answered 422 and kept in
`invalid`, so a test fails on a field fiden invents."""

from __future__ import annotations

import json
import re
import threading
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from spec_check import Spec

from fiden import cli
from fiden.sinks.records import load_gate_record

PROJECT_PY = """
import fiden as fd
from fiden.evals.scoring import exact_match

BAD = "You are terse."
GOOD = "Answer from the order record and quote the order number."

def build(cfg):
    return lambda q, i: "ok" if (cfg["system_prompt"] == GOOD or i % 2) else "wrong, mail ana@example.com"

def project():
    cases = [fd.Case(f"c{i}", {"q": f"question {i} from bob@example.com", "i": i}, expected="ok")
             for i in range(20)]
    space = fd.SearchSpace([fd.Param("system_prompt", [BAD, GOOD]), fd.Param("temperature", [0, 1])])
    return fd.Project("wb", build, {"system_prompt": BAD, "temperature": 0}, cases, exact_match, space,
                      fractions=(0.0, 0.0, 1.0))
"""
GOOD = "Answer from the order record and quote the order number."
GATE = ["gate", "wb_proj.py:project", "--candidate", "cand.json", "--out", "g", "--quiet"]


def write_project(tmp_path, monkeypatch):
    """The project and its candidate in `tmp_path`, the working directory (the `proj` fixture)."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.syspath_prepend(str(tmp_path))
    (tmp_path / "wb_proj.py").write_text(PROJECT_PY)
    (tmp_path / "cand.json").write_text(json.dumps({"system_prompt": GOOD}))
    return tmp_path


def run_gate(tmp_path, capsys) -> dict:
    assert cli.main(GATE) == 0
    capsys.readouterr()
    return load_gate_record(tmp_path / "g")


def leaked(blob: str) -> list[str]:
    """Which of the test project's private strings appear in `blob`."""
    return [s for s in ("question", "bob@example.com", "ana@example.com") if s in blob]


class FakeAPI:
    """A local stand-in for a platform's API (see the module docstring)."""

    spec: Spec
    # (METHOD, regex of the path, spec path): the operations whose request bodies are validated
    operations: list[tuple[str, str, str]] = []

    def __init__(self):
        self.requests: list[dict] = []
        self.invalid: list[tuple[str, list[str]]] = []
        self.throttle = 0  # answer this many requests 429 first
        self.fail: dict[tuple[str, str], int] = {}  # (method, spec path) -> status to answer, once each
        fake = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *a):
                pass

            def _handle(self):
                url = urllib.parse.urlsplit(self.path)
                n = int(self.headers.get("Content-Length") or 0)
                raw = self.rfile.read(n) if n else b""
                body = json.loads(raw) if raw else None
                req = {"method": self.command, "path": urllib.parse.unquote(url.path), "query": urllib.parse.parse_qs(url.query),
                       "headers": {k.lower(): v for k, v in self.headers.items()}, "body": body}  # fmt: skip
                fake.requests.append(req)
                if fake.throttle:
                    fake.throttle -= 1
                    return self.reply(429, {"message": "Too many requests"}, {"Retry-After": "0"})
                op = fake.operation(self.command, req["path"])
                if op and (self.command, op) in fake.fail:
                    return self.reply(fake.fail.pop((self.command, op)), {"message": "boom"})
                if op and body is not None:
                    errs = fake.spec.errors(body, fake.spec.request(self.command, op))
                    if errs:
                        fake.invalid.append((f"{self.command} {op}", errs))
                        return self.reply(422, {"detail": errs[:5]})
                out = fake.route(req)
                if out is None:
                    return self.reply(404, {"message": "not found"})
                return self.reply(*out) if isinstance(out, tuple) else self.reply(200, out)

            do_GET = do_POST = do_PATCH = do_PUT = _handle

            def reply(self, code, body, headers=None):
                data = json.dumps(body).encode()
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                for k, v in (headers or {}).items():
                    self.send_header(k, v)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def operation(self, method: str, path: str) -> str | None:
        for m, pattern, op in self.operations:
            if m == method and re.fullmatch(pattern, path):
                return op
        return None

    def route(self, req: dict):  # -> body, or (status, body[, headers]), or None for 404
        raise NotImplementedError

    def close(self):
        self.server.shutdown()
        self.server.server_close()

    def calls(self, method: str, path_regex: str) -> list[dict]:
        return [r for r in self.requests if r["method"] == method and re.fullmatch(path_regex, r["path"])]
