"""Run an agent in any language through HTTP: `fd.http_agent(url)` is a project's `build`.

fiden's eval, gate and blame call `build(config)(**inputs)` once per run. For an agent written in
TypeScript, Go or anything else, the agent runs as a small local server instead, and this module
is the client. The contract is the one Raindrop Workshop's replay servers use (`GET /health`,
`POST /replay`), with fields fiden adds, so one server can answer both:

    GET  /health   -> {"ok": true, "eventName": "support-agent", "models": [...]}      (the rest optional)
    POST /replay   <- {"replayRunId": "fdn-...", "messages": [{"role": "user", "content": "..."}],
                       "userMessage": "...", "systemPrompt": "...", "model": "...", "context": {...},
                       "input": {...the case's inputs...}, "config": {...the config under test...}}
                   -> {"status": "done", "output": ..., "steps": [{"kind": "tool", "name": "lookup",
                       "input": {...}, "output": ..., "error": null}], "usage": {...}}

The response's `output` is the run's answer, and `steps` what the agent did (tool calls, model
calls), so a judge can check actions as well as words. A Workshop server answers
`{"replayId": ..., "status": "done"}` with no output, because its agent's traces carry the run: then
give `http_agent(..., traces_port=4318)`, point the agent's OpenTelemetry exporter at that port,
and the run is read from the trace whose spans carry the `replayRunId` in any attribute (Workshop's
replay skill already puts it in the SDK's metadata). A non-2xx response, or `"status": "error"`, is
a crashed run with the server's message.

`config` is what a candidate changes. A server that reads only `systemPrompt` and `model` still
follows fiden's `instructions` and `model` params, the names fiden's templates use (`prompt_keys`
and `model_key` map others). The docs: docs/integrations/http-agents.md.
"""

from __future__ import annotations

import atexit
import json
import os
import shlex
import subprocess
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from fiden.tracing import recorder
from fiden.tracing.http_api import safe_urlopen
from fiden.tracing.span import Trace

MESSAGE_KEYS = ("message", "question", "prompt", "query", "input", "text", "task")


class HttpAgentError(RuntimeError):
    """The agent server failed a run (its message), or could not be reached."""


@dataclass
class _Stitcher:
    """An in-process `fiden collect`: traces whose spans carry a pending replay id are kept for it."""

    port: int
    wanted: dict[str, threading.Event] = field(default_factory=dict)  # replay id -> set when it arrives
    found: dict[str, Trace] = field(default_factory=dict)
    by_trace: dict[str, str] = field(default_factory=dict)  # OTLP trace id -> replay id
    lock: threading.Lock = field(default_factory=threading.Lock)
    stop: threading.Event = field(default_factory=threading.Event)

    def start(self, grace: float) -> None:
        from fiden.tracing.collector import Collector, serve

        stitcher = self

        class Stitching(Collector):
            def add(self, doc: dict) -> int:
                for rs in doc.get("resourceSpans") or []:
                    for ss in rs.get("scopeSpans") or []:
                        for s in ss.get("spans") or []:
                            rid = stitcher._match(s)
                            if rid is not None:
                                with stitcher.lock:
                                    stitcher.by_trace[str(s.get("traceId", ""))] = rid
                return super().add(doc)

        ready = threading.Event()
        c = Stitching(self._sink, grace=grace)
        t = threading.Thread(
            target=serve, args=(c, "127.0.0.1", self.port),
            kwargs={"on_ready": lambda _url: ready.set(), "stop": self.stop}, daemon=True,
        )  # fmt: skip
        t.start()
        if not ready.wait(10):
            raise HttpAgentError(f"could not listen for traces on 127.0.0.1:{self.port}")
        atexit.register(self.stop.set)

    def _match(self, span: dict) -> str | None:
        with self.lock:
            pending = set(self.wanted)
        if not pending:
            return None
        for a in span.get("attributes") or []:
            v = (a.get("value") or {}).get("stringValue")
            if v in pending:
                return v
        return None

    def _sink(self, trace: Trace) -> None:
        with self.lock:
            rid = self.by_trace.pop(trace.trace_id, None)
            if rid is None or rid not in self.wanted:
                return
            self.found[rid] = trace
            self.wanted[rid].set()

    def expect(self, rid: str) -> threading.Event:
        with self.lock:
            ev = self.wanted[rid] = threading.Event()
        return ev

    def take(self, rid: str) -> Trace | None:
        with self.lock:
            self.wanted.pop(rid, None)
            return self.found.pop(rid, None)


class HttpAgent:
    """`build` for a project whose agent is a local server speaking the replay contract."""

    def __init__(
        self,
        url: str,
        *,
        command: str | Sequence[str] | None = None,
        cwd: str | Path | None = None,
        timeout: float = 300.0,
        start_timeout: float = 60.0,
        traces_port: int | None = None,
        trace_wait: float = 30.0,
        prompt_keys: Sequence[str] = ("instructions", "system_prompt", "system"),
        model_key: str = "model",
        secret_env: str = "FIDEN_TEST_SECRET",  # noqa: S107 - the name of a variable, not a secret
        headers: dict[str, str] | None = None,
    ):
        parsed = urllib.parse.urlsplit(url)
        if parsed.scheme not in ("http", "https") or not parsed.netloc:
            raise ValueError(f"http_agent needs an http(s) URL such as http://127.0.0.1:61020, not {url!r}")
        self.url = url.rstrip("/")
        self.command, self.cwd = command, Path(cwd) if cwd is not None else None
        self.timeout, self.start_timeout, self.trace_wait = timeout, start_timeout, trace_wait
        self.prompt_keys, self.model_key = tuple(prompt_keys), model_key
        self.secret_env, self.headers = secret_env, dict(headers or {})
        self.health: dict | None = None
        self._proc: subprocess.Popen | None = None
        self._lock = threading.Lock()
        self._stitcher = _Stitcher(traces_port) if traces_port else None
        self._stitch_started = False

    # -- the server -----------------------------------------------------------------------------------

    def _get_health(self) -> dict | None:
        try:
            with safe_urlopen(self.url + "/health", timeout=5) as r:
                body = json.loads(r.read() or b"{}")
        except (urllib.error.URLError, OSError, json.JSONDecodeError, ValueError):
            return None
        return body if isinstance(body, dict) and body.get("ok") is not False else None

    def ready(self) -> dict:
        """The server's /health, starting `command` first when nothing answers. Raises HttpAgentError."""
        with self._lock:
            if self.health is not None:
                return self.health
            health = self._get_health()
            if health is None and self.command is not None:
                argv = shlex.split(self.command) if isinstance(self.command, str) else list(self.command)
                self._proc = subprocess.Popen(argv, cwd=self.cwd, stdout=subprocess.DEVNULL,  # noqa: S603 - the project's own command
                                              stderr=subprocess.PIPE, start_new_session=True)  # fmt: skip
                atexit.register(self.close)
                deadline = time.monotonic() + self.start_timeout
                while health is None and time.monotonic() < deadline:
                    if self._proc.poll() is not None:
                        err = (
                            self._proc.stderr.read().decode(errors="replace") if self._proc.stderr else ""
                        )[-800:]
                        raise HttpAgentError(
                            f"{self.command!s} exited with {self._proc.returncode}: {err.strip()}"
                        )
                    time.sleep(0.2)
                    health = self._get_health()
            if health is None:
                how = (
                    f"; {self.command} did not make it answer"
                    if self.command
                    else " (pass command= to start it)"
                )
                raise HttpAgentError(f"no agent server answers GET {self.url}/health{how}")
            self.health = health
            if self._stitcher is not None and not self._stitch_started:
                self._stitcher.start(grace=0.5)
                self._stitch_started = True
            return health

    def close(self) -> None:
        """Stop the server this client started (the process group: npm run starts a child)."""
        p, self._proc = self._proc, None
        if p is not None and p.poll() is None:
            import signal

            try:
                os.killpg(p.pid, signal.SIGTERM)
                p.wait(10)
            except (OSError, subprocess.TimeoutExpired):
                p.kill()

    # -- one run --------------------------------------------------------------------------------------

    def request(self, inputs: dict, config: dict, run_id: str) -> dict:
        """The body of POST /replay for one run."""
        message = next((inputs[k] for k in MESSAGE_KEYS if isinstance(inputs.get(k), str)), None)
        if message is None:
            strings = [v for v in inputs.values() if isinstance(v, str)]
            message = strings[0] if len(inputs) == 1 and strings else json.dumps(inputs, default=str)
        body: dict[str, Any] = {
            "replayRunId": run_id,
            "messages": [{"role": "user", "content": message}],
            "userMessage": message,
            "context": {k: v for k, v in inputs.items() if inputs.get(k) is not message},
            "input": inputs,
            "config": config,
        }
        prompt = next((config[k] for k in self.prompt_keys if isinstance(config.get(k), str)), None)
        if prompt is not None:
            body["systemPrompt"] = prompt
        if isinstance(config.get(self.model_key), str):
            body["model"] = config[self.model_key]
        return body

    def post(self, body: dict) -> dict:
        data = json.dumps(body, default=str).encode()
        headers = {"Content-Type": "application/json", **self.headers}
        if secret := os.environ.get(self.secret_env):
            headers["X-Fiden-Test"] = secret
        req = urllib.request.Request(self.url + "/replay", data=data, method="POST", headers=headers)  # noqa: S310 - safe_urlopen: http(s) only
        try:
            with safe_urlopen(req, timeout=self.timeout, follow_redirects=False) as r:
                raw = r.read()
        except urllib.error.HTTPError as exc:
            raw = exc.read()
            detail = _message(raw) or f"HTTP {exc.code}"
            raise HttpAgentError(f"the agent server failed the run: {detail}") from None
        except (urllib.error.URLError, OSError) as exc:
            raise HttpAgentError(f"POST {self.url}/replay: {getattr(exc, 'reason', exc)}") from None
        try:
            out = json.loads(raw or b"{}")
        except json.JSONDecodeError:
            raise HttpAgentError(
                f"POST {self.url}/replay answered with something that is not JSON: {raw[:200]!r}"
            ) from None
        if not isinstance(out, dict):
            raise HttpAgentError("POST /replay must answer with a JSON object")
        if out.get("status") == "error":
            raise HttpAgentError(f"the agent server failed the run: {out.get('message') or 'status error'}")
        return out

    def run(self, inputs: dict, config: dict) -> Any:
        self.ready()
        run_id = f"fdn-{uuid.uuid4().hex}"
        stitcher = self._stitcher
        waiting = stitcher.expect(run_id) if stitcher is not None else None
        try:
            out = self.post(self.request(inputs, config, run_id))
            for step in out.get("steps") or []:
                _record(step)
            if "output" in out:
                return out["output"]
            if waiting is None or stitcher is None:
                raise HttpAgentError(
                    'POST /replay answered without an output: return {"output": ...}, or pass traces_port= and '
                    "send the agent's traces there"
                )
            if not waiting.wait(self.trace_wait):
                raise HttpAgentError(
                    f"no trace with replayRunId {run_id} reached 127.0.0.1:{stitcher.port} in "
                    f"{self.trace_wait:g}s: is the agent's OTLP exporter pointed there, and does a span carry the id?"
                )
            trace = stitcher.take(run_id)
            assert trace is not None  # noqa: S101 - set before the event
            _adopt(trace)
            if trace.error:
                raise HttpAgentError(trace.error)
            return trace.output
        finally:
            if self._stitcher is not None:
                self._stitcher.take(run_id)

    def __call__(self, config: dict) -> Callable[..., Any]:
        """A project's build(config): the run function for that config."""

        def run(**inputs: Any) -> Any:
            return self.run(inputs, config)

        run.__name__ = "http_agent"
        return run


def _message(raw: bytes) -> str | None:
    try:
        d = json.loads(raw or b"{}")
    except json.JSONDecodeError:
        return raw.decode(errors="replace")[:500] or None
    if not isinstance(d, dict):
        return None
    return str(d.get("message") or d.get("error") or "")[:500] or None


def _record(step: Any) -> None:
    if not isinstance(step, dict):
        return
    kind = (
        step.get("kind") if step.get("kind") in ("tool", "llm", "retriever", "agent", "component") else "tool"
    )
    name = step.get("name") or step.get("tool") or kind
    attrs = {k: step[k] for k in ("model", "usage") if step.get(k) is not None}
    error = step.get("error")
    recorder.record(
        str(kind), str(name), step.get("input"), step.get("output"),
        error=None if error is None else str(error), attrs=attrs,
    )  # fmt: skip


def _adopt(trace: Trace) -> None:
    """The agent's own trace (from its OpenTelemetry spans) as observed steps of the current run."""
    current = recorder.current_trace()
    if current is None:
        return
    parent = recorder.current_span_id()
    ids = {s.span_id for s in trace.spans}
    for s in trace.spans:  # the agent's top spans (their root is the Trace itself) hang under this run
        if s.parent_id not in ids:
            s.parent_id = parent
        s.set({"replayable": False, "observed": True})
        current.spans.append(s)


def http_agent(url: str, **options: Any) -> HttpAgent:
    """A project's `build` for an agent served over HTTP (see the module doc), e.g.

    project = fd.Project("support", fd.http_agent("http://127.0.0.1:61020", command="npm run agent-server"),
                         base_config, cases, scorer, space)
    """
    return HttpAgent(url, **options)
