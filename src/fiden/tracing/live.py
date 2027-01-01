"""Live tracing: every span sent to `fiden ui` the moment it starts and ends, and a model's streamed
text as it arrives, so a run can be watched while it happens.

Off unless asked for: set `FIDEN_LIVE` to the address `fiden ui` prints (it is read when the first
trace starts), or call `fiden.tracing.live.enable(url)`:

    FIDEN_LIVE=http://127.0.0.1:4318 python my_agent.py

Inside an `@fd.llm` call that streams, `fd.stream_text(chunk)` shows each chunk on that span as it
arrives. The recorded trace is not changed by any of this: it is saved where it always was, whole,
when the run ends.

Sending never slows or breaks the agent. Events go on a bounded queue that one background thread
posts in batches (`POST {url}/v1/live`, JSON); when the queue is full, or `fiden ui` is not running,
events are dropped and counted (`dropped`), and the run goes on. Only a loopback address is
accepted: nothing is sent off the machine.
"""

from __future__ import annotations

import atexit
import contextlib
import json
import os
import queue
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from typing import Any

from fiden.httpd import LOOPBACK

ENV = "FIDEN_LIVE"
PATH = "/v1/live"
_BATCH = 256  # events per POST, at most
_QUEUE = 20_000  # events waiting, at most: past it they are dropped
_RETRY_S = 2.0  # after a failed POST, events are dropped (not queued) for this long


def _check(url: str) -> str:
    """`url` without a trailing slash, or ValueError when it is not an http URL on this machine."""
    u = urllib.parse.urlsplit(url.strip())
    if u.scheme != "http" or not u.hostname:
        raise ValueError(f"{ENV} must be an http:// address on this machine, like http://127.0.0.1:4318")
    if u.hostname.lower() not in LOOPBACK:
        raise ValueError(f"{ENV}: {u.hostname} is not this machine; fiden ui only listens on 127.0.0.1")
    return f"http://{u.netloc}{u.path.rstrip('/').removesuffix(PATH)}"


class Sender:
    """Posts live events to a `fiden ui` in the background. `send` never blocks and never raises."""

    def __init__(self, url: str, timeout: float = 2.0):
        self.url = _check(url)
        self.timeout = timeout
        self.sent = 0
        self.dropped = 0
        self._q: queue.Queue[dict | None] = queue.Queue(_QUEUE)
        self._down_until = 0.0
        self._idle = threading.Event()
        self._idle.set()
        self._thread = threading.Thread(target=self._run, name="fiden-live", daemon=True)
        self._thread.start()

    def send(self, event: dict) -> None:
        if time.monotonic() < self._down_until:
            self.dropped += 1
            return
        try:
            self._idle.clear()
            self._q.put_nowait(event)
        except queue.Full:
            self.dropped += 1

    def flush(self, timeout: float = 2.0) -> bool:
        """Wait up to `timeout` seconds for queued events to be posted. True when none are left."""
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if self._q.empty() and self._idle.wait(0.05):
                return True
        return False

    def _run(self) -> None:
        while True:
            first = self._q.get()
            if first is None:
                return
            batch = [first]
            while len(batch) < _BATCH:
                try:
                    nxt = self._q.get_nowait()
                except queue.Empty:
                    break
                if nxt is None:
                    self._post(batch)
                    return
                batch.append(nxt)
            self._post(batch)
            if self._q.empty():
                self._idle.set()

    def _post(self, batch: list[dict]) -> None:
        body = json.dumps({"events": batch}, default=str).encode()
        req = urllib.request.Request(  # noqa: S310 - http:// on loopback only (_check)
            self.url + PATH, body, {"Content-Type": "application/json"}, method="POST"
        )
        try:
            with _opener.open(req, timeout=self.timeout) as resp:
                resp.read()
            self.sent += len(batch)
        except (OSError, urllib.error.URLError, ValueError):
            self.dropped += len(batch)
            self._down_until = time.monotonic() + _RETRY_S

    def close(self) -> None:
        self.flush()
        with contextlib.suppress(queue.Full):
            self._q.put_nowait(None)


# a loopback address needs no proxy, and an HTTP(S)_PROXY in the environment must not get the traces
_opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

_sender: Sender | None = None
_checked = False
_lock = threading.Lock()


def enable(url: str | None = None) -> Sender:
    """Send live events to the `fiden ui` at `url` (default: `FIDEN_LIVE`)."""
    global _sender, _checked
    url = url or os.environ.get(ENV, "")
    if not url:
        raise ValueError(f"give the address fiden ui printed, or set {ENV}")
    with _lock:
        if _sender is not None:
            _sender.close()
        _sender = Sender(url)
        _checked = True
    return _sender


def disable() -> None:
    global _sender
    with _lock:
        if _sender is not None:
            _sender.close()
        _sender = None


def sender() -> Sender | None:
    """The active sender; the first call reads `FIDEN_LIVE`."""
    global _checked, _sender
    if _checked:
        return _sender
    with _lock:
        if not _checked:
            _checked = True
            url = os.environ.get(ENV, "").strip()
            if url:
                try:
                    _sender = Sender(url)
                except ValueError as exc:
                    import sys

                    print(f"[fiden] live tracing off: {exc}", file=sys.stderr)
    return _sender


@atexit.register
def _drain() -> None:  # a short script's last spans still reach the page
    if _sender is not None:
        _sender.flush(1.0)


# -- what the recorder sends -----------------------------------------------------------------------
def _head(t: Any) -> dict:
    return {"trace_id": t.trace_id, "name": t.name, "inputs": t.inputs, "start": t.start,
            "case_id": t.case_id, "meta": t.meta}  # fmt: skip


def trace_started(t: Any) -> None:
    s = sender()
    if s is not None:
        s.send({"type": "trace", "trace": _head(t)})


def span(t: Any, sp: Any) -> None:
    """A span started, or ended (its `end` is set)."""
    s = sender()
    if s is not None:
        s.send({"type": "span", "trace_id": t.trace_id, "span": sp.to_dict()})


def trace_ended(t: Any) -> None:
    s = sender()
    if s is not None:
        s.send({"type": "end", "trace": t.to_dict()})


def stream_text(text: str) -> None:
    """Show `text`, the next chunk of a streamed model reply, on the active span in `fiden ui`. Call it
    inside an `@fd.llm` call, once per chunk. Without live tracing on, it does nothing."""
    s = sender()
    if s is None or not text:
        return
    from fiden.tracing.recorder import current_span_id, current_trace

    t, sid = current_trace(), current_span_id()
    if t is not None and sid is not None:
        s.send({"type": "delta", "trace_id": t.trace_id, "span_id": sid, "text": str(text)})
