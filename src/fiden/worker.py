"""`fiden worker`: run `fiden loop` and `fiden monitor` jobs for a control plane (fiden cloud), inside your
infrastructure.

    export FIDEN_WORKER_TOKEN=fdw_...          # from the cloud's Workers page; shown once
    fiden worker --server https://cloud.fiden.ai

The worker asks for jobs (a long poll), runs each with the same engine as `fiden loop` (`tick`,
`optimize`) or `fiden monitor` (`monitor`, and `improve` for a confirmed drift), keeps the job's lease
alive with heartbeats, streams events, and sends a report when it is done. Labels people gave in the
cloud's annotation queue are fetched at the start of each job and written to the local label store.
The protocol is in docs/worker-protocol.md.

What leaves this machine is a summary: counts, rates, latency percentiles, token and cost totals,
failure-type labels and descriptions, the judge's model and audit counts, the label queue's size,
gate statistics, changed config values and the pull-request link, every text field passed through
the privacy filter ([privacy] in fiden.toml) first. Traces, inputs, outputs, tests and keys stay
here; short failure examples are sent only if the project opts in ([worker] examples = true), and the
annotation queue's outputs (redacted) only with [worker] annotation = true."""

from __future__ import annotations

import json
import threading
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from typing import Any

from fiden import __version__

PROTOCOL = 1


class ServerError(RuntimeError):
    def __init__(self, status: int, message: str):
        super().__init__(f"{status}: {message}")
        self.status = status


class Client:
    def __init__(self, server: str, token: str, timeout: float = 30):
        self.server, self.token, self.timeout = server.rstrip("/"), token, timeout

    def call(self, path: str, body: dict | None = None, timeout: float | None = None) -> tuple[int, Any]:
        req = urllib.request.Request(
            self.server + path,
            data=json.dumps(body or {}, default=str).encode(),
            method="POST",
            headers={
                "Authorization": f"Bearer {self.token}",
                "Content-Type": "application/json",
                "User-Agent": f"fiden-worker/{__version__}",
            },  # fmt: skip
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout or self.timeout) as r:  # noqa: S310
                data = r.read()
                return r.status, (json.loads(data) if data else None)
        except urllib.error.HTTPError as exc:
            try:
                msg = json.loads(exc.read() or b"{}").get("error") or exc.reason
            except (json.JSONDecodeError, AttributeError):
                msg = exc.reason
            raise ServerError(exc.code, str(msg)) from exc


def _scrub(value: Any, redact: Callable[[str], str], limit: int = 500) -> Any:
    if isinstance(value, str):
        text = redact(value)
        return text if len(text) <= limit else text[:limit] + "…"
    if isinstance(value, dict):
        return {k: _scrub(v, redact, limit) for k, v in value.items()}
    if isinstance(value, list):
        return [_scrub(v, redact, limit) for v in value]
    return value


EXAMPLES_PER_TYPE = 2
EXAMPLE_CHARS = 500


VIEW_CHARS = 4000


def _queue_summary(q: dict, redact: Callable[[str], str], annotation: bool) -> dict:
    """The annotation queue as it may leave: counts, and per item its opaque key (a hash of the output),
    stratum and reasons; never the trace id. The output itself (`view`) only with `annotation`, redacted."""
    out = {k: v for k, v in q.items() if k != "items"}
    items = []
    for it in (q.get("items") or [])[:200]:
        row = {k: it.get(k) for k in ("key", "stratum", "random", "unit")}
        row["reasons"] = [_scrub(str(x), redact, 300) for x in (it.get("reasons") or [])][:6]
        if annotation and isinstance(it.get("view"), dict):
            row["view"] = _scrub(it["view"], redact, VIEW_CHARS)
        items.append(row)
    out["items"] = items
    out["annotation"] = annotation
    return out


def summary(
    report: dict, redact: Callable[[str], str], examples: bool = False, annotation: bool = False
) -> dict:
    """The report as it may leave the machine (see the module doc). Failure examples are text from traces:
    dropped unless `examples` (the project opted in), and then redacted and cut short like every string.
    The annotation queue's outputs likewise need `annotation`."""
    r = dict(report)
    queue = r.pop("queue", None)
    if isinstance(r.get("clusters"), list):  # a cluster's suggested file is a local path
        r["clusters"] = [{k: v for k, v in c.items() if k != "suggested_file"} if isinstance(c, dict) else c
                         for c in r["clusters"]]  # fmt: skip
    if r.get("optimize"):
        r["optimize"] = {k: v for k, v in r["optimize"].items() if k != "report"}  # a local path
    if r.get("change"):
        r["change"] = {k: r["change"].get(k) for k in ("kind", "url", "branch", "number", "state")}
    # the worker's own settings, not text from traces: kept as they are (the redactor would turn the
    # review UI's 127.0.0.1 into a placeholder), only cut short
    own = {}
    if isinstance(r.get("labeling"), dict):
        r["labeling"] = dict(r["labeling"])
        own["labeling"] = {"review_url": r["labeling"].pop("review_url", None)}
    if isinstance(r.get("judge"), dict):
        r["judge"] = dict(r["judge"])
        own["judge"] = {k: r["judge"].pop(k, None) for k in ("model", "agent_model")}
        if isinstance(r["judge"].get("audit"), dict):
            r["judge"]["audit"] = dict(r["judge"]["audit"])
            own["audit"] = r["judge"]["audit"].pop("view", None)
    keys = ("key", "label", "description", "count", "rate", "status", "recent", "recent_rate")
    r["types"] = [{k: t.get(k) for k in keys if k in t} | (
                   {"examples": [str(e) for e in (t.get("examples") or [])][:EXAMPLES_PER_TYPE]} if examples else {})
                  for t in r.get("types") or []]  # fmt: skip
    out = _scrub(r, redact, EXAMPLE_CHARS)
    if isinstance(queue, dict):
        out["queue"] = _queue_summary(_scrub({k: v for k, v in queue.items() if k != "items"}, redact) | {
            "items": queue.get("items") or []}, redact, annotation)  # fmt: skip
    keep = lambda v: v[:300] if isinstance(v, str) else None  # noqa: E731
    if "labeling" in own:
        out["labeling"]["review_url"] = keep(own["labeling"]["review_url"])
    if "judge" in own:
        out["judge"].update({k: keep(v) for k, v in own["judge"].items()})
        if isinstance(out["judge"].get("audit"), dict):
            out["judge"]["audit"]["view"] = keep(own.get("audit"))
    return out


class Worker:
    def __init__(
        self,
        client: Client,
        name: str,
        projects: dict[str, str],
        make_loop: Callable[[str, dict, Callable[[dict], None]], Any],
        redact: Callable[[str], str] = lambda s: s,
        heartbeat_s: float = 60,
        wait_s: int = 25,
        log: Callable[[str], None] | None = None,
        examples: bool = False,
        runners: dict[str, Callable[[str, dict, Callable[[dict], None]], dict]] | None = None,
        on_labels: Callable[[str, list[dict]], list[str]] | None = None,
        annotation: bool = False,
    ):
        """`projects` maps each project name this worker runs to its spec; `make_loop(name, params,
        on_event)` builds the Loop for one `tick` or `optimize` job. `runners` maps other job kinds
        (`monitor`, `improve`) to a function (name, params, on_event) -> report. `on_labels(name, labels)`
        stores labels people gave in the cloud and returns the ids it stored."""
        self.client, self.name, self.projects, self.make_loop = client, name, projects, make_loop
        self.redact, self.heartbeat_s, self.wait_s = redact, heartbeat_s, wait_s
        self.examples = examples  # the project opted in to sending short redacted failure examples
        self.annotation = annotation  # ... and the annotation queue's outputs
        self.runners = dict(runners or {})
        self.on_labels = on_labels
        self.labels_supported = True
        # flushed: a worker usually runs under Docker or systemd, where output is not a terminal
        self.log = log or (lambda m: print(time.strftime("%Y-%m-%d %H:%M:%S"), m, flush=True))
        self.worker_id: str | None = None

    def hello(self) -> None:
        _, data = self.client.call("/api/v1/worker/hello", {
            "name": self.name, "fiden_version": __version__, "protocol": PROTOCOL,
            "projects": [{"name": n, "spec": s} for n, s in self.projects.items()], "kinds": self.kinds,
        })  # fmt: skip
        self.worker_id = data["worker_id"]
        self.wait_s = int(data.get("poll_s") or self.wait_s)

    @property
    def kinds(self) -> list[str]:
        return ["tick", "optimize", *(k for k in self.runners if k not in ("tick", "optimize"))]

    def sync_labels(self, project: str) -> int:
        """Fetch the labels people gave in the cloud for `project`, store them, and acknowledge them:
        how many were stored. A server without the endpoint (404) is not asked again."""
        if self.on_labels is None or not self.labels_supported:
            return 0
        try:
            _, data = self.client.call(
                "/api/v1/worker/labels", {"worker_id": self.worker_id, "project": project}
            )
        except ServerError as exc:
            if exc.status == 404:
                self.labels_supported = False
            else:
                self.log(f"could not fetch labels: {exc}")
            return 0
        except OSError as exc:
            self.log(f"could not fetch labels: {exc}")
            return 0
        labels = [x for x in ((data or {}).get("labels") or []) if isinstance(x, dict)]
        if not labels:
            return 0
        stored = self.on_labels(project, labels)
        done = [str(x.get("id")) for x in labels if str(x.get("id")) in set(map(str, stored))]
        with_errors = len(labels) - len(done)
        try:  # labels that could not be stored (the output is gone) are acknowledged too, as dropped
            self.client.call("/api/v1/worker/labels", {"worker_id": self.worker_id, "project": project,
                             "ack": done, "dropped": [str(x.get("id")) for x in labels if str(x.get("id")) not in done]})  # fmt: skip
        except (ServerError, OSError) as exc:
            self.log(f"could not acknowledge {len(done)} labels (they will come again): {exc}")
        if with_errors:
            self.log(f"{with_errors} labels from the cloud matched no queued output here and were dropped")
        return len(done)

    def claim(self) -> dict | None:
        status, data = self.client.call("/api/v1/worker/jobs/claim", {"worker_id": self.worker_id,
                                        "wait_s": self.wait_s}, timeout=self.wait_s + 15)  # fmt: skip
        return None if status == 204 or not data else data.get("job")

    def run_job(self, job: dict) -> bool:
        """Run one claimed job; True if it was finished and reported."""
        jid = job["id"]
        base = f"/api/v1/worker/jobs/{jid}"
        lost = threading.Event()  # the lease is gone: someone else may run it now
        done = threading.Event()
        pending: list[dict] = []
        lock = threading.Lock()

        def flush() -> None:
            with lock:
                batch, pending[:] = list(pending), []
            if batch and not lost.is_set():
                try:
                    self.client.call(f"{base}/events", {"events": [_scrub(e, self.redact) for e in batch]})
                except (ServerError, OSError) as exc:
                    self.log(f"could not send {len(batch)} events: {exc}")

        def beat() -> None:
            while not done.wait(self.heartbeat_s):
                try:
                    self.client.call(f"{base}/heartbeat", {})
                except ServerError as exc:
                    if exc.status == 409:
                        lost.set()
                        self.log(f"job {jid}: the lease was lost; its result will not be sent")
                        return
                except OSError:
                    pass  # a network blip: the next beat may still be within the lease
                flush()

        def on_event(ev: dict) -> None:
            with lock:
                pending.append(ev)

        try:  # confirm the job at once: an unconfirmed claim goes back to the queue after ack_s
            self.client.call(f"{base}/heartbeat", {})
        except ServerError as exc:
            if exc.status in (404, 409):
                self.log(f"job {jid}: no longer ours ({exc}); skipped")
                return False
            raise
        threading.Thread(target=beat, daemon=True).start()
        self.log(f"job {jid}: {job['kind']} for {job['project']}")
        report, error = None, None
        try:
            if job["project"] not in self.projects:
                raise ValueError(f"this worker does not run project {job['project']!r}")
            if job["kind"] not in self.kinds:
                raise ValueError(f"this worker does not run {job['kind']!r} jobs")
            self.sync_labels(job["project"])
            if job["kind"] in self.runners:
                report = self.runners[job["kind"]](job["project"], job.get("params") or {}, on_event)
            else:
                loop = self.make_loop(job["project"], job.get("params") or {}, on_event)
                report = loop.tick(force_optimize=job["kind"] == "optimize")
        except Exception as exc:  # reported to the server, never crashes the worker
            error = f"{type(exc).__name__}: {exc}"[:2000]
        finally:
            done.set()
        flush()
        if lost.is_set():
            return False
        body = {"ok": error is None,
                "report": summary(report, self.redact, self.examples, self.annotation) if report else None,
                "error": self.redact(error) if error else None}  # fmt: skip
        self.client.call(f"{base}/finish", body)
        self.log(f"job {jid}: " + ("done" if error is None else f"failed: {error}"))
        return True

    def run_forever(self, stop: threading.Event | None = None) -> None:
        stop = stop or threading.Event()
        backoff = 1.0
        while not stop.is_set():
            try:
                if self.worker_id is None:
                    self.hello()
                    self.log(f"connected to {self.client.server} as {self.name}; waiting for jobs")
                job = self.claim()
                backoff = 1.0
                if job:
                    self.run_job(job)
            except ServerError as exc:
                if exc.status == 401:
                    raise SystemExit("the server refused this worker's token (revoked or wrong): "
                                     "make a new one on the Workers page") from exc  # fmt: skip
                self.worker_id = None if exc.status in (404, 410) else self.worker_id
                self.log(f"server error {exc}; retrying in {backoff:.0f}s")
                stop.wait(backoff)
                backoff = min(backoff * 2, 60)
            except OSError as exc:
                self.log(f"cannot reach {self.client.server} ({exc}); retrying in {backoff:.0f}s")
                stop.wait(backoff)
                backoff = min(backoff * 2, 60)
