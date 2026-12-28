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
from fiden.loop import LeaseLost
from fiden.tracing.http_api import safe_urlopen

PROTOCOL = 1
GONE = (404, 409)  # the job is not this worker's any more: re-queued, cancelled, or never was
FINISH_BACKOFF_MAX = 30.0


class ServerError(RuntimeError):
    def __init__(self, status: int, message: str):
        super().__init__(f"{status}: {message}")
        self.status = status


class Client:
    def __init__(self, server: str, token: str, timeout: float = 30):
        self.server, self.token, self.timeout = server.rstrip("/"), token, timeout

    def call(self, path: str, body: dict | None = None, timeout: float | None = None) -> tuple[int, Any]:
        req = urllib.request.Request(  # noqa: S310 - safe_urlopen refuses every scheme but http(s)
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
            with safe_urlopen(req, timeout=timeout or self.timeout) as r:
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
VIEW_FIELDS = {"unit": None, "title": None, "input": None, "output": None, "error": None,
               "steps": ("name", "input", "output"), "turns": ("user", "agent")}  # fmt: skip


def _queue_summary(q: dict, redact: Callable[[str], str], annotation: bool) -> dict:
    """The annotation queue as it may leave: counts, and per item its opaque key (a hash of the output),
    stratum and reasons; never the trace id. The output itself (`view`) only with `annotation`, redacted."""
    out = _scrub(_only(q, QUEUE_FIELDS), redact)
    items = []
    for it in (q.get("items") or [])[:200]:
        if not isinstance(it, dict):
            continue
        row = {k: it.get(k) for k in ("key", "stratum", "random", "unit")}
        row["reasons"] = [_scrub(str(x), redact, 300) for x in (it.get("reasons") or [])][:6]
        if annotation and isinstance(it.get("view"), dict):
            row["view"] = _scrub(_shape(it["view"], VIEW_FIELDS), redact, VIEW_CHARS)
        items.append(row)
    out["items"] = items
    out["annotation"] = annotation
    return out


# What a report may carry to the server (docs/worker-protocol.md#report): anything else the loop adds
# later stays here until it is added to the protocol and to this list.
REPORT_FIELDS = ("project", "traces_new", "scored", "window", "recent", "types", "tests", "optimize",
                 "change", "cost", "duration_s", "period", "outcomes", "latency", "usage", "sample", "judge",
                 "labeling", "graph")  # fmt: skip
OPTIMIZE_FIELDS = ("verdict", "base", "candidate", "delta", "ci", "change", "runs")
CHANGE_FIELDS = ("kind", "url", "branch", "number", "state")
JUDGE_FIELDS = ("model", "family", "agent_model", "agent_family", "same_family", "audit", "calibration")
LABELING_FIELDS = ("source", "queue", "labeled", "target", "strata", "review_url")
TYPE_FIELDS = ("key", "label", "description", "count", "rate", "status", "recent", "recent_rate")


# `fiden monitor` and `improve` reports (docs/worker-protocol.md#monitor-report, #improve-report), field
# by field: a tuple keeps those keys (their values numbers, strings or lists of numbers), a dict maps a key
# to its own shape; a list is shaped item by item. The annotation queue is shaped by `_queue_summary`.
_COMPARISON = {"key": None, "kind": None, "label": None, "bad": None, "alpha": None, "status": None,
               "reference": ("x", "n", "rate", "ci"), "recent": ("x", "n", "rate", "cs"), "delta": None,
               "delta_ci": None, "ci_level": None, "at": None, "raised_at": None}  # fmt: skip
MONITOR_REPORT = {
    "kind": None, "project": None, "traces_new": None,
    "scoring": {"rate": None, "rate_note": None, "seen": None, "sampled_today": None, "scored": None,
                "reused": None, "duplicates": None, "cancelled": None, "not_sampled": None, "unscorable": None,
                "budget": ("daily", "used_today", "skipped_today", "exhausted_at")},
    "sessions": ("judged", "pending", "waiting_for_budget"),
    "epoch": {"number": None, "start": None, "reason": None, "alpha": None, "reference": ("from", "to", "runs"),
              "min_samples": None, "min_effect": None, "carried_alarms": None},
    "drift": _COMPARISON, "alarms": _COMPARISON, "open_alarms": _COMPARISON, "drift_note": None,
    # a cluster's nearest test cases are named by id: test cases stay here
    "clusters": {"key": None, "label": None, "description": None, "count": None, "rate": None,
                 "in_reference": None, "covered": ("test", "similarity", "drafted"), "flags": None,
                 "suggestion": None},
    "period": ("start", "end"), "duration_s": None, "cost": ("judge_calls",),
}  # fmt: skip
QUEUE_FIELDS = ("kind", "queue", "labeled", "target", "strata", "random_waiting", "rebuilt")
IMPROVE_REPORT = {
    "kind": None, "metric": None, "status": None, "message": None, "failures": None,
    "alarm": _COMPARISON, "clusters": ("label", "description", "size"),
    "tests": ("testset", "cases", "confirmed", "needed", "review"), "loop": None,
    "ledger": ("fingerprint", "used", "limit", "left"),
    "optimize": {**dict.fromkeys(OPTIMIZE_FIELDS), "change": None, "stop": None, "next_step": None,
                 "refused": None, "steps": ("n", "node", "verdict", "reason", "change", "delta", "ci", "runs",
                                            "gated", "at")},
    "change": CHANGE_FIELDS, "duration_s": None,
}  # fmt: skip
SHAPES = {"monitor": MONITOR_REPORT, "improve": IMPROVE_REPORT}


def _only(value: Any, keys: tuple[str, ...]) -> Any:
    return {k: value[k] for k in keys if k in value} if isinstance(value, dict) else value


def _shape(value: Any, spec: Any) -> Any:
    """`value` cut to `spec` (see MONITOR_REPORT)."""
    if spec is None:
        return value
    if isinstance(value, list):
        return [_shape(v, spec) for v in value if isinstance(v, dict)]
    if not isinstance(value, dict):
        return None
    if isinstance(spec, tuple):
        return _only(value, spec)
    return {k: _shape(value[k], sub) for k, sub in spec.items() if k in value}


def summary(
    report: dict, redact: Callable[[str], str], examples: bool = False, annotation: bool = False
) -> dict:
    """The report as it may leave the machine (see the module doc): only the protocol's fields, every
    string redacted and cut short. Failure examples are text from traces: dropped unless `examples`
    (the project opted in), and then redacted and cut short like every string. The annotation queue's
    outputs likewise need `annotation`."""
    if report.get("kind") in SHAPES:
        out = _scrub(_shape(report, SHAPES[report["kind"]]), redact, EXAMPLE_CHARS)
        if report["kind"] == "monitor" and isinstance(report.get("queue"), dict):
            out["queue"] = _queue_summary(report["queue"], redact, annotation)
        return out
    r = {k: report[k] for k in REPORT_FIELDS if k in report}
    r["optimize"] = _only(r.get("optimize"), OPTIMIZE_FIELDS) if r.get("optimize") else r.get("optimize")
    r["change"] = (
        {k: r["change"].get(k) for k in CHANGE_FIELDS} if isinstance(r.get("change"), dict) else None
    )
    # the worker's own settings, not text from traces: kept as they are (the redactor would turn the
    # review UI's 127.0.0.1 into a placeholder), only cut short. The agent's model is read from the
    # traces when [judge] agent_model is not set, so it is redacted like any text from them.
    own = {}
    if isinstance(r.get("labeling"), dict):
        r["labeling"] = _only(r["labeling"], LABELING_FIELDS)
        own["labeling"] = {"review_url": r["labeling"].pop("review_url", None)}
    if isinstance(r.get("judge"), dict):
        r["judge"] = _only(r["judge"], JUDGE_FIELDS)
        own["judge"] = {"model": r["judge"].pop("model", None)}
        if isinstance(r["judge"].get("audit"), dict):
            r["judge"]["audit"] = dict(r["judge"]["audit"])
            own["audit"] = r["judge"]["audit"].pop("view", None)
    r["types"] = [{k: t.get(k) for k in TYPE_FIELDS if k in t} | (
                   {"examples": [str(e) for e in (t.get("examples") or [])][:EXAMPLES_PER_TYPE]} if examples else {})
                  for t in r.get("types") or [] if isinstance(t, dict)]  # fmt: skip
    out = _scrub(r, redact, EXAMPLE_CHARS)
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
        runners: dict[str, Callable[..., Any]] | None = None,
        on_labels: Callable[[str, list[dict]], list[str]] | None = None,
        annotation: bool = False,
    ):
        """`projects` maps each project name this worker runs to its spec; `make_loop(name, params,
        on_event, should_stop=, confirm_lease=)` builds the Loop for one `tick` or `optimize` job.
        `runners` maps other job kinds (`monitor`, `improve`) to a function with the same arguments that
        builds the job: its `run(commit=False)` makes the report, its `commit()` (if any) runs once the
        server has it, as `Loop.tick` and `Loop.commit` do. `on_labels(name, labels)` stores labels people
        gave in the cloud and returns the ids it stored."""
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
        """Run one claimed job; True if it was finished and reported.

        The lease is checked all along: a heartbeat every `heartbeat_s`, the loop's steps stop when
        it is lost, and one more heartbeat right before shipping a change. On 404 or 409 (from a
        heartbeat, events or finish) the job is someone else's now: nothing more is shipped or sent,
        and the result is dropped. A finish that fails (5xx, the network) is sent again, the same
        body (the server counts it once), with backoff, while the lease lasts. The traces the job
        read count as read only once the finish is accepted, so a lost report is made again."""
        jid = job["id"]
        base = f"/api/v1/worker/jobs/{jid}"
        lost = threading.Event()  # the lease is gone: someone else may run it now
        done = threading.Event()
        pending: list[dict] = []
        lock = threading.Lock()
        lease = {"until": time.monotonic() + float(job.get("ack_s") or 30)}

        def gone(exc: ServerError, what: str) -> bool:
            if exc.status in GONE and not lost.is_set():
                lost.set()
                self.log(f"job {jid}: the lease was lost ({what}: {exc}); its result will not be sent")
            return exc.status in GONE

        def heartbeat() -> bool:
            """One lease check: True on 200 (and the lease runs `lease_s` from now)."""
            if lost.is_set():
                return False
            try:
                _, data = self.client.call(f"{base}/heartbeat", {})
            except ServerError as exc:
                gone(exc, "heartbeat")
                return False
            except OSError:
                return False  # a network blip: the next beat may still be within the lease
            lease_s = (data or {}).get("lease_s") if isinstance(data, dict) else None
            lease["until"] = time.monotonic() + float(lease_s or job.get("lease_s") or 600)
            return True

        def flush() -> None:
            with lock:
                batch, pending[:] = list(pending), []
            if batch and not lost.is_set():
                try:
                    self.client.call(f"{base}/events", {"events": [_scrub(e, self.redact) for e in batch]})
                except ServerError as exc:
                    if not gone(exc, "events"):
                        self.log(f"could not send {len(batch)} events: {exc}")
                except OSError as exc:
                    self.log(f"could not send {len(batch)} events: {exc}")

        def beat() -> None:
            while not done.wait(self.heartbeat_s) and not lost.is_set():
                heartbeat()
                flush()

        def on_event(ev: dict) -> None:
            with lock:
                pending.append(ev)

        # confirm the job at once: an unconfirmed claim goes back to the queue after ack_s
        try:
            self.client.call(f"{base}/heartbeat", {})
        except ServerError as exc:
            if exc.status in GONE:
                self.log(f"job {jid}: no longer ours ({exc}); skipped")
                return False
            raise
        lease["until"] = time.monotonic() + float(job.get("lease_s") or 600)
        threading.Thread(target=beat, daemon=True).start()
        self.log(f"job {jid}: {job['kind']} for {job['project']}")
        report, error, loop = None, None, None
        try:
            try:
                if job["project"] not in self.projects:
                    raise ValueError(f"this worker does not run project {job['project']!r}")
                if job["kind"] not in self.kinds:
                    raise ValueError(f"this worker does not run {job['kind']!r} jobs")
                self.sync_labels(job["project"])
                lease_kw = {"should_stop": lost.is_set, "confirm_lease": heartbeat}
                if job["kind"] in self.runners:
                    loop = self.runners[job["kind"]](
                        job["project"], job.get("params") or {}, on_event, **lease_kw
                    )
                    report = loop.run(commit=False)
                else:
                    loop = self.make_loop(job["project"], job.get("params") or {}, on_event, **lease_kw)
                    report = loop.tick(force_optimize=job["kind"] == "optimize", commit=False)
            except LeaseLost as exc:
                lost.set()
                self.log(f"job {jid}: stopped: {exc}")
            except Exception as exc:  # reported to the server, never crashes the worker
                error = f"{type(exc).__name__}: {exc}"[:2000]
            flush()
            if lost.is_set():
                return False
            body = {"ok": error is None,
                    "report": summary(report, self.redact, self.examples, self.annotation) if report else None,
                    "error": self.redact(error) if error else None}  # fmt: skip
            if not self._finish(base, jid, body, lost, lease):
                return False
            if loop is not None and hasattr(loop, "commit"):
                loop.commit()  # the server has the report: the traces it covers count as read
            self.log(f"job {jid}: " + ("done" if error is None else f"failed: {error}"))
            return True
        finally:
            done.set()

    def _finish(self, base: str, jid: str, body: dict, lost: threading.Event, lease: dict) -> bool:
        """Send the finish until it is accepted (True), the job is gone, or the lease ends (False).
        The heartbeat thread keeps the lease alive meanwhile."""
        delay = min(1.0, FINISH_BACKOFF_MAX)
        while not lost.is_set():
            try:
                self.client.call(f"{base}/finish", body)
                return True
            except ServerError as exc:
                if exc.status in GONE:
                    lost.set()
                    self.log(f"job {jid}: the lease was lost (finish: {exc}); its result was not recorded")
                    return False
                if exc.status < 500 and exc.status != 429:
                    self.log(f"job {jid}: the server refused the finish ({exc}); not sent again")
                    return False
                why = str(exc)
            except OSError as exc:
                why = f"{type(exc).__name__}: {exc}"
            if time.monotonic() + delay >= lease["until"]:
                self.log(f"job {jid}: could not send the finish before the lease ends ({why}); giving up")
                return False
            self.log(f"job {jid}: finish failed ({why}); sending it again in {delay:.0f}s")
            lost.wait(delay)
            delay = min(delay * 2, FINISH_BACKOFF_MAX)
        return False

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
