"""`fiden worker`: run `fiden loop` and `fiden monitor` jobs for a control plane (fiden cloud), inside your
infrastructure.

    export FIDEN_WORKER_TOKEN=fdw_...          # from the cloud's Workers page; shown once
    fiden worker --server https://<control-plane>  # fiden cloud's control plane is not public yet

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

import http.client
import json
import re
import threading
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from pathlib import Path
from typing import Any

from fiden import __version__
from fiden.loop import LeaseLost
from fiden.text import clip
from fiden.tracing.http_api import safe_urlopen

PROTOCOL = 1
JOBS_PER_DAY = 200  # default of [worker] jobs_per_day
GONE = (404, 409)  # the job is not this worker's any more: re-queued, cancelled, or never was
FINISH_BACKOFF_MAX = 30.0
FINISH_ATTEMPTS = 8  # a finish that never gets a readable answer: the job fails, its traffic is read again


class ServerError(RuntimeError):
    def __init__(self, status: int, message: str):
        super().__init__(f"{status}: {message}")
        self.status = status


class BadReply(OSError):
    """The server's answer could not be read: cut short, not JSON, or not the shape the protocol says (a
    proxy's error page with a 200, a connection dropped mid-body). Handled like a network error: the
    call is made again later, and a job whose finish never gets a readable answer fails cleanly."""


class Client:
    def __init__(self, server: str, token: str, timeout: float = 30):
        self.server, self.token, self.timeout = server.rstrip("/"), token, timeout

    def call(self, path: str, body: dict | None = None, timeout: float | None = None) -> tuple[int, Any]:
        """POST `body` to `path`: (status, the JSON reply or None for an empty body). An HTTP error
        raises ServerError; an unreadable reply BadReply (an OSError, like the network failing)."""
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
                status, data = r.status, r.read()
        except urllib.error.HTTPError as exc:
            try:
                reply = json.loads(exc.read() or b"{}")
                msg = (reply.get("error") if isinstance(reply, dict) else None) or exc.reason
            except (ValueError, OSError, http.client.HTTPException):
                msg = exc.reason
            raise ServerError(exc.code, str(msg)[:300]) from exc
        except http.client.HTTPException as exc:  # IncompleteRead, a bad status line: not an OSError
            raise BadReply(f"{path}: the reply was cut short or malformed ({type(exc).__name__})") from exc
        if not data:
            return status, None
        try:
            reply = json.loads(data)
        except ValueError as exc:  # JSONDecodeError, or bytes that are not UTF-8
            raise BadReply(f"{path}: the reply ({status}, {len(data)} bytes) is not JSON") from exc
        if not isinstance(reply, dict):
            raise BadReply(f"{path}: the reply ({status}) is JSON but not an object")
        return status, reply


# Absolute paths in text (an exception's message, a next step): they name the machine's user and
# layout. Each is cut to its last part, `…/agent.py`. URLs are left alone (a path in a URL follows its host).
_PATH = re.compile(r"(?<![\w.:/~\\-])(?:~|[A-Za-z]:)?[/\\](?:[^\s/\\'\"<>|:;,()\[\]{}`]+[/\\])+"
                   r"(?=[^\s/\\'\"<>|:;,()\[\]{}`]*)")  # fmt: skip


def scrub_paths(text: str) -> str:
    """`text` with each absolute path's directories replaced by `…/` (the file name is kept)."""
    return _PATH.sub("…/", text)


def _scrub(value: Any, redact: Callable[[str], str], limit: int = 500) -> Any:
    if isinstance(value, str):
        text = scrub_paths(redact(value))
        return clip(text, limit, one_line=False)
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


# What a report may carry to the server, field by field (docs/worker-protocol.md#report, #monitor-report,
# #improve-report): anything else the loop or the monitor adds later stays here until it is added to
# the protocol and to these shapes. A shape is
#   None        a leaf: a number, a string, a bool, or a list of those (lists of such lists too). A dict
#               or a list of dicts in a leaf's place is dropped: nothing nested leaves unless it is named;
#   SCALARS     a dict whose values are leaves (a config change, counts per stratum);
#   a tuple     a dict with those keys, each a leaf;
#   a dict      a dict with those keys, each with its own shape.
# A list in a dict's place is shaped item by item. Every string is then redacted, its absolute paths cut
# (`scrub_paths`) and cut short. The annotation queue is shaped by `_queue_summary`.
SCALARS = "scalars"
OPTIMIZE_FIELDS = ("verdict", "base", "candidate", "delta", "ci", "change", "runs")
CHANGE_FIELDS = ("kind", "url", "branch", "number", "state")
JUDGE_FIELDS = ("model", "family", "agent_model", "agent_family", "same_family", "audit", "calibration")
LABELING_FIELDS = ("source", "queue", "labeled", "target", "strata", "review_url")
TYPE_FIELDS = ("key", "label", "description", "count", "rate", "status", "recent", "recent_rate")
_COUNTS = ("total", "passed", "failed", "unscored")
_GRAPH_NODE = {
    **dict.fromkeys(("id", "name", "kind", "owner", "declared", "runs", "calls", "calls_per_run", "errors",
                     "error_rate", "scored", "passed", "pass_rate", "entry", "latency_p50_s", "latency_p90_s",
                     "tokens", "tokens_per_run", "cost_usd", "params", "fixable", "order")),
    "replay": ("hits", "misses", "fidelity"),
    "blame": {"rate": None, "ci": None, "fixed": None, "tried": None, "chance": ("rate", "ci", "fixed", "tried")},
    "clusters": ("key", "label", "size", "runs", "about"),
    "changes": ("at", "params", "delta", "ci", "source", "scope"),
}  # fmt: skip
TICK_REPORT = {
    "project": None, "traces_new": None, "scored": None, "window": _COUNTS, "recent": _COUNTS,
    "types": TYPE_FIELDS, "tests": ("draft", "confirmed", "drafted_now"),
    "optimize": {**dict.fromkeys(OPTIMIZE_FIELDS), "change": SCALARS},
    "change": CHANGE_FIELDS, "cost": ("llm_calls", "usd", "agent_runs"), "duration_s": None,
    "period": ("start", "end"), "outcomes": ("total", "cancelled", "errored"),
    "latency": ("n", "p50_s", "p90_s", "p99_s", "buckets"),
    "usage": ("runs", "input_tokens", "output_tokens", "tokens_p50", "tokens_p90", "cost_runs", "usd"),
    "sample": {"random": ("total", "passed", "failed"), "targeted": None, "unknown": None},
    "judge": {"model": None, "family": None, "agent_model": None, "agent_family": None, "same_family": None,
              "audit": ("judged", "evidence_short", "output_short", "calls_dropped", "evidence_shown_mean",
                        "failed", "failed_blind", "failed_missing_short", "failed_missing", "threshold", "view"),
              "calibration": {**dict.fromkeys(("labels", "agreement", "agreement_ci", "kappa", "false_pass",
                                               "false_pass_ci", "false_fail", "false_fail_ci")),
                              "corrected": ("pass_rate", "ci", "judge_says", "judged")}},
    "labeling": {"source": None, "queue": None, "labeled": None, "target": None, "strata": SCALARS,
                 "review_url": None},
    "graph": {**dict.fromkeys(("version", "fingerprint", "runs", "scored", "passed", "pass_rate", "data_truncated")),
              "attached": SCALARS, "nodes": _GRAPH_NODE, "edges": ("src", "dst", "kind", "count", "runs")},
}  # fmt: skip
_COMPARISON = {"key": None, "kind": None, "label": None, "bad": None, "alpha": None, "status": None,
               "reference": ("x", "n", "rate", "ci"), "recent": ("x", "n", "rate", "cs"), "delta": None,
               "delta_ci": None, "ci_level": None, "at": None, "raised_at": None,
               "traffic_rate": ("reference", "recent")}  # fmt: skip
MONITOR_REPORT = {
    "kind": None, "project": None, "traces_new": None,
    "scoring": {"rate": None, "rate_note": None, "seen": None, "sampled_today": None, "scored": None,
                "reused": None, "duplicates": None, "cancelled": None, "not_sampled": None, "unscorable": None,
                "over_budget": None, "unstamped": None, "quarantined": None,
                "budget": ("daily", "used_today", "skipped_today", "exhausted_at", "allowance")},
    "sessions": ("judged", "pending", "waiting_for_budget"),
    "epoch": {"number": None, "start": None, "reason": None, "alpha": None, "reference": ("from", "to", "runs"),
              "min_samples": None, "min_effect": None, "carried_alarms": None},
    "drift": _COMPARISON, "alarms": _COMPARISON, "open_alarms": _COMPARISON, "resolved": _COMPARISON,
    "drift_note": None,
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
    "optimize": {**dict.fromkeys(OPTIMIZE_FIELDS), "change": SCALARS, "stop": None, "next_step": None,
                 "refused": None, "steps": {**dict.fromkeys(("n", "node", "verdict", "reason", "delta", "ci",
                                                             "runs", "gated", "at")), "change": SCALARS}},
    "change": CHANGE_FIELDS, "duration_s": None,
}  # fmt: skip
SHAPES = {"monitor": MONITOR_REPORT, "improve": IMPROVE_REPORT}
REPORT_FIELDS = tuple(TICK_REPORT)


def _leaf(value: Any, depth: int = 0) -> Any:
    """A leaf as it may leave: a scalar, or a list of leaves (two levels at most); anything else None."""
    if value is None or isinstance(value, bool | int | float | str):
        return value
    if isinstance(value, list | tuple) and depth < 2:
        return [x for x in (_leaf(v, depth + 1) for v in value) if x is not None]
    return None


def _only(value: Any, keys: tuple[str, ...]) -> Any:
    return {k: _leaf(value[k]) for k in keys if k in value} if isinstance(value, dict) else None


def _shape(value: Any, spec: Any) -> Any:
    """`value` cut to `spec` (see TICK_REPORT)."""
    if spec is None:
        return _leaf(value)
    if isinstance(value, list):
        return [_shape(v, spec) for v in value if isinstance(v, dict)]
    if not isinstance(value, dict):
        return None
    if spec == SCALARS:
        return {str(k): _leaf(v) for k, v in value.items()}
    if isinstance(spec, tuple):
        return _only(value, spec)
    return {k: _shape(value[k], sub) for k, sub in spec.items() if k in value}


def summary(
    report: dict, redact: Callable[[str], str], examples: bool = False, annotation: bool = False
) -> dict:
    """The report as it may leave the machine (see the module doc): only the protocol's fields, at every
    level, every string redacted, its paths cut and cut short. Failure examples are text from traces:
    dropped unless `examples` (the project opted in), and then redacted and cut short like every string.
    The annotation queue's outputs likewise need `annotation`."""
    if report.get("kind") in SHAPES:
        out = _scrub(_shape(report, SHAPES[report["kind"]]), redact, EXAMPLE_CHARS)
        if report["kind"] == "monitor" and isinstance(report.get("queue"), dict):
            out["queue"] = _queue_summary(report["queue"], redact, annotation)
        return out
    r = _shape(report, TICK_REPORT)
    # the protocol's change always has its five keys (None when unknown), or is null
    r["change"] = (
        {k: r["change"].get(k) for k in CHANGE_FIELDS} if isinstance(r.get("change"), dict) else None
    )
    if examples:
        sources = [t for t in report.get("types") or [] if isinstance(t, dict)]
        for t, src in zip(r.get("types") or [], sources, strict=False):
            t["examples"] = [str(e) for e in (src.get("examples") or [])][:EXAMPLES_PER_TYPE]
    # the worker's own settings, not text from traces: kept as they are (the redactor would turn the
    # review UI's 127.0.0.1 into a placeholder), only cut short. The agent's model is read from the
    # traces when [judge] agent_model is not set, so it is redacted like any text from them.
    own = {}
    if isinstance(r.get("labeling"), dict):
        own["labeling"] = {"review_url": r["labeling"].pop("review_url", None)}
    if isinstance(r.get("judge"), dict):
        own["judge"] = {"model": r["judge"].pop("model", None)}
        if isinstance(r["judge"].get("audit"), dict):
            own["audit"] = r["judge"]["audit"].pop("view", None)
    out = _scrub(r, redact, EXAMPLE_CHARS)
    keep = lambda v: scrub_paths(v)[:300] if isinstance(v, str) else None  # noqa: E731
    if "labeling" in own:
        out["labeling"]["review_url"] = keep(own["labeling"]["review_url"])
    if "judge" in own:
        out["judge"].update({k: keep(v) for k, v in own["judge"].items()})
        if isinstance(out["judge"].get("audit"), dict):
            out["judge"]["audit"]["view"] = keep(own.get("audit"))
    return out


def error_text(exc: BaseException, redact: Callable[[str], str]) -> str:
    """A job's error as it may leave the machine: the exception's type and message, redacted (personal
    data, secrets), its absolute paths cut, and cut short. A traceback never leaves."""
    text = " ".join(f"{type(exc).__name__}: {exc}".split())  # one line
    return _scrub(text, redact, 500)


def _seconds(*values: Any, default: float = 600) -> float:
    """The first of `values` that is a positive number of seconds (a lease, an ack window), else `default`."""
    for v in values:
        if isinstance(v, int | float) and not isinstance(v, bool) and 0 < v < 86400:
            return float(v)
    return default


class Worker:
    def __init__(
        self,
        client: Client,
        name: str,
        projects: dict[str, str],
        make_loop: Callable[[str, dict, Callable[[dict], None]], Any],
        redact: Callable[[str], str] | None = None,
        heartbeat_s: float = 60,
        wait_s: int = 25,
        log: Callable[[str], None] | None = None,
        examples: bool = False,
        runners: dict[str, Callable[..., Any]] | None = None,
        on_labels: Callable[[str, list[dict]], Any] | None = None,
        annotation: bool = False,
        jobs_per_day: int | None = JOBS_PER_DAY,
        state_dir: str | Path | None = None,
    ):
        """`projects` maps each project name this worker runs to its spec; `make_loop(name, params,
        on_event, should_stop=, confirm_lease=)` builds the Loop for one `tick` or `optimize` job.
        `runners` maps other job kinds (`monitor`, `improve`) to a function with the same arguments that
        builds the job: its `run(commit=False)` makes the report, its `commit()` (if any) runs once the
        server has it, as `Loop.tick` and `Loop.commit` do. `on_labels(name, labels)` stores labels people
        gave in the cloud and returns the ids it stored (or `{"stored": [...], "dropped": [...]}`, dropped
        being labels that can never be stored, such as one without a verdict).

        `redact` filters every string that leaves (default: `fiden.redact`'s default kinds). At most
        `jobs_per_day` jobs are claimed per UTC day (None: no cap), counted in `state_dir` (shared by the
        workers of one work dir; in memory without one): a job's budget is this machine's bound per job,
        and this bounds how many jobs a server can ask for."""
        if redact is None:
            from fiden.redact import Redactor

            redact = Redactor().redact
        self.client, self.name, self.projects, self.make_loop = client, name, projects, make_loop
        self.redact, self.heartbeat_s, self.wait_s = redact, heartbeat_s, wait_s
        self.jobs_per_day = jobs_per_day
        self._jobs_path = Path(state_dir) / "jobs.json" if state_dir is not None else None
        self._jobs_mem: dict = {}
        self._capped_on: str | None = None  # the UTC day the cap was last logged for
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
        if not isinstance(data, dict) or not isinstance(data.get("worker_id"), str):
            raise BadReply("/api/v1/worker/hello: the reply has no worker_id")
        self.worker_id = data["worker_id"]
        poll = data.get("poll_s")
        if isinstance(poll, int | float) and not isinstance(poll, bool) and 0 < poll <= 300:
            self.wait_s = int(poll)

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
        got = (data or {}).get("labels")
        labels = [x for x in (got if isinstance(got, list) else []) if isinstance(x, dict)]
        if not labels:
            return 0
        result = self.on_labels(project, labels)
        stored, dropped = (result.get("stored") or [], result.get("dropped") or []) if isinstance(result, dict) \
            else (result or [], [])  # fmt: skip
        ids = [str(x.get("id")) for x in labels]
        done = [i for i in ids if i in set(map(str, stored))]
        gone = [i for i in ids if i in set(map(str, dropped)) and i not in done]
        # a label that matched nothing here (its output is not in this machine's queue or its history)
        # is not acknowledged: it comes again, and is stored once its output is known
        waiting = len(ids) - len(done) - len(gone)
        if done or gone:
            try:
                self.client.call("/api/v1/worker/labels", {"worker_id": self.worker_id, "project": project,
                                 "ack": done, "dropped": gone})  # fmt: skip
            except (ServerError, OSError) as exc:
                self.log(f"could not acknowledge {len(done)} labels (they will come again): {exc}")
        if gone:
            self.log(f"{len(gone)} labels from the cloud cannot be stored (no verdict) and were dropped")
        if waiting:
            self.log(f"{waiting} labels from the cloud matched no queued output here; kept on the server")
        return len(done)

    # -- the daily job cap ---------------------------------------------------------------------------
    def _jobs_today(self, add: int = 0) -> int:
        """Jobs claimed this UTC day (after adding `add`), shared through `state_dir` by the workers of
        one work dir."""
        from fiden import jsonl

        today = time.strftime("%Y-%m-%d", time.gmtime())
        if self._jobs_path is None:
            if self._jobs_mem.get("date") != today:
                self._jobs_mem = {"date": today, "count": 0}
            self._jobs_mem["count"] += add
            return self._jobs_mem["count"]
        with jsonl.locked(self._jobs_path.with_suffix(".lock")):
            try:
                rec = json.loads(self._jobs_path.read_text())
            except (OSError, ValueError):
                rec = {}
            if not isinstance(rec, dict) or rec.get("date") != today or not isinstance(rec.get("count"), int):
                rec = {"date": today, "count": 0}
            if add:
                rec["count"] += add
                tmp = self._jobs_path.with_suffix(".tmp")
                tmp.write_text(json.dumps(rec))
                tmp.replace(self._jobs_path)
            return rec["count"]

    def capped(self) -> bool:
        """Whether today's job cap is reached (logged once a day)."""
        if self.jobs_per_day is None or self._jobs_today() < self.jobs_per_day:
            return False
        today = time.strftime("%Y-%m-%d", time.gmtime())
        if self._capped_on != today:
            self._capped_on = today
            self.log(f"{self.jobs_per_day} jobs ran today, the most [worker] jobs_per_day allows: "
                     "no more jobs until 00:00 UTC")  # fmt: skip
        return True

    def claim(self) -> dict | None:
        """The next job, or None (none waiting, or today's job cap is reached). A claimed job counts
        against the cap whether it then succeeds or not."""
        if self.capped():
            return None
        status, data = self.client.call("/api/v1/worker/jobs/claim", {"worker_id": self.worker_id,
                                        "wait_s": self.wait_s}, timeout=self.wait_s + 15)  # fmt: skip
        job = None if status == 204 or not data else data.get("job")
        if job is None:
            return None
        if not isinstance(job, dict) or not isinstance(job.get("id"), str) or not job.get("id"):
            raise BadReply("/api/v1/worker/jobs/claim: the job has no id")
        self._jobs_today(add=1)
        return job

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
        lease = {"until": time.monotonic() + _seconds(job.get("ack_s"), default=30)}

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
            lease["until"] = time.monotonic() + _seconds((data or {}).get("lease_s"), job.get("lease_s"))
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
        except BadReply as exc:  # not confirmed: the claim goes back to the queue after ack_s
            self.log(f"job {jid}: could not confirm the job ({exc}); skipped")
            return False
        lease["until"] = time.monotonic() + _seconds(job.get("lease_s"))
        threading.Thread(target=beat, daemon=True).start()
        self.log(f"job {jid}: {job.get('kind')} for {job.get('project')}")
        report, error, loop = None, None, None
        try:
            try:
                if job.get("project") not in self.projects:
                    raise ValueError(f"this worker does not run project {job.get('project')!r}")
                if job.get("kind") not in self.kinds:
                    raise ValueError(f"this worker does not run {job.get('kind')!r} jobs")
                if not isinstance(job.get("params") or {}, dict):
                    raise ValueError("the job's params are not an object")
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
                error = error_text(exc, self.redact)
                self.log(f"job {jid}: {type(exc).__name__}: {exc}"[:2000])  # the full text stays in the log
            flush()
            if lost.is_set():
                return False
            body = {"ok": error is None,
                    "report": summary(report, self.redact, self.examples, self.annotation) if report else None,
                    "error": error}  # fmt: skip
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
        for attempt in range(1, FINISH_ATTEMPTS + 1):
            if lost.is_set():
                return False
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
            if attempt == FINISH_ATTEMPTS:
                self.log(f"job {jid}: the finish failed {attempt} times ({why}); giving up: the job is "
                         "not counted as done, and its traffic is read again by the next job")  # fmt: skip
                return False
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
                if self.capped():
                    stop.wait(min(600.0, 86400 - time.time() % 86400 + 1))  # until the next UTC day
                    continue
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
            except Exception as exc:  # noqa: BLE001 - a worker keeps running whatever one reply holds
                self.log(f"unexpected error {type(exc).__name__}: {exc}; retrying in {backoff:.0f}s")
                stop.wait(backoff)
                backoff = min(backoff * 2, 60)
