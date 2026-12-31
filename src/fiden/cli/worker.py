"""`fiden worker`."""

from __future__ import annotations

import os
from pathlib import Path

from fiden.cli._common import _budget, _settings
from fiden.cli.loop import _loop
from fiden.cli.monitor import _improve_cases, _monitor


def _worker_budget(a, st, spec) -> None:
    """fiden worker runs what a remote server asks for, with this machine's keys: it needs a local
    ceiling on model spend (and, with a project to optimize, on agent runs) before it takes a job."""
    budget = _budget(a)
    a._budget = None
    missing = []
    if not (budget.llm_calls or budget.llm_usd):
        missing.append("model calls ([budget] llm_calls or llm_usd, or --max-llm-calls/--max-llm-usd)")
    if spec and not (budget.agent_runs or st.loop.get("max_runs")):
        missing.append("agent runs ([budget] agent_runs or [loop] max_runs, or --max-runs)")
    if missing:
        raise SystemExit("fiden worker needs a local budget, the most a job from the server may spend: set "
                         + " and ".join(missing))  # fmt: skip


def cmd_worker(a) -> int:
    import socket

    from fiden.project import load_project
    from fiden.worker import Client, Worker

    st = _settings(a)
    spec = a.project or st.project
    if not spec and not st.name:
        raise SystemExit("fiden worker runs a project: set `project` (or, to only monitor traces, `name`) in "
                         "fiden.toml, or pass --project")  # fmt: skip
    token = os.environ.get(a.token_env)
    if not token:
        raise SystemExit(f"${a.token_env} is not set: make a worker token on the cloud's Workers page")
    _worker_budget(a, st, spec)
    name = load_project(spec).name if spec else st.name
    redact = lambda text: text  # noqa: E731
    if st.pii or st.pii_patterns:
        from fiden.redact import Redactor

        redact = Redactor(st.pii, st.pii_patterns).redact
    annotation = bool(st.worker.get("annotation"))

    def monitor_job(project, params, on_event, should_stop=None, confirm_lease=None):
        from types import SimpleNamespace

        from fiden.online import item_view, queued_traces

        mon = _monitor(a, params, on_event, should_stop=should_stop)

        def run(commit: bool = False) -> dict:
            report = mon.run(commit=commit)
            if annotation and isinstance(report.get("queue"), dict):  # opted in: the queued outputs, readable
                traces = queued_traces(st)
                for it in report["queue"].get("items") or []:
                    if (t := traces.get(it.get("trace_id"))) is not None:
                        it["view"] = item_view(t, st.redact)
            return report

        return SimpleNamespace(run=run, commit=mon.commit)

    def improve_job(project, params, on_event, should_stop=None, confirm_lease=None):
        from types import SimpleNamespace

        from fiden.drift_improve import improve

        params = dict(params)
        metric = params.pop("metric", None)
        if metric is not None and not isinstance(metric, str):
            raise ValueError(f"job param metric={metric!r}: not a drift metric key")
        cases = _improve_cases(params.pop("min_new_cases", None), params.pop("new_cases", None))
        # the loop's budget is the job's: the monitor's judges (its component judges) draw on it too
        loop = _loop(a, params, on_event, should_stop=should_stop, confirm_lease=confirm_lease)
        mon = _monitor(a, None, on_event, should_stop=should_stop, fresh_budget=False)
        return SimpleNamespace(
            run=lambda commit=False: improve(
                mon, loop, metric or None, min_new_cases=cases[0], new_cases=cases[1]
            )
        )

    def labels(project, items):
        from fiden.online import apply_labels

        return apply_labels(st, items)

    def loop_job(project, params, on_event, should_stop=None, confirm_lease=None):
        """A `tick` or `optimize` job: the job's lease reaches the loop, which stops between steps once
        it is lost and confirms it before shipping."""
        return _loop(a, params, on_event, should_stop=should_stop, confirm_lease=confirm_lease)

    from fiden.worker import JOBS_PER_DAY

    per_day = a.max_jobs_per_day or st.worker.get("jobs_per_day") or JOBS_PER_DAY
    worker = Worker(Client(a.server, token), a.name or socket.gethostname(), {name: spec or ""},
                    loop_job, redact=redact,
                    examples=bool(st.worker.get("examples")), annotation=annotation,
                    runners={"monitor": monitor_job, "improve": improve_job}, on_labels=labels,
                    jobs_per_day=per_day, state_dir=Path(st.workdir) / "worker")  # fmt: skip
    if a.once:  # one job if there is one: for cron, or to check the setup
        worker.hello()
        if worker.capped():
            print(f"no job run: {per_day} jobs ran today, the most [worker] jobs_per_day allows")
            return 0
        job = worker.claim()
        if job is None:
            print("no job waiting")
            return 0
        return 0 if worker.run_job(job) else 1
    worker.run_forever()
    return 0


def register(sub) -> None:
    p = sub.add_parser("worker", help="run loop jobs for fiden cloud, inside your infrastructure")
    p.add_argument(
        "--server",
        required=True,
        help="the control plane's URL (fiden cloud's control plane is not public yet)",
    )
    p.add_argument("--project", help="the project (default: project in fiden.toml)")
    p.add_argument("--name", help="how this worker is shown (default: the host name)")
    p.add_argument("--token-env", default="FIDEN_WORKER_TOKEN", help="environment variable with the token")
    p.add_argument(
        "--llm", help="the model for drafting tests and proposing fixes (default: draft_llm in fiden.toml)"
    )
    p.add_argument("--once", action="store_true", help="run one waiting job, then exit")
    p.add_argument("--max-llm-calls", type=int, help="model calls for this command, per job")
    p.add_argument("--max-llm-usd", type=float, help="model spend for this command, in USD, per job")
    p.add_argument("--max-runs", type=int, help="agent runs for this command, per job")
    p.add_argument("--max-jobs-per-day", type=int, metavar="N",
                   help="the most jobs to run per UTC day (default: [worker] jobs_per_day, else 200)")  # fmt: skip
    p.set_defaults(fn=cmd_worker)
