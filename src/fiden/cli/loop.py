"""`fiden loop`, and the Loop that `fiden monitor` and `fiden worker` jobs build."""

from __future__ import annotations

import os
import time

from fiden.cli._common import _budget, _design, _design_flag, _private, _settings, make_llm


def _shipper(st):
    from fiden.ship.shippers import BranchShipper, GitHubShipper

    cfg = st.loop
    if not cfg.get("config_file"):
        return None
    repo = st.root
    if cfg.get("github_repo"):
        token = os.environ.get(cfg.get("token_env", "GITHUB_TOKEN"))
        if not token:
            raise SystemExit(f"[loop] github_repo is set but ${cfg.get('token_env', 'GITHUB_TOKEN')} is not")
        return GitHubShipper(repo, cfg["config_file"], cfg["github_repo"], token, base=cfg.get("base", "main"),
                             remote=cfg.get("remote", "origin"), api=cfg.get("github_api", "https://api.github.com"))  # fmt: skip
    return BranchShipper(repo, cfg["config_file"], cfg.get("base"))


# A job's params (from fiden cloud) are requests, not orders: the worker spends this machine's model
# keys, so its own [loop] and [budget] settings are bounds a job can only tighten. A cap of 0 (or null)
# asks for nothing: the local cap holds (0 would otherwise read as "no limit" in places, or turn the
# job into a no-op nobody asked for).
_AT_MOST = ("window", "judge_sample", "draft_per_tick", "rounds", "max_runs", "max_llm_calls", "max_llm_usd")


_AT_LEAST = ("min_cases", "growth", "min_confirmed")


def _job_number(key: str, value) -> float:
    import math

    if isinstance(value, bool) or not isinstance(value, int | float) or not math.isfinite(value) or value < 0:
        raise ValueError(f"job param {key}={value!r}: not a non-negative number")
    return value


def _job_params(params: dict | None, caps: tuple[str, ...]) -> dict:
    """A job's params without the caps it leaves to this machine: a cap of 0 or null (see `_AT_MOST`)."""
    return {
        k: v
        for k, v in (params or {}).items()
        if not (k in caps and (v is None or (v == 0 and not isinstance(v, bool))))
    }


def _loop(a, params: dict | None = None, on_event=None, should_stop=None, confirm_lease=None):
    """A Loop for this command: settings, project (re-imported each tick), model, policy, shipper.
    `params` are a fiden cloud job's: each may only tighten this machine's own setting (`_AT_MOST`
    take the smaller value, `_AT_LEAST` the larger); `should_stop`/`confirm_lease` are the job's lease."""
    from fiden.loop import Loop, LoopPolicy
    from fiden.project import load_project

    st = _settings(a)
    spec = getattr(a, "project", None) or st.project
    policy_keys = {"window", "min_cases", "growth", "judge_sample", "draft_per_tick", "min_confirmed", "rounds",
                   "max_runs"}  # fmt: skip
    params = _job_params(params, _AT_MOST)
    unknown = set(params) - set(_AT_MOST) - set(_AT_LEAST)
    if unknown:
        raise ValueError(f"unknown loop settings {sorted(unknown)}")
    job = {k: _job_number(k, v) for k, v in params.items()}
    local = LoopPolicy().updated({k: v for k, v in st.loop.items() if k in policy_keys})
    tight = {}
    for k, v in job.items():
        if k in policy_keys and k != "max_runs":
            mine = getattr(local, k)
            v = min(mine, v) if k in _AT_MOST else max(mine, v)
            v = int(v) if isinstance(mine, int) and not isinstance(mine, bool) else v
            if k in _AT_MOST and not v:  # a cap that rounds to 0: the local one holds (see `_AT_MOST`)
                continue
            tight[k] = v
    policy = local.updated(tight)
    a._budget = None  # a fresh budget per tick
    budget = _budget(a)
    tighter = lambda mine, job: job if mine is None else min(mine, job)  # noqa: E731
    if int(job.get("max_llm_calls") or 0):
        budget.llm_calls = tighter(budget.llm_calls, int(job["max_llm_calls"]))
    if job.get("max_llm_usd"):
        budget.llm_usd = tighter(budget.llm_usd, float(job["max_llm_usd"]))
    llm = _private(make_llm(getattr(a, "llm", None) or st.draft_llm), a)
    runs = budget.agent_runs
    if int(job.get("max_runs") or 0):  # rounds to 0: the local cap holds
        runs = tighter(runs, int(job["max_runs"]))
    if runs:
        policy.max_runs = tighter(policy.max_runs, runs)
    return Loop(st, (lambda: load_project(spec, fresh=True)) if spec else None, llm, policy, _shipper(st),
                on_event=on_event, webhook=st.loop.get("webhook"), should_stop=should_stop,
                confirm_lease=confirm_lease, gate=_design(a))  # fmt: skip


def _print_tick(r: dict) -> None:
    w = r.get("window") or {}
    scored = w.get("passed", 0) + w.get("failed", 0)
    rate = f"{w['passed'] / scored:.1%} passed" if scored else "nothing scored yet"
    print(f"{r['traces_new']} new traces ({r['scored']} scored now); last {w.get('total', 0)}: {rate}")
    for t in r["types"][:8]:
        print(f"  {t['status']:<8} {t['count']:>4}  {t['label']}  ({t.get('recent', 0)} in this run)")
    tests = r.get("tests")
    if tests:
        print(f"tests: {tests['confirmed']} confirmed, {tests['draft']} waiting for review")
    if r.get("optimize"):
        o = r["optimize"]
        print(
            f"search: {o['verdict']}"
            + (f" ({o['base']:.1%} -> {o['candidate']:.1%})" if o.get("base") is not None else "")
        )
    if r.get("change"):
        c = r["change"]
        print(f"change: {c.get('url') or c.get('branch')} ({c.get('state')})")


def cmd_loop(a) -> int:
    if a.status:
        from fiden.loop import Loop, LoopState

        lp = Loop(_settings(a))
        state = LoopState.load(lp.state_path)
        when = (
            time.strftime("%Y-%m-%d %H:%M", time.localtime(state.last_tick)) if state.last_tick else "never"
        )
        print(f"{state.ticks} runs, last {when}; {len(state.window)} traces in the window")
        if state.change:
            print(
                f"waiting on: {state.change.get('url') or state.change.get('branch')} ({state.change.get('state')})"
            )
        for ev in lp.events(a.n):
            print(time.strftime("%m-%d %H:%M", time.localtime(ev["at"])), ev["message"])
        return 0
    every = a.every if a.every is not None else _settings(a).loop.get("every") if not a.once else None
    while True:
        loop = _loop(a)
        report = loop.tick(force_optimize=a.optimize_now)
        _print_tick(report)
        a.optimize_now = False
        if not every:
            return 0
        print(f"next run in {every} min (Ctrl-C to stop)", flush=True)
        try:
            time.sleep(float(every) * 60)
        except KeyboardInterrupt:
            return 0


def register(sub) -> None:
    p = sub.add_parser("loop", help="watch new traces, report failure types, draft tests, ship gated fixes")
    p.add_argument("project", nargs="?", help="the project (default: project in fiden.toml)")
    p.add_argument(
        "--llm", help="the model for drafting tests and proposing fixes (default: draft_llm in fiden.toml)"
    )
    p.add_argument("--once", action="store_true", help="one run, even if [loop] every is set")
    p.add_argument("--every", type=float, metavar="MIN", help="run every MIN minutes")
    p.add_argument("--optimize-now", action="store_true", help="search now, below the usual threshold")
    p.add_argument("--status", action="store_true", help="what the loop has seen and done")
    p.add_argument("-n", type=int, default=20, help="events shown by --status")
    p.add_argument("--max-llm-calls", type=int, help="model calls for this command, per run of the loop")
    p.add_argument(
        "--max-llm-usd", type=float, help="model spend for this command, in USD, per run of the loop"
    )
    p.add_argument("--max-runs", type=int, help="agent runs for this command, per run of the loop")
    _design_flag(p)
    p.set_defaults(fn=cmd_loop)
