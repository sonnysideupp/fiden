"""`fiden monitor`, and the Monitor that `fiden worker` jobs build."""

from __future__ import annotations

import json
import time
from pathlib import Path

from fiden.cli._common import _budget, _private, _settings, make_llm
from fiden.cli.loop import _job_number, _job_params, _loop

# A monitor job's params, like a loop job's, may only tighten this machine's [monitor] settings: less
# sampling and spend, more evidence before an alarm. The `_MONITOR_SHAPE` ones change what is looked at,
# not how much is spent or how sure an alarm is, and are taken as they come.
_MONITOR_AT_MOST = ("sample_rate", "daily_budget", "component_calls", "queue_size", "horizon_days", "alpha",
                    "max_llm_calls", "max_llm_usd")  # fmt: skip


_MONITOR_AT_LEAST = ("min_failures", "min_samples", "min_effect", "slot_after", "epoch_days")


_MONITOR_SHAPE = ("session_idle_minutes", "coverage_similarity", "random_share", "rebuild_queue_at",
                  "reference_days")  # fmt: skip


IMPROVE_MIN_NEW_CASES, IMPROVE_NEW_CASES = 3, 12  # the defaults of --min-new-cases and --new-cases


def _improve_cases(min_new: object = None, new: object = None) -> tuple[int, int]:
    """An improve job's (min_new_cases, new_cases): it may ask for more confirmed cases, or fewer drafted
    ones (each drafted case is a model call), never the other way."""
    lo, hi = IMPROVE_MIN_NEW_CASES, IMPROVE_NEW_CASES
    if min_new is not None:
        lo = max(lo, int(_job_number("min_new_cases", min_new)))
    if new:  # 0 or null: the local default
        hi = min(hi, int(_job_number("new_cases", new)))
    if lo > hi:
        raise ValueError(f"min_new_cases={lo} confirmed cases cannot come from new_cases={hi} drafted ones")
    return lo, hi


def _monitor_policy(cfg: dict, params: dict | None):
    """[monitor] in fiden.toml, then a job's `params` (each may only tighten it, see `_MONITOR_AT_MOST`)."""
    from fiden.drift import DriftPolicy
    from fiden.online import MonitorPolicy

    keys = set(MonitorPolicy.KEYS) | set(DriftPolicy().__dict__)
    try:
        local = MonitorPolicy().updated({k: v for k, v in cfg.items() if k in keys})
    except (ValueError, TypeError) as exc:
        raise SystemExit(f"fiden: [monitor] {exc}") from None
    params = {
        k: v
        for k, v in _job_params(params, _MONITOR_AT_MOST).items()
        if k not in ("max_llm_calls", "max_llm_usd")
    }
    unknown = set(params) - set(_MONITOR_AT_MOST) - set(_MONITOR_AT_LEAST) - set(_MONITOR_SHAPE)
    if unknown:
        raise ValueError(f"unknown monitor settings {sorted(unknown)}")
    tight = {}
    for k, v in params.items():
        v = _job_number(k, v)
        mine = getattr(local.drift if k in local.drift.__dict__ else local, k)
        if k in _MONITOR_AT_MOST and mine is not None:
            v = min(mine, v)
        elif k in _MONITOR_AT_LEAST:
            v = max(mine, v)
        whole = isinstance(mine, int) and not isinstance(mine, bool) or k == "daily_budget"
        v = int(v) if whole else float(v)
        if k in _MONITOR_AT_MOST and not v:  # rounds to 0: the local setting holds (see `_AT_MOST`)
            continue
        tight[k] = v
    return local.updated(tight)


def _monitor(a, params: dict | None = None, on_event=None, should_stop=None, fresh_budget: bool = True):
    """A Monitor for this command: settings, project, judges ([monitor] in fiden.toml), policy, budget.
    `params` are a fiden cloud job's (see `_monitor_policy`), `should_stop` the job's lease. With
    `fresh_budget=False` its models draw on the command's budget as it stands (an improve job's)."""
    from fiden.online import Monitor
    from fiden.project import load_project

    st = _settings(a)
    cfg = dict(st.monitor)
    caps = {k: _job_number(k, v) for k, v in _job_params(params, _MONITOR_AT_MOST).items()
            if k in ("max_llm_calls", "max_llm_usd")}  # fmt: skip
    policy = _monitor_policy(cfg, params)
    if fresh_budget:
        a._budget = None  # a fresh budget per run
    budget = _budget(a)
    tighter = lambda mine, job: job if mine is None else min(mine, job)  # noqa: E731
    if int(caps.get("max_llm_calls") or 0):
        budget.llm_calls = tighter(budget.llm_calls, int(caps["max_llm_calls"]))
    if caps.get("max_llm_usd"):
        budget.llm_usd = tighter(budget.llm_usd, float(caps["max_llm_usd"]))
    llm = _private(make_llm(getattr(a, "llm", None) or st.draft_llm), a)
    spec = getattr(a, "project", None) or st.project
    project = load_project(spec, fresh=True) if spec else None
    judge = None
    if cfg.get("judge"):  # a monitoring-only setup, or a judge other than the project's scorer
        from fiden.judge.scorer import llm_judge

        judge = llm_judge(_private(make_llm(cfg["judge"]), a), rubric=cfg.get("rubric") or None)
        judge.bind_workdir(st.workdir)
    elif project is None:
        raise SystemExit("fiden monitor scores traces with the project's judge: set `project` in fiden.toml, "
                         "or [monitor] judge = \"<model spec>\" with rubric = \"...\" to monitor without one")  # fmt: skip
    comp_llm = _private(make_llm(cfg.get("component_judge") or cfg.get("judge") or getattr(a, "llm", None)
                                 or st.draft_llm), a)  # fmt: skip
    comps = {}
    for name in policy.components:
        from fiden.components import component_judge, load_rubric, parse_rubric, rubric_file

        if project is not None:
            criteria, _ = load_rubric(rubric_file(project, name), comp_llm, project, name)
        else:
            path = Path(st.workdir) / "components" / name / "rubric.md"
            if not path.exists():
                raise SystemExit(f"fiden: the {name} component judge needs its rubric: write {path}")
            criteria = parse_rubric(path.read_text())
        if comp_llm is None:
            raise SystemExit("fiden: [monitor] components need a judge model: set [monitor] component_judge")
        cj = component_judge(comp_llm, name, criteria, policy=getattr(project, "behavior", None))
        cj.bind_workdir(st.workdir)
        comps[name] = cj
    sj = None
    if policy.sessions:
        from fiden.judge.session import session_judge

        model = _private(make_llm(cfg.get("session_judge") or cfg.get("judge") or getattr(a, "llm", None)
                                  or st.draft_llm), a)  # fmt: skip
        if model is None:
            raise SystemExit(
                "fiden: [monitor] sessions = true needs a judge model: set [monitor] session_judge"
            )
        sj = session_judge(model, policy=getattr(project, "behavior", None))
        sj.bind_workdir(st.workdir)
    return Monitor(st, (lambda: load_project(spec, fresh=True)) if spec else None, llm, policy, judge, comps, sj,
                   on_event=on_event, webhook=st.loop.get("webhook"), should_stop=should_stop)  # fmt: skip


def _print_monitor(r: dict) -> None:
    sc = r.get("scoring") or {}
    b = sc.get("budget") or {}
    line = (f"{r['traces_new']} new traces; {sc.get('scored', 0)} scored (sampling {sc.get('rate', 0):.1%})"
            + (f", {sc['reused']} reused" if sc.get("reused") else "")
            + (f"; judge calls today {b.get('used_today')}/{b['daily']}" if b.get("daily") else ""))  # fmt: skip
    print(line)
    if sc.get("rate_note"):
        print(f"  sampling rate {sc['rate_note']}")
    if sc.get("over_budget"):
        print(f"  over today's budget: scored a uniform part of the sample, {sc['over_budget']} sampled traces "
              "left unscored")  # fmt: skip
    elif b.get("exhausted_at"):
        print("  today's sample is more than the daily budget: each run scores a uniform part of its traffic")
    if n := sc.get("quarantined"):
        print(f"  {n} trace{'s have' if n != 1 else ' has'} a time that cannot be right (before 2000 or ahead of "
              "this clock): not scored, listed in .fiden/monitor/quarantine.jsonl")  # fmt: skip
    if n := sc.get("unstamped"):
        print(f"  {n} trace{'s record' if n != 1 else ' records'} no time: counted from when read")
    if sc.get("unscorable"):
        print(f"  {sc['unscorable']} sampled traces could not be judged (a scorer that needs an expected answer "
              "cannot judge live traffic: set [monitor] judge and rubric for a reference-free judge)")  # fmt: skip
    if r.get("sessions"):
        s = r["sessions"]
        print(f"sessions: {s['judged']} judged now, {s['pending']} still open")
    ep = r.get("epoch")
    if ep is None:
        print(r.get("drift_note") or "drift: not started")
    else:
        ref = ep["reference"]
        print(f"drift epoch {ep['number']} ({ep['reason']}): reference {ref['runs']} runs; at most {ep['alpha']:.0%} "
              "chance of any false alarm this epoch, however often it is checked")  # fmt: skip
        if ep.get("carried_alarms"):
            print(f"  open since an earlier epoch: {', '.join(ep['carried_alarms'])} (resolved once shown back, "
                  "or accept the new level with --rebaseline)")  # fmt: skip
        for c in r.get("resolved") or []:
            print(
                f"  resolved     {c['label']}: back to {c['recent']['rate']:.1%} (reference {c['reference']['rate']:.1%})"
            )
        for c in r.get("drift") or []:
            if c["status"] == "insufficient" and c["kind"] == "failure_type":
                continue
            rr, nn = c["reference"], c["recent"]
            d = c["delta"]
            change = "" if d is None else (f", change {d * 100:+.1f} pts [{c['delta_ci'][0] * 100:+.1f}, "
                                           f"{c['delta_ci'][1] * 100:+.1f}]")  # fmt: skip
            pct = lambda v: "n/a" if v is None else f"{v:.1%}"  # noqa: E731
            print(f"  {c['status']:<12} {c['label']}: {pct(rr['rate'])} (n={rr['n']}) -> {pct(nn['rate'])} "
                  f"(n={nn['n']}){change}")  # fmt: skip
    for c in r.get("clusters") or []:
        if c.get("flags"):
            print(f"  {', '.join(c['flags'])}: {c['label']} ({c['count']} runs)")
            if c.get("suggestion"):
                print(f"    {c['suggestion']}")
    iss = r.get("issues") or {}
    if iss.get("issues"):
        sev = ", ".join(
            f"{n} {lvl}" for lvl, n in reversed(list((iss.get("by_severity") or {}).items())) if n
        )
        print(
            f"issues: {iss['active']} active"
            + (f" ({sev})" if sev else "")
            + f" of {iss['issues']}; `fiden issues` lists them"
        )
        for ev in iss.get("events") or []:
            print(f"  {ev['kind']:<10} {ev['issue']} ({ev['severity']})")
        a = iss.get("alerts") or {}
        if a.get("sent") or a.get("held") or a.get("failed"):
            print(f"  alerts: {a.get('sent', 0)} sent" + (f", {a['held']} waiting" if a.get("held") else "")
                  + "".join(f"; not delivered: {f}" for f in a.get("failed") or []))  # fmt: skip
    if sb := r.get("sandbox"):
        from fiden.sandbox.sync import SyncReport

        rep = SyncReport(**{k: v for k, v in sb.items() if k in SyncReport.__dataclass_fields__})
        print(f"sandbox: {rep.summary()}")
    q = r.get("queue") or {}
    if q.get("target"):
        strata = ", ".join(f"{n} {s.replace('_', ' ')}" for s, n in sorted((q.get("strata") or {}).items()))
        print(f"annotation queue: {q['queue']} waiting ({strata or 'none'}); label with `fiden judge label --queue` "
              "or in fiden review")  # fmt: skip


def cmd_monitor(a) -> int:
    from fiden.online import Monitor, MonitorState

    if a.status:
        m = Monitor(_settings(a))
        state = MonitorState.load(m.state_path)
        when = time.strftime("%Y-%m-%d %H:%M", time.localtime(state.last_run)) if state.last_run else "never"
        ep = state.epoch
        print(f"{state.runs} runs, last {when}; drift epoch {ep['number'] if ep else '(not started)'}"
              + (f", {len(ep.get('alarms') or {})} open alarms" if ep else ""))  # fmt: skip
        for ev in m.events(a.n):
            print(time.strftime("%m-%d %H:%M", time.localtime(ev["at"])), ev["message"])
        return 0
    if a.improve is not None:
        from fiden.drift_improve import improve

        loop = _loop(a)
        mon = _monitor(a, fresh_budget=False)  # one budget for the loop and the monitor's judges
        report = improve(mon, loop, a.improve or None, min_new_cases=a.min_new_cases, new_cases=a.new_cases)
        if a.json:
            print(json.dumps(report, default=str, indent=1))
            return 0
        _print_improvement(report)
        return 0
    every = a.every if a.every is not None else _settings(a).monitor.get("every") if not a.once else None
    rebaseline = a.rebaseline
    while True:
        report = _monitor(a).run(rebaseline=rebaseline)
        rebaseline = False
        if a.json:
            print(json.dumps(report, default=str, indent=1))
        else:
            _print_monitor(report)
        if not every:
            return 0
        print(f"next run in {every} min (Ctrl-C to stop)", flush=True)
        try:
            time.sleep(float(every) * 60)
        except KeyboardInterrupt:
            return 0


def _print_improvement(r: dict) -> None:
    alarm = r.get("alarm") or {}
    if alarm:
        print(f"drift: {alarm.get('label') or r['metric']} ({(alarm.get('delta') or 0) * 100:+.1f} pts)")
    for c in r.get("clusters") or []:
        print(f"  {c['size']:>4}  {c['label']}")
    t = r.get("tests")
    if t:
        print(f"test set {t['testset']}: {t['cases']} cases aimed at the drift, {t['confirmed']} confirmed "
              f"(the gate needs {t['needed']})")  # fmt: skip
    o = r.get("optimize") or {}
    if o.get("verdict"):
        print(f"{r.get('loop')}: {o['verdict']}" + (f" ({o['stop']})" if o.get("stop") else ""))
    if (r.get("change") or {}).get("state") == "open":
        print(
            f"for review: {r['change'].get('url') or r['change'].get('branch')} (nothing merges on its own)"
        )
    print(f"{r['status']}: {r['message']}" if r.get("message") else r["status"])


def register(sub) -> None:
    p = sub.add_parser(
        "monitor", help="score new production traces online, test for drift, keep the label queue"
    )
    p.add_argument("project", nargs="?", help="the project (default: project in fiden.toml)")
    p.add_argument("--llm", help="the model that sorts failures into types (default: [draft] llm)")
    p.add_argument("--once", action="store_true", help="one run, even if [monitor] every is set")
    p.add_argument("--every", type=float, metavar="MIN", help="run every MIN minutes")
    p.add_argument("--status", action="store_true", help="what the monitor has seen and raised")
    p.add_argument("-n", type=int, default=20, help="events shown by --status")
    p.add_argument("--rebaseline", action="store_true",
                   help="start a new drift epoch now: the latest traffic becomes the reference (closes open alarms)")  # fmt: skip
    p.add_argument("--improve", nargs="?", const="", metavar="METRIC",
                   help="the suggested improvement for a confirmed drift (default: the largest open alarm): "
                        "held-out cases aimed at it (as tests generate --to-power writes them), then, once "
                        "enough are confirmed, fiden improve (components) or the loop's optimizer, gated on them")  # fmt: skip
    p.add_argument("--min-new-cases", type=int, default=IMPROVE_MIN_NEW_CASES,
                   help="with --improve: confirmed held-out cases aimed at the drift before a search (default 3)")  # fmt: skip
    p.add_argument("--new-cases", type=int, default=IMPROVE_NEW_CASES,
                   help="with --improve: held-out cases to write aimed at the drift, once per alarm (default 12)")  # fmt: skip
    p.add_argument("--json", action="store_true", help="print the full report as JSON")
    p.add_argument("--max-llm-calls", type=int, help="model calls for this command")
    p.add_argument("--max-llm-usd", type=float, help="model spend for this command, in USD")
    p.add_argument("--max-runs", type=int, help="agent runs for this command")
    p.set_defaults(fn=cmd_monitor)
