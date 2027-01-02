"""`fiden improve`."""

from __future__ import annotations

from pathlib import Path

from fiden.cli._common import (
    _budget,
    _cached_on_interrupt,
    _design,
    _design_flag,
    _early_stop,
    _path,
    _private,
    _project,
    _settings,
    _speed_flags,
    _usage_wait,
    _wait_flags,
    existing_file,
    make_llm,
)
from fiden.cli.blame import _stronger
from fiden.cli.optimize import make_proposers
from fiden.tracing.store import TraceStore


def cmd_improve(a) -> int:
    from fiden.blame import Blame
    from fiden.evals.gate import GatePolicy
    from fiden.improve import Improver, ImproveRefused, component_scorers, record, write

    project = _project(a)
    st = _settings(a)
    traces = TraceStore(_path(a.traces, st.traces, "traces file")).load()
    llm = _private(make_llm(a.llm), a)
    judge = _private(make_llm(a.judge), a) if a.judge else llm
    rubrics = {}
    for item in a.rubric:
        node, eq, file = item.partition("=")
        if not (eq and node and file):
            raise SystemExit(f"fiden: --rubric {item!r}: expected NODE=FILE")
        rubrics[node] = Path(file)
    scorer_for = component_scorers(project, judge, rubrics)

    start = None
    if a.blame:
        start = Blame.load(a.blame)
        known = {t.trace_id for t in traces}
        missing = [x for x in start.failing if x not in known]
        if missing:
            raise SystemExit(f"fiden: {a.blame} blames {len(missing)} runs that are not in {a.traces}: "
                             "it is about other runs (run without --blame to blame these)")  # fmt: skip
    kw = dict(
        sources=tuple(x.strip() for x in a.sources.split(",") if x.strip()), stronger=_stronger(project, a),
        match=a.match,
    )  # fmt: skip
    imp = Improver(
        project, traces, scorer_for, lambda: make_proposers(a.proposers, llm, rules=a.rules, seed=a.seed),
        max_runs=_budget(a).agent_runs, max_steps=a.max_steps, rounds=a.rounds, max_candidates=a.max_candidates,
        calls=a.calls, blame_kw=kw, blame_runs=a.blame_runs, usage_wait=_usage_wait(a), progress=not a.quiet,
        out=a.out, preflight="warn" if a.anyway else "stop", min_failing=a.min_failing, early_stop=_early_stop(a),
        policy=GatePolicy.from_settings(st), **_design(a),
    )  # fmt: skip
    plan = imp.plan(start)
    lk = plan["looks"]
    print(f"improve {project.name}: the end-to-end test set {lk['fingerprint']} has had {lk['used']} of "
          f"{lk['limit']} looks; {lk['left']} left; this plan spends up to {plan['steps']} "
          "(one per component gate)")  # fmt: skip
    bl = plan["blame"]
    if bl["source"] == "given":
        print(f"  blame: {a.blame} ({bl['failing']} failing train runs)")
        for i, r in enumerate(plan["ranking"], 1):
            print(f"  {i}. {r['node']}: blame {r['rate']:.0%} [{r['ci'][0]:.0%}, {r['ci'][1]:.0%}] of {r['tried']}; "
                  f"tunes {', '.join(r['params'])}")  # fmt: skip
    else:
        c = bl["cost"]
        print(f"  blame first: {bl['failing']} failing train runs, {c['planned']} swap runs planned, "
              f"{c['cached']} cached, {c['to_make']} to make")  # fmt: skip
    if plan.get("first_step") and "max_total" in plan["first_step"]:
        f = plan["first_step"]
        print(f"  first step ({f['node']}): at most {f['max_total']:,} agent runs (base {f['base']}, "
              f"{f['per_candidate']} per candidate, gate {f['gate']}); recorded and cached runs are free")  # fmt: skip
    if a.max_runs:
        print(f"  budget: --max-runs {a.max_runs} agent runs for the whole loop")
    if plan["refusal"]:
        print(f"REFUSED: {plan['refusal']}")
        return 3
    if a.plan:
        print("plan only: nothing was run")
        return 0
    try:
        with _cached_on_interrupt(project.workdir):
            res = imp.run(start)
    except ImproveRefused as exc:
        print(f"REFUSED: {exc}")
        return 3
    except ValueError as exc:
        raise SystemExit(f"fiden: {exc}") from None
    paths = write(res, a.out)
    record(res, project.workdir)
    print(res.render())
    print(f"report: {paths['report']}\nconfig: {paths['config']}")
    return 0


def register(sub) -> None:
    p = sub.add_parser("improve", help="optimize one component at a time, in blame order, each gated")
    p.add_argument(
        "project",
        nargs="?",
        help="the project, as file.py:attr or module:attr (default: project in fiden.toml)",
    )
    p.add_argument(
        "--traces", help="recorded runs of the base config on every split (e.g. fiden eval --traces)"
    )
    p.add_argument(
        "--blame",
        metavar="FILE",
        type=existing_file,
        help="a blame.json of these runs: reused for the first ranking",
    )
    p.add_argument("--llm", help="the proposers' model (and the component judges', unless --judge)")
    p.add_argument("--judge", metavar="SPEC", help="the component judges' model")
    p.add_argument(
        "--proposers", default="reflect", help="comma-separated, from: sweep, reflect, gepa, fewshot"
    )
    p.add_argument("--rules", action="store_true", help="reflect and gepa: failure types as numbered rules")
    p.add_argument("--seed", type=int, default=0, help="gepa and fewshot: random seed for sampling")
    p.add_argument("--rounds", type=int, default=5, help="optimizer rounds per component step")
    p.add_argument("--max-candidates", type=int, default=4, help="candidates per round")
    p.add_argument(
        "--max-runs", type=int, help="agent runs for the whole loop: blame, measuring, searches, gates"
    )
    p.add_argument("--max-steps", type=int,
                   help="component gates at most, each one look at the end-to-end test set "
                        "(default: the components blame ranks at the start)")  # fmt: skip
    p.add_argument("--blame-runs", type=int, help="swap runs per blame at most")
    p.add_argument(
        "--sources", default="passing,stronger,fixture", help="blame's known-good sources, in order"
    )
    p.add_argument("--stronger", metavar="VALUE", help="blame: set each component's model param to this")
    p.add_argument("--stronger-config", action="append", default=[], metavar="NAME:KEY=VALUE",
                   help="blame: the config change that makes component NAME stronger (repeat)")  # fmt: skip
    p.add_argument(
        "--match",
        choices=["order", "key"],
        default="order",
        help="blame's swapped calls get outputs by order per caller (default) or by exact inputs",
    )
    p.add_argument("--calls", choices=["each", "first"], default="each",
                   help="a component case per call, or per run's first call")  # fmt: skip
    p.add_argument("--rubric", action="append", default=[], metavar="NODE=FILE",
                   help="a component judge's criteria (default: drafted into .fiden/components/NODE/rubric.md)")  # fmt: skip
    p.add_argument("--plan", action="store_true", help="print the ranking, the looks and the cost, then stop")
    p.add_argument("--anyway", action="store_true",
                   help="search a component even when its test calls most likely can't certify a change")  # fmt: skip
    p.add_argument("--min-failing", type=int, default=10, metavar="N",
                   help="fewest failing train runs blame must rank on; below it the loop stops (default 10)")  # fmt: skip
    p.add_argument("--out", default=".fiden/improve", help="directory for the report and the final config")
    _speed_flags(p, gate=True)
    _design_flag(p)
    p.add_argument("--max-llm-calls", type=int, help="model calls for this command")
    p.add_argument("--max-llm-usd", type=float, help="model spend for this command, in USD")
    p.add_argument("--quiet", action="store_true", help="no progress lines")
    _wait_flags(p)
    p.set_defaults(fn=cmd_improve)
