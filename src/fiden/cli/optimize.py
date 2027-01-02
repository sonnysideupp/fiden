"""`fiden optimize` and `fiden simplify`."""

from __future__ import annotations

import json

from fiden import history
from fiden.cli._common import (
    _budget,
    _cached_on_interrupt,
    _component_flags,
    _component_project,
    _design,
    _design_flag,
    _early_stop,
    _private,
    _project,
    _sanity,
    _settings,
    _speed_flags,
    _timing_lines,
    _usage_wait,
    _wait_flags,
    existing_file,
    make_llm,
    read_json,
)
from fiden.evals.gate import GatePolicy
from fiden.optimize.engine import Optimizer
from fiden.optimize.fewshot import FewShotProposer
from fiden.optimize.gepa import GEPAProposer
from fiden.optimize.proposers import ReflectiveProposer, SweepProposer

PROPOSERS = ("sweep", "reflect", "gepa", "fewshot", "code")


def make_proposers(names: str, llm, rules: bool = False, seed: int = 0, code=None, blame=None) -> list:
    """Proposers by name, in order: sweep, reflect, gepa (these two need a model), fewshot (demos
    alone without one; instruction variants too with one) and code (`code`: a zero-argument factory
    of the CodeProposer, which needs the project and its checkouts). `blame` (a fiden.blame.Blame)
    goes to reflect."""
    out = []
    for name in [n.strip() for n in names.split(",") if n.strip()]:
        if name in ("reflect", "gepa") and llm is None:
            raise SystemExit(f"the {name} proposer needs --llm")
        if name == "sweep":
            out.append(SweepProposer())
        elif name == "code":
            if code is None:
                raise SystemExit(
                    "the code proposer runs in `fiden optimize` (with [optimize.code] in fiden.toml)"
                )
            out.append(code())
        elif name == "reflect":
            out.append(ReflectiveProposer(llm, rules=rules, blame=blame))
        elif name == "gepa":
            out.append(GEPAProposer(llm, rules=rules, seed=seed))
        elif name == "fewshot":
            out.append(FewShotProposer(llm, seed=seed))
        else:
            raise SystemExit(f"unknown proposer {name!r} (choose from {', '.join(PROPOSERS)})")
    if not out:
        raise SystemExit("no proposer: pass --proposers, e.g. sweep,reflect")
    if len({p.name for p in out}) != len(out):
        raise SystemExit(f"a proposer is named twice in {names!r}")
    return out


def _blame(a):
    """The blame result --blame names (fiden blame's blame.json), or None."""
    if not getattr(a, "blame", None):
        return None
    from fiden.blame import Blame

    try:
        return Blame.load(a.blame)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise SystemExit(f"fiden: --blame {a.blame}: {exc}") from None


def _code_proposer(a, project, blame):
    """The CodeProposer `[optimize.code]` in fiden.toml describes, on the project's repository."""
    import shutil

    from fiden.certify import ChangeError, Checkouts
    from fiden.optimize.code import CodeProposer

    st = _settings(a)
    cs = st.optimize.get("code")
    if cs is None:
        raise SystemExit("fiden: the code proposer needs [optimize.code] in fiden.toml, at least "
                         'editable = ["path/to/file.py"]: the files the coding agent may change')  # fmt: skip
    if getattr(a, "component", None):
        raise SystemExit("fiden: --proposers code does not take --component: it changes the agent's code")
    if cs.model.startswith("claude-code:") and shutil.which("claude") is None:
        raise SystemExit("fiden: the code proposer runs the Claude Code CLI (`claude`), which is not on PATH: "
                         "install it and sign in (`claude auth login`)")  # fmt: skip
    from_settings = st.path is not None and a.project is None
    try:
        checkouts = Checkouts(a.project or st.project, st.root if from_settings else None,
                              copy_ignored=cs.copy_ignored, limits=st.concurrency)  # fmt: skip
        checkouts.base()  # a dirty checkout fails now, not after the base config's runs
        return CodeProposer(project, checkouts, cs.editable, cs.read, agent=cs.model,
                            max_proposals=cs.max_proposals, timeout=cs.timeout, blame=blame, mode=cs.mode,
                            hidden=cs.hidden,
                            root=st.root if st.path is not None else None)  # fmt: skip
    except (ChangeError, ValueError, TypeError, ImportError, AttributeError) as exc:
        raise SystemExit(f"fiden: [optimize.code]: {exc}") from None


def cmd_optimize(a) -> int:
    project, recorded = _component_project(a, _project(a))
    llm = _private(make_llm(a.llm), a)
    blame = _blame(a)
    proposers = make_proposers(a.proposers, llm, rules=a.rules, seed=a.seed, blame=blame,
                               code=lambda: _code_proposer(a, project, blame))  # fmt: skip
    opt = Optimizer(
        project,
        proposers,
        rounds=a.rounds,
        max_candidates=a.max_candidates,
        patience=a.patience,
        gate=not a.no_gate,
        max_runs=_budget(a).agent_runs,
        preflight="warn" if a.anyway else "stop",
        progress=not a.quiet,
        usage_wait=_usage_wait(a),
        early_stop=_early_stop(a),
        policy=GatePolicy.from_settings(_settings(a)),
        **_design(a),
    )
    if a.estimate:
        e = opt.estimate()
        print(f"at most {e['max_total']:,} agent runs (trials={project.trials}):")
        print(f"  base config        {e['base']:>8,}")
        print(f"  candidates         {e['per_candidate']:>8,} each, up to {e['max_candidates']}")
        print(f"  simplification     {e['simplify']:>8,}")
        print(f"  gate (test+guards) {e['gate']:>8,}")
        searching = [prop.name for prop in proposers if getattr(prop, "searches", False)]
        if searching:
            print(
                f"  {', '.join(searching)} search on train: up to what --max-runs leaves (not in the total)"
            )
        print("cached results, racing and settled cases usually cut this a lot; cap it with --max-runs")
        return 0
    from fiden.optimize.engine import BudgetTooSmall

    try:
        opt.check_budget()  # before seeding: scoring the recorded runs is not free
    except BudgetTooSmall as exc:
        raise SystemExit(f"fiden: {exc}") from None
    if recorded is not None and not a.rerun_base:
        from fiden.components import seed_base

        seeded = seed_base(opt, project, recorded)
        if seeded:
            print(f"[fiden] the base config's runs on the {a.component} cases are the {seeded} recorded runs "
                  "(scored by the component judge; no agent run)")  # fmt: skip
    with _cached_on_interrupt(project.workdir):
        report = opt.run()
    from fiden.ship import write_outputs

    paths = write_outputs(report, a.out, opt.gate_run)
    for w in _sanity(
        [t for e in report.history[:1] for t in e.result.traces + (e.val.traces if e.val else [])]
    ):
        print(f"[fiden] WARNING: {w}")
    g = report.gate
    from fiden.graph import fingerprint_of

    base_traces = [t for e in report.history[:1] for t in e.result.traces]
    history.record(
        project.workdir,
        "optimize",
        graph=fingerprint_of(base_traces),
        project=project.name,
        verdict=g.verdict if g else None,
        base_mean=g.primary.baseline if g else None,
        cand_mean=g.primary.candidate if g else None,
        delta=g.primary.delta if g else None,
        ci=[g.primary.ci_low, g.primary.ci_high] if g else None,
        change={k: v for k, v in report.best_config.items() if report.base_config.get(k) != v},
        code_change={k: report.best_code.get(k) for k in ("commit", "ref", "base", "files")}
        if report.best_code
        else None,
        cost=report.cost,
        report=str(paths["report"]),
    )
    for line in _timing_lines(report.cost.get("timing") or {}):
        print(f"[fiden] time: {line}")
    print(f"report: {paths['report']}\nconfig: {paths['config']}")
    if report.best_code:
        from fiden.ship import gate_command

        print(f"code: {paths['patch']} ({report.best_code.get('ref') or report.best_code['commit']})")
        print(
            f"{'gate it' if a.no_gate else 'gate it again'}: {gate_command(report.best_code, str(paths['config']))}"
        )
    return 4 if report.stopped else 0


def cmd_simplify(a) -> int:
    """The optimizer's simplification on its own, for a candidate whose run had no budget left for it:
    validation runs only. The simplified config still needs `fiden gate`."""
    project = _project(a)
    candidate = read_json(a.candidate, "--candidate")
    opt = Optimizer(project, [], max_runs=_budget(a).agent_runs, verbose=not a.quiet, progress=not a.quiet,
                    usage_wait=_usage_wait(a))  # fmt: skip
    try:
        with _cached_on_interrupt(project.workdir):
            state = opt.simplify_config(candidate)
    except ValueError as exc:
        raise SystemExit(f"fiden: {a.candidate}: {exc}") from None
    from fiden.provenance import output_dir

    out = output_dir(a.out)
    best = state.best.config
    (out / "config.json").write_text(json.dumps(best, indent=2) + "\n")
    steps = [
        {"step": e.candidate.rationale, "result": e.candidate.meta.get("simplify"),
         "val_delta": (e.vs_parent_val or {}).get("delta"), "config": e.config}
        for e in state.history if e.candidate.origin == "simplify"
    ]  # fmt: skip
    cost = {"runs": opt.evaluations, "cached": opt.reused, "charged": opt.charged, "max_runs": opt.max_runs}
    (out / "simplify.json").write_text(
        json.dumps(
            {
                "candidate": {**project.base_config, **candidate},
                "config": best,
                "steps": steps,
                "cost": cost,
                "log": state.messages,
            },
            indent=2,
            default=str,
        )  # fmt: skip
    )
    dropped = sorted(
        k for k in project.space.names if best.get(k) != {**project.base_config, **candidate}.get(k)
    )
    print(f"simplified: {', '.join(dropped) or 'nothing'} changed back; {opt.charged} runs charged "
          f"({opt.evaluations} made)")  # fmt: skip
    print(f"config: {out / 'config.json'} (gate it: fiden gate --candidate {out / 'config.json'})")
    return 0


def register(sub) -> None:
    p = sub.add_parser("optimize", help="search for a better config and gate it on test cases")
    p.add_argument(
        "project",
        nargs="?",
        help="the project, as file.py:attr or module:attr (default: project in fiden.toml)",
    )
    p.add_argument(
        "--estimate", action="store_true", help="print the most agent runs this could take, then stop"
    )
    p.add_argument("--max-runs", type=int, help="agent runs for the whole optimization (gate runs reserved)")
    p.add_argument("--rounds", type=int, default=3, help="search rounds at most")
    p.add_argument("--max-candidates", type=int, default=8, help="candidates per round")
    p.add_argument(
        "--no-gate",
        action="store_true",
        help="search only: run no test case, and gate the result later with `fiden gate` (on other "
        "infrastructure, or with a gate design the search can't run)",
    )
    p.add_argument(
        "--patience",
        type=int,
        help="rounds in a row without a win before the search stops (default: "
        "1, or every round when a proposer learns from earlier rounds, as code does)",
    )
    p.add_argument("--proposers", default="sweep",
                   help="comma-separated, from: sweep, reflect, gepa, fewshot, code (reflect and gepa need --llm; "
                        "code needs [optimize.code] in fiden.toml)")  # fmt: skip
    p.add_argument("--blame", metavar="BLAME_JSON",
                   help="a `fiden blame` result: reflect and code also show each failure type's blamed component")  # fmt: skip
    p.add_argument("--rules", action="store_true",
                   help="reflect and gepa: write failure types as numbered rules into an instruction")  # fmt: skip
    p.add_argument("--seed", type=int, default=0, help="gepa and fewshot: random seed for sampling")
    p.add_argument("--llm", help="the proposers' model (reflect and gepa need one)")
    p.add_argument("--out", default=".fiden/latest", help="directory for the report and the best config.json")
    p.add_argument("--max-llm-calls", type=int, help="model calls for this command")
    p.add_argument("--max-llm-usd", type=float, help="model spend for this command, in USD")
    p.add_argument("--anyway", action="store_true",
                   help="search even when the test split most likely can't certify any change")  # fmt: skip
    p.add_argument("--quiet", action="store_true", help="no progress lines")
    _component_flags(p)
    _wait_flags(p)
    _speed_flags(p, gate=True)
    _design_flag(p)
    p.set_defaults(fn=cmd_optimize)

    p = sub.add_parser(
        "simplify", help="revert the parts of a candidate config it doesn't need (validation runs only)"
    )
    p.add_argument(
        "project",
        nargs="?",
        help="the project, as file.py:attr or module:attr (default: project in fiden.toml)",
    )
    p.add_argument(
        "--candidate", required=True, type=existing_file, help="a config.json, e.g. from fiden optimize --out"
    )
    p.add_argument("--max-runs", type=int, help="agent runs for the simplification (cached ones count)")
    p.add_argument(
        "--out", default=".fiden/simplified", help="directory for the simplified config.json and its report"
    )
    p.add_argument("--quiet", action="store_true", help="no progress lines")
    _wait_flags(p)
    _speed_flags(p)
    p.set_defaults(fn=cmd_simplify)
