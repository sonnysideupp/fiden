"""fiden command line.

  fiden eval      PROJECT [--config c.json] [--split all|train|val|test] [--traces out.jsonl]
                             [--repeat-failures K]   (re-run failures: which repeat, which were chance)
  fiden splits    PROJECT            (sizes, near-duplicate merges, strata without val/test cases)
  fiden optimize  PROJECT [--rounds N] [--proposers sweep,reflect,gepa,fewshot] [--llm SPEC] [--out DIR]
  fiden simplify  PROJECT --candidate c.json [--max-runs N] [--out DIR]
                                    (revert what a candidate doesn't need, on validation only)
  fiden gate      PROJECT --candidate c.json [--out DIR]     (exit 1 rejected, 2 inconclusive,
                                                             3 insufficient evidence: no change could pass)
  fiden checks synth PROJECT --traces T.jsonl --llm SPEC [--checks F] [--brief TEXT]
  fiden checks ci    PROJECT [--checks F] [--split S] [--limit N] [--update | --accept]
                                    (agent runs + deterministic checks only; exit 1 on new failures)
  fiden tests draft  [--traces T] --llm SPEC [--failed] [-n N]   (draft expected outcomes from traces)
  fiden tests list | stats         (drafted / confirmed ground truth and what it cost)
  fiden tests spec INTENTS | generate -n N  (ground truth from the architecture, no trace)
  fiden tests corrections [--out F] (reviewer decisions as drafter training data)
  fiden review   [--port P]        (local page: confirm tests, label outputs, dashboard)
  fiden init                       (write a fiden.toml)
  fiden comment  GATE.md           (post / update the gate's pull-request comment in CI)
  fiden import    EXPORT.json [--feedback NAME]   (OTLP/JSON, LangSmith runs, Langfuse traces)
  fiden collect   [--port 4318]   (OTLP/HTTP endpoint for any OpenTelemetry exporter, any language)
  fiden fingerprint [PROJECT]   (what a verdict depends on: test cases, scorer, guards)
  fiden clusters  TRACES.jsonl [--llm SPEC] [--min-fail-rate 0.5] [--blame BLAME.json]
  fiden blame     PROJECT --traces T.jsonl [--component NAME ...] [--stronger-config NAME:KEY=VALUE]
                             [--max-runs N]  (which component caused each failure: counterfactual swaps)
  fiden optimize  PROJECT --component NAME --component-traces T.jsonl ...  (optimize one component:
                             its own cases with the upstream replayed, gated with the end-to-end guard)
  fiden train export PROJECT --component NAME --component-traces T.jsonl --format sft|dpo --out DIR
                             [--teacher KEY=VALUE]  (training rows from train-split runs only)
  fiden train run --data DIR --base MODEL --name NAME   (LoRA adapter -> local:NAME@DIGEST)
  fiden train register | serve | models   (local open models on 127.0.0.1)
  fiden rescore   [PROJECT] TRACES.jsonl [--out F | --in-place]   (current scorer, recorded outputs)
  fiden show      TRACES.jsonl [--failed] [--limit N]
  fiden otlp      TRACES.jsonl OUT.json

eval, optimize and gate wait out a usage limit that says when it resets, then rerun what it left
unscored (--no-wait leaves it unscored; --max-wait caps a wait, default 6h).

PROJECT is `module:attr` or `file.py:attr` naming a fiden Project; it, and every path, defaults
from the nearest fiden.toml (see `fiden init`). An LLM SPEC is `anthropic:<model>`,
`claude-code:<model>`, `openai:<model>[@<base_url>]` or `local:<name>[@<digest>]` (an open model,
fine-tuned or not, served on this machine)."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

from fiden import history
from fiden import settings as settings_mod
from fiden.cluster import cluster_failures
from fiden.evals.gate import GateLedger, gate, project_fingerprint
from fiden.evals.stats import wilson
from fiden.llm import ChatModel
from fiden.llm import make_llm as _make_llm
from fiden.optimize.engine import Optimizer
from fiden.optimize.fewshot import FewShotProposer
from fiden.optimize.gepa import GEPAProposer
from fiden.optimize.proposers import ReflectiveProposer, SweepProposer
from fiden.project import load_project
from fiden.tracing.otel import to_otlp
from fiden.tracing.store import TraceStore


def make_llm(spec: str | None) -> ChatModel | None:
    try:
        return _make_llm(spec)
    except (ValueError, TypeError, ImportError, AttributeError) as exc:
        raise SystemExit(str(exc)) from exc


def _budget(a):
    """One budget per command, shared by every model it uses: [budget] in fiden.toml, flags win."""
    if getattr(a, "_budget", None) is None:
        from fiden.budget import Budget

        st = _settings(a)
        a._budget = Budget(
            llm_calls=getattr(a, "max_llm_calls", None) or st.budget_llm_calls,
            llm_usd=getattr(a, "max_llm_usd", None) or st.budget_llm_usd,
            price_input=st.budget_price.get("input"),
            price_output=st.budget_price.get("output"),
            agent_runs=getattr(a, "max_runs", None) or st.budget_agent_runs,
        )
    return a._budget


def _failures(errors: list[tuple[str, BaseException]], verb: str) -> None:
    """Per-item failures; a spent budget is one line, not one per item it stopped."""
    from fiden.errors import Unavailable

    stopped = [x for x, e in errors if isinstance(e, Unavailable) and str(e).startswith("budget:")]
    for label, exc in [(x, e) for x, e in errors if x not in stopped][:10]:
        print(f"  could not {verb} {label}: {exc}")
    if stopped:
        reason = next(str(e) for _, e in errors if str(e).startswith("budget:"))
        print(f"stopped at the budget ({reason.removeprefix('budget: ')}): {len(stopped)} not done; "
              "run again to continue, finished ones are kept")  # fmt: skip


def _private(llm: ChatModel | None, a) -> ChatModel | None:
    """Every model fiden talks to goes through the privacy filter ([privacy] in fiden.toml) and the
    command's budget ([budget])."""
    if llm is None:
        return None
    from fiden.budget import BudgetChat

    st = _settings(a)
    if st.pii or st.pii_patterns:
        from fiden.redact import RedactingChat

        llm = RedactingChat(llm, st.pii, st.pii_patterns)
    return BudgetChat(llm, _budget(a))


def _settings(a) -> settings_mod.Settings:
    try:
        return settings_mod.load(path=getattr(a, "settings", None))
    except ValueError as exc:  # a mistake in fiden.toml: say which, without a traceback
        raise SystemExit(f"fiden: {exc}") from None


def _project(a):
    st = _settings(a)
    spec = getattr(a, "project", None) or st.project
    if not spec:
        raise SystemExit("no project: pass PROJECT (module:attr) or set `project` in fiden.toml")
    project = load_project(spec)
    if st.path is not None and getattr(a, "project", None) is None:
        project.workdir = str(st.workdir)  # the project file says where the work dir is
        for scorer in [project.scorer, *(g.scorer for g in project.guards)]:
            bind = getattr(scorer, "bind_workdir", None)
            if bind is not None:
                bind(project.workdir)
    from fiden.train import local

    local.set_root(Path(project.workdir) / "models")  # local:NAME models are the project's
    return project


def _path(value, default, what: str) -> Path:
    path = value or default
    if path is None:
        raise SystemExit(f"no {what}: pass it, or set it in fiden.toml")
    return Path(path)


def _usage_wait(a):
    """Wait out a usage limit that says when it resets (--no-wait: leave its runs unscored)."""
    from fiden.limits import UsageWait, parse_duration

    if getattr(a, "no_wait", False):
        return None
    try:
        return UsageWait(max_wait=parse_duration(a.max_wait))
    except ValueError as exc:
        raise SystemExit(f"fiden: --max-wait: {exc}") from None


def _wait_flags(p) -> None:
    p.add_argument("--no-wait", action="store_true",
                   help="when a usage limit is reached, leave the rest unscored instead of waiting for its reset")  # fmt: skip
    p.add_argument("--max-wait", default="6h", metavar="DURATION",
                   help="longest wait for a usage limit to reset (default 6h; e.g. 90m, 1h30m)")  # fmt: skip


def _cases(project, which: str):
    if which == "all":
        return project.cases
    return project.splits()[which]


def cmd_eval(a) -> int:
    project = _project(a)
    if a.trials:
        project.trials = a.trials
    config = json.loads(Path(a.config).read_text()) if a.config else project.base_config
    project.space.validate(config, project.base_config)
    store = TraceStore(a.traces) if a.traces else None
    saved: set[str] = set()

    def keep(t) -> None:  # each trace as it finishes: a crash an hour in keeps what ran
        if store is not None:
            store.save(t)
            saved.add(t.trace_id)

    opt = Optimizer(project, [], verbose=False, cache=not a.no_cache, progress=not a.quiet, on_trace=keep,
                    usage_wait=_usage_wait(a))  # fmt: skip
    result = opt.run_suite(project.primary, config, _cases(project, a.split))
    traces = list(result.traces)
    rates: dict = {}
    if a.repeat_failures:
        import dataclasses

        from fiden.cluster import failure_rates

        failing = {t.case_id for t in result.traces if t.error or t.passed is False}
        cases = [c for c in _cases(project, a.split) if c.id in failing]
        if cases:  # never from the cache: the point is a fresh run
            suite = dataclasses.replace(project.primary, trials=a.repeat_failures)
            traces += opt._evaluate(suite, config, cases, "repeat").traces
            rates = failure_rates(traces)
    if store is not None:
        store.save_all(t for t in traces if t.trace_id not in saved)  # cached runs
    passed, n = sum(bool(t.passed) for t in result.scored), len(result.scored)
    lo, hi = wilson(passed, n)
    print(
        f"{project.name} [{a.split}]: {passed}/{n} passed = {passed / max(n, 1):.1%} (95% CI {lo:.1%}–{hi:.1%})"
        + (
            f"; {scorer_errors} unscored (scorer error)"
            if (scorer_errors := result.unscored - result.unavailable)
            else ""
        )
        + (f"; {result.unavailable} not run" if result.unavailable else "")
    )
    from fiden.evals.sanity import is_binary

    if n and not is_binary(result.scored):
        print(f"  mean score {sum(result.scores().values()) / max(len(result.scores()), 1):.1%} "
              "(scores are partial credit: the optimizer compares this, not the pass rate)")  # fmt: skip
    print("  " + _cost_line(result.traces))
    from fiden.toolcall import protocol_report

    for line in protocol_report(result.traces):
        print(f"  {line} (harness trouble, not the agent's)")
    for w in _sanity(result.traces):
        print(f"  WARNING: {w}")
    clusters = cluster_failures(traces, min_fail_rate=0.5 if rates else None)
    if rates:
        repeat = sorted(k for k, (f, r) in rates.items() if f / r >= 0.5)
        flaky = sorted(k for k, (f, r) in rates.items() if f / r < 0.5)
        print(f"  re-ran {len(rates)} failing cases {a.repeat_failures}x more: {len(repeat)} fail again "
              f"(at least half their runs), {len(flaky)} look like chance")  # fmt: skip
        for k in flaky[:10]:
            print(f"    chance: {k} failed {rates[k][0]} of {rates[k][1]} runs")
        print("  failure types that repeat:" if clusters else "  no failure repeats")
    for c in clusters[:10]:
        print(
            f"  {c.size:4d}  {c.label}"
            + (f"  (fails {c.fail_rate:.0%} of runs)" if c.fail_rate is not None else "")
        )
    history.record(
        project.workdir,
        "eval",
        project=project.name,
        split=a.split,
        n=n,
        passed=passed,
        mean=result.mean,
        unscored=result.unscored,
        config=config,
        failure_types=[
            {"label": c.label, "size": c.size, "cases": c.case_ids[:20], "fail_rate": c.fail_rate}
            for c in clusters[:30]
        ],
        repeat_failures=a.repeat_failures or 0,
        flaky=sorted(k for k, (f, r) in rates.items() if f / r < 0.5),
    )
    return 0


PROPOSERS = ("sweep", "reflect", "gepa", "fewshot")


def make_proposers(names: str, llm, rules: bool = False, seed: int = 0) -> list:
    """Proposers by name, in order: sweep, reflect, gepa (these two need a model) and fewshot (demos
    alone without one; instruction variants too with one)."""
    out = []
    for name in [n.strip() for n in names.split(",") if n.strip()]:
        if name in ("reflect", "gepa") and llm is None:
            raise SystemExit(f"the {name} proposer needs --llm")
        if name == "sweep":
            out.append(SweepProposer())
        elif name == "reflect":
            out.append(ReflectiveProposer(llm, rules=rules))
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


def _component_project(a, project):
    """With --component NAME: the project narrowed to that component (`fiden.components`), from the
    base config's recorded runs in --component-traces, graded by a component judge. Returns
    (project, the recorded runs), or (project, None) without --component."""
    name = getattr(a, "component", None)
    if not name:
        return project, None
    from fiden.components import base_runs, component_judge, component_project, load_rubric, rubric_file

    if not a.component_traces:
        raise SystemExit("fiden: --component needs --component-traces: recorded runs of the base config "
                         "on every split (e.g. from fiden eval --traces)")  # fmt: skip
    traces, other = base_runs(project, TraceStore(a.component_traces).load())
    if other:
        print(f"[fiden] {other} runs in {a.component_traces} used another config than the base: left out")
    judge = _private(make_llm(a.judge or a.llm), a)
    path = Path(a.rubric) if a.rubric else rubric_file(project, name)
    try:
        criteria, drafted = load_rubric(path, judge, project, name)
        scorer = component_judge(judge, name, criteria, policy=project.behavior)
        narrowed = component_project(project, name, traces, scorer, calls=a.calls)
    except ValueError as exc:
        raise SystemExit(f"fiden: {exc}") from None
    if drafted:
        print(f"[fiden] drafted the {name} judge's rubric in {path}; review it (it is fixed from now on):")
        for line in criteria:
            print(f"[fiden]   - {line}")
    n = {s: len(narrowed.splits()[s]) for s in ("train", "val", "test")}
    print(f"[fiden] component {name}: {n['train']} train / {n['val']} val / {n['test']} test calls from "
          f"{len(traces)} recorded runs; only {', '.join(narrowed.space.names)} may change; "
          f"guard: the {len(narrowed.guards[0].cases)} end-to-end test cases")  # fmt: skip
    return narrowed, traces


def _component_flags(p, optimize: bool = True) -> None:
    p.add_argument("--component", metavar="NAME",
                   help="optimize/gate one component: its own calls, upstream replayed, end-to-end test set as a guard")  # fmt: skip
    p.add_argument("--component-traces", metavar="FILE",
                   help="recorded runs of the base config on every split: the component's cases come from them")  # fmt: skip
    p.add_argument("--judge", metavar="SPEC", help="the component judge's model (default: --llm)")
    p.add_argument("--rubric", metavar="FILE",
                   help="the component judge's criteria, one per '- ' line (default: drafted into "
                        ".fiden/components/NAME/rubric.md)")  # fmt: skip
    p.add_argument("--calls", choices=["each", "first"], default="each",
                   help="a case per call to the component, or per run's first call")  # fmt: skip
    if optimize:
        p.add_argument("--rerun-base", action="store_true",
                       help="run the base config on the component's cases instead of reusing the recorded runs")  # fmt: skip


def cmd_optimize(a) -> int:
    project, recorded = _component_project(a, _project(a))
    llm = _private(make_llm(a.llm), a)
    proposers = make_proposers(a.proposers, llm, rules=a.rules, seed=a.seed)
    opt = Optimizer(
        project,
        proposers,
        rounds=a.rounds,
        max_candidates=a.max_candidates,
        max_runs=_budget(a).agent_runs,
        preflight="warn" if a.anyway else "stop",
        progress=not a.quiet,
        usage_wait=_usage_wait(a),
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
    report = opt.run()
    from fiden.ship import write_outputs

    paths = write_outputs(report, a.out)
    for w in _sanity(
        [t for e in report.history[:1] for t in e.result.traces + (e.val.traces if e.val else [])]
    ):
        print(f"[fiden] WARNING: {w}")
    g = report.gate
    history.record(
        project.workdir,
        "optimize",
        project=project.name,
        verdict=g.verdict if g else None,
        base_mean=g.primary.baseline if g else None,
        cand_mean=g.primary.candidate if g else None,
        delta=g.primary.delta if g else None,
        ci=[g.primary.ci_low, g.primary.ci_high] if g else None,
        change={k: v for k, v in report.best_config.items() if report.base_config.get(k) != v},
        cost=report.cost,
        report=str(paths["report"]),
    )
    print(f"report: {paths['report']}\nconfig: {paths['config']}")
    return 4 if report.stopped else 0


def cmd_simplify(a) -> int:
    """The optimizer's simplification on its own, for a candidate whose run had no budget left for it:
    validation runs only. The simplified config still needs `fiden gate`."""
    project = _project(a)
    candidate = json.loads(Path(a.candidate).read_text())
    opt = Optimizer(project, [], max_runs=_budget(a).agent_runs, verbose=not a.quiet, progress=not a.quiet,
                    usage_wait=_usage_wait(a))  # fmt: skip
    try:
        state = opt.simplify_config(candidate)
    except ValueError as exc:
        raise SystemExit(f"fiden: {a.candidate}: {exc}") from None
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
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


def _write_gate(a, payload: dict, comment: str | None = None) -> None:
    if a.out:
        Path(a.out).mkdir(parents=True, exist_ok=True)
        (Path(a.out) / "gate.json").write_text(json.dumps(payload, indent=2, default=str))
    if getattr(a, "comment", None) and comment is not None:
        Path(a.comment).write_text(comment)


def cmd_gate(a) -> int:
    from fiden.evals.costs import describe
    from fiden.evals.gate import GatePolicy
    from fiden.evals.power import best_case

    project, _ = _component_project(a, _project(a))
    if a.trials:
        project.trials = a.trials
    # a candidate file may hold only the changes: the rest is the base config
    candidate = {**project.base_config, **json.loads(Path(a.candidate).read_text())}
    try:
        project.space.validate(candidate, project.base_config)
    except ValueError as exc:
        raise SystemExit(f"fiden: {a.candidate}: {exc}") from None
    test = project.splits().test
    actual = project_fingerprint(project, test)
    expected = a.expect_fingerprint
    run_file = Path(a.candidate).with_name("run.json")
    if expected is None and run_file.exists():  # a candidate from `fiden optimize --out`: its own record
        expected = json.loads(run_file.read_text()).get("fingerprint")
    change = {k: v for k, v in candidate.items() if project.base_config.get(k) != v}
    from fiden.train import report as train_report

    models = train_report.models_in(change)
    trained_check = train_report.held_out_check(models, project)
    for m in models:
        print(f"MODEL {train_report.describe(m)}")
    if trained_check is not None and not trained_check.passed:
        # decided before any run: a model trained on the cases that judge it can't be judged by them
        print(f"FAIL  {trained_check.name}: {trained_check.detail}")
        print("REJECTED: the change's model was trained on validation or test cases (or can't be "
              "resolved); no test case was run")  # fmt: skip
        checks = [trained_check.__dict__]
        history.record(project.workdir, "gate", project=project.name, verdict="REJECTED", change=change,
                       checks=checks)  # fmt: skip
        _write_gate(a, {"accepted": False, "verdict": "REJECTED", "checks": checks, "models": models})
        return 1
    if expected is not None and expected != actual and not a.run_anyway:
        # decided before any run: a gate on different tests can only fail "tests untouched"
        detail = f"fingerprint {actual} != {expected}"
        print(f"FAIL  tests untouched: {detail}")
        print("REJECTED: the test cases, scorer or a guard suite differ from the ones this candidate is "
              "judged against; no test case was run (--run-anyway runs them)")  # fmt: skip
        history.record(project.workdir, "gate", project=project.name, verdict="REJECTED", change=change,
                       checks=[{"name": "tests untouched", "passed": False, "detail": detail}])  # fmt: skip
        _write_gate(a, {"accepted": False, "verdict": "REJECTED", "checks": [
            {"name": "tests untouched", "passed": False, "detail": detail}]})  # fmt: skip
        return 1
    policy = GatePolicy()
    opt = Optimizer(project, [], verbose=False, progress=not a.quiet, usage_wait=_usage_wait(a))
    base_run = opt.run_suite(project.primary, project.base_config, test)
    power = best_case(base_run.scores(), {c.id: c.group for c in test}, policy)
    complete = {c.id for c in test} <= set(base_run.scores())
    if complete:  # the base config's own test results: what `fiden optimize` checks before searching
        GateLedger(project.workdir).save_base(actual, project.base_config, base_run.scores(),
                                              project.code_version)  # fmt: skip
    if power.possible is False and complete and not a.run_anyway:
        n = len(test) * project.trials + sum(
            len(g.cases) * (g.trials or project.trials) for g in project.guards
        )
        print(f"INSUFFICIENT_EVIDENCE: {power.summary()}")
        print(f"The candidate was not run ({n} runs saved): on this test split no change could be "
              "accepted, so a verdict would say nothing about it. Add test cases the base config fails "
              "(--run-anyway runs it regardless).")  # fmt: skip
        history.record(project.workdir, "gate", project=project.name, verdict="INSUFFICIENT_EVIDENCE",
                       change=change, power=power.to_dict())  # fmt: skip
        _write_gate(a, {"accepted": False, "verdict": "INSUFFICIENT_EVIDENCE", "power": power.to_dict()})
        return 3
    cand_run = opt.run_suite(project.primary, candidate, test)
    guards = {
        g.name: (opt.run_suite(g, project.base_config), opt.run_suite(g, candidate), g.cases)
        for g in project.guards
    }
    from fiden.optimize.engine import record_uses

    uses = record_uses(GateLedger(project.workdir), actual, candidate, project.guards)
    result = gate(
        base_run,
        cand_run,
        test,
        policy,
        guards=guards,
        test_uses=uses,
        expected_fingerprint=expected,
        actual_fingerprint=actual,
        extra_checks=[trained_check] if trained_check is not None else None,
    )
    for c in result.checks:
        print(f"{'PASS' if c.passed else 'FAIL'}  {c.name}: {c.detail}")
    if expected is None:
        print(
            f"NOTE  tests untouched: not checked (fingerprint {actual}); pass --expect-fingerprint from the base branch"
        )
    for metric, r in result.costs.items():
        print(f"COST  {describe(metric, r, policy.confidence)}")
    moved = [row for row in result.cases if row["change"]]
    for row in moved[:10]:
        print(f"CASE  {row['case']}: {row['base']:.2f} -> {row['candidate']:.2f}")
    if len(moved) > 10:
        print(f"CASE  ... {len(moved) - 10} more changed cases in gate.json")
    for w in _sanity(base_run.traces + cand_run.traces):
        print(f"WARN  {w}")
    usage = {}
    if models:
        usage = {"test": train_report.local_usage(cand_run.traces)}
        usage.update(
            {f"guard: {name}": train_report.local_usage(runs[1].traces) for name, runs in guards.items()}
        )
        for where, per in usage.items():
            for spec, u in per.items():
                print(f"LOCAL {where}: {train_report.usage_line(spec, u)}")
    print(f"{result.verdict}: {result.reason}" if result.reason else result.verdict)
    history.record(
        project.workdir,
        "gate",
        project=project.name,
        verdict=result.verdict,
        base_mean=result.primary.baseline,
        cand_mean=result.primary.candidate,
        delta=result.primary.delta,
        ci=[result.primary.ci_low, result.primary.ci_high],
        groups=result.primary.n,
        change=change,
        checks=[{"name": c.name, "passed": c.passed, "detail": c.detail} for c in result.checks],
    )
    payload = result.to_dict()
    if models:
        payload.update(models=models, local_usage=usage)
    _write_gate(a, payload, _gate_comment(project, candidate, result, models, usage))
    if result.accepted:
        return 0
    return 2 if result.inconclusive else (3 if result.insufficient else 1)  # 2: no verdict, re-run


def _cost_line(traces) -> str:
    """Latency percentiles, model calls and tokens per run, from the traces' spans."""
    from fiden.evals.costs import run_metrics

    runs = [run_metrics(t) for t in traces if not t.outcome.get("unavailable")]
    if not runs:
        return "cost: no runs"
    lat = sorted(r["latency_s"] for r in runs)

    def q(p: float) -> float:
        return lat[min(len(lat) - 1, int(p * len(lat)))]

    calls = sum(r["llm_calls"] for r in runs) / len(runs)
    tokens = sum(r["tokens"] for r in runs) / len(runs)
    line = f"per run: latency p50 {q(0.5):.1f}s, p90 {q(0.9):.1f}s; {calls:.1f} model calls"
    return line + (f", {tokens:,.0f} tokens" if tokens else "")


def _sanity(traces) -> list[str]:
    from fiden.evals.sanity import scorer_warnings

    return scorer_warnings(traces)


def cmd_splits(a) -> int:
    project = _project(a)
    s = project.splits()
    for line in s.summary():
        print(line)
    for cid, why in s.excluded[:20]:
        print(f"  dropped {cid}: {why}")
    if a.list:
        print("split\tgroup\tcases")
        for line in s.listing():
            print(line)
    return 0


def cmd_checks_synth(a) -> int:
    from fiden.checks import CheckSet
    from fiden.checks.synth import examples_from_traces, synthesize_checks

    project = _project(a)
    st = _settings(a)
    a.checks = str(_path(a.checks, st.checks, "checks file"))
    existing = CheckSet.load(a.checks)
    examples = examples_from_traces(
        TraceStore(_path(a.traces, st.traces, "traces file")).load(), project.cases
    )
    brief = a.brief or f"The agent '{project.name}'."
    llm = _private(make_llm(a.llm), a)
    if llm is None:
        raise SystemExit("checks synth needs --llm")
    out = synthesize_checks(llm, examples, brief, existing, n=a.n)
    print(f"{len(examples)} judged runs ({sum(not e.passed for e in examples)} failures)")
    print(out.summary())
    if out.accepted and not a.dry_run:
        for c in out.accepted:
            existing.add(c)
        existing.save(a.checks)
        print(f"wrote {a.checks}: review it like any test change")
    return 0


def cmd_checks_ci(a) -> int:
    from fiden.checks import CheckSet
    from fiden.checks.ci import accept_failures, run_ci, update_baseline

    project = _project(a)
    a.checks = str(_path(a.checks, _settings(a).checks, "checks file"))
    checks = CheckSet.load(a.checks)
    if not len(checks):
        raise SystemExit(f"no checks in {a.checks}")
    cases = _cases(project, a.split)
    if a.limit:
        import hashlib  # a fixed pseudo-random subset, not the alphabetically first groups

        cases = sorted(cases, key=lambda c: hashlib.sha256(c.group.encode()).hexdigest())[: a.limit]
    config = json.loads(Path(a.config).read_text()) if a.config else None
    result = run_ci(project, checks, cases, config, reruns=a.reruns)
    print(result.render())
    history.record(
        project.workdir, "checks_ci", project=project.name, passed=result.passed, cases=result.cases,
        new=len(result.new), flaky=len(result.flaky), known=len(result.known), fixed=len(result.fixed),
    )  # fmt: skip
    if a.update or a.accept:
        update_baseline(checks, result)
        if a.accept:
            accept_failures(checks, result)
        checks.save(a.checks)
        print(f"baseline updated in {a.checks}")
        return 0
    return 0 if result.passed else 1


def _judge_traces(a, st) -> list:
    """The traces to label or grade; with --component NAME, each seen as that component's call
    (`fiden.components.component_view`): its input and output, so labels attach to what it returned."""
    traces = TraceStore(_path(a.traces, st.traces, "traces file")).load()
    if not getattr(a, "component", None):
        return traces
    from fiden.components import component_view

    return [v for t in traces if (v := component_view(t, a.component, a.call)) is not None]


def cmd_judge_label(a, ask=input) -> int:
    """Label judged outputs blind: the judge's verdict is never shown, so it cannot anchor people."""
    from fiden.judge import Label, LabelStore, sample_for_labeling

    st = _settings(a)
    store = LabelStore(_path(a.labels, st.labels, "labels file"))
    todo = sample_for_labeling(_judge_traces(a, st), a.n, a.seed, store.load())
    print(f"{len(todo)} outputs to label (random sample). p = pass, f = fail, s = skip, q = quit")
    for i, t in enumerate(todo, 1):
        print(f"\n[{i}/{len(todo)}] case {t.case_id}\ninput: {json.dumps(t.inputs, default=str)[:1500]}")
        print(f"output: {json.dumps(t.output, default=str)[:3000]}")
        while (answer := ask("pass/fail/skip/quit? ").strip().lower()[:1]) not in ("p", "f", "s", "q"):
            pass
        if answer == "q":
            break
        if answer != "s":
            store.add(Label(t.case_id or t.trace_id, t.output, answer == "p", by=a.by or st.review_by))
    return 0


def cmd_judge_calibrate(a) -> int:
    from fiden.judge import LabelStore, calibrate, judge_vs_labels, ppi_mean

    st = _settings(a)
    traces = [t for t in _judge_traces(a, st) if t.outcome.get("passed") is not None]
    labels = {
        k: v
        for k, v in LabelStore(_path(a.labels, st.labels, "labels file")).load().items()
        if v.sampled == "random"
    }
    pairs = judge_vs_labels(traces, labels)
    if not pairs:
        print("no labeled outputs match these traces; run `fiden judge label` first")
        return 1
    print(calibrate(pairs).render())
    est = ppi_mean([float(t.outcome["passed"]) for t in traces], [(float(j), float(h)) for j, h in pairs])
    print(
        f"pass rate: judge says {est.judge_only:.1%}; corrected for the judge's errors "
        f"{est.value:.1%} (95% CI {est.ci_low:.1%}-{est.ci_high:.1%}) from {est.n_labeled} labels"
    )
    return 0


def cmd_judge_audit(a) -> int:
    from fiden.judge.audit import audit, llm_judge_view
    from fiden.judge.scorer import LLMJudge
    from fiden.project import load_attr

    st = _settings(a)
    traces = TraceStore(_path(a.traces, st.traces, "traces file")).load()
    if a.failed:
        traces = [t for t in traces if t.outcome.get("passed") is False]
    if a.limit:
        traces = traces[-a.limit :]
    if a.view:
        view = load_attr(a.view, "view")
    else:
        spec = a.project or (st.project and str(st.project))
        scorer = load_project(spec).scorer if spec else None
        scorer = getattr(scorer, "fallback", None) if not isinstance(scorer, LLMJudge) else scorer
        if not isinstance(scorer, LLMJudge):
            print("no judge view: pass --view file.py:fn (a function trace -> the text your judge is given), "
                  "or a --project whose scorer is an fd.llm_judge")  # fmt: skip
            return 2
        view = llm_judge_view(scorer)
    report = audit(traces, view, a.threshold)
    if not report.traces:
        print("no judged traces (traces with a pass/fail outcome) to audit")
        return 1
    print(report.render(a.examples))
    return 0


def _grader(a, st):
    """--grader file.py:fn (trace -> (passed, reason)), else the project's fd.llm_judge."""
    from fiden.judge.scorer import LLMJudge
    from fiden.project import load_attr

    if a.grader:
        return load_attr(a.grader, "grade")
    spec = a.project or (st.project and str(st.project))
    scorer = load_project(spec).scorer if spec else None
    scorer = scorer if isinstance(scorer, LLMJudge) else getattr(scorer, "fallback", None)
    if not isinstance(scorer, LLMJudge):
        raise SystemExit(
            "fiden: pass --grader file.py:fn (trace -> (passed, reason)), or a --project with an fd.llm_judge"
        )
    from fiden.evals.cases import Case
    from fiden.tracing.codec import plain

    def grade(t):
        inputs = plain(t.inputs)
        case = Case(t.case_id or t.trace_id, inputs if isinstance(inputs, dict) else {"input": inputs})
        sc = scorer(case, plain(t.output), t)
        return sc.passed, sc.detail or ""

    return grade


def _judge_dir(st) -> Path:
    return Path(st.workdir)


def cmd_judge_reference(a) -> int:
    from fiden.judge.triage import run_reference

    st = _settings(a)
    traces = _judge_traces(a, st)
    if a.limit:
        traces = traces[-a.limit :]
    path = _judge_dir(st) / "reference.jsonl"
    grade = _grader(a, st)

    def progress(i, n):
        if i == n or i % 10 == 0:
            print(f"  {i}/{n} graded", flush=True)

    votes = run_reference(traces, grade, path, a.samples, a.tiebreak, a.workers, progress)
    split = sum(1 for v in votes.values() if v.split)
    print(f"{len(votes)} outputs graded by the reference judge ({path}); {split} with a split vote")
    return 0


def cmd_judge_plan(a) -> int:
    from fiden.judge import LabelStore
    from fiden.judge.triage import load_votes, make_plan
    from fiden.project import load_attr

    st = _settings(a)
    traces = _judge_traces(a, st)
    votes = load_votes(_judge_dir(st) / "reference.jsonl")
    if not votes:
        print("no reference votes yet: run `fiden judge reference` first")
        return 1
    traces = [t for t in traces if t.trace_id in votes]
    checks = {}
    if a.check:
        fn = load_attr(a.check, "check")
        checks = {t.trace_id: fn(t) for t in traces}
    labeled = LabelStore(_path(a.labels, st.labels, "labels file")).load()
    plan = make_plan(traces, votes, a.n, a.disputed_share, checks, a.seed, labeled)
    out = _judge_dir(st) / "label_plan.json"
    plan.save(out)
    d = sum(1 for i in plan.items if i.stratum == "disputed")
    print(
        f"label plan ({out}): {len(plan.items)} outputs, {d} of the {plan.strata['disputed']} disputed and "
        f"{len(plan.items) - d} of the {plan.strata['agreed']} agreed; label them in `fiden review`"
    )
    if a.check:
        decided = sum(1 for v in checks.values() if v is not None)
        print(f"  the code check decided {decided} of {len(checks)} outputs")
    return 0


def cmd_judge_agreement(a) -> int:
    from fiden.judge import LabelStore
    from fiden.judge.triage import Plan, agreement, human_pass_rate, load_votes
    from fiden.project import load_attr

    st = _settings(a)
    plan = Plan.load(_judge_dir(st) / "label_plan.json")
    if plan is None:
        print("no label plan: run `fiden judge plan` first")
        return 1
    traces = {t.trace_id: t for t in _judge_traces(a, st)}
    labels = LabelStore(_path(a.labels, st.labels, "labels file")).load()
    human = {i.trace_id: labels[i.key].passed for i in plan.items if i.key in labels}
    print(f"{len(human)} of {len(plan.items)} planned outputs labeled")
    if not human:
        return 1
    graders = {
        "production judge": {
            k: (None if t.outcome.get("passed") is None else bool(t.outcome["passed"]))
            for k, t in traces.items()
        },  # fmt: skip
        "reference judge": {k: v.majority for k, v in load_votes(_judge_dir(st) / "reference.jsonl").items()},
    }
    if a.check:
        fn = load_attr(a.check, "check")
        graders["code check (where it decides)"] = {i.trace_id: fn(traces[i.trace_id]) for i in plan.items}
    for name, verdicts in graders.items():
        ag = agreement(plan, human, verdicts, name)
        print(ag.render() if ag else f"{name}: no overlap with the labels")
    pr = human_pass_rate(plan, human)
    if pr:
        print(f"people would pass {pr[0]:.0%} of all outputs (95% CI {pr[1][0]:.0%}-{pr[1][1]:.0%})")
    return 0


NEXT_STEPS = """
Next:
  1. Fill in the TODOs in fiden_project.py (or check what --auto wrote).
  2. Trace production: once at startup  fd.configure(store="traces/prod.jsonl"),  and @fd.agent on
     the entry point (or point `traces` in fiden.toml at an import: fiden import --help).
  3. fiden eval                score today's config on the tests
     fiden loop --once         one run of the improvement loop on the traces
     fiden review              confirm drafted tests, see the dashboard"""


def _write_toml(path: Path, by: str) -> None:
    text = settings_mod.TEMPLATE.format(by=by)
    text = text.replace('project = "app.py:project"', 'project = "fiden_project.py:project"', 1)
    text = text.replace('# config_file = "agent_config.json"', 'config_file = "agent_config.json"', 1)
    path.write_text(text)


def cmd_init(a) -> int:
    import getpass

    from fiden.templates import TEMPLATES, config, render

    path = Path(settings_mod.FILENAME)
    if a.list:
        for name, what in TEMPLATES.items():
            print(f"  {name:<18} {what}")
        return 0
    if not a.template and not a.auto:
        if path.exists() and not a.force:
            print(f"{path} already exists (use --force to overwrite)")
            return 1
        path.write_text(settings_mod.TEMPLATE.format(by=getpass.getuser()))
        print(f"wrote {path}. Set `project` and `traces` in it, or start from a template:\n"
              "  fiden init --template function     (fiden init --list for all; --auto reads your repo)")  # fmt: skip
        return 0
    project_file = Path("fiden_project.py")
    if project_file.exists() and not a.force:
        print(f"{project_file} already exists (use --force to overwrite)")
        return 1
    name = a.name or Path.cwd().name
    wrote = []
    if a.auto:
        from fiden import setup_agent

        spec = a.llm or (_settings(a).draft_llm if path.exists() else None)
        llm = _private(make_llm(spec), a) if spec else None
        if llm is None:
            raise SystemExit(
                "--auto needs a model: --llm claude-code:sonnet (or anthropic:<model>, fiden:setup)"
            )
        print("reading the repository to set up fiden (nothing in it is changed)...")
        try:
            s = setup_agent.setup(Path.cwd(), llm, name=a.name, template=a.template)
        except ValueError as exc:
            raise SystemExit(f"{exc}\nStart from a template instead: fiden init --template <name>") from exc
        wrote = setup_agent.write(Path.cwd(), s, force=a.force)
        print(f"template: {s.template}; the project loads, with {len(s.checked.get('params', []))} things a fix may "
              f"change: {', '.join(s.checked.get('params', []))}")  # fmt: skip
        for w in s.warnings:
            print(f"  WARNING: {w}")
        for n in s.notes:
            print(f"  check: {n}")
        if s.patch:
            print("Your agent hardcodes its config. fiden/wire-config.patch makes it read agent_config.json, so "
                  "fixes reach production. Review it, then: git apply fiden/wire-config.patch")  # fmt: skip
    else:
        project_file.write_text(render(a.template, name))
        wrote.append(str(project_file))
        cfg = Path("agent_config.json")
        if not cfg.exists():
            cfg.write_text(config(a.template))
            wrote.append(str(cfg))
    if not path.exists():
        _write_toml(path, getpass.getuser())
        wrote.append(str(path))
    print("wrote " + ", ".join(wrote) + NEXT_STEPS)
    return 0


def _drafter(a, st):
    from fiden.groundtruth import GroundTruthSpec

    spec = a.llm or st.draft_llm
    llm = _private(make_llm(spec), a)
    if llm is None:
        raise SystemExit("tests draft needs --llm (or [draft] llm in fiden.toml)")
    gt = None
    if getattr(a, "project", None) or st.project:  # a project may say how to draft and verify
        gt = _project(a).groundtruth
    gt = gt if isinstance(gt, GroundTruthSpec) else GroundTruthSpec()
    from fiden import behavior

    brief = behavior.with_brief(a.brief or st.draft_brief or None, behavior.text(settings=st))
    d = gt.drafter(llm, name=spec, brief=brief, redact_keys=st.redact)
    if st.draft_blind and d.hide is None:
        raise SystemExit("[draft] blind = true needs a `hide` rule in the project's GroundTruthSpec")
    return d


def cmd_tests_draft(a) -> int:
    from fiden.groundtruth import ExpectationStore, draft_many

    st = _settings(a)
    traces = TraceStore(_path(a.traces, st.traces, "traces file")).load()
    store = ExpectationStore(_path(a.tests, st.tests, "tests file"))
    errors: list = []
    made = draft_many(
        traces, _drafter(a, st), store, only_failed=a.failed, limit=a.n, workers=a.workers,
        on_error=lambda t, e: errors.append((t.case_id or t.trace_id, e)),
    )  # fmt: skip
    low = sum(1 for e in made if e.confidence is not None and e.confidence < 0.85)
    print(f"drafted {len(made)} expected outcomes into {store.path} ({low} low-confidence: look carefully)")
    _failures(errors, "draft")
    print("review them: fiden review")
    return 0 if made or not errors else 1


def _architecture(a, st):
    from fiden.groundtruth import GroundTruthSpec

    gt = _project(a).groundtruth if (getattr(a, "project", None) or st.project) else None
    if not isinstance(gt, GroundTruthSpec) or gt.architecture is None:
        raise SystemExit("this needs a project whose GroundTruthSpec sets `architecture`")
    spec = a.llm or st.draft_llm
    llm = _private(make_llm(spec), a)
    if llm is None:
        raise SystemExit("this needs --llm (or [draft] llm in fiden.toml)")
    return gt, llm, spec


def cmd_tests_spec(a) -> int:
    """Expected outcomes for known intents (one per line in a file), derived from the architecture."""
    from concurrent.futures import ThreadPoolExecutor

    from fiden.groundtruth import ExpectationStore
    from fiden.groundtruth.spec import SpecDrafter

    st = _settings(a)
    gt, llm, spec = _architecture(a, st)
    store = ExpectationStore(_path(a.tests, st.tests, "tests file"))
    intents = [x.strip() for x in Path(a.intents).read_text().splitlines() if x.strip()]
    drafter = SpecDrafter(llm, gt.architecture, name=spec)

    def one(intent):
        try:
            return store.add(drafter.solve(intent).expectation), None
        except Exception as exc:  # noqa: BLE001 - reported per intent
            return None, (intent[:60], exc)

    with ThreadPoolExecutor(max_workers=max(1, a.workers)) as pool:
        done = list(pool.map(one, intents))
    made = [e for e, _ in done if e]
    bad = sum(1 for e in made if not (e.verify or {}).get("ok"))
    print(f"derived {len(made)} expected outcomes into {store.path} ({bad} failed on a copy of the system)")
    _failures([err for _, err in done if err], "derive")
    print("review them: fiden review")
    return 0 if made else 1


def cmd_tests_generate(a) -> int:
    """New scenarios from the system's data, each solved twice independently."""
    from fiden.groundtruth import ExpectationStore
    from fiden.groundtruth.spec import ScenarioGenerator, generate_many, targets_from_clusters

    st = _settings(a)
    gt, llm, spec = _architecture(a, st)
    store = ExpectationStore(_path(a.tests, st.tests, "tests file"))
    errors: list[str] = []
    targets = None
    if a.aim:
        from fiden.cluster import cluster_failures, failure_rates

        traces = TraceStore(_path(a.traces, st.traces, "traces file")).load()
        floor = a.min_fail_rate if a.min_fail_rate is not None else (0.5 if failure_rates(traces) else None)
        clusters = cluster_failures(traces, llm, min_fail_rate=floor)
        if not clusters:
            raise SystemExit("--aim found no failing traces to aim at")
        targets = targets_from_clusters(clusters, redact_keys=st.redact)
        print(
            f"aiming at {len(targets)} failure types: " + "; ".join(f"{c.label} ({c.size})" for c in clusters)
        )
    gen = ScenarioGenerator(
        llm,
        gt.architecture,
        categories=gt.categories,
        complications=gt.complications,
        targets=targets,
        name=spec,
    )
    scs = generate_many(
        gen, a.n, store, seed=a.seed, workers=a.workers, on_error=lambda s, e: errors.append((f"seed {s}", e))
    )
    written = [sc for sc in scs if sc.expectation is not None]
    errors += [(f"({sc.category})", ValueError(sc.detail)) for sc in scs if sc.expectation is None]
    agreed = sum(sc.agreed for sc in written)
    print(f"generated {len(written)} of {a.n} scenarios into {store.path}: {agreed} agreed by an independent "
          f"solver, {len(written) - agreed} flagged")  # fmt: skip
    _failures(errors, "generate")
    if written:
        print("review them: fiden review")
    return 0 if written else 1


def cmd_tests_list(a) -> int:
    from fiden.groundtruth import ExpectationStore

    st = _settings(a)
    store = ExpectationStore(_path(a.tests, st.tests, "tests file"))
    rows = sorted(store.load().values(), key=lambda e: (e.status, e.id))
    for e in rows:
        if a.status and e.status != a.status:
            continue
        conf = f"{e.confidence:.0%}" if e.confidence is not None else "  - "
        req = json.dumps(e.inputs, default=str)
        print(f"{e.id}  {e.status:9}  {conf:>4}  {req[:90]}")
    return 0


def cmd_tests_corrections(a) -> int:
    """Reviewer decisions as drafter training pairs (JSONL), and acceptance rates per draft source."""
    from fiden.groundtruth import ExpectationStore, accuracy_by_source, corrections

    st = _settings(a)
    store = ExpectationStore(_path(a.tests, st.tests, "tests file"))
    rows = corrections(store)
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text("".join(json.dumps(r, default=str) + "\n" for r in rows))
        print(f"wrote {len(rows)} reviewed drafts to {a.out}")
    for src, r in sorted(accuracy_by_source(store).items()):
        conf = (
            f"; {r['confident_as_is_rate']:.0%} of {r['confident']} confident ones" if r["confident"] else ""
        )
        print(
            f"{src:9} {r['reviewed']:4} reviewed: {r['as_is_rate']:.0%} accepted as is, {r['edited']} edited, {r['rejected']} rejected{conf}"
        )
    if not rows:
        print("no reviewed drafts yet: confirm or reject some in `fiden review`")
    return 0


def cmd_tests_stats(a) -> int:
    from fiden.groundtruth import ExpectationStore, review_stats

    st = _settings(a)
    s = review_stats(ExpectationStore(_path(a.tests, st.tests, "tests file")))
    print(
        f"{s['confirmed']} confirmed, {s['draft']} waiting, {s['rejected']} rejected"
        + (f"; {s['edited']} confirmed after edits ({s['edit_rate']:.0%})" if s["confirmed"] else "")
        + (
            f"; median review {s['median_review_s']:.0f}s, {s['total_review_min']:.1f} min in all"
            if s["median_review_s"] is not None
            else ""
        )
    )
    return 0


def cmd_review(a) -> int:
    import webbrowser

    from fiden.review import App, make_server

    st = _settings(a)
    for key in ("tests", "labels", "traces"):
        value = getattr(a, key, None)
        if value:
            setattr(st, key, Path(value).resolve())
    name, extra = None, []
    if getattr(a, "project", None) or st.project:
        try:
            p = _project(a)
            name, extra = p.name, list(getattr(p.groundtruth, "extra_keys", None) or {})
            st.workdir = Path(p.workdir)
        except (SystemExit, ImportError, AttributeError) as exc:
            print(f"(could not load the project, showing files only: {exc})")
    import errno

    from fiden.review import LOOPBACK, Reviewers, Sessions
    from fiden.review.supabase import SupabaseAuth

    host = a.host or st.review_host
    team = a.team or host not in LOOPBACK
    reviewers = Reviewers(st.workdir / "reviewers.json") if team else None
    auth = None
    supa = {**st.review_supabase}
    supa["url"] = os.environ.get("FIDEN_SUPABASE_URL") or supa.get("url", "")
    supa["anon_key"] = os.environ.get("FIDEN_SUPABASE_ANON_KEY") or supa.get("anon_key", "")
    if team and supa["url"]:
        if not st.review_allow:
            raise SystemExit(
                "[review.supabase] is set but [review] allow is empty, so nobody could sign in with Google:"
                ' add emails or "@yourcompany.com"'
            )
        try:
            auth = SupabaseAuth(supa["url"], supa["anon_key"], tuple(st.review_allow),
                                supa.get("provider") or "google")  # fmt: skip
        except ValueError as exc:
            raise SystemExit(f"{st.path or 'fiden.toml'}: {exc}") from exc
    if team and auth is None and not reviewers.load():  # type: ignore[union-attr]
        raise SystemExit(
            "a shared review server needs people to sign in: add them first with fiden reviewers add NAME,"
            " or set [review.supabase] and [review] allow for Google sign-in"
        )
    opts = {"host": host, "reviewers": reviewers, "hosts": a.allow_host or st.review_hosts or None,
            "secure_cookie": a.secure_cookie, "auth": auth, "public_url": a.url or st.review_url,
            "sessions": Sessions(st.workdir / "review_sessions.json") if team else None}  # fmt: skip
    app, port = App(st, extra, name), a.port or st.review_port
    try:
        server = make_server(app, port, **opts)
    except OSError as exc:
        if exc.errno != errno.EADDRINUSE:
            raise
        server = make_server(app, 0, **opts)  # busy: any free port, and say which
        print(f"port {port} is in use; using {server.server_address[1]} instead", flush=True)
    shown = "127.0.0.1" if host in ("0.0.0.0", "::") else host
    url = f"http://{shown}:{server.server_address[1]}/"
    ways = []
    if auth is not None:
        ways.append(f"Google sign-in for {', '.join(st.review_allow)}")
    if reviewers is not None and reviewers.load():
        ways.append(f"{len(reviewers.load())} access keys")
    who = "sign in with " + " or ".join(ways) if ways else "just you"
    print(f"fiden review at {url}  ({who}; Ctrl-C to stop)", flush=True)
    if not a.no_browser and not team:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


def cmd_reviewers(a) -> int:
    from fiden.review import Reviewers

    r = Reviewers(_settings(a).workdir / "reviewers.json")
    if a.reviewers_cmd == "add":
        try:
            key = r.add(a.name)
        except ValueError as exc:
            raise SystemExit(str(exc)) from exc
        print(
            f"access key for {a.name.strip()} (shown once; send it privately, it is not stored):\n\n  {key}\n"
        )
        print(f"stored as a hash in {r.path}; revoke with: fiden reviewers remove {a.name.strip()!r}")
        return 0
    if a.reviewers_cmd == "remove":
        if not r.remove(a.name):
            raise SystemExit(f"no reviewer named {a.name!r}")
        print(f"{a.name} can no longer sign in (signed-in pages stop working on their next request)")
        return 0
    users = r.load()
    for name, rec in sorted(users.items()):
        print(f"{name}  (added {time.strftime('%Y-%m-%d', time.localtime(rec.get('added', 0)))})")
    if not users:
        print("no reviewers yet: fiden reviewers add NAME")
    return 0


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


def _loop(a, params: dict | None = None, on_event=None):
    """A Loop for this command: settings, project (re-imported each tick), model, policy, shipper."""
    from fiden.loop import Loop, LoopPolicy
    from fiden.project import load_project

    st = _settings(a)
    spec = getattr(a, "project", None) or st.project
    policy_keys = {"window", "min_cases", "growth", "judge_sample", "draft_per_tick", "min_confirmed", "rounds",
                   "max_runs"}  # fmt: skip
    params = dict(params or {})
    caps = {k: params.pop(k) for k in ("max_llm_calls", "max_llm_usd", "max_runs") if k in params}
    policy = LoopPolicy().updated({k: v for k, v in st.loop.items() if k in policy_keys}).updated(params)
    a._budget = None  # a fresh budget per tick
    budget = _budget(a)
    # a job's limits (from fiden cloud) can only tighten the ones set here, never loosen them
    tighter = lambda mine, job: job if mine is None else min(mine, job)  # noqa: E731
    if "max_llm_calls" in caps:
        budget.llm_calls = tighter(budget.llm_calls, int(caps["max_llm_calls"]))
    if "max_llm_usd" in caps:
        budget.llm_usd = tighter(budget.llm_usd, float(caps["max_llm_usd"]))
    llm = _private(make_llm(getattr(a, "llm", None) or st.draft_llm), a)
    runs = budget.agent_runs
    if "max_runs" in caps:
        runs = tighter(runs, int(caps["max_runs"]))
    if runs:
        policy.max_runs = tighter(policy.max_runs, runs)
    return Loop(st, (lambda: load_project(spec, fresh=True)) if spec else None, llm, policy, _shipper(st),
                on_event=on_event, webhook=st.loop.get("webhook"))  # fmt: skip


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
    name = load_project(spec).name if spec else st.name
    redact = lambda text: text  # noqa: E731
    if st.pii or st.pii_patterns:
        from fiden.redact import Redactor

        redact = Redactor(st.pii, st.pii_patterns).redact
    worker = Worker(Client(a.server, token), a.name or socket.gethostname(), {name: spec or ""},
                    lambda project, params, on_event: _loop(a, params, on_event), redact=redact,
                    examples=bool(st.worker.get("examples")))  # fmt: skip
    if a.once:  # one job if there is one: for cron, or to check the setup
        worker.hello()
        job = worker.claim()
        if job is None:
            print("no job waiting")
            return 0
        return 0 if worker.run_job(job) else 1
    worker.run_forever()
    return 0


def _gate_comment(project, candidate: dict, result, models=None, usage=None) -> str:
    from fiden.ship.github import gate_comment

    body = gate_comment(project.name, project.base_config, candidate, result)
    if models:
        from fiden.train import report as train_report

        lines = ["", "<details><summary>Models in this change</summary>", ""]
        lines += [f"- {train_report.describe(m)}" for m in models]
        for where, per in (usage or {}).items():
            lines += [f"- {where}: {train_report.usage_line(spec, u)}" for spec, u in per.items()]
        body += "\n".join([*lines, "", "</details>"]) + "\n"
    return body


def cmd_comment(a) -> int:
    """Post (or update) the gate's comment on the pull request this CI run is for."""

    from fiden.ship.github import pr_from_env, upsert_comment

    body = Path(a.file).read_text()
    target = (a.repo, a.pr) if a.repo and a.pr else pr_from_env()
    if target is None:
        print("not a pull-request run (no GITHUB_REPOSITORY / event): comment not posted")
        return 0 if a.optional else 1
    token = os.environ.get(a.token_env)
    if not token:
        raise SystemExit(f"${a.token_env} is not set")
    out = upsert_comment(target[0], target[1], body, token, a.api)
    print(f"{out['action']} the fiden comment on {target[0]}#{target[1]}: {out['url']}")
    return 0


def cmd_clusters(a) -> int:
    traces = TraceStore(a.traces).load()
    from fiden import behavior

    llm = _private(make_llm(a.llm), a)
    intended = behavior.text(settings=_settings(a)) if llm is not None else None
    blamed = None
    if a.blame:
        from fiden.blame import Blame

        blamed = Blame.load(a.blame)
    clusters = cluster_failures(traces, llm, min_fail_rate=a.min_fail_rate, behavior=intended, blame=blamed)
    failed = sum(c.size for c in clusters)
    what = (
        f"cases failing at least {a.min_fail_rate:.0%} of their runs"
        if a.min_fail_rate is not None
        else "failed"
    )
    print(f"{failed} {what} of {len(traces)} traces, {len(clusters)} failure types")
    for c in clusters:
        rate = f"  (fails {c.fail_rate:.0%} of runs)" if c.fail_rate is not None else ""
        cause = f"  [{c.cause}]" if c.cause else ""
        print(
            f"\n{c.size:4d}  {c.label}{rate}{cause}" + (f"\n      {c.description}" if c.description else "")
        )
        if c.case_ids:  # production traces have none
            print("      cases: " + ", ".join(c.case_ids[:8]) + (" …" if len(c.case_ids) > 8 else ""))
        if c.example and c.example not in c.label:
            print(f"      e.g. {c.example[:160]}")
        for e in c.evidence:
            print(f"      seen: {e}")
    return 0


# -- post-training ---------------------------------------------------------------------------------
def _kv(items: list[str], flag: str) -> dict:
    """KEY=VALUE pairs (values read as JSON when they parse)."""
    out = {}
    for item in items:
        key, eq, value = item.partition("=")
        if not (eq and key):
            raise SystemExit(f"fiden: {flag} {item!r}: expected KEY=VALUE")
        try:
            out[key] = json.loads(value)
        except json.JSONDecodeError:
            out[key] = value
    return out


def _models_dir(a) -> Path:
    """The local-model registry: --workdir (or fiden.toml's work dir, else .fiden) + /models."""
    from fiden.train import local

    if os.environ.get("FIDEN_MODELS"):
        return local.root()
    workdir = getattr(a, "workdir", None)
    if workdir is None:
        st = _settings(a)
        workdir = st.workdir if st.path is not None else ".fiden"
    local.set_root(Path(workdir) / "models")
    return local.root()


def cmd_train_export(a) -> int:
    """Training rows for one component (or the whole agent) from train-split runs only."""
    from dataclasses import replace

    from fiden.train import data

    original = _project(a)
    project, recorded = _component_project(a, original)
    splits = project.splits()
    guard = data.TrainOnly(splits, original.splits() if a.component else None)
    train = [guard.check(c) for c in splits.train]
    if not train:
        raise SystemExit("fiden: the train split is empty: nothing to train on")
    opt = Optimizer(project, [], verbose=False, progress=not a.quiet, usage_wait=_usage_wait(a))
    if recorded is not None:
        from fiden.components import seed_base

        seed_base(opt, project, recorded)
    base = opt.run_suite(project.primary, project.base_config, train)
    runs = [("passing", base.traces)]
    teacher = _kv(a.teacher, "--teacher") if a.teacher else None
    made = 0
    if teacher:
        tconfig = {**project.base_config, **teacher}
        budget = a.max_runs if a.max_runs is not None else 10**9
        suite = replace(project.primary, trials=1)
        for r in range(a.teacher_samples):
            have: dict[str, int] = {}
            for _, traces in runs:
                for t in traces:
                    if t.passed:
                        have[t.case_id] = have.get(t.case_id, 0) + 1
            todo = train if r == 0 else [c for c in train if have.get(c.id, 0) < a.min_per_case]
            todo = todo[: max(0, budget - made)]
            if not todo:
                break
            before = opt.evaluations
            got = opt.run_suite(suite, tconfig, todo, tag=f"teacher-sample-{r}" if r else None)
            made += opt.evaluations - before
            runs.insert(r, ("teacher", got.traces))  # teacher rows first: preferred under --per-case
            ok = sum(1 for t in got.traces if t.passed)
            print(f"[fiden] teacher sample {r + 1}: {ok}/{len(got.traces)} of {len(todo)} train cases pass "
                  f"({opt.evaluations - before} runs made)")  # fmt: skip
    rows = data.collect(runs, train, guard, a.component, a.unit)
    scorer = getattr(project.scorer, "scorer_version", None)
    manifest = data.write(
        a.out, a.format, rows, guard, component=a.component, unit=a.unit, project=original.name,
        teacher={"config": teacher, "samples": a.teacher_samples, "runs_made": made} if teacher else None,
        scorer=scorer, per_case=a.per_case, test_fingerprint=project_fingerprint(original),
    )  # fmt: skip
    n = manifest["rows"]
    print(f"{a.format} rows: {n['train']} train + {n['valid']} valid (the trainer's held-out loss; "
          f"train-split groups) from {len(manifest['cases'])} of {len(train)} train-split cases; "
          f"by origin {manifest['by_origin']}")  # fmt: skip
    print(f"split {manifest['split_fingerprint']}; manifest: {Path(a.out) / 'manifest.json'}")
    print(f"next: fiden train run --data {a.out} --base MODEL --name NAME")
    return 0


def cmd_train_run(a) -> int:
    """Train an adapter on exported rows, and register base + adapter as a local model."""
    from fiden.train import backends, data, local

    where = _models_dir(a)
    manifest = data.load_manifest(a.data)
    job = backends.TrainJob(
        a.base, str(Path(a.data).resolve()), method=manifest["format"], rank=a.rank, scale=a.scale,
        layers=a.layers, iters=a.iters, batch_size=a.batch_size, grad_accumulation=a.grad_accumulation,
        learning_rate=a.learning_rate, max_seq_length=a.max_seq_length, seed=a.seed,
        save_every=a.save_every or a.iters, steps_per_eval=a.steps_per_eval,
    )  # fmt: skip
    trainer = backends.make_trainer(a.backend, **({"python": a.python} if a.python else {}))
    out = where / local._name_ok(a.name)
    print(f"[fiden] training {a.backend} LoRA on {a.base}: {manifest['rows']['train']} rows, {a.iters} steps "
          f"-> {out}", flush=True)  # fmt: skip
    import shutil

    out.mkdir(parents=True, exist_ok=True)
    free_gb = shutil.disk_usage(out).free / 1e9
    if free_gb < a.min_free_gb:  # training swaps a large model in and out: a full disk stops the machine
        raise SystemExit(f"fiden: only {free_gb:.1f} GB free on the disk of {out} (need --min-free-gb "
                         f"{a.min_free_gb:g}); not training")  # fmt: skip
    try:
        trained = trainer.train(job, out)
    except (RuntimeError, ValueError) as exc:
        raise SystemExit(f"fiden: {exc}") from None
    model = local.register_model(
        a.name, trained.base_model, trained.adapter_path, backend=trained.backend,
        training={"job": job.to_dict(), "metrics": trained.meta, "data": manifest, "data_dir": job.data},
        serve={"chat_template_args": {"enable_thinking": bool(a.thinking)}}, where=where,
    )  # fmt: skip
    m = trained.meta
    print(f"trained: {m.get('steps')} steps in {m.get('seconds', 0) / 60:.1f} min, peak memory "
          f"{m.get('peak_memory_gb')} GB; loss {m.get('train_loss', [[0, None]])[-1][1]} (train), "
          f"{(m.get('val_loss') or [[0, None]])[-1][1]} (held-out train rows)")  # fmt: skip
    print(f'model: {model.spec}  (use it in a config, e.g. {{"qa_model": "{model.spec}"}}, and gate it)')
    return 0


def cmd_train_register(a) -> int:
    from fiden.train import local

    model = local.register_model(
        a.name, a.base, a.adapter, serve={"chat_template_args": {"enable_thinking": bool(a.thinking)}},
        where=_models_dir(a),
    )  # fmt: skip
    print(f"model: {model.spec}")
    return 0


def cmd_train_models(a) -> int:
    from fiden.train import local

    models = local.registered(_models_dir(a))
    for m in models:
        print(m.summary())
    if not models:
        print(f"no local models in {local.root()}")
    return 0


def cmd_train_serve(a) -> int:
    """Serve a local model in the foreground (agents can then use local:NAME@URL)."""
    from fiden.train import local

    _models_dir(a)
    model = local.resolve(a.name)
    server = local.LocalServer(model, port=a.port)
    url = server.start()
    print(f"serving {model.summary()} at {url}  (Ctrl-C to stop)")
    print(f"model id: local:{model.name}@{url}")
    try:
        while server.proc is not None and server.proc.poll() is None:
            time.sleep(1)
    except KeyboardInterrupt:
        pass
    finally:
        server.stop()
    return 0


def _stronger(project, a) -> dict[str, dict]:
    """--stronger-config NAME:KEY=VALUE (values read as JSON when they parse) and --stronger VALUE
    (every component's model params set to VALUE)."""
    out: dict[str, dict] = {}
    if a.stronger:
        for p in project.space.params:
            if p.model and p.component:
                if p.choices is not None and a.stronger not in p.choices:
                    raise SystemExit(f"fiden: --stronger {a.stronger!r} is not one of {p.name}'s {p.choices}")
                out.setdefault(p.component, {})[p.name] = a.stronger
        if not out:
            raise SystemExit("fiden: --stronger: no Param(model=True, component=...) in the search space; "
                             "use --stronger-config NAME:KEY=VALUE")  # fmt: skip
    for item in a.stronger_config:
        name, sep, rest = item.partition(":")
        key, eq, value = rest.partition("=")
        if not (sep and eq and name and key):
            raise SystemExit(f"fiden: --stronger-config {item!r}: expected NAME:KEY=VALUE")
        try:
            parsed = json.loads(value)
        except json.JSONDecodeError:
            parsed = value
        out.setdefault(name, {})[key] = parsed
    return out


def cmd_blame(a) -> int:
    from fiden.blame import blame
    from fiden.jsonl import lines

    project = _project(a)
    st = _settings(a)
    traces = TraceStore(_path(a.traces, st.traces, "traces file")).load()
    if a.split != "all":
        ids = {c.id for c in project.splits()[a.split]}
        traces = [t for t in traces if t.case_id in ids]
    fixtures: dict = {}
    if a.fixtures:
        for line in lines(Path(a.fixtures)):
            row = json.loads(line)
            fixtures[(row["case"], row["component"])] = list(row["outputs"])
    kw = dict(
        components=a.component, sources=tuple(x.strip() for x in a.sources.split(",") if x.strip()),
        stronger=_stronger(project, a), fixtures=fixtures, match=a.match, max_runs=a.max_runs,
        trials=a.trials, control=a.control,
    )  # fmt: skip
    try:
        planned = blame(project, traces, **kw, dry_run=True)
    except ValueError as exc:
        raise SystemExit(f"fiden: {exc}") from None
    c = planned.cost
    print(f"{len(planned.failing)} failing {a.split} runs, components {', '.join(planned.components) or '(none)'}: "
          f"{c['planned']} swap runs planned, {c['cached']} in the result cache, {c['to_make']} to make"
          + (f", {c['over_budget']} left out by --max-runs {a.max_runs}" if c["over_budget"] else ""))  # fmt: skip
    for reason, k in sorted(planned.skipped.items()):
        print(f"  not tried ({k}): {reason}")
    if a.plan or not c["planned"]:
        return 0
    result = blame(project, traces, **kw, usage_wait=_usage_wait(a), progress=not a.quiet)
    out = Path(a.out) if a.out else Path(project.workdir) / "blame.json"
    result.save(out)
    print(result.render())
    print(f"blame: {out}")
    history.record(project.workdir, "blame", project=project.name, failing=len(result.failing),
                   rates={k: {"rate": r.rate, "ci": [r.ci_low, r.ci_high], "tried": r.tried}
                          for k, r in result.rates().items()},
                   attribution={k: v for k, v in result.attribution().items() if k != "shared_runs"},
                   cost=result.cost)  # fmt: skip
    return 0


def cmd_rescore(a) -> int:
    from fiden.evals.rescore import rescore

    project = _project(a)
    src = Path(a.traces)
    if not src.is_file():
        raise SystemExit(f"no traces file at {src}")
    out = src if a.in_place else Path(a.out or src.with_name(src.stem + ".rescored.jsonl"))
    if out.exists() and not a.in_place:
        raise SystemExit(f"{out} exists: pass another --out, or --in-place to rewrite {src}")
    r = rescore(TraceStore(src).load(), list(project.cases), project.scorer)
    tmp = out.with_name(out.name + ".part.jsonl")
    tmp.unlink(missing_ok=True)
    TraceStore(tmp).save_all(r.traces)
    tmp.replace(out)
    print(f"rescored {len(r.traces) - sum(r.skipped.values())} of {len(r.traces)} runs -> {out}")
    if r.stale:
        print(f"  {r.stale} outcomes had been scored by another scorer version")
    for reason, n in sorted(r.skipped.items()):
        print(f"  kept as they were: {n} {reason}")
    pct = lambda v: "n/a" if v is None else f"{v:.1%}"  # noqa: E731
    print(
        f"pass rate {pct(r.pass_rate(before=True))} -> {pct(r.pass_rate())}, {len(r.changed)} verdicts changed"
    )
    verdict = {True: "pass", False: "fail", None: "unscored"}
    for t, before, after in r.changed[: a.limit]:
        print(
            f"  {t.case_id or t.trace_id}: {verdict[before]} -> {verdict[after]}  {str(t.outcome.get('detail') or '')[:100]}"
        )
    if len(r.changed) > a.limit:
        print(f"  … {len(r.changed) - a.limit} more")
    return 0


def cmd_show(a) -> int:
    traces = TraceStore(a.traces).load()
    if a.failed:
        traces = [t for t in traces if t.error or t.passed is False]
    for t in traces[: a.limit]:
        print(t.summary(4000), end="\n\n")
    return 0


def cmd_fingerprint(a) -> int:
    print(project_fingerprint(_project(a)))
    return 0


def cmd_otlp(a) -> int:
    traces = TraceStore(a.traces).load()
    merged = {"resourceSpans": [rs for t in traces for rs in to_otlp(t)["resourceSpans"]]}
    Path(a.out).write_text(json.dumps(merged))
    print(f"wrote {sum(len(t.spans) for t in traces)} spans from {len(traces)} traces to {a.out}")
    return 0


def _traces_out(a) -> Path:
    if a.out:
        return Path(a.out)
    st = _settings(a)
    return Path(_path(None, st.traces, "traces file (--out)"))


def _when(text: str, now: float) -> float:
    """`7d`, `36h` (that long ago) or an ISO date/time, as a Unix time."""
    from fiden.limits import parse_duration
    from fiden.tracing.importers import parse_time

    try:
        return now - parse_duration(text)
    except ValueError:
        t = parse_time(text)
        if not t:
            raise SystemExit(
                f"not a time: {text!r} (e.g. 7d, 36h, 2026-12-01 or 2026-12-01T09:00:00Z)"
            ) from None
        return t


def _fetch_langfuse(a) -> tuple[str, list]:
    from fiden.tracing.importers import from_langfuse
    from fiden.tracing.langfuse_api import LangfuseAPI, LangfuseError, fetch

    now = time.time()
    try:
        api = LangfuseAPI.from_env(per_minute=a.rate)
        print(f"reading {api.host} (v4 API)", flush=True)
        bundle = fetch(
            api,
            _when(a.since, now),
            _when(a.until, now) if a.until else None,
            session=a.session,
            trace=a.trace,
            environment=a.environment,
            max_observations=a.max_observations,
            experiments=a.experiments,
            progress=lambda m: print("  " + m, flush=True),
        )
    except LangfuseError as exc:
        raise SystemExit(f"fiden import langfuse: {exc}") from None
    if a.save_raw:
        Path(a.save_raw).write_text(json.dumps(bundle))
        print(f"  saved the raw rows to {a.save_raw} (fiden import {a.save_raw} reads them again)")
    return "langfuse API", from_langfuse([bundle], feedback=a.feedback, threshold=a.threshold)


def cmd_import(a) -> int:
    from fiden.tracing.importers import import_file

    out = _traces_out(a)
    if a.file == "langfuse":  # the API; a file of that name is ./langfuse
        fmt, traces = _fetch_langfuse(a)
    else:
        fmt, traces = import_file(a.file, a.format, a.feedback, a.threshold, a.observations)
    store = TraceStore(out)
    have = {t.trace_id for t in store} if out.exists() else set()
    new = [t for t in traces if t.trace_id not in have]
    store.save_all(new)
    failed = sum(t.passed is False for t in new)
    scored = sum(t.passed is not None for t in new)
    print(
        f"imported {len(new)} traces from {fmt} into {out}"
        + (f" ({len(traces) - len(new)} already there)" if len(new) < len(traces) else "")
    )
    print(f"  {sum(len(t.spans) for t in new)} spans; {failed} failed of {scored} scored"
          + ("" if a.feedback else "; pass --feedback NAME to score them from production feedback"))  # fmt: skip
    if failed:
        print("next: fiden clusters " + str(out))
    return 0 if traces else 1


def cmd_collect(a) -> int:
    from fiden.tracing.collector import Collector, serve

    out = _traces_out(a)
    store = TraceStore(out)

    def sink(t):
        store.save(t)
        print(
            f"  trace {t.trace_id[:16]}  {t.name}  {len(t.spans)} spans" + ("  CRASHED" if t.error else ""),
            flush=True,
        )

    c = Collector(sink, grace=a.grace, feedback=a.feedback, threshold=a.threshold)
    serve(
        c,
        a.host,
        a.port,
        on_ready=lambda url: print(
            f"collecting OTLP traces at {url} into {out}  (Ctrl-C to stop)", flush=True
        ),
    )
    print(f"wrote {c.written} traces to {out}", flush=True)
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="fiden", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--settings", help="fiden.toml to use (default: the nearest one)")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser(
        "init", help="set up fiden here: fiden.toml, and a project from a template or your repo"
    )
    p.add_argument("--template", choices=["function", "http", "openai-agents", "langgraph", "claude-agent-sdk"],
                   help="write fiden_project.py from this template (fiden init --list)")  # fmt: skip
    p.add_argument("--auto", action="store_true", help="read this repository and write a working project")
    p.add_argument("--list", action="store_true", help="the templates")
    p.add_argument("--name", help="the project's name (default: this directory's)")
    p.add_argument("--llm", help="the model --auto uses (e.g. claude-code:sonnet)")
    p.add_argument("--max-llm-calls", type=int)
    p.add_argument("--max-llm-usd", type=float)
    p.add_argument("--force", action="store_true")
    p.set_defaults(fn=cmd_init)

    p = sub.add_parser("eval", help="score a config and summarize its failures")
    p.add_argument("project", nargs="?")
    p.add_argument("--config")
    p.add_argument("--split", choices=["all", "train", "val", "test"], default="all")
    p.add_argument("--traces")
    p.add_argument("--no-cache", action="store_true")
    p.add_argument("--repeat-failures", type=int, metavar="K", help="re-run each failing case K more times")
    p.add_argument("--trials", type=int, help="runs per case (default: the project's trials)")
    p.add_argument("--quiet", action="store_true", help="no progress lines")
    _wait_flags(p)
    p.set_defaults(fn=cmd_eval)

    p = sub.add_parser("optimize", help="search for a better config and gate it on test cases")
    p.add_argument("project", nargs="?")
    p.add_argument(
        "--estimate", action="store_true", help="print the most agent runs this could take, then stop"
    )
    p.add_argument("--max-runs", type=int, help="agent runs for the whole optimization (gate runs reserved)")
    p.add_argument("--rounds", type=int, default=3)
    p.add_argument("--max-candidates", type=int, default=8)
    p.add_argument("--proposers", default="sweep",
                   help="comma-separated, from: sweep, reflect, gepa, fewshot (reflect and gepa need --llm)")  # fmt: skip
    p.add_argument("--rules", action="store_true",
                   help="reflect and gepa: write failure types as numbered rules into an instruction")  # fmt: skip
    p.add_argument("--seed", type=int, default=0, help="gepa and fewshot: random seed for sampling")
    p.add_argument("--llm")
    p.add_argument("--out", default=".fiden/latest")
    p.add_argument("--max-llm-calls", type=int, help="model calls for this command")
    p.add_argument("--max-llm-usd", type=float, help="model spend for this command, in USD")
    p.add_argument("--anyway", action="store_true",
                   help="search even when the test split most likely can't certify any change")  # fmt: skip
    p.add_argument("--quiet", action="store_true", help="no progress lines")
    _component_flags(p)
    _wait_flags(p)
    p.set_defaults(fn=cmd_optimize)

    p = sub.add_parser(
        "simplify", help="revert the parts of a candidate config it doesn't need (validation runs only)"
    )
    p.add_argument("project", nargs="?")
    p.add_argument("--candidate", required=True, help="a config.json, e.g. from fiden optimize --out")
    p.add_argument("--max-runs", type=int, help="agent runs for the simplification (cached ones count)")
    p.add_argument("--out", default=".fiden/simplified")
    p.add_argument("--quiet", action="store_true", help="no progress lines")
    _wait_flags(p)
    p.set_defaults(fn=cmd_simplify)

    p = sub.add_parser(
        "gate",
        help="accept or reject a candidate config (exit 1 rejected, 2 inconclusive, 3 insufficient evidence)",
    )
    p.add_argument("project", nargs="?")
    p.add_argument("--candidate", required=True)
    p.add_argument("--out")
    p.add_argument("--comment", help="also write the verdict as a pull-request comment (markdown) here")
    p.add_argument(
        "--expect-fingerprint",
        metavar="FP",
        help="`fiden fingerprint` on the base branch: fail if the tests, scorer or guards changed "
        "(default: the fingerprint in run.json next to the candidate, if any)",
    )
    p.add_argument("--trials", type=int, help="runs per test case (default: the project's trials)")
    p.add_argument("--run-anyway", action="store_true",
                   help="run every test case even when the verdict is decided before (changed tests, no power)")  # fmt: skip
    p.add_argument("--quiet", action="store_true", help="no progress lines")
    p.add_argument("--llm", help="the component judge's model, with --component (or --judge)")
    p.add_argument("--max-llm-calls", type=int, help="model calls for this command")
    _component_flags(p, optimize=False)
    _wait_flags(p)
    p.set_defaults(fn=cmd_gate)

    p = sub.add_parser("fingerprint", help="print the fingerprint of the test cases, scorer and guards")
    p.add_argument("project", nargs="?")
    p.set_defaults(fn=cmd_fingerprint)

    p = sub.add_parser("splits", help="show how cases split into train / val / test")
    p.add_argument("project", nargs="?")
    p.add_argument("--list", action="store_true", help="every group with its split and case ids")
    p.set_defaults(fn=cmd_splits)

    checks = sub.add_parser("checks", help="deterministic checks: synthesize from judged traces, gate in CI")
    csub = checks.add_subparsers(dest="checks_cmd", required=True)
    p = csub.add_parser("synth", help="propose checks from judged traces and keep those that validate")
    p.add_argument("project", nargs="?")
    p.add_argument("--traces")
    p.add_argument("--llm", required=True)
    p.add_argument("--checks")
    p.add_argument("--brief", help="one paragraph on what the agent does and what a good output is")
    p.add_argument("-n", type=int, default=8)
    p.add_argument("--dry-run", action="store_true")
    p.set_defaults(fn=cmd_checks_synth)
    p = csub.add_parser("ci", help="run the agent with checks only; exit 1 on new failures")
    p.add_argument("project", nargs="?")
    p.add_argument("--checks")
    p.add_argument("--config")
    p.add_argument("--split", choices=["all", "train", "val", "test"], default="all")
    p.add_argument("--limit", type=int, help="run at most this many cases (a fixed, deterministic subset)")
    p.add_argument("--reruns", type=int, default=2, help="re-runs a new failure must reproduce in")
    p.add_argument("--update", action="store_true", help="drop known failures that now pass")
    p.add_argument("--accept", action="store_true", help="also record current failures as known")
    p.set_defaults(fn=cmd_checks_ci)

    judge = sub.add_parser("judge", help="check the LLM judge: against human labels, and what it is shown")
    jsub = judge.add_subparsers(dest="judge_cmd", required=True)
    p = jsub.add_parser("label", help="label a random sample of judged outputs, blind to the judge")
    p.add_argument("--traces")
    p.add_argument("--labels")
    p.add_argument("-n", type=int, default=30)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--by")
    p.add_argument("--component", metavar="NAME", help="judge one component's calls: its input and output")
    p.add_argument(
        "--call", type=int, default=0, help="with --component: which of its calls in a run (from 0)"
    )
    p.set_defaults(fn=cmd_judge_label)
    p = jsub.add_parser("calibrate", help="judge-vs-human agreement and a corrected pass rate")
    p.add_argument("--traces")
    p.add_argument("--labels")
    p.add_argument("--component", metavar="NAME", help="judge one component's calls: its input and output")
    p.add_argument(
        "--call", type=int, default=0, help="with --component: which of its calls in a run (from 0)"
    )
    p.set_defaults(fn=cmd_judge_calibrate)
    p = jsub.add_parser("audit", help="does the judge see what the agent saw? (no labels needed)")
    p.add_argument("--traces")
    p.add_argument("--view", help="file.py:fn, a function trace -> the text your judge is given")
    p.add_argument("--project", help="a Project whose scorer is an fd.llm_judge (the default view)")
    p.add_argument("--failed", action="store_true", help="only failed verdicts")
    p.add_argument("--limit", type=int, help="the last N traces")
    p.add_argument("--threshold", type=float, default=0.9, help="share of facts a view must carry")
    p.add_argument("--examples", type=int, default=5)
    p.set_defaults(fn=cmd_judge_audit)
    p = jsub.add_parser("reference", help="grade every output with a reference judge, several times")
    p.add_argument("--traces")
    p.add_argument("--grader", help="file.py:fn, a function trace -> (passed, reason)")
    p.add_argument("--project", help="a Project whose scorer is an fd.llm_judge (the default grader)")
    p.add_argument("--samples", type=int, default=2)
    p.add_argument("--tiebreak", type=int, default=1, help="extra votes on a split")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--limit", type=int, help="the last N traces")
    p.add_argument("--component", metavar="NAME", help="judge one component's calls: its input and output")
    p.add_argument(
        "--call", type=int, default=0, help="with --component: which of its calls in a run (from 0)"
    )
    p.set_defaults(fn=cmd_judge_reference)
    p = jsub.add_parser("plan", help="choose the few outputs worth labeling (stratified, weighted)")
    p.add_argument("--traces")
    p.add_argument("--labels")
    p.add_argument("-n", type=int, default=30)
    p.add_argument("--disputed-share", type=float, default=0.7)
    p.add_argument("--check", help="file.py:fn, a code check trace -> True/False/None")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--component", metavar="NAME", help="judge one component's calls: its input and output")
    p.add_argument(
        "--call", type=int, default=0, help="with --component: which of its calls in a run (from 0)"
    )
    p.set_defaults(fn=cmd_judge_plan)
    p = jsub.add_parser("agreement", help="each grader's agreement with people over all outputs")
    p.add_argument("--traces")
    p.add_argument("--labels")
    p.add_argument("--check", help="file.py:fn, the same code check as the plan")
    p.add_argument("--component", metavar="NAME", help="judge one component's calls: its input and output")
    p.add_argument(
        "--call", type=int, default=0, help="with --component: which of its calls in a run (from 0)"
    )
    p.set_defaults(fn=cmd_judge_agreement)

    tests = sub.add_parser(
        "tests", help="ground truth: draft from traces or derive from the architecture, review stats"
    )
    tsub = tests.add_subparsers(dest="tests_cmd", required=True)
    p = tsub.add_parser("draft", help="draft an expected outcome for each new request in the traces")
    p.add_argument("--project", help="a Project whose `groundtruth` dict gives brief / extra_keys / verify")
    p.add_argument("--traces")
    p.add_argument("--tests")
    p.add_argument("--llm")
    p.add_argument("--brief")
    p.add_argument("--failed", action="store_true", help="only traces that failed or crashed")
    p.add_argument("-n", type=int, help="draft at most this many")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--max-llm-calls", type=int, help="model calls for this command")
    p.add_argument("--max-llm-usd", type=float, help="model spend for this command, in USD")
    p.set_defaults(fn=cmd_tests_draft)
    p = tsub.add_parser("spec", help="expected outcomes for known intents, derived from the architecture")
    p.add_argument("intents", help="a text file with one intent per line")
    p.add_argument("--project")
    p.add_argument("--tests")
    p.add_argument("--llm")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--max-llm-calls", type=int, help="model calls for this command")
    p.add_argument("--max-llm-usd", type=float, help="model spend for this command, in USD")
    p.set_defaults(fn=cmd_tests_spec)
    p = tsub.add_parser("generate", help="new test scenarios from the system's data, each solved twice")
    p.add_argument("-n", type=int, default=10)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--aim", action="store_true", help="aim scenarios at the failure types in the traces")
    p.add_argument(
        "--min-fail-rate",
        type=float,
        help="aim only at cases failing this share of runs (default 0.5 if re-run)",
    )
    p.add_argument("--traces")
    p.add_argument("--project")
    p.add_argument("--tests")
    p.add_argument("--llm")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--max-llm-calls", type=int, help="model calls for this command")
    p.add_argument("--max-llm-usd", type=float, help="model spend for this command, in USD")
    p.set_defaults(fn=cmd_tests_generate)
    p = tsub.add_parser("list", help="every expectation with its status")
    p.add_argument("--tests")
    p.add_argument("--status", choices=["draft", "confirmed", "rejected"])
    p.set_defaults(fn=cmd_tests_list)
    p = tsub.add_parser(
        "corrections", help="reviewer decisions as drafter training data, and acceptance rates"
    )
    p.add_argument("--tests")
    p.add_argument("--out", help="write the pairs as JSONL here")
    p.set_defaults(fn=cmd_tests_corrections)
    p = tsub.add_parser("stats", help="how much ground truth exists and what it cost to review")
    p.add_argument("--tests")
    p.set_defaults(fn=cmd_tests_stats)

    p = sub.add_parser("comment", help="post or update the gate's comment on this CI run's pull request")
    p.add_argument("file", help="markdown written by `fiden gate --comment FILE`")
    p.add_argument("--repo", help="owner/repo (default: from the GitHub Actions environment)")
    p.add_argument("--pr", type=int, help="pull-request number (default: from the Actions event)")
    p.add_argument("--token-env", default="GITHUB_TOKEN")
    p.add_argument("--api", default="https://api.github.com")
    p.add_argument("--optional", action="store_true", help="exit 0 when not in a pull-request run")
    p.set_defaults(fn=cmd_comment)

    p = sub.add_parser("review", help="open the local review page: tests, labels, dashboard")
    p.add_argument("--project")
    p.add_argument("--traces")
    p.add_argument("--tests")
    p.add_argument("--labels")
    p.add_argument("--port", type=int)
    p.add_argument("--no-browser", action="store_true")
    p.add_argument(
        "--host", help="address to listen on (default 127.0.0.1; 0.0.0.0 for a team: sign-in required)"
    )
    p.add_argument("--team", action="store_true", help="require sign-in even on 127.0.0.1 (behind a proxy)")
    p.add_argument(
        "--allow-host", action="append", metavar="NAME", help="only answer to this host name (repeatable)"
    )
    p.add_argument(
        "--secure-cookie", action="store_true", help="mark the sign-in cookie Secure (served over HTTPS)"
    )
    p.add_argument("--url", help="the address people open, when a proxy is in front (for Google sign-in)")
    p.set_defaults(fn=cmd_review)

    p = sub.add_parser("loop", help="watch new traces, report failure types, draft tests, ship gated fixes")
    p.add_argument("project", nargs="?", help="the project (default: project in fiden.toml)")
    p.add_argument("--llm")
    p.add_argument("--once", action="store_true", help="one run, even if [loop] every is set")
    p.add_argument("--every", type=float, metavar="MIN", help="run every MIN minutes")
    p.add_argument("--optimize-now", action="store_true", help="search now, below the usual threshold")
    p.add_argument("--status", action="store_true", help="what the loop has seen and done")
    p.add_argument("-n", type=int, default=20, help="events shown by --status")
    p.add_argument("--max-llm-calls", type=int)
    p.add_argument("--max-llm-usd", type=float)
    p.add_argument("--max-runs", type=int)
    p.set_defaults(fn=cmd_loop)

    p = sub.add_parser("worker", help="run loop jobs for fiden cloud, inside your infrastructure")
    p.add_argument("--server", required=True, help="the control plane, e.g. https://cloud.fiden.ai")
    p.add_argument("--project", help="the project (default: project in fiden.toml)")
    p.add_argument("--name", help="how this worker is shown (default: the host name)")
    p.add_argument("--token-env", default="FIDEN_WORKER_TOKEN", help="environment variable with the token")
    p.add_argument("--llm")
    p.add_argument("--once", action="store_true", help="run one waiting job, then exit")
    p.add_argument("--max-llm-calls", type=int)
    p.add_argument("--max-llm-usd", type=float)
    p.add_argument("--max-runs", type=int)
    p.set_defaults(fn=cmd_worker)

    p = sub.add_parser("reviewers", help="who may sign in to a shared review server")
    rsub = p.add_subparsers(dest="reviewers_cmd", required=True)
    for name, help_ in (
        ("add", "make (or replace) a person's access key; shown once"),
        ("remove", "revoke access now"),
    ):
        q = rsub.add_parser(name, help=help_)
        q.add_argument("name")
        q.set_defaults(fn=cmd_reviewers)
    q = rsub.add_parser("list", help="who has a key")
    q.set_defaults(fn=cmd_reviewers)

    p = sub.add_parser("clusters", help="group failed traces into failure types")
    p.add_argument("traces")
    p.add_argument("--llm")
    p.add_argument("--min-fail-rate", type=float, help="only cases failing at least this share of their runs")
    p.add_argument(
        "--blame", metavar="FILE", help="a blame.json from fiden blame: which component caused each type"
    )
    p.add_argument("--max-llm-calls", type=int, help="model calls for this command")
    p.add_argument("--max-llm-usd", type=float, help="model spend for this command, in USD")
    p.set_defaults(fn=cmd_clusters)

    p = sub.add_parser(
        "blame", help="which component caused each failure: re-run it with one component swapped"
    )
    p.add_argument("project", nargs="?")
    p.add_argument(
        "--traces", help="recorded runs; the failing ones are blamed, passing ones give known-good outputs"
    )
    p.add_argument("--split", choices=["train", "val", "test", "all"], default="train",
                   help="only runs of this split's cases (default train: blame decides what to work on)")  # fmt: skip
    p.add_argument("--component", action="append", metavar="NAME",
                   help="a component to blame (repeat; default: every one the runs recorded)")  # fmt: skip
    p.add_argument("--sources", default=",".join(("passing", "stronger", "fixture")),
                   help="known-good sources in order of preference (default passing,stronger,fixture)")  # fmt: skip
    p.add_argument("--stronger", metavar="VALUE",
                   help="a stronger model: set each component's model param (Param(model=True)) to it")  # fmt: skip
    p.add_argument("--stronger-config", action="append", default=[], metavar="NAME:KEY=VALUE",
                   help="config change that makes component NAME stronger (repeat), e.g. qa:qa_model=sonnet")  # fmt: skip
    p.add_argument("--fixtures", metavar="FILE",
                   help='JSONL of {"case": ID, "component": NAME, "outputs": [...]}: known-good outputs')  # fmt: skip
    p.add_argument("--match", choices=["order", "key"], default="order",
                   help="swapped calls get outputs by order per caller (default) or by exact inputs")  # fmt: skip
    p.add_argument("--max-runs", type=int, help="swap runs to make at most (cached ones are free)")
    p.add_argument("--trials", type=int, default=1, help="runs per swap")
    p.add_argument("--control", action="store_true",
                   help="also re-run each component as is, upstream held: the chance a failure goes away")  # fmt: skip
    p.add_argument("--plan", action="store_true", help="say what it would run, then stop")
    p.add_argument("--out", help="where to write blame.json (default: .fiden/blame.json)")
    p.add_argument("--quiet", action="store_true", help="no progress lines")
    _wait_flags(p)
    p.set_defaults(fn=cmd_blame)

    train = sub.add_parser(
        "train", help="post-train an open model for a component: export rows, train, serve"
    )
    tsub2 = train.add_subparsers(dest="train_cmd", required=True)
    p = tsub2.add_parser(
        "export", help="SFT or DPO rows from train-split runs (known-good: passing or teacher runs)"
    )
    p.add_argument("project", nargs="?")
    p.add_argument("--split", choices=["train"], default="train",
                   help="always train: validation and test cases can never become training data")  # fmt: skip
    p.add_argument("--format", choices=["sft", "dpo"], default="sft")
    p.add_argument("--unit", choices=["llm", "component"], default="llm",
                   help="a row per model call inside the component (as the model saw it), or per component call")  # fmt: skip
    p.add_argument("--teacher", action="append", default=[], metavar="KEY=VALUE",
                   help="a teacher config change (repeat), e.g. qa_model=sonnet: its passing outputs are rows too")  # fmt: skip
    p.add_argument("--teacher-samples", type=int, default=1,
                   help="teacher passes: the first over every train case, later ones over cases still short")  # fmt: skip
    p.add_argument("--min-per-case", type=int, default=1,
                   help="passing calls a case should have before later teacher passes skip it")  # fmt: skip
    p.add_argument("--per-case", type=int, help="at most this many passing calls per case in the rows")
    p.add_argument("--max-runs", type=int, help="teacher runs to make at most (cached ones are free)")
    p.add_argument("--out", required=True, help="directory for train.jsonl, valid.jsonl, manifest.json")
    p.add_argument("--llm", help="the component judge's model, with --component (or --judge)")
    p.add_argument("--max-llm-calls", type=int, help="model calls for this command")
    p.add_argument("--quiet", action="store_true", help="no progress lines")
    _component_flags(p, optimize=False)
    _wait_flags(p)
    p.set_defaults(fn=cmd_train_export)

    p = tsub2.add_parser("run", help="train a LoRA adapter on exported rows and register it as local:NAME")
    p.add_argument("--data", required=True, help="a directory from fiden train export")
    p.add_argument("--base", required=True, help="the base model, e.g. mlx-community/Qwen3-8B-4bit")
    p.add_argument("--name", required=True, help="the local model's name: agents use local:NAME@DIGEST")
    p.add_argument("--backend", default="mlx", help="training backend (built in: mlx)")
    p.add_argument("--python", help="the Python with the backend installed (default $FIDEN_MLX_PYTHON)")
    p.add_argument("--iters", type=int, default=200)
    p.add_argument("--rank", type=int, default=16)
    p.add_argument("--scale", type=float, default=20.0)
    p.add_argument("--layers", type=int, default=-1, help="blocks to adapt from the last; -1 all")
    p.add_argument("--batch-size", type=int, default=1)
    p.add_argument("--grad-accumulation", type=int, default=4)
    p.add_argument("--learning-rate", type=float, default=1e-4)
    p.add_argument("--max-seq-length", type=int, default=8192)
    p.add_argument("--steps-per-eval", type=int, default=50)
    p.add_argument("--save-every", type=int, help="checkpoint every N steps (default: only the last)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--thinking", action="store_true", help="serve with the chat template's thinking on")
    p.add_argument("--workdir", help="where models are kept (default: fiden.toml's work dir, else .fiden)")
    p.add_argument("--min-free-gb", type=float, default=5.0,
                   help="refuse to start with less free disk than this (default 5)")  # fmt: skip
    p.set_defaults(fn=cmd_train_run)

    p = tsub2.add_parser("register", help="register a base model (and optionally an adapter) as local:NAME")
    p.add_argument("name")
    p.add_argument("--base", required=True)
    p.add_argument("--adapter", help="an adapter directory (adapters.safetensors, adapter_config.json)")
    p.add_argument("--thinking", action="store_true", help="serve with the chat template's thinking on")
    p.add_argument("--workdir")
    p.set_defaults(fn=cmd_train_register)

    p = tsub2.add_parser("models", help="list the registered local models")
    p.add_argument("--workdir")
    p.set_defaults(fn=cmd_train_models)

    p = tsub2.add_parser("serve", help="serve a local model on 127.0.0.1 in the foreground")
    p.add_argument("name")
    p.add_argument("--port", type=int)
    p.add_argument("--workdir")
    p.set_defaults(fn=cmd_train_serve)

    p = sub.add_parser("rescore", help="apply the current scorer to recorded runs (no agent runs)")
    p.add_argument("project", nargs="?")
    p.add_argument("traces")
    p.add_argument("--out", help="default: TRACES.rescored.jsonl")
    p.add_argument("--in-place", action="store_true", help="rewrite TRACES")
    p.add_argument("--limit", type=int, default=20, help="changed verdicts to list")
    p.set_defaults(fn=cmd_rescore)

    p = sub.add_parser("show", help="print readable trace summaries")
    p.add_argument("traces")
    p.add_argument("--failed", action="store_true")
    p.add_argument("--limit", type=int, default=20)
    p.set_defaults(fn=cmd_show)

    p = sub.add_parser("import", help="import traces from OTLP/JSON, LangSmith or Langfuse")
    p.add_argument("file", help="an export (JSON or JSON Lines), or `langfuse` to read Langfuse's API")
    p.add_argument("--format", choices=["otlp", "langsmith", "langfuse", "fiden"], help="default: detected")
    p.add_argument("--out", help="traces file to add to (default: `traces` in fiden.toml)")
    p.add_argument(
        "--feedback", metavar="NAME", help="score name that marks a trace failed when below --threshold"
    )
    p.add_argument("--threshold", type=float, default=0.5)
    p.add_argument("--observations", help="Langfuse observations exported separately from the traces")
    g = p.add_argument_group(
        "fiden import langfuse",
        "read Langfuse's v4 API; keys from LANGFUSE_PUBLIC_KEY, LANGFUSE_SECRET_KEY and LANGFUSE_HOST",
    )
    g.add_argument("--since", default="7d", help="observations started since: 7d, 36h or a date (default 7d)")
    g.add_argument("--until", help="and before: a duration ago or a date (default now)")
    g.add_argument("--session", help="one session id")
    g.add_argument("--trace", help="one trace id")
    g.add_argument("--environment", action="append", help="only this environment (repeatable)")
    g.add_argument("--max-observations", type=int, help="stop after this many observation rows")
    g.add_argument("--experiments", action="store_true", help="also read experiment items (expected outputs)")
    g.add_argument("--rate", type=float, default=30, help="requests per minute (default 30, the Hobby limit)")
    g.add_argument("--save-raw", metavar="PATH", help="also write the rows as read, to import again later")
    p.set_defaults(fn=cmd_import)

    p = sub.add_parser("collect", help="receive traces from any OpenTelemetry exporter (OTLP/HTTP)")
    p.add_argument("--out", help="traces file to add to (default: `traces` in fiden.toml)")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=4318)
    p.add_argument("--grace", type=float, default=2.0, help="seconds to wait for late spans after the root")
    p.add_argument(
        "--feedback", metavar="NAME", help="span attribute fiden.feedback.NAME that scores a trace"
    )
    p.add_argument("--threshold", type=float, default=0.5)
    p.set_defaults(fn=cmd_collect)

    p = sub.add_parser("otlp", help="export traces as OTLP/JSON")
    p.add_argument("traces")
    p.add_argument("out")
    p.set_defaults(fn=cmd_otlp)

    a = ap.parse_args(argv)
    try:
        return a.fn(a)
    finally:
        b = getattr(a, "_budget", None)
        if b is not None and b.calls:
            print(b.summary(), file=sys.stderr)


if __name__ == "__main__":
    sys.exit(main())
