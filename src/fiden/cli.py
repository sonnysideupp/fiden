"""fiden command line.

  fiden start     [PLATFORM | --traces FILE | --demo]   (a first verdict on traces you have: failure
                             types, judge trust, power, replay coverage; no agent code)
  fiden doctor    (environment, keys present, project, replay coverage, ledger, cache: PASS/WARN/FAIL)
  fiden verify    A B   (recompute an A/B you already ran: paired CI, sign test, power; exit 0 helps,
                             1 hurts, 2 not shown)
  fiden eval      PROJECT [--config c.json] [--split val|train|test|all [--spend-test-look]] [--traces out.jsonl]
                             [--repeat-failures K]   (re-run failures: which repeat, which were chance)
  fiden splits    PROJECT            (sizes, near-duplicate merges, strata without val/test cases)
  fiden optimize  PROJECT [--rounds N] [--proposers sweep,reflect,gepa,fewshot] [--llm SPEC] [--out DIR]
  fiden simplify  PROJECT --candidate c.json [--max-runs N] [--out DIR]
                                    (revert what a candidate doesn't need, on validation only)
  fiden gate      PROJECT --candidate c.json [--out DIR]     (exit 1 rejected, 2 inconclusive,
                                                             3 insufficient evidence: no change could pass)
  fiden compare   DIR [--sort regressions|delta|case] [--only regressions|improvements|tradeoffs] [--html F]
                                    (a saved gate, case by case: deltas with their intervals)
  fiden gate      PROJECT --base REF [--head REF]   (certify any change between two commits: code,
                                                     prompts, models; the base's test set, pinned)
  fiden checks synth PROJECT --traces T.jsonl --llm SPEC [--checks F] [--brief TEXT]
  fiden checks ci    PROJECT [--checks F] [--split S] [--limit N] [--update | --accept]
                                    (agent runs + deterministic checks only; exit 1 on new failures)
  fiden tests draft  [--traces T] --llm SPEC [--failed] [-n N]   (draft expected outcomes from traces)
  fiden tests list | stats         (drafted / confirmed ground truth and what it cost)
  fiden tests spec INTENTS | generate -n N  (ground truth from the architecture, no trace)
  fiden tests corrections [--out F] (reviewer decisions as drafter training data)
  fiden review   [--port P]        (local page: confirm tests, label outputs, dashboard)
  fiden monitor  [--every MIN] [--status] [--rebaseline] [--improve [METRIC]]
                                    (score a sample of new traces online, test for drift, flag failure types
                                     the test set misses, keep the annotation queue filled)
  fiden judge queue [-n N] | label --queue   (the annotation queue: outputs worth labeling next)
  fiden init                       (write a fiden.toml)
  fiden comment  GATE.md           (post / update the gate's pull-request comment in CI)
  fiden import    EXPORT.json [--feedback NAME]   (OTLP/JSON, LangSmith runs, Langfuse traces)
  fiden import    langfuse | langsmith | phoenix | braintrust [--since 7d]   (read the service's API)
  fiden push langfuse | langsmith | phoenix | braintrust --run DIR | --scores T.jsonl [--dry-run]
  fiden collect   [--port 4318]   (OTLP/HTTP endpoint for any OpenTelemetry exporter, any language)
  fiden fingerprint [PROJECT]   (what a verdict depends on: test cases, scorer, guards)
  fiden power     [PROJECT]     (could a gate decide at all? from earlier runs; runs nothing; exit 3: no)
  fiden power     [PROJECT] --plan [--gate DIR] [--effect E]   (groups / trials for 80% power, their cost)
  fiden tests generate --to-power [--gate DIR] [--accept]   (held-out cases aimed at failures, new version)
  fiden gate      [PROJECT] --continue DIR   (continue an INSUFFICIENT / INCONCLUSIVE gate on added evidence)
  fiden mcp       [--transport stdio|streamable-http]   (fiden's tools for coding agents; needs fiden[mcp])
  fiden clusters  TRACES.jsonl [--llm SPEC] [--min-fail-rate 0.5] [--blame BLAME.json]
  fiden blame     PROJECT --traces T.jsonl [--component NAME ...] [--stronger-config NAME:KEY=VALUE]
                             [--max-runs N]  (which component caused each failure: counterfactual swaps)
  fiden optimize  PROJECT --component NAME --component-traces T.jsonl ...  (optimize one component:
                             its own cases with the upstream replayed, gated with the end-to-end guard)
  fiden graph     [TRACES.jsonl] [--blame B.json] [--format text|json|mermaid] [--diff A B]
                             (the system graph: components, calls, data flow, per-node stats)
  fiden improve   PROJECT --traces T.jsonl [--blame B.json] --llm SPEC [--max-runs N] [--max-steps K]
                             [--plan]  (optimize one component at a time in blame order, each gated)
  fiden train export PROJECT --component NAME --component-traces T.jsonl --format sft|dpo --out DIR
                             [--teacher KEY=VALUE]  (training rows from train-split runs only)
  fiden train run --data DIR --base MODEL --name NAME   (LoRA adapter -> local:NAME@DIGEST)
  fiden train register | serve | models   (local open models on 127.0.0.1)
  fiden rescore   [PROJECT] TRACES.jsonl [--out F | --in-place]   (current scorer, recorded outputs)
  fiden show      TRACES.jsonl [--failed] [--limit N]
  fiden otlp      TRACES.jsonl OUT.json

eval, optimize and gate wait out a usage limit that says when it resets, then rerun what it left
unscored (--no-wait leaves it unscored; --max-wait caps a wait, default 6h).

Exit codes (fiden.exit_codes): 0 accepted or done, 1 rejected, 2 inconclusive, 3 insufficient
evidence, 4 optimize stopped (no change could pass); never a verdict: 64 a usage or configuration
error, 70 an internal error (traceback on stderr), 130 interrupted.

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
from fiden.attribution import CLASSES as ERROR_CLASSES
from fiden.cluster import cluster_failures
from fiden.evals.gate import project_fingerprint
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
    from fiden.actions import configured_project

    st = _settings(a)
    spec = getattr(a, "project", None)
    try:
        project = configured_project(st, spec)
    except ValueError as exc:  # no project named anywhere
        raise SystemExit(str(exc)) from None
    except (FileNotFoundError, ModuleNotFoundError) as exc:  # the name is wrong, not the project's code
        named = (spec or st.project or "").partition(":")[0]
        missing = getattr(exc, "name", None) or getattr(exc, "filename", None) or ""
        if not named or (missing and missing not in (named, named.removesuffix(".py"), str(Path(named)))):
            raise  # something the project imports is missing: its own error, with the traceback
        raise SystemExit(f"fiden: no project at {named!r}: {exc}") from None
    if getattr(a, "concurrency", None):
        if a.concurrency < 1:
            raise SystemExit("fiden: --concurrency must be at least 1")
        project.workers = a.concurrency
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


def _speed_flags(p, gate: bool = False) -> None:
    p.add_argument("--concurrency", type=int, metavar="N",
                   help="agent runs (and scorer calls) at once; the agent must be thread-safe above 1 "
                        "(default: [concurrency] runs in fiden.toml, else the project's workers). Model calls "
                        "are also limited per provider: [concurrency] in fiden.toml, $FIDEN_CLAUDE_CODE_WORKERS")  # fmt: skip
    if gate:
        stop = p.add_mutually_exclusive_group()
        stop.add_argument("--sequential", action="store_true",
                          help="stop the gate as soon as the evidence is clear either way (group-sequential "
                               "sign test at the same alpha; see docs/guides/fast-gates.md). Default: stop only when the "
                               "fixed gate's verdict is already certain")  # fmt: skip
        stop.add_argument("--no-early-stop", action="store_true",
                          help="run the candidate on every test group, even once the verdict is certain")  # fmt: skip


def _early_stop(a) -> str:
    return (
        "sequential"
        if getattr(a, "sequential", False)
        else "off"
        if getattr(a, "no_early_stop", False)
        else "exact"
    )


def _timing_lines(timing: dict) -> list[str]:
    from fiden.evals.timing import lines

    return lines(timing) if timing else []


def _held_out(a, command: str) -> None:
    """Refuse the test split (`--split test` or `all`) unless `--allow-test` says so. These commands
    record no look: what they show of the test split is seen for free, and a change made from it is
    then gated on cases it was fitted to."""
    if a.split in ("test", "all") and not a.allow_test:
        raise SystemExit(f"fiden {command}: --split {a.split} shows the gate's test split, and {command} records "
                         "no look at it (a change fitted to what it shows would be gated on the same cases). "
                         "Use --split val (or train), or pass --allow-test if you mean to")  # fmt: skip


def _cases(project, which: str):
    if which == "all":
        return project.cases
    return project.splits()[which]


def cmd_eval(a) -> int:
    from fiden.actions import run_eval

    project = _project(a)
    if a.trials:
        project.trials = a.trials
    config = json.loads(Path(a.config).read_text()) if a.config else project.base_config
    store = TraceStore(a.traces) if a.traces else None
    saved: set[str] = set()

    def keep(t) -> None:  # each trace as it finishes: a crash an hour in keeps what ran
        if store is not None:
            store.save(t)
            saved.add(t.trace_id)

    from fiden.actions import HeldOutSplitError

    wait = _usage_wait(a)  # (a bad --max-wait is reported first)
    if a.split in ("val", "train") and not project.splits()[a.split]:
        sizes = ", ".join(f"{k} {len(project.splits()[k])}" for k in ("train", "val", "test"))
        other = "train" if a.split == "val" and project.splits().train else None
        raise SystemExit(f"fiden eval: the {a.split} split has no cases ({sizes}): "
                         + (f"pass --split {other}, or " if other else "pass ")
                         + "--split test --spend-test-look (a candidate's test runs spend a look)")  # fmt: skip
    if a.split in ("test", "all") and a.spend_test_look:
        print(f"NOTE  --split {a.split} looks at the test split: a candidate config's runs on it spend one of "
              "the test set's looks, as a gate does (the base config's do not)", file=sys.stderr)  # fmt: skip
    try:
        run = run_eval(project, config, a.split, repeat_failures=a.repeat_failures or 0, cache=not a.no_cache,
                       on_trace=keep, usage_wait=wait, progress=not a.quiet,
                       allow_test=a.spend_test_look)  # fmt: skip
    except HeldOutSplitError as exc:
        raise SystemExit(f"fiden eval: {exc}: pass --spend-test-look") from None
    except ValueError as exc:  # the config changes something the search space doesn't declare
        raise SystemExit(f"fiden: {a.config or 'base config'}: {exc}") from None
    if run.looks:
        from fiden.evals.gate import GatePolicy

        limit = GatePolicy().max_test_uses
        print(f"NOTE  this evaluation spent a look at the test set: it has had {run.test_uses} "
              f"(the gate's limit is {limit})", file=sys.stderr)  # fmt: skip
    result, rates, clusters = run.result, run.rates, run.clusters
    if store is not None:
        store.save_all(t for t in run.traces if t.trace_id not in saved)  # cached runs
    passed, n = run.passed, run.n
    lo, hi = wilson(passed, n)
    print(
        f"{project.name} [{a.split}]: {passed}/{n} passed = {passed / max(n, 1):.1%} (95% CI {lo:.1%}–{hi:.1%})"
        + (
            f"; {scorer_errors} unscored (scorer error)"
            if (scorer_errors := result.unscored - result.unavailable)
            else ""
        )
        + (f"; {result.unavailable} not run" if result.unavailable else "")
        + (f"; {infra} infra" if (infra := result.infra - result.unavailable) > 0 else "")
    )
    from fiden.evals.sanity import is_binary

    if n and not is_binary(result.scored):
        print(f"  mean score {sum(result.scores().values()) / max(len(result.scores()), 1):.1%} "
              "(scores are partial credit: the optimizer compares this, not the pass rate)")  # fmt: skip
    print("  " + _cost_line(result.traces))
    from fiden.attribution import lines as error_lines

    for line in error_lines(run.errors):
        print(f"  errors  {line}")
    from fiden.toolcall import protocol_report

    for line in protocol_report(result.traces):
        print(f"  {line} (harness trouble, not the agent's)")
    for w in _sanity(result.traces):
        print(f"  WARNING: {w}")
    if rates:
        repeat, flaky = run.repeating, run.flaky
        print(f"  re-ran {len(rates)} failing cases {a.repeat_failures}x more: {len(repeat)} fail again "
              f"(at least half their runs), {len(flaky)} look like chance")  # fmt: skip
        for k in flaky[:10]:
            print(f"    chance: {k} failed {rates[k][0]} of {rates[k][1]} runs")
        print("  failure types that repeat:" if clusters else "  no failure repeats")
    for c in clusters[:10]:
        print(
            f"  {c.size:4d}  [{c.error_class}] {c.label}"
            + (f"  (fails {c.fail_rate:.0%} of runs)" if c.fail_rate is not None else "")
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
        early_stop=_early_stop(a),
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
        cost=report.cost,
        report=str(paths["report"]),
    )
    for line in _timing_lines(report.cost.get("timing") or {}):
        print(f"[fiden] time: {line}")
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


def _write_gate(a, payload: dict, comment: str | None = None, comp=None) -> None:
    """gate.json, report.md and report.html with --out (the HTML holds case inputs and outputs: a
    local file only), and the pull-request comment with --comment."""
    if a.out:
        out = Path(a.out)
        out.mkdir(parents=True, exist_ok=True)
        (out / "gate.json").write_text(json.dumps(payload, indent=2, default=str))
        if comp is not None:
            from fiden.compare import html, markdown

            (out / "report.md").write_text(markdown.report(comp, scrub=_scrub(a)))
            (out / "report.html").write_text(html.render(comp))
    if getattr(a, "comment", None) and comment is not None:
        Path(a.comment).write_text(comment)


def _scrub(a):
    """The [privacy] filter from fiden.toml (every kind, when there is none)."""
    from fiden.sinks.base import Scrub

    try:
        return Scrub.from_settings(_settings(a))
    except (ValueError, OSError):
        from fiden.redact import DEFAULT_KINDS

        return Scrub(DEFAULT_KINDS)


def cmd_gate(a) -> int:
    from fiden.actions import fingerprint_beside, run_gate
    from fiden.evals.gate import GatePolicy
    from fiden.sinks.cli import gate_sink, gate_writeback

    if getattr(a, "continue_dir", None):
        return _gate_continue(a)
    if a.base or a.head:
        return _gate_change(a)
    if a.copy_ignored:
        raise SystemExit(
            "fiden gate: --copy-ignored is for --base/--head, whose sides are fresh git worktrees"
        )
    if not a.candidate:
        raise SystemExit("fiden gate: pass --candidate CONFIG (a config change), or --base REF [--head REF] "
                         "(any change between two commits)")  # fmt: skip
    project, _ = _component_project(a, _project(a))
    if a.trials:
        project.trials = a.trials
    # a candidate file may hold only the changes: the rest is the base config
    candidate = json.loads(Path(a.candidate).read_text())
    expected = a.expect_fingerprint
    if expected is None:  # a candidate from `fiden optimize --out`: its own record
        expected = fingerprint_beside(a.candidate)
    policy = GatePolicy()
    sink = gate_sink(a, _settings(a))  # --push: missing keys fail before anything runs
    extra = {}
    if getattr(a, "test_set", None):  # a test-set version (fiden tests generate --to-power)
        from fiden.evals.testsets import test_cases

        try:
            extra = {"test": test_cases(project, a.test_set), "test_version": a.test_set}
        except ValueError as exc:
            raise SystemExit(f"fiden: {exc}") from None
    try:
        run = run_gate(project, candidate, expected_fingerprint=expected, run_anyway=a.run_anyway, policy=policy,
                       max_runs=a.max_runs, usage_wait=_usage_wait(a), progress=not a.quiet,
                       early_stop=_early_stop(a), trust_unverified_model=a.trust_unverified_model,
                       **extra)  # fmt: skip
    except ValueError as exc:  # the candidate changes something the search space doesn't declare
        raise SystemExit(f"fiden: {a.candidate}: {exc}") from None
    code = _report_gate(a, project.name, project.base_config, run, policy, expected)
    gate_writeback(
        a, project.name, run, sink
    )  # --out: gate_run.json; --push: the run and verdict, written back
    _print_next(a, run)
    return code


def _print_next(a, run, gate_dir: str | None = None) -> None:
    """The last line of a gate without a verdict: the single cheapest next step and its cost."""
    step = getattr(run, "next_step", None)
    if run.verdict not in ("INSUFFICIENT_EVIDENCE", "INCONCLUSIVE") or not step:
        return
    where = gate_dir or getattr(a, "out", None)
    line = step["line"].replace("{gate}", where or "DIR")
    if not where and "{gate}" in step["line"]:
        line += " (re-run this gate with --out DIR to keep what continuing needs)"
    print(f"NEXT  {line}")


def _gate_continue(a) -> int:
    """`fiden gate --continue DIR`: the same gate, on added evidence (fiden.evals.continuation)."""
    from fiden.actions import continue_gate
    from fiden.evals.gate import GatePolicy

    if a.candidate or a.base or a.head:
        raise SystemExit(
            "fiden gate --continue DIR takes the candidate from DIR/gate.json: drop --candidate/--base"
        )
    project, _ = _component_project(a, _project(a))
    policy = GatePolicy()
    gate_dir = Path(a.continue_dir)
    try:
        run = continue_gate(project, gate_dir, version=a.test_set, trials=a.trials, target_effect=a.effect,
                            policy=policy, max_runs=a.max_runs, usage_wait=_usage_wait(a),
                            progress=not a.quiet,
                            trust_unverified_model=a.trust_unverified_model)  # fmt: skip
    except ValueError as exc:
        raise SystemExit(f"fiden: {exc}") from None
    k = len(list(gate_dir.glob("gate.look*.json"))) + 1
    old = gate_dir / "gate.json"
    (gate_dir / f"gate.look{k}.json").write_text(old.read_text())  # the earlier look, kept
    looks = run.evidence.get("looks", {})
    print(f"LOOK  look {len(looks.get('looks', []))} of gate {looks.get('gate')}: alpha {looks.get('alpha', 0):.3g} "
          f"in all, {looks.get('fixed_alpha', 0):.3g} spent by the first look, the e-process needs "
          f"{looks.get('threshold') or float('inf'):.1f}")  # fmt: skip
    a.out = str(gate_dir)
    code = _report_gate(a, project.name, project.base_config, run, policy, run.fingerprint)
    _print_next(a, run, str(gate_dir))
    return code


def _gate_change(a) -> int:
    """`fiden gate --base REF [--head REF]`: the change between two checkouts (fiden.certify)."""
    from fiden.certify import ChangeError, certify, change_lines
    from fiden.evals.gate import GatePolicy
    from fiden.sinks.cli import gate_sink, gate_writeback

    if a.candidate:
        raise SystemExit("fiden gate: --candidate and --base/--head are two ways to name the change: pass one. "
                         "With --base/--head the candidate is the head's own config.")  # fmt: skip
    if getattr(a, "component", None):
        raise SystemExit("fiden gate: --component does not take --base/--head yet")
    if not a.base:
        raise SystemExit("fiden gate: --head needs --base, the commit the change is judged against")
    st = _settings(a)
    spec = a.project or st.project
    if not spec:
        raise SystemExit("no project: pass PROJECT (module:attr) or set `project` in fiden.toml")
    from_settings = st.path is not None and a.project is None
    policy = GatePolicy()
    sink = gate_sink(a, st)  # --push: missing keys fail before anything runs
    try:
        run = certify(a.base, a.head or "HEAD", spec, start=st.root if from_settings else None,
                      workdir=st.workdir if from_settings else None, expected_fingerprint=a.expect_fingerprint,
                      run_anyway=a.run_anyway, policy=policy, trials=a.trials, max_runs=a.max_runs,
                      usage_wait=_usage_wait(a), progress=not a.quiet, early_stop=_early_stop(a),
                      concurrency=a.concurrency or int((st.concurrency or {}).get("runs") or 0) or None,
                      limits=st.concurrency, copy_ignored=a.copy_ignored or ())  # fmt: skip
    except (ChangeError, ValueError) as exc:
        raise SystemExit(f"fiden: {exc}") from None
    for line in change_lines(run.diff):
        print(line)
    # the base side is the reference: its fingerprint is the one the head is checked against
    code = _report_gate(a, run.diff["project"], None, run, policy, run.fingerprint)
    gate_writeback(a, run.diff["project"], run, sink)
    return code


def _print_models(comp) -> None:
    """MODEL and LOCAL lines: the local models in the change, before the verdict decides anything."""
    for m in comp.models:
        print(f"MODEL {m.summary}")
        for where, line in m.usage.items():
            print(f"LOCAL {where}: {line}")


def _report_gate(a, name: str, base_config: dict | None, run, policy, expected) -> int:
    """Print a gate's verdict and write gate.json, report.md, report.html and the pull-request
    comment. `base_config` is None for a code change: its reports show the change (run.diff)."""
    from fiden.compare import from_run
    from fiden.compare.text import render, wants_color

    comp = from_run(run, name, component=getattr(a, "component", None))
    comment = _gate_comment(a, comp)
    from fiden.train.report import unseen_note

    if note := unseen_note(run.models):
        print(f"NOTE  {note}")
    result = run.result
    if result is None:  # decided before (all) runs: changed tests, a budget too small, no power
        if run.stopped == "training data":
            _print_models(comp)
            for c in run.checks:
                print(f"FAIL  {c.name}: {c.detail}")
            print(f"REJECTED: {run.headline}")
        elif run.stopped == "fingerprint":
            for c in run.checks:
                print(f"FAIL  {c.name}: {c.detail}")
            if run.diff is not None:
                print(f"REJECTED: {run.note}; no test case was run")
            else:
                print("REJECTED: the test cases, scorer or a guard suite differ from the ones this candidate is "
                      "judged against; no test case was run (--run-anyway runs them)")  # fmt: skip
        elif run.stopped == "power":
            print(f"INSUFFICIENT_EVIDENCE: {run.power.summary()}")
            print(f"The candidate was not run ({run.not_run} runs saved): on this test split no change could be "
                  "accepted, so a verdict would say nothing about it. Add test cases the base config fails "
                  "(--run-anyway runs it regardless).")  # fmt: skip
        else:
            print(f"{run.verdict}: {run.note or run.headline}")
        _write_gate(a, run.report(), comment, comp)
        return run.exit_code
    for c in result.checks:
        print(f"{c.label:<5} {c.name}: {c.detail}")
    if expected is None:
        print(
            f"NOTE  tests untouched: not checked (fingerprint {run.fingerprint}); pass --expect-fingerprint from the base branch"
        )
    print()
    hint = f"fiden compare {a.out}" if a.out else "--out DIR keeps every case: fiden compare DIR"
    print(render(comp, sort=a.sort, only=a.only, limit=a.limit, color=wants_color(), more_hint=hint))
    for w in run.warnings:
        print(f"WARN  {w}")
    if run.early is not None:
        print(f"STOP  {run.early.summary()} (order seed {run.early.seed}, {run.early.batch} groups per look)")
    for line in _timing_lines(run.timing):
        print(f"TIME  {line}")
    print(f"{result.verdict}: {result.reason}" if result.reason else result.verdict)
    if a.out:
        print(f"report: {Path(a.out) / 'report.html'} (local: it holds each case's input and outputs)")
    _write_gate(a, run.report(), comment, comp)
    return run.exit_code  # 1 rejected, 2 inconclusive (no verdict, re-run), 3 insufficient evidence


def cmd_power(a) -> int:
    """Could a gate on this project accept anything? Reads earlier results only; runs nothing."""
    from fiden.actions import plan_power, power_check

    if getattr(a, "plan", False) or getattr(a, "gate", None):
        try:
            plan = plan_power(_project(a), gate_dir=a.gate, fix=a.fix, effect=a.effect)
        except ValueError as exc:
            raise SystemExit(f"fiden: {exc}") from None
        if a.json:
            print(json.dumps(plan.to_dict(), indent=2, default=str))
        else:
            for line in plan.summary():
                print(line)
        return 0 if plan.cheapest is not None or plan.power_now >= plan.target else 3
    check = power_check(_project(a))
    for line in check.splits:
        print(line)
    print(check.summary())
    if check.note:
        print(f"  note: {check.note}")
    return {"no": 3, "unlikely": 3}.get(check.can_decide, 0)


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

    _held_out(a, "checks ci")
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
    how: dict[str, tuple[str, list]] = {}  # trace id -> (Label.sampled, why it is queued)
    if getattr(a, "queue", False):
        from fiden.judge.triage import Plan
        from fiden.online import Monitor

        plan = Plan.load(_judge_dir(st) / "label_plan.json")
        if plan is None:
            print("no annotation queue: run `fiden judge queue` or `fiden monitor` first")
            return 1
        done = store.load()
        index = {t.trace_id: t for t in Monitor(st).stored()}
        if st.traces and Path(st.traces).exists():
            from fiden.tracing.store import TraceIndex

            raw = TraceIndex(st.traces)
        else:
            raw = None
        todo = []
        for it in plan.items:
            if it.key in done:
                continue
            t = index.get(it.trace_id) or (raw.get(it.trace_id) if raw else None)
            if t is not None:
                todo.append(t)
                how[t.trace_id] = (it.sampled(), list(it.reasons))
        todo = todo[: a.n] if a.n else todo
        print(f"{len(todo)} outputs to label from the annotation queue (blind: the judge's verdict is not shown). "
              "p = pass, f = fail, s = skip, q = quit")  # fmt: skip
    else:
        todo = sample_for_labeling(_judge_traces(a, st), a.n, a.seed, store.load())
        print(f"{len(todo)} outputs to label (random sample). p = pass, f = fail, s = skip, q = quit")
    for i, t in enumerate(todo, 1):
        why = how.get(t.trace_id, ("random", []))[1]
        print(
            f"\n[{i}/{len(todo)}] case {t.case_id or t.trace_id}" + (f"  ({'; '.join(why)})" if why else "")
        )
        print(f"input: {json.dumps(t.inputs, default=str)[:1500]}")
        print(f"output: {json.dumps(t.output, default=str)[:3000]}")
        while (answer := ask("pass/fail/skip/quit? ").strip().lower()[:1]) not in ("p", "f", "s", "q"):
            pass
        if answer == "q":
            break
        if answer != "s":
            store.add(Label(t.case_id or t.trace_id, t.output, answer == "p", by=a.by or st.review_by,
                            sampled=how.get(t.trace_id, ("random", []))[0]))  # fmt: skip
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
    from fiden.judge.audit import audit, find_judge, judge_view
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
        judge = find_judge(load_project(spec).scorer if spec else None)
        if judge is None:
            print("no judge view: pass --view file.py:fn (a function trace -> the text your judge is given), "
                  "or a --project whose scorer is an fd.llm_judge or a DeepEval metric")  # fmt: skip
            return 2
        view = judge_view(judge)
    report = audit(traces, view, a.threshold)
    if not report.traces:
        print("no judged traces (traces with a pass/fail outcome) to audit")
        return 1
    print(report.render(a.examples))
    return 0


def _grader(a, st):
    """--grader file.py:fn (trace -> (passed, reason)), else the project's judge (an fd.llm_judge or a
    DeepEval metric)."""
    from fiden.judge.audit import find_judge, trace_case
    from fiden.project import load_attr

    if a.grader:
        return load_attr(a.grader, "grade")
    spec = a.project or (st.project and str(st.project))
    judge = find_judge(load_project(spec).scorer if spec else None)
    if judge is None:
        raise SystemExit(
            "fiden: pass --grader file.py:fn (trace -> (passed, reason)), or a --project whose scorer is an "
            "fd.llm_judge or a DeepEval metric"
        )
    from fiden.evals.scoring import as_score
    from fiden.tracing.codec import plain

    def grade(t):
        sc = as_score(judge(trace_case(t), plain(t.output), t))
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
    from fiden.judge.triage import Plan, agreement_report, load_votes
    from fiden.project import load_attr

    st = _settings(a)
    plan = Plan.load(_judge_dir(st) / "label_plan.json")
    if plan is None:
        print("no label plan: run `fiden judge plan` first")
        return 1
    traces = {t.trace_id: t for t in _judge_traces(a, st)}
    labels = LabelStore(_path(a.labels, st.labels, "labels file")).load()
    votes = load_votes(_judge_dir(st) / "reference.jsonl")
    report = agreement_report(plan, traces, labels, votes, load_attr(a.check, "check") if a.check else None)
    print(f"{report.labeled} of {report.planned} planned outputs labeled")
    if not report.labeled:
        return 1
    for name, ag in report.graders.items():
        print(ag.render() if ag else f"{name}: no overlap with the labels")
    pr = report.human_pass_rate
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
    if a.from_langgraph:
        return _init_from_langgraph(a, path)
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


def _init_from_langgraph(a, path: Path) -> int:
    import getpass
    import json

    from fiden.integrations import langgraph

    project_file = Path("fiden_project.py")
    if project_file.exists() and not a.force:
        print(f"{project_file} already exists (use --force to overwrite)")
        return 1
    try:
        made = langgraph.init_files(a.from_langgraph, a.name or Path.cwd().name)
    except (ImportError, AttributeError, TypeError, ValueError) as exc:
        raise SystemExit(f"fiden: --from-langgraph {a.from_langgraph}: {exc}") from exc
    wrote, kept = [], []
    for name, text in made.items():
        target = Path(name)
        if name == "agent_config.json" and target.exists() and not a.force:  # add the keys it lacks
            old = json.loads(target.read_text())
            new = {**json.loads(text), **old}
            if new != old:
                target.write_text(json.dumps(new, indent=2) + "\n")
                wrote.append(f"{name} (added {', '.join(k for k in new if k not in old)})")
            continue
        if name == "BEHAVIOR.md" and target.exists() and not a.force:
            kept.append(name)
            continue
        target.write_text(text)
        wrote.append(name)
    if not path.exists():
        _write_toml(path, getpass.getuser())
        wrote.append(str(path))
    params = [k for k in json.loads(made["agent_config.json"]) if k != "unused"]
    print("wrote " + ", ".join(wrote) + (f"; kept your {', '.join(kept)}" if kept else ""))
    print(f"params found in the graph's nodes: {', '.join(params) or 'none (add your own in SPACE)'}")
    try:
        import langgraph.checkpoint.sqlite  # noqa: F401
    except ImportError:
        print("  note: pip install langgraph-checkpoint-sqlite, so per-node tests can fork from checkpoints "
              "recorded by an earlier process (without it they are kept in memory)")  # fmt: skip
    print("""Next:
  1. Fill in the TODOs in fiden_project.py (the rubric, a few seed cases) and BEHAVIOR.md.
  2. fiden eval --traces runs.jsonl     score today's config; every run's tool I/O is recorded
  3. fiden blame --traces runs.jsonl    which node caused each failure
     fiden optimize --component NODE --component-traces runs.jsonl
                                        one node at a time, forked from the checkpoint before it""")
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


def _tests_to_power(a) -> int:
    """`fiden tests generate --to-power`: held-out cases aimed at what the base fails, into a new
    test-set version, as many as the power plan needs."""
    from fiden.actions import generate_for_power

    st = _settings(a)
    spec = a.llm or st.draft_llm
    llm = _private(make_llm(spec), a)
    if llm is None:
        raise SystemExit("tests generate --to-power needs --llm (or [draft] llm in fiden.toml)")
    project = _project(a)
    try:
        plan, gen = generate_for_power(project, llm, gate_dir=a.gate, groups=a.groups, accept=a.accept,
                                       llm_name=spec, fix=a.fix, effect=a.effect,
                                       log=lambda s: print(s, file=sys.stderr))  # fmt: skip
    except ValueError as exc:
        raise SystemExit(f"fiden: {exc}") from None
    if plan is not None and plan.next_step():
        print(f"plan: {plan.next_step()['action']} for {plan.target:.0%} power")
    print(
        f"wrote {len(gen.kept)} new cases ({gen.asked} asked for, {len(gen.dropped)} dropped) into {gen.version.root}"
    )
    for what, why in gen.dropped[:5]:
        print(f"  dropped {what[:80]}: {why}")
    print(gen.version.summary())
    if not a.accept:
        print(f"review them: fiden review --tests {gen.version.tests_file}")
    nxt = (
        f"fiden gate --continue {a.gate}"
        if a.gate
        else f"fiden gate --candidate C --test-set {gen.version.id}"
    )
    print(f"then: {nxt}")
    return 0 if gen.kept else 1


def cmd_tests_generate(a) -> int:
    """New scenarios from the system's data, each solved twice independently."""
    if getattr(a, "to_power", False):
        return _tests_to_power(a)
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
    shown = "127.0.0.1" if host in ("0.0.0.0", "::") else host  # noqa: S104 - compares a host name, binds nothing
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
                confirm_lease=confirm_lease)  # fmt: skip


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


# -- fiden monitor ----------------------------------------------------------------------------------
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


def cmd_judge_queue(a) -> int:
    """Build (or show) the annotation queue from the monitor's scored traces."""
    from fiden.judge import LabelStore
    from fiden.judge.queue import QueuePolicy, build_queue, queue_view
    from fiden.judge.triage import Plan, load_votes
    from fiden.online import Monitor, observation

    st = _settings(a)
    path = _judge_dir(st) / "label_plan.json"
    labels = LabelStore(_path(a.labels, st.labels, "labels file")).load()
    plan = Plan.load(path)
    if a.show:
        if plan is None:
            print("no annotation queue yet: run `fiden judge queue` (or `fiden monitor`)")
            return 1
        v = queue_view(plan, labels)
        print(f"{v['queue']} of {v['target']} waiting ({v['labeled']} labeled): "
              + ", ".join(f"{n} {s}" for s, n in sorted(v["strata"].items())))  # fmt: skip
        return 0
    if (
        plan is not None
        and plan.kind == "triage"
        and any(i.key not in labels for i in plan.items)
        and not a.force
    ):
        print(
            f"{path} is a `fiden judge plan` with unlabeled outputs: label it first, or pass --force to replace it"
        )
        return 1
    m = Monitor(st)
    stored = [t for t in m.stored() if observation(t) is not None] if not a.traces else [
        t for t in TraceStore(a.traces).load() if t.outcome.get("passed") is not None]  # fmt: skip
    if not stored:
        print("no judged traces to queue: run `fiden monitor` first (or pass --traces)")
        return 1
    flagged = {}
    from fiden.online import MonitorState

    state = MonitorState.load(m.state_path)
    for k, info in state.types.items():
        if info.get("flagged_epochs"):
            flagged[k] = "not in the test set"
    for k in (state.epoch or {}).get("alarms") or {}:
        if k.startswith("failure:"):
            flagged[k.removeprefix("failure:")] = "drifting"
    votes = load_votes(_judge_dir(st) / "reference.jsonl")
    plan = build_queue(stored, labels, flagged, QueuePolicy(n=a.n, random_share=a.random_share, seed=a.seed),
                       votes=votes)  # fmt: skip
    plan.save(path)
    v = queue_view(plan, labels)
    print(f"annotation queue ({path}): {v['queue']} outputs, {v['random_waiting']} of them a random sample; "
          + ", ".join(f"{n} {s.replace('_', ' ')}" for s, n in sorted(v["strata"].items()))
          + ". Label them with `fiden judge label --queue` or in `fiden review`")  # fmt: skip
    return 0


def _gate_comment(a, comp) -> str | None:
    """The pull-request comment (with --comment): regressions first, the rest folded, every outside
    text through the [privacy] filter."""
    if not getattr(a, "comment", None):
        return None
    from fiden.compare.markdown import comment

    return comment(comp, scrub=_scrub(a))


def cmd_compare(a) -> int:
    """A saved gate, baseline vs candidate case by case: `fiden gate --out DIR`, then this."""
    from fiden.compare import html, load, markdown
    from fiden.compare.text import render, wants_color

    try:
        comp = load(a.dir)
    except (ValueError, OSError, json.JSONDecodeError) as exc:
        raise SystemExit(f"fiden compare: {exc}") from None
    print(render(comp, sort=a.sort, only=a.only, limit=a.limit, color=wants_color() and not a.no_color,
                 more_hint="--limit N shows more"), end="")  # fmt: skip
    if a.html:
        Path(a.html).write_text(html.render(comp))
        print(f"report: {a.html} (local: it holds each case's input and outputs)")
    if a.md:
        Path(a.md).write_text(markdown.report(comp, scrub=_scrub(a), sort=a.sort))
        print(f"markdown: {a.md}")
    return 0


def _compare_flags(p, limit: int | None) -> None:
    from fiden.compare import ONLY, SORTS

    p.add_argument("--sort", choices=SORTS, default="regressions",
                   help="case order: regressions first (default), largest score change, or case id")  # fmt: skip
    p.add_argument("--only", choices=list(ONLY), help="only the cases of this class")
    p.add_argument("--limit", type=int, default=limit, metavar="N",
                   help=f"case rows to print (default {'all' if limit is None else limit})")  # fmt: skip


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
    from fiden import attribution, behavior

    llm = _private(make_llm(a.llm), a)
    intended = behavior.text(settings=_settings(a)) if llm is not None else None
    rules = _settings(a).errors
    blamed = None
    if a.blame:
        from fiden.blame import Blame

        blamed = Blame.load(a.blame)
    clusters = cluster_failures(traces, llm, min_fail_rate=a.min_fail_rate, behavior=intended, blame=blamed,
                                errors=rules)  # fmt: skip
    failed = sum(c.size for c in clusters)
    what = (
        f"cases failing at least {a.min_fail_rate:.0%} of their runs"
        if a.min_fail_rate is not None
        else "failed"
    )
    print(f"{failed} {what} of {len(traces)} traces, {len(clusters)} failure types")
    infra = [t for t in traces if attribution.of(t, rules).infra]
    if infra:
        print(f"  left out: {len(infra)} run{'s' * (len(infra) != 1)} an infra error spoiled "
              f"({attribution.infra_kinds(infra)})")  # fmt: skip
    for c in clusters:
        rate = f"  (fails {c.fail_rate:.0%} of runs)" if c.fail_rate is not None else ""
        cause = f"  [{c.cause}]" if c.cause else ""
        print(
            f"\n{c.size:4d}  [{c.error_class}] {c.label}{rate}{cause}"
            + (f"\n      {c.description}" if c.description else "")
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
        for r in range(a.teacher_samples):  # sample r is trial r: the cache keeps each apart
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
            # trials 0..r-1 of these cases ran in earlier samples: the cache answers them
            got = opt.run_suite(replace(project.primary, trials=r + 1), tconfig, todo)
            made += opt.evaluations - before
            traces = [t for t in got.traces if int(t.meta.get("trial", 0) or 0) == r]
            runs.insert(r, ("teacher", traces))  # teacher rows first: preferred under --per-case
            ok = sum(1 for t in traces if t.passed)
            print(f"[fiden] teacher sample {r + 1}: {ok}/{len(traces)} of {len(todo)} train cases pass "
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
    """Train an adapter on exported rows, and register base + adapter as a local model. A refusal
    (rows that changed, an unknown backend, a Python without the backend's library, too little free
    disk) is a usage error, 64; a training run that started and failed is 70, with its reason."""
    import shutil

    from fiden import exit_codes
    from fiden.train import backends, data, local

    where = _models_dir(a)
    try:
        manifest = data.load_manifest(a.data)
        job = backends.TrainJob(
            a.base, str(Path(a.data).resolve()), method=manifest["format"], rank=a.rank, scale=a.scale,
            layers=a.layers, iters=a.iters, batch_size=a.batch_size, grad_accumulation=a.grad_accumulation,
            learning_rate=a.learning_rate, max_seq_length=a.max_seq_length, seed=a.seed,
            save_every=a.save_every or a.iters, steps_per_eval=a.steps_per_eval,
        )  # fmt: skip
        trainer = backends.make_trainer(a.backend, **({"python": a.python} if a.python else {}))
        out = where / local._name_ok(a.name)
        check = getattr(trainer, "check", None)
        if check is not None:  # the backend's environment, before anything is written
            check()
    except (ValueError, OSError, backends.TrainerUnavailable) as exc:
        raise SystemExit(f"fiden: {exc}") from None
    print(f"[fiden] training {a.backend} LoRA on {a.base}: {manifest['rows']['train']} rows, {a.iters} steps "
          f"-> {out}", flush=True)  # fmt: skip
    where.mkdir(parents=True, exist_ok=True)
    free_gb = shutil.disk_usage(where).free / 1e9
    if free_gb < a.min_free_gb:  # training swaps a large model in and out: a full disk stops the machine
        raise SystemExit(f"fiden: only {free_gb:.1f} GB free on the disk of {where} (need --min-free-gb "
                         f"{a.min_free_gb:g}); not training")  # fmt: skip
    out.mkdir(parents=True, exist_ok=True)
    try:
        trained = trainer.train(job, out)
    except (ValueError, backends.TrainerUnavailable) as exc:  # refused before a training step
        raise SystemExit(f"fiden: {exc}") from None
    except RuntimeError as exc:  # TrainingFailed, or a registered backend's own error: it ran and failed
        reason = str(exc).splitlines()[0] if str(exc) else type(exc).__name__
        print(f"fiden: training failed: {reason}", file=sys.stderr)
        return exit_codes.INTERNAL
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

    _held_out(a, "blame")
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
        trials=a.trials, control=a.control, classes=set(a.error_class) if a.error_class else None,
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


# -- the system graph, and improving it node by node --------------------------------------------------
def _graph_input(path: str, a=None):
    """(system graph, its traces) from a traces file, or (graph, None) from one saved with `fiden graph
    --format json`. With --config, only the runs whose config has those values."""
    from fiden.graph import SystemGraph
    from fiden.tracing.codec import plain

    file = Path(path)
    if not file.exists():
        raise SystemExit(f"fiden: {path}: no such file")
    with file.open("rb") as f:
        head = f.read(4096)
    if head.lstrip()[:1] == b"{" and b'"fingerprint"' in head and b'"nodes"' in file.read_bytes()[:200_000]:
        try:
            d = json.loads(file.read_text())
            if isinstance(d, dict) and "nodes" in d and "edges" in d:
                return SystemGraph.from_dict(d), None
        except json.JSONDecodeError:
            pass  # a traces file after all
    traces = TraceStore(file).load()
    if a is not None and getattr(a, "config", None):
        want = json.loads(Path(a.config).read_text())
        traces = [
            t for t in traces if all(plain(t.meta.get("config") or {}).get(k) == v for k, v in want.items())
        ]
    return SystemGraph.from_traces(traces), traces


def cmd_graph(a) -> int:
    from fiden.graph import render_diff

    if a.diff:
        (ga, _), (gb, _) = (_graph_input(x, a) for x in a.diff)
        d = ga.diff(gb)
        print(json.dumps(d, indent=1) if a.format == "json" else render_diff(d))
        return 0
    st = _settings(a)
    path = _path(a.traces, st.traces, "traces file")
    g, traces = _graph_input(str(path), a)
    if not g.nodes:
        raise SystemExit(f"fiden: no component calls in {path}")
    project = None
    if a.project or st.project:
        try:
            project = _project(a)
        except (SystemExit, Exception) as exc:  # the graph needs no project; it only adds what is tunable
            print(
                f"[fiden] project not loaded ({exc}): no parameters or accepted changes shown",
                file=sys.stderr,
            )
    if project is not None:
        g.attach_project(project)
        g.attach_changes(history.load(project.workdir), project)
    b = None
    if a.blame:
        from fiden.blame import Blame

        b = Blame.load(a.blame)
        g.attach_blame(b)
    if traces is not None:
        g.attach_clusters(cluster_failures(traces, blame=b))
    if a.format == "json":
        text = json.dumps(g.to_dict(), indent=1, default=str)
    elif a.format == "mermaid":
        text = g.mermaid()
    else:
        text = g.render()
        if a.clusters:  # the failure types about one component; every failing run goes through the root
            about = [(n, c) for n in g.ordered() for c in n.clusters if c.get("about")]
            text += (
                "\nfailure types about one component (its error signature, or its swap fixed most of them):"
            )
            for n, c in about:
                text += f"\n  {n.id}: {c['runs']} of {c['size']} runs  {c['label'][:90]}  [{c['about']}]"
            if not about:
                text += "\n  none" + ("" if a.blame else " (judged failures need --blame to be attributed)")
    if a.out:
        Path(a.out).write_text(text + "\n")
        print(f"graph: {a.out} (fingerprint {g.fingerprint()})")
    else:
        print(text)
    return 0


def cmd_improve(a) -> int:
    from fiden.blame import Blame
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
    )  # fmt: skip
    plan = imp.plan(start)
    lk = plan["looks"]
    print(f"improve {project.name}: the end-to-end test set {lk['fingerprint']} has judged {lk['used']} "
          f"candidate(s) of {lk['limit']}; {lk['left']} look(s) left; this plan spends up to {plan['steps']} "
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
    from fiden import attribution

    traces = TraceStore(a.traces).load()
    rules = _settings(a).errors
    if a.failed:
        traces = [t for t in traces if t.error or t.passed is False]
    if a.error_class:
        traces = [t for t in traces if (attribution.of(t, rules).cls or "ok") in a.error_class]
    for t in traces[: a.limit]:
        found = attribution.of(t, rules)
        notes = [f"error: {found.line()}"]
        notes += [f"  also: {f.line()}" + (" (recovered)" if f.recovered else "")
                  for f in found.findings if f != found.evidence][:5]  # fmt: skip
        print(t.summary(4000, notes=notes), end="\n\n")
    return 0


def cmd_mcp(a) -> int:
    """fiden's tools over MCP, for coding agents: stdio for a local agent, or streamable HTTP."""
    try:
        from fiden.mcp import serve
    except ImportError as exc:
        if (exc.name or "").split(".")[0] not in ("mcp", "pydantic"):
            raise
        raise SystemExit(
            "fiden mcp needs the MCP SDK: pip install 'fiden[mcp] @ git+https://github.com/sonnysideupp/fiden'"
        ) from None
    token = os.environ.get(a.token_env) if a.token_env else None
    if a.token_env and not token:
        raise SystemExit(f"fiden mcp: ${a.token_env} is not set")
    try:
        serve(a.settings, a.transport, a.host, a.port, token=token)
    except ValueError as exc:
        raise SystemExit(f"fiden mcp: {exc}") from None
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
        api = LangfuseAPI.from_env(per_minute=30 if a.rate is None else a.rate)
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


def _fetch_langsmith(a) -> tuple[str, list]:
    from fiden.tracing.importers import from_langsmith
    from fiden.tracing.langsmith_api import (
        DEFAULT_PROJECT,
        ENV_PROJECT,
        ENV_PROJECT_FALLBACK,
        LangSmithAPI,
        LangSmithError,
        fetch,
    )

    now = time.time()
    project = (
        a.project or os.environ.get(ENV_PROJECT) or os.environ.get(ENV_PROJECT_FALLBACK) or DEFAULT_PROJECT
    )
    try:
        api = LangSmithAPI.from_env(per_minute=60 if a.rate is None else a.rate)
        print(f"reading {api.host} (v2 API), project {project}", flush=True)
        bundle = fetch(
            api,
            _when(a.since, now),
            _when(a.until, now) if a.until else None,
            project=project,
            thread=a.thread,
            trace=a.trace,
            max_runs=a.max_runs,
            progress=lambda m: print("  " + m, flush=True),
        )
    except LangSmithError as exc:
        raise SystemExit(f"fiden import langsmith: {exc}") from None
    if a.save_raw:
        Path(a.save_raw).write_text(json.dumps(bundle))
        print(f"  saved the raw rows to {a.save_raw} (fiden import {a.save_raw} reads them again)")
    return "langsmith API", from_langsmith([bundle], feedback=a.feedback, threshold=a.threshold)


def _fetch_phoenix(a) -> tuple[str, list]:
    from fiden.tracing.importers import from_phoenix
    from fiden.tracing.phoenix_api import PhoenixAPI, PhoenixError, fetch, project_from_env

    if a.experiments and not a.dataset:
        raise SystemExit(
            "fiden import phoenix: --experiments reads a dataset's experiments: add --dataset NAME"
        )
    now = time.time()
    try:
        api = PhoenixAPI.from_env(per_minute=60 if a.rate is None else a.rate)
        project = a.project or project_from_env()
        print(f"reading {api.host} (project {project})", flush=True)
        bundle = fetch(
            api,
            project,
            _when(a.since, now),
            _when(a.until, now) if a.until else None,
            session=a.session,
            trace=a.trace,
            max_spans=a.max_spans,
            annotations=not a.no_annotations,
            dataset=a.dataset,
            experiments=a.experiments,
            progress=lambda m: print("  " + m, flush=True),
        )
    except PhoenixError as exc:
        raise SystemExit(f"fiden import phoenix: {exc}") from None
    if a.save_raw:
        Path(a.save_raw).write_text(json.dumps(bundle))
        print(f"  saved the raw rows to {a.save_raw} (fiden import {a.save_raw} reads them again)")
    return "phoenix API", from_phoenix([bundle], feedback=a.feedback, threshold=a.threshold)


def _fetch_braintrust(a) -> tuple[str, list]:
    from fiden.tracing.braintrust_api import (
        ENV_PROJECT,
        BraintrustAPI,
        BraintrustError,
        fetch,
        project_from_env,
    )
    from fiden.tracing.importers import from_braintrust

    project = a.project or project_from_env()
    if not project:
        raise SystemExit(f"fiden import braintrust: pass --project NAME (or set {ENV_PROJECT})")
    now = time.time()
    try:
        api = BraintrustAPI.from_env(per_minute=20 if a.rate is None else a.rate)
        print(f"reading {api.host}, project {project}", flush=True)
        bundle = fetch(
            api,
            project,
            _when(a.since, now),
            _when(a.until, now) if a.until else None,
            trace=a.trace,
            max_spans=a.max_spans,
            logs=not a.no_logs,
            experiments=a.experiment,
            all_experiments=a.experiments,
            dataset=a.dataset,
            progress=lambda m: print("  " + m, flush=True),
        )
    except BraintrustError as exc:
        raise SystemExit(f"fiden import braintrust: {exc}") from None
    if a.save_raw:
        Path(a.save_raw).write_text(json.dumps(bundle))
        print(f"  saved the raw rows to {a.save_raw} (fiden import {a.save_raw} reads them again)")
    return "braintrust API", from_braintrust([bundle], feedback=a.feedback, threshold=a.threshold)


def cmd_import(a) -> int:
    from fiden.tracing.importers import import_file

    out = _traces_out(a)
    if a.file == "langfuse":  # the API; a file of that name is ./langfuse
        fmt, traces = _fetch_langfuse(a)
    elif a.file == "langsmith":  # likewise
        fmt, traces = _fetch_langsmith(a)
    elif a.file == "phoenix":  # likewise
        fmt, traces = _fetch_phoenix(a)
    elif a.file == "braintrust":  # likewise
        fmt, traces = _fetch_braintrust(a)
    else:
        fmt, traces = import_file(a.file, a.format, a.feedback, a.threshold, a.observations)
    new, refreshed = TraceStore(out).merge(traces)  # traces already there get feedback that came later
    failed = sum(t.passed is False for t in new)
    scored = sum(t.passed is not None for t in new)
    print(
        f"imported {len(new)} traces from {fmt} into {out}"
        + (f" ({len(traces) - len(new)} already there" if len(new) < len(traces) else "")
        + (f", {len(refreshed)} with new feedback or scores" if refreshed else "")
        + (")" if len(new) < len(traces) else "")
    )
    print(f"  {sum(len(t.spans) for t in new)} spans; {failed} failed of {scored} scored"
          + ("" if a.feedback else "; pass --feedback NAME to score them from production feedback"))  # fmt: skip
    if failed:
        print("next: fiden clusters " + str(out))
    return 0 if traces else 1


def cmd_push(a) -> int:
    """Write fiden's results back to the tool the traces came from."""
    from fiden.sinks.cli import cmd_push as push

    return push(a, _settings(a))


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


class _Parser(argparse.ArgumentParser):
    """argparse, with a usage error exiting 64 (EX_USAGE) instead of 2, which is INCONCLUSIVE."""

    def error(self, message: str):
        from fiden.exit_codes import USAGE

        self.print_usage(sys.stderr)
        self.exit(USAGE, f"{self.prog}: error: {message}\n")


def main(argv: list[str] | None = None) -> int:
    ap = _Parser(prog="fiden", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--settings", help="fiden.toml to use (default: the nearest one)")
    from fiden import __version__

    ap.add_argument("--version", action="version", version=f"fiden {__version__}")
    sub = ap.add_subparsers(dest="cmd", required=True)
    from fiden.onboard.cli import add_parsers as add_onboard_parsers

    add_onboard_parsers(sub)  # start, doctor, verify: the first commands a new user runs

    p = sub.add_parser(
        "init", help="set up fiden here: fiden.toml, and a project from a template or your repo"
    )
    p.add_argument("--template", choices=["function", "http", "openai-agents", "langgraph", "claude-agent-sdk"],
                   help="write fiden_project.py from this template (fiden init --list)")  # fmt: skip
    p.add_argument("--auto", action="store_true", help="read this repository and write a working project")
    p.add_argument("--from-langgraph", metavar="MODULE:GRAPH",
                   help="wrap this compiled LangGraph graph: nodes as components, tool I/O recorded, "
                        "its prompts and models as params")  # fmt: skip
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
    p.add_argument("--split", choices=["val", "train", "test", "all"], default="val",
                   help="the cases to run (default val; test and all include the gate's test split)")  # fmt: skip
    p.add_argument("--spend-test-look", action="store_true",
                   help="allow --split test or all: a candidate config's test runs spend one of the test set's "
                        "looks, as a gate does")  # fmt: skip
    p.add_argument("--traces")
    p.add_argument("--no-cache", action="store_true")
    p.add_argument("--repeat-failures", type=int, metavar="K", help="re-run each failing case K more times")
    p.add_argument("--trials", type=int, help="runs per case (default: the project's trials)")
    p.add_argument("--quiet", action="store_true", help="no progress lines")
    _wait_flags(p)
    _speed_flags(p)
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
    _speed_flags(p, gate=True)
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
    _speed_flags(p)
    p.set_defaults(fn=cmd_simplify)

    p = sub.add_parser(
        "gate",
        help="accept or reject a candidate config or a code change (exit 1 rejected, 2 inconclusive, 3 insufficient evidence)",
    )
    p.add_argument("project", nargs="?")
    p.add_argument("--candidate", help="a config change: config.json (only the changed keys, or all of them)")
    p.add_argument("--base", metavar="REF",
                   help="certify any change: the commit (or a checkout's directory) it is judged against")  # fmt: skip
    p.add_argument("--head", metavar="REF",
                   help="with --base: the change, as a commit or a checkout's directory (default HEAD)")  # fmt: skip
    p.add_argument("--copy-ignored", metavar="PATH", action="append",
                   help="with --base: a git-ignored file or directory both sides need (.env, a local database), "
                        "copied from this checkout into each worktree; repeat for more")  # fmt: skip
    p.add_argument("--max-runs", type=int,
                   help="agent runs the gate may make (cached ones are free); more needed: INCONCLUSIVE, nothing run")  # fmt: skip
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
    p.add_argument("--trust-unverified-model", action="store_true",
                   help="pass the training-data check for a local model served at a URL (whose training data "
                        "can't be checked) as trusted, not verified; without it such a gate is never ACCEPTED")  # fmt: skip
    p.add_argument("--quiet", action="store_true", help="no progress lines")
    p.add_argument("--continue", dest="continue_dir", metavar="DIR",
                   help="continue the INSUFFICIENT_EVIDENCE / INCONCLUSIVE gate in DIR on added evidence: its "
                        "looks share one alpha (an e-process; see docs/guides/to-a-verdict.md)")  # fmt: skip
    p.add_argument("--test-set", metavar="VERSION",
                   help="judge on a test-set version from `fiden tests generate --to-power`")  # fmt: skip
    p.add_argument("--effect", type=float,
                   help="with --continue: the effect (0..1 points) the evidence was planned for; a CI below it "
                        "rejects for futility")  # fmt: skip
    p.add_argument("--llm", help="the component judge's model, with --component (or --judge)")
    p.add_argument("--max-llm-calls", type=int, help="model calls for this command")
    _component_flags(p, optimize=False)
    _wait_flags(p)
    _speed_flags(p, gate=True)
    from fiden.sinks.cli import add_gate_flags, add_push_parser

    add_gate_flags(p)
    _compare_flags(p, limit=15)
    p.set_defaults(fn=cmd_gate)

    p = sub.add_parser(
        "compare", help="a saved gate (fiden gate --out DIR), baseline vs candidate case by case"
    )
    p.add_argument(
        "dir", help="the gate's --out directory (gate.json, gate_run.json), or fiden optimize --out"
    )
    _compare_flags(p, limit=None)
    p.add_argument("--html", metavar="FILE", help="also write the self-contained HTML report here")
    p.add_argument("--md", metavar="FILE", help="also write the markdown report here")
    p.add_argument("--no-color", action="store_true", help="no color, even on a terminal")
    p.set_defaults(fn=cmd_compare)

    p = sub.add_parser("fingerprint", help="print the fingerprint of the test cases, scorer and guards")
    p.add_argument("project", nargs="?")
    p.set_defaults(fn=cmd_fingerprint)

    p = sub.add_parser("power", help="could a gate on this project accept any change? (runs nothing)")
    p.add_argument("project", nargs="?")
    p.add_argument("--plan", action="store_true",
                   help="how many more groups or trials 80%% power needs, what each costs in runs, and the "
                        "minimum detectable effect now")  # fmt: skip
    p.add_argument("--gate", metavar="DIR", help="plan for continuing the gate in DIR (implies --plan)")
    p.add_argument("--effect", type=float, help="the change to plan for, in points of pass rate (0..1)")
    p.add_argument("--fix", type=float, help="... or as the share of failing runs it fixes (default 0.5)")
    p.add_argument("--json", action="store_true")
    p.set_defaults(fn=cmd_power)

    p = sub.add_parser("mcp", help="serve fiden's tools to coding agents over MCP (needs fiden[mcp])")
    p.add_argument("--transport", choices=["stdio", "streamable-http"], default="stdio")
    p.add_argument("--host", default="127.0.0.1",
                   help="streamable-http only; an address other than loopback needs --token-env")  # fmt: skip
    p.add_argument("--token-env", metavar="NAME",
                   help="streamable-http: the environment variable holding a bearer token every request must send")  # fmt: skip
    p.add_argument("--port", type=int, default=8000, help="streamable-http only")
    p.set_defaults(fn=cmd_mcp)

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
    p.add_argument("--split", choices=["val", "train", "test", "all"], default="val",
                   help="the cases to run (default val; test and all need --allow-test)")  # fmt: skip
    p.add_argument("--allow-test", action="store_true",
                   help="allow --split test or all: shows the test split without recording a look")  # fmt: skip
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
    p.add_argument("--queue", action="store_true",
                   help="label the annotation queue (fiden judge queue / fiden monitor) in its order instead")  # fmt: skip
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
    p.add_argument(
        "--project",
        help="a Project whose scorer is a judge: an fd.llm_judge or a DeepEval metric (the default view)",
    )
    p.add_argument("--failed", action="store_true", help="only failed verdicts")
    p.add_argument("--limit", type=int, help="the last N traces")
    p.add_argument("--threshold", type=float, default=0.9, help="share of facts a view must carry")
    p.add_argument("--examples", type=int, default=5)
    p.set_defaults(fn=cmd_judge_audit)
    p = jsub.add_parser("reference", help="grade every output with a reference judge, several times")
    p.add_argument("--traces")
    p.add_argument("--grader", help="file.py:fn, a function trace -> (passed, reason)")
    p.add_argument(
        "--project",
        help="a Project whose scorer is a judge: an fd.llm_judge or a DeepEval metric (the default grader)",
    )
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
    p = jsub.add_parser("queue", help="the annotation queue: outputs to label, by judge uncertainty, "
                        "judge-human disagreement and new failure types (stratified)")  # fmt: skip
    p.add_argument("--traces", help="judged traces to queue from (default: the monitor's scored traces)")
    p.add_argument("--labels")
    p.add_argument("-n", type=int, default=30)
    p.add_argument("--random-share", type=float, default=0.2,
                   help="share drawn uniformly at random: their labels feed calibration (default 0.2)")  # fmt: skip
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--show", action="store_true", help="only show what is waiting")
    p.add_argument(
        "--force", action="store_true", help="replace a `fiden judge plan` that is not fully labeled"
    )
    p.set_defaults(fn=cmd_judge_queue)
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
    p.add_argument("--to-power", action="store_true",
                   help="held-out cases aimed at what the base fails, as many as `fiden power --plan` needs, "
                        "into a new test-set version (reviewed before they count)")  # fmt: skip
    p.add_argument("--gate", metavar="DIR", help="with --to-power: plan and aim for continuing this gate")
    p.add_argument("--groups", type=int, help="with --to-power: this many cases, not the plan's number")
    p.add_argument("--accept", action="store_true", help="with --to-power: count them without review")
    p.add_argument("--effect", type=float, help="with --to-power: the change to plan for (points, 0..1)")
    p.add_argument("--fix", type=float, help="with --to-power: ... or the share of failing runs it fixes")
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
    p.add_argument("--max-llm-calls", type=int)
    p.add_argument("--max-llm-usd", type=float)
    p.add_argument("--max-runs", type=int)
    p.set_defaults(fn=cmd_monitor)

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
    p.add_argument("--max-jobs-per-day", type=int, metavar="N",
                   help="the most jobs to run per UTC day (default: [worker] jobs_per_day, else 200)")  # fmt: skip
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
                   help="only runs of this split's cases (default train: blame decides what to work on; "
                        "test and all need --allow-test)")  # fmt: skip
    p.add_argument("--allow-test", action="store_true",
                   help="allow --split test or all: shows the test split without recording a look")  # fmt: skip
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
    p.add_argument("--error-class", action="append", choices=[c for c in ERROR_CLASSES if c != "infra"],
                   metavar="CLASS", help="only failing runs of this error class (repeat): "
                   + ", ".join(c for c in ERROR_CLASSES if c != "infra"))  # fmt: skip
    p.add_argument("--control", action="store_true",
                   help="also re-run each component as is, upstream held: the chance a failure goes away")  # fmt: skip
    p.add_argument("--plan", action="store_true", help="say what it would run, then stop")
    p.add_argument("--out", help="where to write blame.json (default: .fiden/blame.json)")
    p.add_argument("--quiet", action="store_true", help="no progress lines")
    _wait_flags(p)
    p.set_defaults(fn=cmd_blame)

    p = sub.add_parser("graph", help="the system graph: components, calls and data flow, from traces")
    p.add_argument(
        "traces", nargs="?", help="recorded runs (default: `traces` in fiden.toml), or a saved graph"
    )
    p.add_argument(
        "--project",
        dest="project",
        help="PROJECT: show which parameters tune each node, and accepted changes",
    )
    p.add_argument("--blame", metavar="FILE", help="a blame.json: each component's blame share and CI")
    p.add_argument("--config", metavar="FILE", help="only runs whose config has these values (a config.json)")
    p.add_argument("--format", choices=["text", "json", "mermaid"], default="text")
    p.add_argument(
        "--clusters", action="store_true", help="text: also list the failure types through each node"
    )
    p.add_argument("--diff", nargs=2, metavar=("A", "B"),
                   help="compare two graphs (traces files or saved graphs): two configs or code versions")  # fmt: skip
    p.add_argument("--out", help="write here instead of printing")
    p.set_defaults(fn=cmd_graph)

    p = sub.add_parser("improve", help="optimize one component at a time, in blame order, each gated")
    p.add_argument("project", nargs="?")
    p.add_argument(
        "--traces", help="recorded runs of the base config on every split (e.g. fiden eval --traces)"
    )
    p.add_argument("--blame", metavar="FILE", help="a blame.json of these runs: reused for the first ranking")
    p.add_argument("--llm", help="the proposers' model (and the component judges', unless --judge)")
    p.add_argument("--judge", metavar="SPEC", help="the component judges' model")
    p.add_argument(
        "--proposers", default="reflect", help="comma-separated, from: sweep, reflect, gepa, fewshot"
    )
    p.add_argument("--rules", action="store_true", help="reflect and gepa: failure types as numbered rules")
    p.add_argument("--seed", type=int, default=0)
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
    p.add_argument("--match", choices=["order", "key"], default="order")
    p.add_argument("--calls", choices=["each", "first"], default="each",
                   help="a component case per call, or per run's first call")  # fmt: skip
    p.add_argument("--rubric", action="append", default=[], metavar="NODE=FILE",
                   help="a component judge's criteria (default: drafted into .fiden/components/NODE/rubric.md)")  # fmt: skip
    p.add_argument("--plan", action="store_true", help="print the ranking, the looks and the cost, then stop")
    p.add_argument("--anyway", action="store_true",
                   help="search a component even when its test calls most likely can't certify a change")  # fmt: skip
    p.add_argument("--min-failing", type=int, default=10, metavar="N",
                   help="fewest failing train runs blame must rank on; below it the loop stops (default 10)")  # fmt: skip
    p.add_argument("--out", default=".fiden/improve")
    _speed_flags(p, gate=True)
    p.add_argument("--max-llm-calls", type=int, help="model calls for this command")
    p.add_argument("--max-llm-usd", type=float, help="model spend for this command, in USD")
    p.add_argument("--quiet", action="store_true", help="no progress lines")
    _wait_flags(p)
    p.set_defaults(fn=cmd_improve)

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
    p.add_argument("--error-class", action="append", choices=("ok", *ERROR_CLASSES), metavar="CLASS",
                   help="only runs of this error class (repeat): ok, " + ", ".join(ERROR_CLASSES))  # fmt: skip
    p.set_defaults(fn=cmd_show)

    p = sub.add_parser(
        "import", help="import traces from OTLP/JSON, Phoenix, LangSmith, Langfuse or Braintrust"
    )
    p.add_argument(
        "file",
        help="an export (JSON or JSON Lines), or `langfuse` / `langsmith` / `phoenix` / `braintrust` to read "
        "that service's API",
    )
    p.add_argument(
        "--format",
        choices=["otlp", "phoenix", "langsmith", "langfuse", "braintrust", "fiden"],
        help="default: detected",
    )
    p.add_argument("--out", help="traces file to add to (default: `traces` in fiden.toml)")
    p.add_argument(
        "--feedback", metavar="NAME", help="score name that marks a trace failed when below --threshold"
    )
    p.add_argument("--threshold", type=float, default=0.5)
    p.add_argument("--observations", help="Langfuse observations exported separately from the traces")
    g = p.add_argument_group(
        "fiden import langfuse | langsmith | phoenix | braintrust", "read the service's API"
    )
    g.add_argument("--since", default="7d", help="runs started since: 7d, 36h or a date (default 7d)")
    g.add_argument("--until", help="and before: a duration ago or a date (default now)")
    g.add_argument("--trace", help="one trace id")
    g.add_argument(
        "--project",
        help="LangSmith: project name or id (default LANGSMITH_PROJECT); "
        "Phoenix: the project (default PHOENIX_PROJECT); else `default`; "
        "Braintrust: project name or id (default BRAINTRUST_PROJECT; required)",
    )
    g.add_argument("--session", help="Langfuse or Phoenix: one session id")
    g.add_argument(
        "--experiments",
        action="store_true",
        help="also read experiments: Langfuse's experiment items, the Phoenix --dataset's experiment runs, "
        "or every Braintrust experiment created since --since",
    )
    g.add_argument(
        "--rate",
        type=float,
        help="requests per minute (default 30 for Langfuse, its Hobby limit; 60 for LangSmith and Phoenix; "
        "20 for Braintrust, its query limit)",
    )
    g.add_argument("--save-raw", metavar="PATH", help="also write the rows as read, to import again later")
    g = p.add_argument_group(
        "fiden import langfuse",
        "Langfuse's v4 API; keys from LANGFUSE_PUBLIC_KEY, LANGFUSE_SECRET_KEY and LANGFUSE_HOST",
    )
    g.add_argument("--environment", action="append", help="only this environment (repeatable)")
    g.add_argument("--max-observations", type=int, help="stop after this many observation rows")
    g = p.add_argument_group(
        "fiden import langsmith",
        "LangSmith's v2 API; key from LANGSMITH_API_KEY (or LANGCHAIN_API_KEY), host from LANGSMITH_ENDPOINT",
    )
    g.add_argument("--thread", help="one thread (conversation) id")
    g.add_argument("--max-runs", type=int, help="stop after this many runs")
    g = p.add_argument_group(
        "fiden import phoenix",
        "Phoenix's REST API; key from PHOENIX_API_KEY, server from PHOENIX_ENDPOINT, "
        "PHOENIX_COLLECTOR_ENDPOINT or PHOENIX_BASE_URL (default http://localhost:6006)",
    )
    g.add_argument("--max-spans", type=int, help="stop after this many spans (Phoenix and Braintrust)")
    g.add_argument(
        "--dataset",
        help="also read this dataset's examples (Phoenix) or records (Braintrust): expected outputs",
    )
    g.add_argument("--no-annotations", action="store_true", help="skip span, trace and session annotations")
    g = p.add_argument_group(
        "fiden import braintrust",
        "Braintrust's REST API; key from BRAINTRUST_API_KEY, data plane from BRAINTRUST_API_URL "
        "(default https://api.braintrust.dev)",
    )
    g.add_argument(
        "--experiment", action="append", metavar="NAME", help="also read this experiment's rows (repeatable)"
    )
    g.add_argument("--no-logs", action="store_true", help="read only --experiment/--dataset, not the logs")
    p.set_defaults(fn=cmd_import)

    add_push_parser(sub)
    sub.choices["push"].set_defaults(fn=cmd_push)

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


def run(argv: list[str] | None = None) -> int:
    """The `fiden` command: `main`, with every way out mapped to an exit code that cannot be read as
    a verdict (`fiden.exit_codes`): a usage or configuration error is 64, a crash 70 (with its
    traceback), Ctrl-C 130. Only a finished verdict exits 0 to 3."""
    from fiden import exit_codes
    from fiden.errors import Refused

    try:
        return main(argv)
    except SystemExit as exc:
        if exc.code is None or isinstance(exc.code, int):
            return exc.code or 0
        print(exc.code, file=sys.stderr)  # a message: fiden refused to run or to finish
        return exit_codes.USAGE
    except Refused as exc:  # fiden refused to run (a damaged store, splits not recorded): not a crash
        print(exc, file=sys.stderr)
        return exit_codes.USAGE
    except KeyboardInterrupt:
        print("fiden: interrupted", file=sys.stderr)
        return exit_codes.INTERRUPTED
    except Exception:  # noqa: BLE001 - any crash: never 1 (REJECTED) or 2 (INCONCLUSIVE)
        import traceback

        traceback.print_exc()
        print(f"fiden: internal error (exit {exit_codes.INTERNAL}); the traceback is above", file=sys.stderr)
        return exit_codes.INTERNAL


if __name__ == "__main__":
    sys.exit(run())
