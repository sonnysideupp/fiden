"""proofloop command line.

  proofloop eval      PROJECT [--config c.json] [--split all|train|val|test] [--traces out.jsonl]
  proofloop splits    PROJECT            (sizes, near-duplicate merges, strata without val/test cases)
  proofloop optimize  PROJECT [--rounds N] [--proposers sweep,reflect] [--llm SPEC] [--out DIR]
  proofloop gate      PROJECT --candidate c.json [--out DIR]     (exit 1 when rejected, 2 when inconclusive)
  proofloop checks synth PROJECT --traces T.jsonl --llm SPEC [--checks F] [--brief TEXT]
  proofloop checks ci    PROJECT [--checks F] [--split S] [--limit N] [--update | --accept]
                                    (agent runs + deterministic checks only; exit 1 on new failures)
  proofloop clusters  TRACES.jsonl [--llm SPEC]
  proofloop show      TRACES.jsonl [--failed] [--limit N]
  proofloop otlp      TRACES.jsonl OUT.json

PROJECT is `module:attr` or `file.py:attr` naming a proofloop Project. An LLM SPEC is
`anthropic:<model>` or `openai:<model>[@<base_url>]`."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from proofloop.cluster import cluster_failures
from proofloop.evals.gate import GateLedger, fingerprint, gate
from proofloop.evals.stats import wilson
from proofloop.llm import AnthropicChat, ChatModel, ClaudeCodeChat, OpenAICompatChat
from proofloop.optimize.engine import Optimizer
from proofloop.optimize.proposers import ReflectiveProposer, SweepProposer
from proofloop.project import load_project
from proofloop.tracing.otel import to_otlp
from proofloop.tracing.store import TraceStore


def make_llm(spec: str | None) -> ChatModel | None:
    if not spec:
        return None
    provider, _, rest = spec.partition(":")
    if provider == "anthropic":
        return AnthropicChat(rest or "claude-sonnet-5-5")
    if provider == "claude-code":  # the local Claude Code CLI, billed to the signed-in plan
        return ClaudeCodeChat(rest or "haiku")
    if provider == "openai":
        model, _, url = rest.partition("@")
        return OpenAICompatChat(model, url or "https://api.openai.com/v1")
    raise SystemExit(
        f"unknown LLM provider {provider!r} (use anthropic:<model>, claude-code:<model> or openai:<model>[@url])"
    )


def _cases(project, which: str):
    if which == "all":
        return project.cases
    return project.splits()[which]


def cmd_eval(a) -> int:
    project = load_project(a.project)
    config = json.loads(Path(a.config).read_text()) if a.config else project.base_config
    project.space.validate(config, project.base_config)
    opt = Optimizer(project, [], verbose=False, cache=not a.no_cache)
    result = opt.run_suite(project.primary, config, _cases(project, a.split))
    if a.traces:
        TraceStore(a.traces).save_all(result.traces)
    passed, n = sum(bool(t.passed) for t in result.scored), len(result.scored)
    lo, hi = wilson(passed, n)
    print(
        f"{project.name} [{a.split}]: {passed}/{n} passed = {passed / max(n, 1):.1%} (95% CI {lo:.1%}–{hi:.1%})"
        + (f"; {result.unscored} unscored (scorer error)" if result.unscored else "")
    )
    for c in cluster_failures(result.traces)[:10]:
        print(f"  {c.size:4d}  {c.label}")
    return 0


def cmd_optimize(a) -> int:
    project = load_project(a.project)
    llm = make_llm(a.llm)
    proposers = []
    for name in a.proposers.split(","):
        if name == "sweep":
            proposers.append(SweepProposer())
        elif name == "reflect":
            if llm is None:
                raise SystemExit("the reflect proposer needs --llm")
            proposers.append(ReflectiveProposer(llm))
        else:
            raise SystemExit(f"unknown proposer {name!r}")
    report = Optimizer(project, proposers, rounds=a.rounds, max_candidates=a.max_candidates).run()
    from proofloop.ship import write_outputs

    paths = write_outputs(report, a.out)
    print(f"report: {paths['report']}\nconfig: {paths['config']}")
    return 0


def cmd_gate(a) -> int:
    project = load_project(a.project)
    candidate = json.loads(Path(a.candidate).read_text())
    project.space.validate(candidate, project.base_config)
    test = project.splits().test
    opt = Optimizer(project, [], verbose=False)
    base_run, cand_run = (
        opt.run_suite(project.primary, project.base_config, test),
        opt.run_suite(project.primary, candidate, test),
    )
    guards = {
        g.name: (opt.run_suite(g, project.base_config), opt.run_suite(g, candidate), g.cases)
        for g in project.guards
    }
    uses = GateLedger(project.workdir).record(fingerprint(test, project.scorer), candidate)
    result = gate(base_run, cand_run, test, guards=guards, test_uses=uses)
    for c in result.checks:
        print(f"{'PASS' if c.passed else 'FAIL'}  {c.name}: {c.detail}")
    print(result.verdict)
    if a.out:
        Path(a.out).mkdir(parents=True, exist_ok=True)
        (Path(a.out) / "gate.json").write_text(json.dumps(result.to_dict(), indent=2))
    return 0 if result.accepted else (2 if result.inconclusive else 1)  # 2: no verdict, re-run


def cmd_splits(a) -> int:
    project = load_project(a.project)
    s = project.splits()
    for line in s.summary():
        print(line)
    for cid, why in s.excluded[:20]:
        print(f"  dropped {cid}: {why}")
    return 0


def cmd_checks_synth(a) -> int:
    from proofloop.checks import CheckSet
    from proofloop.checks.synth import examples_from_traces, synthesize_checks

    project = load_project(a.project)
    existing = CheckSet.load(a.checks)
    examples = examples_from_traces(TraceStore(a.traces).load(), project.cases)
    brief = a.brief or f"The agent '{project.name}'."
    llm = make_llm(a.llm)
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
    from proofloop.checks import CheckSet
    from proofloop.checks.ci import accept_failures, run_ci, update_baseline

    project = load_project(a.project)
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
    if a.update or a.accept:
        update_baseline(checks, result)
        if a.accept:
            accept_failures(checks, result)
        checks.save(a.checks)
        print(f"baseline updated in {a.checks}")
        return 0
    return 0 if result.passed else 1


def cmd_judge_label(a, ask=input) -> int:
    """Label judged outputs blind: the judge's verdict is never shown, so it cannot anchor people."""
    from proofloop.judge import Label, LabelStore, sample_for_labeling

    store = LabelStore(a.labels)
    todo = sample_for_labeling(TraceStore(a.traces).load(), a.n, a.seed, store.load())
    print(f"{len(todo)} outputs to label (random sample). p = pass, f = fail, s = skip, q = quit")
    for i, t in enumerate(todo, 1):
        print(f"\n[{i}/{len(todo)}] case {t.case_id}\ninput: {json.dumps(t.inputs, default=str)[:1500]}")
        print(f"output: {json.dumps(t.output, default=str)[:3000]}")
        while (answer := ask("pass/fail/skip/quit? ").strip().lower()[:1]) not in ("p", "f", "s", "q"):
            pass
        if answer == "q":
            break
        if answer != "s":
            store.add(Label(t.case_id or t.trace_id, t.output, answer == "p", by=a.by))
    return 0


def cmd_judge_calibrate(a) -> int:
    from proofloop.judge import LabelStore, calibrate, judge_vs_labels, ppi_mean

    traces = [t for t in TraceStore(a.traces).load() if t.outcome.get("passed") is not None]
    labels = {k: v for k, v in LabelStore(a.labels).load().items() if v.sampled == "random"}
    pairs = judge_vs_labels(traces, labels)
    if not pairs:
        print("no labeled outputs match these traces; run `proofloop judge label` first")
        return 1
    print(calibrate(pairs).render())
    est = ppi_mean([float(t.outcome["passed"]) for t in traces], [(float(j), float(h)) for j, h in pairs])
    print(
        f"pass rate: judge says {est.judge_only:.1%}; corrected for the judge's errors "
        f"{est.value:.1%} (95% CI {est.ci_low:.1%}-{est.ci_high:.1%}) from {est.n_labeled} labels"
    )
    return 0


def cmd_clusters(a) -> int:
    traces = TraceStore(a.traces).load()
    clusters = cluster_failures(traces, make_llm(a.llm))
    failed = sum(c.size for c in clusters)
    print(f"{failed} failed of {len(traces)} traces, {len(clusters)} failure types")
    for c in clusters:
        print(f"\n{c.size:4d}  {c.label}" + (f"\n      {c.description}" if c.description else ""))
        print("      cases: " + ", ".join(c.case_ids[:8]) + (" …" if len(c.case_ids) > 8 else ""))
    return 0


def cmd_show(a) -> int:
    traces = TraceStore(a.traces).load()
    if a.failed:
        traces = [t for t in traces if t.error or t.passed is False]
    for t in traces[: a.limit]:
        print(t.summary(4000), end="\n\n")
    return 0


def cmd_otlp(a) -> int:
    traces = TraceStore(a.traces).load()
    merged = {"resourceSpans": [rs for t in traces for rs in to_otlp(t)["resourceSpans"]]}
    Path(a.out).write_text(json.dumps(merged))
    print(f"wrote {sum(len(t.spans) for t in traces)} spans from {len(traces)} traces to {a.out}")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="proofloop", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("eval", help="score a config and summarize its failures")
    p.add_argument("project")
    p.add_argument("--config")
    p.add_argument("--split", choices=["all", "train", "val", "test"], default="all")
    p.add_argument("--traces")
    p.add_argument("--no-cache", action="store_true")
    p.set_defaults(fn=cmd_eval)

    p = sub.add_parser("optimize", help="search for a better config and gate it on test cases")
    p.add_argument("project")
    p.add_argument("--rounds", type=int, default=3)
    p.add_argument("--max-candidates", type=int, default=8)
    p.add_argument("--proposers", default="sweep")
    p.add_argument("--llm")
    p.add_argument("--out", default=".proofloop/latest")
    p.set_defaults(fn=cmd_optimize)

    p = sub.add_parser("gate", help="accept or reject a candidate config (exit 1 when rejected)")
    p.add_argument("project")
    p.add_argument("--candidate", required=True)
    p.add_argument("--out")
    p.set_defaults(fn=cmd_gate)

    p = sub.add_parser("splits", help="show how cases split into train / val / test")
    p.add_argument("project")
    p.set_defaults(fn=cmd_splits)

    checks = sub.add_parser("checks", help="deterministic checks: synthesize from judged traces, gate in CI")
    csub = checks.add_subparsers(dest="checks_cmd", required=True)
    p = csub.add_parser("synth", help="propose checks from judged traces and keep those that validate")
    p.add_argument("project")
    p.add_argument("--traces", required=True)
    p.add_argument("--llm", required=True)
    p.add_argument("--checks", default="proofloop_checks.json")
    p.add_argument("--brief", help="one paragraph on what the agent does and what a good output is")
    p.add_argument("-n", type=int, default=8)
    p.add_argument("--dry-run", action="store_true")
    p.set_defaults(fn=cmd_checks_synth)
    p = csub.add_parser("ci", help="run the agent with checks only; exit 1 on new failures")
    p.add_argument("project")
    p.add_argument("--checks", default="proofloop_checks.json")
    p.add_argument("--config")
    p.add_argument("--split", choices=["all", "train", "val", "test"], default="all")
    p.add_argument("--limit", type=int, help="run at most this many cases (a fixed, deterministic subset)")
    p.add_argument("--reruns", type=int, default=2, help="re-runs a new failure must reproduce in")
    p.add_argument("--update", action="store_true", help="drop known failures that now pass")
    p.add_argument("--accept", action="store_true", help="also record current failures as known")
    p.set_defaults(fn=cmd_checks_ci)

    judge = sub.add_parser("judge", help="check the LLM judge against human labels")
    jsub = judge.add_subparsers(dest="judge_cmd", required=True)
    p = jsub.add_parser("label", help="label a random sample of judged outputs, blind to the judge")
    p.add_argument("--traces", required=True)
    p.add_argument("--labels", default=".proofloop/labels.jsonl")
    p.add_argument("-n", type=int, default=30)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--by", default="human")
    p.set_defaults(fn=cmd_judge_label)
    p = jsub.add_parser("calibrate", help="judge-vs-human agreement and a corrected pass rate")
    p.add_argument("--traces", required=True)
    p.add_argument("--labels", default=".proofloop/labels.jsonl")
    p.set_defaults(fn=cmd_judge_calibrate)

    p = sub.add_parser("clusters", help="group failed traces into failure types")
    p.add_argument("traces")
    p.add_argument("--llm")
    p.set_defaults(fn=cmd_clusters)

    p = sub.add_parser("show", help="print readable trace summaries")
    p.add_argument("traces")
    p.add_argument("--failed", action="store_true")
    p.add_argument("--limit", type=int, default=20)
    p.set_defaults(fn=cmd_show)

    p = sub.add_parser("otlp", help="export traces as OTLP/JSON")
    p.add_argument("traces")
    p.add_argument("out")
    p.set_defaults(fn=cmd_otlp)

    a = ap.parse_args(argv)
    return a.fn(a)


if __name__ == "__main__":
    sys.exit(main())
