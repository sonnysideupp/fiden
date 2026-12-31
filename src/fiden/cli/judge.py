"""`fiden judge`: label, calibrate, audit, reference, plan, queue, agreement."""

from __future__ import annotations

import json
from pathlib import Path

from fiden.cli._common import _path, _settings
from fiden.project import load_project
from fiden.tracing.store import TraceStore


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
            raise SystemExit(
                "fiden judge label: no annotation queue: run `fiden judge queue` or `fiden monitor` first"
            )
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
    made = 0
    for i, t in enumerate(todo, 1):
        why = how.get(t.trace_id, ("random", []))[1]
        print(
            f"\n[{i}/{len(todo)}] case {t.case_id or t.trace_id}" + (f"  ({'; '.join(why)})" if why else "")
        )
        print(_readable("input", t.inputs, 1500))
        expected = (t.outcome or {}).get("expected")  # the case's spec, never the judge's verdict
        if expected not in (None, "", {}, []):
            print(_readable("expected", expected, 1500))
        print(_readable("output", t.output, 4000, show=getattr(a, "show", None)))
        try:
            while (answer := ask("pass/fail/skip/quit? ").strip().lower()[:1]) not in ("p", "f", "s", "q"):
                pass
        except (EOFError, KeyboardInterrupt):  # end of input or Ctrl-C: the labels so far are kept
            print()
            answer = "q"
        if answer == "q":
            break
        if answer != "s":
            store.add(Label(t.case_id or t.trace_id, t.output, answer == "p", by=a.by or st.review_by,
                            sampled=how.get(t.trace_id, ("random", []))[0]))  # fmt: skip
            made += 1
    print(
        f"\n{made} labelled this session, {len(store.load())} in {store.path}. Next: `fiden judge calibrate`"
    )
    return 0


#: Output fields that may carry a verdict (an agent that grades itself, a harness that returns its judge's
#: result with the answer): hidden while labeling, which must be blind to the judge.
VERDICT_FIELDS = ("judge", "grade", "grading", "score", "scores", "verdict", "passed", "eval", "evaluation",
                  "feedback", "rationale")  # fmt: skip


def _readable(name: str, value, limit: int, show: str | None = None) -> str:
    """A run's input, expected behavior or output as a person reads it: decoded (no codec tags or escaped
    characters), one field per line, long text cut with how much was cut. For an output, `show` (comma-
    separated field names) picks the fields shown; without it, fields that may carry a verdict are hidden."""
    from fiden.text import clip
    from fiden.tracing.codec import plain

    value = plain(value)
    hidden: list[str] = []
    if isinstance(value, dict) and name == "output":
        keep = [f.strip() for f in show.split(",") if f.strip()] if show else None
        hidden = [k for k in value if (k not in keep if keep else k.lower() in VERDICT_FIELDS)]
        value = {k: v for k, v in value.items() if k not in hidden}
    if isinstance(value, dict) and value:
        lines = [f"{name}:" + (f" (hidden, may carry the verdict: {', '.join(hidden)}; --show picks fields)"
                               if hidden and not show else "")]  # fmt: skip
        for k, v in value.items():
            text = v if isinstance(v, str) else json.dumps(v, ensure_ascii=False, default=str)
            body = clip(text, limit, one_line=False, more=True)
            lines.append(f"  {k}: " + body.replace("\n", "\n    "))
        return "\n".join(lines)
    text = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False, default=str)
    return f"{name}: " + clip(text, limit, one_line=False, more=True).replace("\n", "\n  ")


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
        raise SystemExit("fiden judge: no labeled outputs match these traces; run `fiden judge label` first")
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
            raise SystemExit("fiden judge audit: no judge view: pass --view file.py:fn (a function trace -> the text "
                             "your judge is given), or a --project whose scorer is an fd.llm_judge or a DeepEval "
                             "metric")  # fmt: skip
        view = judge_view(judge)
    report = audit(traces, view, a.threshold)
    if not report.traces:
        raise SystemExit("fiden judge audit: no judged traces (traces with a pass/fail outcome) to audit")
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
        raise SystemExit("fiden judge: no reference votes yet: run `fiden judge reference` first")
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
        raise SystemExit("fiden judge: no label plan: run `fiden judge plan` first")
    traces = {t.trace_id: t for t in _judge_traces(a, st)}
    labels = LabelStore(_path(a.labels, st.labels, "labels file")).load()
    votes = load_votes(_judge_dir(st) / "reference.jsonl")
    report = agreement_report(plan, traces, labels, votes, load_attr(a.check, "check") if a.check else None)
    print(f"{report.labeled} of {report.planned} planned outputs labeled")
    if not report.labeled:
        raise SystemExit(
            "fiden judge agreement: nothing labeled yet: label the plan's outputs with `fiden judge label`"
        )
    for name, ag in report.graders.items():
        print(ag.render() if ag else f"{name}: no overlap with the labels")
    pr = report.human_pass_rate
    if pr:
        print(f"people would pass {pr[0]:.0%} of all outputs (95% CI {pr[1][0]:.0%}-{pr[1][1]:.0%})")
    return 0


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
            raise SystemExit(
                "fiden judge queue: no annotation queue yet: run `fiden judge queue` (or `fiden monitor`)"
            )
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
        raise SystemExit(
            f"fiden judge queue: {path} is a `fiden judge plan` with unlabeled outputs: label it first, or pass "
            "--force to replace it"
        )
    m = Monitor(st)
    stored = [t for t in m.stored() if observation(t) is not None] if not a.traces else [
        t for t in TraceStore(a.traces).load() if t.outcome.get("passed") is not None]  # fmt: skip
    if not stored:
        raise SystemExit(
            "fiden judge queue: no judged traces to queue: run `fiden monitor` first (or pass --traces)"
        )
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


def register(sub) -> None:
    judge = sub.add_parser("judge", help="check the LLM judge: against human labels, and what it is shown")
    jsub = judge.add_subparsers(dest="judge_cmd", required=True)
    p = jsub.add_parser("label", help="label a random sample of judged outputs, blind to the judge")
    p.add_argument("--traces", help="judged traces file (default: traces in fiden.toml)")
    p.add_argument("--labels", help="labels file (default: labels in fiden.toml): labels are added to it")
    p.add_argument("--queue", action="store_true",
                   help="label the annotation queue (fiden judge queue / fiden monitor) in its order instead")  # fmt: skip
    p.add_argument("-n", type=int, default=30, help="outputs to label (with --queue, 0 labels all of it)")
    p.add_argument("--seed", type=int, default=0, help="random seed for the sample")
    p.add_argument(
        "--by", help="who is labeling, recorded with each label (default: review_by in fiden.toml)"
    )
    p.add_argument("--show", metavar="FIELDS",
                   help="output fields to show, comma-separated (default: all but fields that may carry a verdict, "
                        "such as judge or grade)")  # fmt: skip
    p.add_argument("--component", metavar="NAME", help="judge one component's calls: its input and output")
    p.add_argument(
        "--call", type=int, default=0, help="with --component: which of its calls in a run (from 0)"
    )
    p.set_defaults(fn=cmd_judge_label)
    p = jsub.add_parser("calibrate", help="judge-vs-human agreement and a corrected pass rate")
    p.add_argument("--traces", help="judged traces file (default: traces in fiden.toml)")
    p.add_argument("--labels", help="labels file (default: labels in fiden.toml)")
    p.add_argument("--component", metavar="NAME", help="judge one component's calls: its input and output")
    p.add_argument(
        "--call", type=int, default=0, help="with --component: which of its calls in a run (from 0)"
    )
    p.set_defaults(fn=cmd_judge_calibrate)
    p = jsub.add_parser("audit", help="does the judge see what the agent saw? (no labels needed)")
    p.add_argument("--traces", help="judged traces file (default: traces in fiden.toml)")
    p.add_argument("--view", help="file.py:fn, a function trace -> the text your judge is given")
    p.add_argument(
        "--project",
        help="a Project whose scorer is a judge: an fd.llm_judge or a DeepEval metric (the default view)",
    )
    p.add_argument("--failed", action="store_true", help="only failed verdicts")
    p.add_argument("--limit", type=int, help="the last N traces")
    p.add_argument("--threshold", type=float, default=0.9, help="share of facts a view must carry")
    p.add_argument("--examples", type=int, default=5, help="missed facts to show per view")
    p.set_defaults(fn=cmd_judge_audit)
    p = jsub.add_parser("reference", help="grade every output with a reference judge, several times")
    p.add_argument("--traces", help="traces file to grade (default: traces in fiden.toml)")
    p.add_argument("--grader", help="file.py:fn, a function trace -> (passed, reason)")
    p.add_argument(
        "--project",
        help="a Project whose scorer is a judge: an fd.llm_judge or a DeepEval metric (the default grader)",
    )
    p.add_argument("--samples", type=int, default=2, help="votes per output")
    p.add_argument("--tiebreak", type=int, default=1, help="extra votes on a split")
    p.add_argument("--workers", type=int, default=4, help="outputs graded at once")
    p.add_argument("--limit", type=int, help="the last N traces")
    p.add_argument("--component", metavar="NAME", help="judge one component's calls: its input and output")
    p.add_argument(
        "--call", type=int, default=0, help="with --component: which of its calls in a run (from 0)"
    )
    p.set_defaults(fn=cmd_judge_reference)
    p = jsub.add_parser("plan", help="choose the few outputs worth labeling (stratified, weighted)")
    p.add_argument("--traces", help="judged traces file (default: traces in fiden.toml)")
    p.add_argument(
        "--labels",
        help="labels file (default: labels in fiden.toml): outputs already labeled are not planned again",
    )
    p.add_argument("-n", type=int, default=30, help="outputs to plan for labeling")
    p.add_argument(
        "--disputed-share",
        type=float,
        default=0.7,
        help="share of the plan drawn from outputs the graders disagree on (default 0.7)",
    )
    p.add_argument("--check", help="file.py:fn, a code check trace -> True/False/None")
    p.add_argument("--seed", type=int, default=0, help="random seed for the sample")
    p.add_argument("--component", metavar="NAME", help="judge one component's calls: its input and output")
    p.add_argument(
        "--call", type=int, default=0, help="with --component: which of its calls in a run (from 0)"
    )
    p.set_defaults(fn=cmd_judge_plan)
    p = jsub.add_parser("queue", help="the annotation queue: outputs to label, by judge uncertainty, "
                        "judge-human disagreement and new failure types (stratified)")  # fmt: skip
    p.add_argument("--traces", help="judged traces to queue from (default: the monitor's scored traces)")
    p.add_argument("--labels", help="labels file (default: labels in fiden.toml)")
    p.add_argument("-n", type=int, default=30, help="outputs to queue")
    p.add_argument("--random-share", type=float, default=0.2,
                   help="share drawn uniformly at random: their labels feed calibration (default 0.2)")  # fmt: skip
    p.add_argument("--seed", type=int, default=0, help="random seed for the sample")
    p.add_argument("--show", action="store_true", help="only show what is waiting")
    p.add_argument(
        "--force", action="store_true", help="replace a `fiden judge plan` that is not fully labeled"
    )
    p.set_defaults(fn=cmd_judge_queue)
    p = jsub.add_parser("agreement", help="each grader's agreement with people over all outputs")
    p.add_argument("--traces", help="judged traces file (default: traces in fiden.toml)")
    p.add_argument("--labels", help="labels file (default: labels in fiden.toml)")
    p.add_argument("--check", help="file.py:fn, the same code check as the plan")
    p.add_argument("--component", metavar="NAME", help="judge one component's calls: its input and output")
    p.add_argument(
        "--call", type=int, default=0, help="with --component: which of its calls in a run (from 0)"
    )
    p.set_defaults(fn=cmd_judge_agreement)
