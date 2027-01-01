"""`fiden start`: a first verdict on the traces a team already has, with no agent code.

It reads a bounded recent window of traces (a platform found from the environment, a local file, or
the bundled demo), keeps them in a local file, and reports four things fiden can tell from recorded
runs alone:

1. **Failure types**, with how often each occurs (`fiden.cluster`): read against the passing runs, so
   a pattern passing runs show as often is not called a cause.
2. **Judge trust**, without labels (`fiden.judge.audit`): failed verdicts that say support was
   missing although the facts they cite are in the agent's tool results, and, when the judge's input
   is known, how much of the agent's evidence the judge was shown.
3. **Power** (`fiden.evals.power`): the smallest improvement a gate on this many cases could certify,
   and how many cases it would take to certify a given one.
4. **Replay coverage** (`fiden.tracing.coverage`): how many tool calls are recorded whole enough for a
   gate to replay them.

Verdicts come from the traces' own scores (`--feedback NAME`, or the score most traces carry), else
from a judge model when one is given (`--judge SPEC`; verdicts are cached, so a rerun is offline),
else only crashes count as failures. Content stays local: the traces are read into a local file and
nothing is sent anywhere, except the prompts of a judge you name, through the `[privacy]` filter."""

from __future__ import annotations

import json
import os
import time
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

from fiden.evals.stats import wilson
from fiden.onboard import platforms as registry
from fiden.onboard.platforms import Platform, Window
from fiden.text import clip
from fiden.tracing.span import Trace
from fiden.tracing.store import TraceStore

DEMO = Path(__file__).with_name("demo") / "traces.jsonl"
GENERIC_CRITERIA = (
    "The reply does what the request asked, completely and correctly.",
    "Every specific fact in the reply (numbers, names, dates, settings, policies) is supported by the "
    "tool results in the run, or is common knowledge.",
    "The reply can be sent to the user as written.",
)


@dataclass
class Options:
    platform: str | None = None
    traces: str | None = None
    demo: bool = False
    since: float = 0.0
    until: float | None = None
    limit: int = 500
    max_rows: int | None = None
    rate: float | None = None
    feedback: str | None = None
    threshold: float = 0.5
    judge: Any = None  # a ChatModel (already behind the privacy filter), or None
    judge_sample: int = 50
    view: Callable[[Trace], str] | None = None  # the judge's input, when known
    view_name: str | None = None
    lift: float = 0.05
    workdir: Path = Path(".fiden")


class StartError(RuntimeError):
    pass


@dataclass
class Report:
    source: str
    platform: Platform | None
    traces: list[Trace]
    saved: Path
    verdicts: str  # where the pass/fail verdicts came from
    other_scores: list[str] = field(default_factory=list)
    clusters: list = field(default_factory=list)
    contradictions: dict = field(default_factory=dict)
    audit: Any = None  # fiden.judge.audit.AuditReport, when the judge's input is known
    audit_view: str | None = None
    # a judge graded some of the runs (fiden's, or one whose verdicts the traces carry): what the
    # judge-trust audit is about; without one there is nothing to audit
    judged: bool = False
    power: dict = field(default_factory=dict)
    coverage: Any = None
    model_calls: int = 0
    elapsed: float = 0.0
    also: list[str] = field(default_factory=list)  # other configured platforms

    @property
    def scored(self) -> list[Trace]:
        return [t for t in self.traces if t.passed is not None]

    @property
    def failed(self) -> list[Trace]:
        return [t for t in self.traces if t.passed is False]


# -- reading ----------------------------------------------------------------------------------------------


LOCAL_TRACES = ("traces/prod.jsonl", "traces.jsonl")  # where fd.configure and fiden collect are pointed


def local_traces(cwd: Path | None = None) -> Path | None:
    """The traces file this project records to, when it has one: `traces` in fiden.toml, else the
    usual places (`fd.configure("traces/prod.jsonl")`, `fiden collect --out traces.jsonl`)."""
    from fiden import settings as settings_mod

    cwd = cwd or Path.cwd()
    try:
        st = settings_mod.load(start=cwd)
    except Exception:  # a broken fiden.toml is fiden doctor's to report, not start's
        st = None
    named = [st.traces] if st is not None and st.path is not None and st.traces else []
    for path in [*named, *(cwd / p for p in LOCAL_TRACES)]:
        if Path(path).is_file() and Path(path).stat().st_size > 0:
            return Path(path)
    return None


def _load(opts: Options, say: Callable[[str], None]) -> tuple[str, list[Trace], Platform | None, list[str]]:
    if opts.demo:
        return "the bundled demo (a support agent's traces)", TraceStore(DEMO).load(), None, []
    if opts.traces:
        from fiden.plugins import SOURCES
        from fiden.tracing.sources import import_file

        path = Path(opts.traces)
        if not path.exists():
            raise StartError(f"no such file: {path}")
        try:
            fmt, traces = import_file(path, None, opts.feedback, opts.threshold)
        except ValueError as exc:
            raise StartError(f"{path}: {exc}") from None
        traces = sorted(traces, key=lambda t: t.start)[-opts.limit :]
        source = SOURCES.find(fmt)
        return f"{path} ({source.title if source else fmt})", traces, None, []
    if opts.platform:
        platform = registry.get(opts.platform)
        if platform is None:
            names = ", ".join(p.name for p in registry.platforms())
            raise StartError(
                f"unknown platform {opts.platform!r}: choose from {names}, or pass --traces FILE"
            )
        if not platform.configured():
            raise StartError(f"{platform.title} is not configured: set {', '.join(platform.missing())}\n  "
                             f"{platform.setup}")  # fmt: skip
        also: list[str] = []
    else:
        found = registry.detect()
        if not found and (local := local_traces()) is not None:
            say(f"  no trace platform is configured; reading the local traces in {local}")
            return _load(replace(opts, traces=str(local)), say)
        if not found:
            lines = [f"  {p.title}: {p.setup}" for p in registry.platforms() if p.recent]
            raise StartError(
                "no trace platform is configured. Set one of:\n" + "\n".join(lines)
                + "\nor run on a local file (fiden start --traces traces.jsonl), or try the demo (fiden start --demo)"
            )  # fmt: skip
        platform, also = found[0], [p.name for p in found[1:]]
    if platform.recent is None:
        raise StartError(f"fiden cannot read {platform.title} traces yet")
    window = Window(opts.since, opts.until, opts.limit, opts.max_rows, opts.rate, progress=say)
    traces = platform.recent(window)
    where = platform.where(os.environ) if platform.where is not None else platform.name
    return f"{platform.title} ({where})", traces, platform, also


# -- verdicts ---------------------------------------------------------------------------------------------


def score_names(traces: list[Trace]) -> Counter:
    """Numeric score names on the traces, by how many traces carry each."""
    return Counter(k for t in traces for k in (t.outcome.get("feedback") or {}))


def apply_feedback(traces: list[Trace], name: str, threshold: float) -> int:
    """Pass/fail from score `name` (below `threshold` fails), as `fiden import --feedback` does; a
    crash stays a failure. Returns how many traces it scored."""
    n = 0
    for t in traces:
        if t.error or t.outcome.get("unavailable"):
            continue
        s = (t.outcome.get("feedback") or {}).get(name)
        if isinstance(s, (int, float)):
            reason = (t.outcome.get("feedback_reasons") or {}).get(name)  # the evaluator's comment
            t.outcome.update(passed=s >= threshold, score=float(s), detail=reason or f"{name} = {s:g}")
            n += 1
    return n


def _pick_feedback(traces: list[Trace]) -> str | None:
    """The score most traces carry, if its values are on 0..1 (a threshold of 0.5 means something)."""
    for name, _ in score_names(traces).most_common():
        vals = [t.outcome["feedback"][name] for t in traces if name in (t.outcome.get("feedback") or {})]
        if vals and all(0.0 <= v <= 1.0 for v in vals):
            return name
    return None


class _Counting:
    """Counts the calls a judge makes, for the closing privacy line."""

    def __init__(self, inner):
        self.inner, self.calls = inner, 0

    def complete(self, messages, **kw):
        self.calls += 1
        from fiden.llm import complete

        return complete(self.inner, messages, **kw)


def _judge(traces: list[Trace], llm, n: int, workdir: Path, say: Callable[[str], None]):
    """Grade up to `n` unscored traces with fd.llm_judge on generic criteria (verdicts cached in the
    work dir). Returns the judge."""
    from fiden.judge.audit import trace_case
    from fiden.judge.scorer import JudgeError, LLMJudge
    from fiden.tracing.codec import plain

    judge = LLMJudge(llm, criteria=GENERIC_CRITERIA, policy=_behavior())
    judge.bind_workdir(workdir)
    todo = [t for t in traces if t.passed is None and not t.error and not t.outcome.get("unavailable")][-n:]
    for i, t in enumerate(todo, 1):
        try:
            sc = judge(trace_case(t), plain(t.output), t)
        except (JudgeError, RuntimeError, ValueError) as exc:  # a spent budget included
            say(f"  judge stopped after {i - 1}: {exc}")
            break
        t.outcome.update(passed=sc.passed, score=sc.value, detail=sc.detail, judge="fiden.start")
        if i % 10 == 0 or i == len(todo):
            say(f"  judged {i} of {len(todo)} ({judge.stats['cached']} from the cache)")
    return judge


def _behavior() -> str | None:
    from fiden import behavior

    return behavior.text()


def _view_of(judge) -> Callable[[Trace], str]:
    from fiden.judge.audit import judge_view

    return judge_view(judge)


class _NoModel:
    def complete(self, messages):  # pragma: no cover - only its prompt is ever read
        raise RuntimeError("the audit reads the judge's prompt; it never calls a model")


# -- the checks -------------------------------------------------------------------------------------------


def contradictions(traces: list[Trace]) -> dict:
    """Failed verdicts that say support was missing, although facts their reason cites are in the
    agent's tool results: the judge may not have been shown them. Needs no view and no labels."""
    from fiden.judge.audit import _MISSING, _text, facts

    failed = [t for t in traces if t.passed is False and not t.error]
    with_reason = [t for t in failed if str(t.outcome.get("detail") or "").strip()]
    missing, cited, examples = 0, 0, []
    for t in with_reason:
        detail = str(t.outcome.get("detail"))
        if not _MISSING.search(detail):
            continue
        missing += 1
        evidence = set().union(*(facts(_text(s.output)) for s in t.spans if s.kind == "tool")) or set()
        found = sorted(facts(detail) & evidence)
        if found:
            cited += 1
            if len(examples) < 3:
                examples.append(f"{t.trace_id}: cites {', '.join(found[:4])}, which the tool results hold")
    return {
        "failed": len(failed),
        "with_reason": len(with_reason),
        "says_missing": missing,
        "says_missing_but_present": cited,
        "examples": examples,
    }


def _groups(traces: list[Trace]) -> dict[str, list[Trace]]:
    out: dict[str, list[Trace]] = {}
    for t in traces:
        out.setdefault(str(t.meta.get("group") or t.case_id or t.trace_id), []).append(t)
    return out


def power(traces: list[Trace], lift: float) -> dict:
    """What a gate on these cases could certify: each case group (a conversation, a case run several
    times) is one paired unit, as in the gate."""
    from fiden.evals.gate import GatePolicy
    from fiden.evals.power import cases_needed, detectable_lift, needed_groups

    scored = [t for t in traces if t.passed is not None]
    groups = _groups(scored)
    n = len(groups)
    failing = sum(any(t.passed is False for t in g) for g in groups.values())
    test = max(n // 5, 0)  # the default split is 60/20/20
    # a change that fixes `lift` net, breaking one group for every three it fixes
    win, loss = 1.5 * lift, 0.5 * lift
    return {
        "groups": n,
        "failing": failing,
        "fail_share": failing / n if n else None,
        "needed_all": needed_groups(n, GatePolicy()) if n else None,
        "detectable_all": detectable_lift(n) if n else None,
        "test_groups": test,
        "detectable_test": detectable_lift(test) if test else None,
        "lift": lift,
        "cases_for_lift": cases_needed(win, loss),
        "cases_for_lift_clean": cases_needed(lift),
    }


# -- the run ----------------------------------------------------------------------------------------------


def run(opts: Options, say: Callable[[str], None] = lambda m: None) -> Report:
    from fiden.cluster import cluster_failures
    from fiden.judge.audit import audit
    from fiden.tracing.coverage import coverage

    t0 = time.time()
    say("[1/5] reading traces")
    source, traces, platform, also = _load(opts, say)
    if not traces:
        raise StartError(f"no traces in {source} (a longer --since, or another --traces file?)")
    opts.workdir.mkdir(parents=True, exist_ok=True)
    saved = opts.workdir / "start" / "traces.jsonl"
    saved.parent.mkdir(parents=True, exist_ok=True)
    saved.unlink(missing_ok=True)
    TraceStore(saved).save_all(traces)
    say(f"  {len(traces)} traces, saved locally to {saved}")

    say("[2/5] verdicts")
    names = score_names(traces)
    verdicts, judge = "", None
    counter = _Counting(opts.judge) if opts.judge is not None else None
    feedback = opts.feedback
    if feedback is None and not any(t.passed is not None and not t.error for t in traces):
        feedback = _pick_feedback(traces)
    if feedback is not None:
        if feedback not in names:
            raise StartError(f"no trace has a score named {feedback!r}; scores seen: "
                             f"{', '.join(n for n, _ in names.most_common(10)) or 'none'}")  # fmt: skip
        k = apply_feedback(traces, feedback, opts.threshold)
        verdicts = f"score {feedback!r} on {k} traces (below {opts.threshold:g} fails)"
    elif any(t.passed is not None and not t.error for t in traces):
        verdicts = "the verdicts recorded in the traces"
    if counter is not None and any(t.passed is None and not t.error for t in traces):
        judge = _judge(traces, counter, opts.judge_sample, opts.workdir, say)
        verdicts = (
            verdicts + "; " if verdicts else ""
        ) + f"fiden's judge on up to {opts.judge_sample} unscored traces"
    if not verdicts:
        verdicts = "none: only crashes count as failures"
    report = Report(source, platform, traces, saved, verdicts, also=also)
    report.other_scores = [n for n, _ in names.most_common(6) if n != feedback]

    say("[3/5] failure types")
    report.clusters = cluster_failures(traces, counter if counter is not None else None)

    say("[4/5] judge audit")
    report.contradictions = contradictions(traces)
    report.judged = (judge is not None or opts.view is not None or report.contradictions["with_reason"] > 0
                     or any(t.meta.get("verdict") in ("judged", "cached") or t.outcome.get("judge") for t in traces))  # fmt: skip
    view, view_name = opts.view, opts.view_name
    if view is None and judge is not None:
        view, view_name = _view_of(judge), "the judge this run used"
    elif view is None and any(t.meta.get("verdict") in ("judged", "cached") for t in traces):
        from fiden.judge.scorer import LLMJudge

        view = _view_of(LLMJudge(_NoModel(), criteria=GENERIC_CRITERIA, policy=""))
        view_name = "fd.llm_judge's default view, which judged these traces"
    if view is not None:
        rep = audit(traces, view)
        if rep.traces:
            report.audit, report.audit_view = rep, view_name

    say("[5/5] power and replay coverage")
    report.power = power(traces, opts.lift)
    report.coverage = coverage(traces)
    report.model_calls = counter.calls if counter is not None else 0
    report.elapsed = time.time() - t0
    return report


# -- the report -------------------------------------------------------------------------------------------


def _pct(x: float | None) -> str:
    return "n/a" if x is None else f"{x:.0%}"


def next_commands(r: Report) -> list[str]:
    cmds: list[str] = []
    saved = str(r.saved)
    if not r.scored:
        src = f"fiden start {r.platform.name}" if r.platform else f"fiden start --traces {saved}"
        cmds.append(f"{src} --feedback NAME     # pass/fail from one of the traces' scores"
                    if r.other_scores else f"{src} --judge SPEC     # grade a sample with a judge model")  # fmt: skip
    if r.failed:
        cmds.append(f"fiden tests draft --traces {saved} --failed --llm SPEC   # failures -> reviewed tests")
    if r.source.startswith("the bundled demo"):
        cmds.append("fiden verify --demo   # recheck an A/B: is a dashboard's +6 pts real?")
    elif r.platform is not None and r.platform.experiment is not None:
        ds = "DATASET/" if "<dataset>/" in r.platform.experiment_syntax else ""
        name = r.platform.name
        cmds.append(
            f"fiden verify {name}:{ds}BASELINE {name}:{ds}CANDIDATE   # recheck an A/B you already ran"
        )
    else:
        cmds.append(
            "fiden verify baseline.csv candidate.csv   # recheck an A/B you already ran (per-case scores)"
        )
    cmds.append("fiden init --auto --llm SPEC   # wire the agent up: then fiden gate certifies a change")
    return cmds[:3]


def _label(c) -> str:
    """A failure type's name: the judge's label, or for a mechanical group one real example of it."""
    label = c.label.removeprefix("labelled: ")
    for prefix in ("wrong: ", "crash: "):  # a masked pattern ("KeyError: <lit>") reads better as a real case
        if label.startswith(prefix) and c.example:
            label = prefix + c.example
    return clip(label, 110, words=True)


def render(r: Report) -> str:
    n, scored, failed = len(r.traces), len(r.scored), len(r.failed)
    lines = [f"fiden start: {n} traces from {r.source}"]
    if r.also:
        lines.append(f"  also configured: {', '.join(r.also)} (fiden start NAME reads one of them)")
    lo, hi = wilson(failed, scored)
    crashes = 0
    lines.append(f"  verdicts: {r.verdicts}")
    if scored:
        # a crashed run has no verdict but is a failure: say so, so that "146 traces" (the verdicts) and
        # "44 of 150" (the failures) add up
        crashed = sum(1 for t in r.traces if t.passed is False and t.error)
        why = (f": {failed - crashed} of the {scored - crashed} with a verdict, and the {crashed} that crashed"
               if crashed else "")  # fmt: skip
        lines.append(
            f"  {failed} of {scored} runs failed ({failed / scored:.0%}, 95% CI {lo:.0%}-{hi:.0%}){why}"
        )
    elif crashes := sum(1 for t in r.traces if t.error):  # no verdicts, but a crash is a failure
        lo, hi = wilson(crashes, n)
        lines.append(f"  {crashes} of {n} runs crashed ({crashes / n:.0%}, 95% CI {lo:.0%}-{hi:.0%})")
    if r.other_scores and not scored:
        lines.append(f"  scores on the traces: {', '.join(r.other_scores)} (--feedback NAME uses one)")

    lines.append("")
    lines.append("Failure types")
    if not r.clusters:
        lines.append("  no failures to group" if not failed else "  none found")
    runs = scored or n  # without verdicts, the failures are crashes, out of every run
    for c in r.clusters[:3]:
        share = f"{c.size / runs:.0%} of runs" if runs else f"{c.size} runs"
        lo, hi = wilson(c.size, runs) if runs else (0.0, 1.0)
        lines.append(
            f"  {c.size:3d} of {max(failed, crashes if not scored else 0, c.size)} failures ({share}, CI {lo:.0%}-{hi:.0%}): {_label(c)}"
        )
        if c.evidence:
            lines.append(f"       seen {c.evidence[0][:150]}")
    if len(r.clusters) > 3:
        more = len(r.clusters) - 3
        lines.append(f"  ... {more} more type{'s' if more != 1 else ''}: fiden clusters {r.saved}")

    lines.append("")
    lines.append("Judge trust (no labels needed)")
    c = r.contradictions
    if not r.judged:
        lines.append(f"  no judge graded these runs (verdicts: {r.verdicts}): nothing to audit")
    elif not c.get("failed"):
        lines.append("  no failed verdicts to audit")
    elif not c.get("with_reason"):
        lines.append(f"  the {c['failed']} failed verdicts carry no reasons: nothing to check them against")
    elif not c.get("says_missing"):
        lines.append(
            f"  none of the {c['with_reason']} failed verdicts with a reason says support was missing"
        )
    else:
        lines.append(f"  {c['says_missing']} of {c['with_reason']} failed verdicts say support was missing; "
                     f"{c['says_missing_but_present']} of them cite facts that are in the agent's tool results"
                     + (" (the judge may not have been shown them)" if c["says_missing_but_present"] else ""))  # fmt: skip
        lines += [f"    {e}" for e in c["examples"][:2]]
    if r.audit is not None:
        s = r.audit.summary()
        lines.append(f"  the judge's input ({r.audit_view}):")
        if s["evidence_shown_mean"] is not None:
            lines.append(f"    it sees {s['evidence_shown_mean']:.0%} of the facts in the tool results on average; "
                         f"{s['evidence_short']} of {s['judged']} views miss over 10% of them")  # fmt: skip
        if s["calls_dropped"]:
            lines.append(f"    {s['calls_dropped']} views leave tool calls out entirely")
        if s["failed"]:
            lines.append(
                f"    {s['failed_blind']} of {s['failed']} failed verdicts cite facts the judge was never shown"
            )
    elif r.judged:
        lines.append("  its input is unknown: --judge-view file.py:fn (trace -> the judge's text) audits it")

    p = r.power
    lines.append("")
    lines.append("Power: what a gate on cases like these could certify")
    if not p.get("groups"):
        lines.append("  no judged runs: nothing to size a gate from")
    else:
        need = p["needed_all"]
        lines.append(
            f"  {p['groups']} case groups, {p['failing']} with a failing run ({_pct(p['fail_share'])})"
        )
        if p["detectable_all"] is not None:
            lines.append(f"  as one test set: a change must fix at least {need} of them; it could certify a fix of "
                         f"{p['detectable_all']:.1%} or more, breaking none (80% power)")  # fmt: skip
        if p["detectable_test"] is not None:
            lines.append(f"  at the default 60/20/20 split ({p['test_groups']} test groups): a fix of "
                         f"{p['detectable_test']:.1%} or more")  # fmt: skip
        elif p["groups"]:
            lines.append(
                f"  at the default 60/20/20 split ({p['test_groups']} test groups): too few to certify anything"
            )
        lift = p["lift"]
        if p["cases_for_lift"]:
            lines.append(f"  to certify +{lift * 100:.0f} pts: about {p['cases_for_lift']:,} test groups when the change "
                         f"also breaks 1 for every 3 it fixes; {p['cases_for_lift_clean']:,} if it breaks none")  # fmt: skip
        if p["fail_share"] is not None and p["fail_share"] < lift:
            lines.append(
                f"  only {p['fail_share']:.0%} fail: no gate on these cases can show +{lift * 100:.0f} pts"
            )

    cov = r.coverage
    lines.append("")
    lines.append("Replay coverage")
    lines.append(f"  {cov.summary()}")
    if cov.calls and cov.share is not None and cov.share < 0.9:
        for name, total, ok in cov.worst_tools():
            lines.append(f"    {name}: {ok} of {total} replayable")
        lines.append("  a gate needs 90% (GatePolicy.max_replay_miss_rate): record tool results whole "
                     "(fd.tool, or raise the exporter's size limit)")  # fmt: skip
    if cov.caps:
        lines.append(f"  {cov.truncated} results stop at exactly {cov.caps[0]:,} characters: a size cap")

    lines.append("")
    lines.append("Next")
    lines += [f"  {cmd}" for cmd in next_commands(r)]
    lines.append("")
    if r.model_calls:
        n = r.model_calls
        sent = f"Sent: {n} model call{'s' if n != 1 else ''} (judge, failure labels), through the [privacy] filter; nothing else"
    else:
        sent = "Sent: nothing; no model calls"
    lines.append(f"{sent}. Kept locally: {r.saved}. {r.elapsed:.1f}s.")
    return "\n".join(lines)


def to_dict(r: Report) -> dict:
    return {
        "source": r.source,
        "platform": r.platform.name if r.platform else None,
        "traces": len(r.traces),
        "scored": len(r.scored),
        "failed": len(r.failed),
        "verdicts": r.verdicts,
        "saved": str(r.saved),
        "clusters": [{**c.to_dict(), "traces": [t.trace_id for t in c.traces[:20]]} for c in r.clusters[:20]],
        "judged": r.judged,
        "contradictions": r.contradictions,
        "audit": {"view": r.audit_view, **r.audit.summary()} if r.audit is not None else None,
        "power": r.power,
        "coverage": r.coverage.to_dict() if r.coverage is not None else None,
        "next": next_commands(r),
        "model_calls": r.model_calls,
        "elapsed_s": round(r.elapsed, 3),
    }


def write(r: Report) -> Path:
    path = r.saved.with_name("report.json")
    path.write_text(json.dumps(to_dict(r), indent=1, default=str))
    return path
