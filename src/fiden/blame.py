"""Which component caused a failure: blame by counterfactual swap.

For each failing run and each component in it, fiden runs the case again with that one component
done right and everything else as it was, and checks whether the end result now passes. Swapping the
component's output fixed the run: the component is to blame for it. No single swap fixes it: the
blame is shared (two components each did part of the damage, or the failure is elsewhere).

A swap run holds everything before the component fixed (`Cassette.upstream`: replayed by name and
exact inputs, so the component sees exactly the inputs it saw in the failing run), puts a
known-good version of the component in its place, and runs everything after it live with the base
config, scored by the project's own scorer. Known-good versions, in order of preference:

1. **passing**: the component's outputs in a passing run of the same case, swapped in for its own
   (`Swap`: the k-th call from a given caller gets the k-th output recorded under that caller; see
   `Swap` for matching by key). Not used for the component that produces the run's answer (its last
   output *is* the answer, so swapping in a passing run's would only re-score that run);
2. **stronger**: the component run live under a stronger config (e.g. its model param set to a
   larger model) on the failing run's own inputs;
3. **fixture**: outputs a person gave for that case and component.

`rerun` (`control=True`) also re-runs each component live with the base config, upstream held: how
often a failure goes away by chance, the floor to read blame rates against.

Cost: one swap run per failing run, component and trial (`plan` says how many before anything
runs). Runs are kept in the project's result cache, one entry per swap, so a later blame with a
larger `max_runs` or more components makes only the new ones; `max_runs` caps the runs *made* (cached
ones are free). It picks whole failing runs, every component of each, so per-run results (shared
blame) stay complete, spreading the runs over case groups."""

from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from fiden.evals.cases import Case
from fiden.evals.runner import Progress, RunResult, evaluate
from fiden.evals.stats import cluster_share
from fiden.project import Project, Suite
from fiden.tracing.codec import plain
from fiden.tracing.recorder import Cassette, Swap, ancestors, component_spans
from fiden.tracing.span import Trace
from fiden.tracing.tree import mentions

SOURCES = ("passing", "stronger", "fixture")


@dataclass
class SwapRun:
    """One counterfactual run: a failing run re-run with one component swapped for a known-good one."""

    trace: str  # the failing run
    case: str | None
    group: str
    component: str
    source: str  # passing | stronger | fixture | rerun
    detail: str  # which passing run, which config
    fixed: float | None = None  # share of its trials that passed; None: not scored (or not run)
    runs: list[str] = field(default_factory=list)  # trace ids of the swap runs
    swapped: int = 0  # calls answered by the known-good outputs
    live: int = 0  # calls of the component that ran live (stronger config, rerun, or no counterpart)
    cached: bool = False


@dataclass
class Rate:
    component: str
    fixed: float  # failing runs the swap fixed (trial shares summed)
    tried: int  # failing runs with a scored swap
    rate: float
    ci_low: float
    ci_high: float
    sources: dict[str, int]


@dataclass
class Blame:
    components: list[str]
    failing: list[str]  # failing runs considered (trace ids)
    runs: list[SwapRun] = field(default_factory=list)
    skipped: dict[str, int] = field(default_factory=dict)  # reason -> (failing run, component) pairs
    cost: dict = field(default_factory=dict)

    def rates(self, source: str | None = None) -> dict[str, Rate]:
        """Per component: the share of failing runs that swapping it fixed, with a 95% interval that
        resamples case groups, never narrower than Wilson's on one observation per group (so 12 of 12 reads
        about 76-100%, not 100-100%). `source="rerun"` gives the chance floor (needs `control=True`)."""
        out = {}
        for comp in self.components:
            rows = [
                r
                for r in self.runs
                if r.component == comp
                and r.fixed is not None
                and (r.source == source if source else r.source != "rerun")
            ]
            if not rows:
                continue
            by_group: dict[str, list[float]] = defaultdict(list)
            for r in rows:
                by_group[r.group].append(r.fixed)
            mean, lo, hi = cluster_share(by_group)
            sources: dict[str, int] = defaultdict(int)
            for r in rows:
                sources[r.source] += 1
            out[comp] = Rate(comp, sum(r.fixed for r in rows), len(rows), mean, lo, hi, dict(sources))
        return out

    def by_trace(self) -> dict[str, dict[str, float | None]]:
        """failing run -> component -> share of the swap's trials that passed (None: not scored)."""
        out: dict[str, dict[str, float | None]] = defaultdict(dict)
        for r in self.runs:
            if r.source != "rerun":
                out[r.trace][r.component] = r.fixed
        return dict(out)

    def attribution(self) -> dict[str, Any]:
        """How the failing runs whose every swap was scored split: fixed by one component only, by
        several (any one of them was enough), or by none (shared blame: no single swap fixes it)."""
        only: dict[str, int] = defaultdict(int)
        several = shared = 0
        shared_runs: list[str] = []
        complete = 0
        for trace, comps in self.by_trace().items():
            if any(v is None for v in comps.values()):
                continue
            complete += 1
            fixers = [c for c, v in comps.items() if v >= 0.5]
            if len(fixers) == 1:
                only[fixers[0]] += 1
            elif fixers:
                several += 1
            else:
                shared += 1
                shared_runs.append(trace)
        return {
            "runs": complete,
            "only": dict(only),
            "several": several,
            "shared": shared,
            "shared_runs": shared_runs,
        }

    def render(self) -> str:
        n = len(self.failing)
        lines = [f"blame over {n} failing run{'s' * (n != 1)}, components: {', '.join(self.components)}"]
        rates, floor = self.rates(), self.rates("rerun")
        lines.append(
            f"  {'component':<16} {'fixed':>6} {'of':>4} {'rate':>6}  95% CI        known-good source"
        )
        for comp in self.components:
            r = rates.get(comp)
            if r is None:
                lines.append(f"  {comp:<16} {'-':>6} {'0':>4}  (no swap scored)")
                continue
            src = ", ".join(f"{k} {v}" for k, v in sorted(r.sources.items()))
            lines.append(
                f"  {comp:<16} {r.fixed:>6g} {r.tried:>4} {r.rate:>6.0%}  [{r.ci_low:.0%}, {r.ci_high:.0%}]"
                f"{'':<4} {src}"
            )
            if comp in floor:
                f = floor[comp]
                lines.append(
                    f"  {'':<16} re-run as is (chance): {f.rate:.0%} [{f.ci_low:.0%}, {f.ci_high:.0%}] of {f.tried}"
                )
        a = self.attribution()
        if a["runs"]:
            only = ", ".join(f"{c} {k}" for c, k in sorted(a["only"].items(), key=lambda x: -x[1])) or "none"
            lines.append(
                f"  of {a['runs']} runs with every swap scored: fixed by one component only: {only}; "
                f"by any of several: {a['several']}; by no single swap (shared blame): {a['shared']}"
            )
        for reason, k in sorted(self.skipped.items()):
            lines.append(f"  not tried ({k}): {reason}")
        c = self.cost
        if c:
            lines.append(
                f"  cost: {c.get('planned', 0)} swap runs planned, {c.get('made', 0)} made, "
                f"{c.get('cached', 0)} from the result cache"
                + (f", {c['over_budget']} left out by --max-runs" if c.get("over_budget") else "")
            )
        return "\n".join(lines)

    def to_dict(self) -> dict:
        return {
            "components": self.components,
            "failing": self.failing,
            "rates": {k: asdict(v) for k, v in self.rates().items()},
            "chance": {k: asdict(v) for k, v in self.rates("rerun").items()},
            "attribution": self.attribution(),
            "skipped": self.skipped,
            "cost": self.cost,
            "runs": [asdict(r) for r in self.runs],
        }

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=1, default=str))

    @classmethod
    def load(cls, path: str | Path) -> Blame:
        d = json.loads(Path(path).read_text())
        return cls(d["components"], d["failing"], [SwapRun(**r) for r in d.get("runs", [])],
                   d.get("skipped", {}), d.get("cost", {}))  # fmt: skip


# -- planning -------------------------------------------------------------------------------------------
def _failed(t: Trace) -> bool:
    from fiden.attribution import not_scored

    return not not_scored(t) and (bool(t.error) or t.passed is False)


def _norm(value: Any) -> str:
    value = plain(value)
    return " ".join(
        (value if isinstance(value, str) else json.dumps(value, sort_keys=True, default=str)).split()
    )


def answers(t: Trace, component: str) -> bool:
    """`component` gave the run its answer: its last output is the run's output and no other component
    ran after it. Swapping in a passing run's output would then only re-score that run."""
    spans = component_spans(t, component)
    if not spans or t.output is None or _norm(spans[-1].output) != _norm(t.output):
        return False
    last = spans[-1]
    inside = {last.span_id}
    for s in t.spans[t.spans.index(last) + 1 :]:
        if s.parent_id in inside:
            inside.add(s.span_id)
        elif not s.attrs.get("observed") and s.kind in ("agent", "component", "llm"):
            return False  # something ran after it, and could have changed the answer
    return True


def components_of(traces: list[Trace]) -> list[str]:
    """The components fiden recorded in these runs (agents, LLM calls, `@component`s), in the order
    they first ran, without the entry point (a call every other one runs inside)."""
    names: dict[str, None] = {}
    entry: set[str] = set()
    for t in traces:
        spans = [
            s for s in t.spans if not s.attrs.get("observed") and s.kind in ("agent", "component", "llm")
        ]
        for s in spans:
            names.setdefault(s.name, None)
        for s in spans:
            inside = [x for x in spans if x is not s and s.span_id in {a.span_id for a in ancestors(t, x)}]
            if s.parent_id is None and len(spans) > 1 and len(inside) == len(spans) - 1:
                entry.add(s.name)
    return [n for n in names if n not in entry]


@dataclass
class _Job:
    failing: Trace
    case: Case
    component: str
    source: str
    detail: str
    config: dict
    swap: Swap | None


def _case(project: Project, t: Trace) -> Case:
    known = {c.id: c for c in project.cases}.get(t.case_id or "")
    if known is not None:
        return known
    inputs = plain(t.inputs)
    return Case(t.case_id or f"trace-{t.trace_id}", inputs if isinstance(inputs, dict) else {"input": inputs},
                t.outcome.get("expected"))  # fmt: skip


def _order(t: Trace, group: str) -> str:
    return hashlib.sha256(f"{group}:{t.trace_id}".encode()).hexdigest()


def plan(
    project: Project,
    traces: list[Trace],
    components: list[str] | None = None,
    sources: tuple[str, ...] = SOURCES,
    stronger: dict[str, dict] | None = None,
    fixtures: dict[tuple[str, str], list] | None = None,
    match: str = "order",
    control: bool = False,
    classes: set[str] | None = None,
) -> tuple[list[_Job], list[str], list[str], dict[str, int]]:
    """(swap jobs, failing run ids, components, skipped reason -> count), before anything runs.
    Jobs come per failing run, all its components together, failing runs ordered so consecutive ones
    are from different case groups. `classes`: only failing runs of these error classes
    (`fiden.attribution`: tool, tool_args, model, harness, quality)."""
    bad = [s for s in sources if s not in SOURCES]
    if bad:
        raise ValueError(f"unknown known-good source(s) {bad}; choose from {', '.join(SOURCES)}")
    stronger, fixtures = stronger or {}, fixtures or {}
    failing = [t for t in traces if _failed(t)]
    if classes is not None:
        from fiden.attribution import of

        failing = [t for t in failing if (of(t, project.errors).cls or "quality") in classes]
    components = components or components_of(failing)
    passing: dict[str, list[Trace]] = defaultdict(list)
    for t in traces:
        if t.passed is True and not t.error and t.case_id:
            passing[t.case_id].append(t)
    cases = {t.trace_id: _case(project, t) for t in failing}
    # interleave case groups: the k-th run of every group before the (k+1)-th of any
    seen: dict[str, int] = defaultdict(int)
    ranked = []
    for t in sorted(failing, key=lambda t: _order(t, cases[t.trace_id].group)):
        g = cases[t.trace_id].group
        ranked.append((seen[g], _order(t, g), t))
        seen[g] += 1
    failing = [t for _, _, t in sorted(ranked, key=lambda x: (x[0], x[1]))]
    jobs: list[_Job] = []
    skipped: dict[str, int] = defaultdict(int)
    base = dict(project.base_config)
    for t in failing:
        case = cases[t.trace_id]
        for comp in components:
            if not component_spans(t, comp):
                if mentions(t, comp):  # it ran, but only a framework's or an import's spans show it
                    skipped[f"{comp} ran in the failing run but fiden did not record it by name "
                            f"(@fd.agent(name={comp!r})): it can't be swapped"] += 1  # fmt: skip
                else:
                    skipped[f"{comp} was not called in the failing run"] += 1
                continue
            job = None
            for src in sources:
                if src == "passing" and not answers(t, comp):
                    good = next(
                        (p for p in passing.get(t.case_id or "", []) if component_spans(p, comp)), None
                    )
                    if good is not None:
                        job = _Job(t, case, comp, "passing", f"passing run {good.trace_id}", base,
                                   Swap.from_trace(good, comp, match))  # fmt: skip
                elif src == "stronger" and comp in stronger:
                    patch = stronger[comp]
                    missing = sorted(set(patch) - set(base))
                    if missing:
                        raise ValueError(f"--stronger for {comp}: {missing} not in the base config")
                    detail = ", ".join(f"{k}={v}" for k, v in sorted(patch.items()))
                    job = _Job(t, case, comp, "stronger", detail, {**base, **patch}, None)
                elif src == "fixture":
                    outputs = fixtures.get((case.id, comp))
                    if outputs is not None:
                        job = _Job(t, case, comp, "fixture", f"{len(outputs)} fixture output(s)", base,
                                   Swap.of(outputs, match))  # fmt: skip
                if job is not None:
                    break
            if job is None:
                why = f"{comp}: no known-good version (no passing run, --stronger config or fixture for it)"
                if "passing" in sources and answers(t, comp) and comp not in stronger:
                    why = (
                        f"{comp}: its output is the answer, so a passing run's can't stand in "
                        "(give it a --stronger config or a fixture)"
                    )
                skipped[why] += 1
                continue
            jobs.append(job)
            if control:
                jobs.append(_Job(t, case, comp, "rerun", "base config, re-run as is", base, None))
    return jobs, [t.trace_id for t in failing], list(components), dict(skipped)


# -- running ----------------------------------------------------------------------------------------------
def _job_case(job: _Job) -> Case:
    swap = json.dumps(job.swap.outputs if job.swap else None, sort_keys=True, default=str)
    meta = {
        **job.case.meta,
        "group": job.case.group,
        "blame": {
            "trace": job.failing.trace_id,
            "component": job.component,
            "source": job.source,
            "detail": job.detail,
            "swap": hashlib.sha256(swap.encode()).hexdigest()[:16],
        },
    }
    meta.pop("split", None)
    return Case(f"{job.failing.trace_id}/{job.component}/{job.source}", dict(job.case.inputs),
                job.case.expected, list(job.case.tags), meta)  # fmt: skip


def _cassette(job: _Job) -> Cassette:
    cas = Cassette.upstream(job.failing, job.component, 0)
    return cas.with_swap(job.component, job.swap) if job.swap is not None else cas


def blame(
    project: Project,
    traces: list[Trace],
    components: list[str] | None = None,
    sources: tuple[str, ...] = SOURCES,
    stronger: dict[str, dict] | None = None,
    fixtures: dict[tuple[str, str], list] | None = None,
    match: str = "order",
    max_runs: int | None = None,
    trials: int = 1,
    control: bool = False,
    usage_wait=None,
    progress: bool = False,
    cache: bool = True,
    dry_run: bool = False,
    classes: set[str] | None = None,
) -> Blame:
    """Blame the failing runs in `traces` on their components (see the module doc). `stronger` maps
    a component to the config changes that make it stronger (`{"qa": {"qa_model": "sonnet"}}`);
    `fixtures` maps (case id, component) to known-good outputs. `dry_run` makes no run: the result
    has no swap runs, and its `cost` says what a real one would make and reuse. `classes` blames only
    the failing runs of those error classes (`fiden.attribution`)."""
    from fiden.optimize.engine import ResultCache

    jobs, failing, components, skipped = plan(
        project, traces, components, sources, stronger, fixtures, match, control, classes
    )
    store = ResultCache(project.workdir) if cache else None
    cases = {id(j): _job_case(j) for j in jobs}
    suites: dict[str, Suite] = {}

    def suite(job: _Job) -> Suite:
        name = f"blame:{job.component}:{job.source}"
        if name not in suites:
            suites[name] = Suite(name, [], project.scorer, None, {}, trials)
        return suites[name]

    done: dict[int, RunResult] = {}
    for j in jobs:
        hit = store.cached_result(project, suite(j), j.config, [cases[id(j)]], trials) if store else None
        if hit is not None:
            done[id(j)] = hit
    # whole failing runs, in plan order, while the runs to make fit max_runs
    todo: list[_Job] = []
    made_budget, over = 0, 0
    by_run: dict[str, list[_Job]] = defaultdict(list)
    for j in jobs:
        by_run[j.failing.trace_id].append(j)
    chosen: list[_Job] = []
    for tid in failing:
        group = by_run.get(tid, [])
        new = [j for j in group if id(j) not in done]
        if max_runs is not None and made_budget + len(new) * trials > max_runs:
            over += len(group)
            continue
        made_budget += len(new) * trials
        chosen += group
        todo += new
    if dry_run:
        cached = sum(len(done[id(j)].traces) for j in chosen if id(j) in done)
        cost = {"planned": len(jobs) * trials, "to_make": len(todo) * trials, "cached": cached,
                "over_budget": over * trials, "max_runs": max_runs}  # fmt: skip
        return Blame(
            components, failing, [], {**skipped, **({"over --max-runs": over} if over else {})}, cost
        )
    by_config: dict[str, list[_Job]] = defaultdict(list)
    for j in todo:
        by_config[json.dumps(j.config, sort_keys=True, default=str)].append(j)
    bar = (Progress("blame", len(todo) * trials, wait=usage_wait, workers=project.workers)
           if progress and todo else None)  # fmt: skip
    for group in by_config.values():
        cas = {cases[id(j)].id: _cassette(j) for j in group}
        result = evaluate(
            project.build, group[0].config, [cases[id(j)] for j in group], project.scorer, trials=trials,
            workers=project.workers, cassettes=cas, name=f"{project.name}:blame",
            on_trace=bar.tick if bar else None, wait=usage_wait,
        )  # fmt: skip
        by_case: dict[str, list[Trace]] = defaultdict(list)
        for t in result.traces:
            by_case[t.case_id].append(t)
        for j in group:
            res = RunResult(j.config, by_case.get(cases[id(j)].id, []))
            done[id(j)] = res
            if store is not None:
                store.store(store.keys(project, suite(j), j.config, [cases[id(j)]], trials), res.traces)
    if bar is not None:
        bar.done()
    runs = []
    fresh = {id(j) for j in todo}
    made = sum(len(done[id(j)].traces) for j in todo if id(j) in done)
    for j in chosen:
        res = done.get(id(j))
        traces_ = res.traces if res else []
        scored = res.scored if res else []
        spans = [s for t in traces_ for s in component_spans(t, j.component)]
        runs.append(SwapRun(
            j.failing.trace_id, j.failing.case_id, j.case.group, j.component, j.source, j.detail,
            sum(bool(t.passed) for t in scored) / len(scored) if scored else None,
            [t.trace_id for t in traces_],
            sum(s.replay == "swap" for s in spans), sum(s.replay != "swap" for s in spans),
            cached=id(j) not in fresh,
        ))  # fmt: skip
    if over:
        skipped["over --max-runs"] = over
    cost = {
        "planned": len(jobs) * trials,
        "made": made,
        "cached": sum(len(done[id(j)].traces) for j in chosen if id(j) not in fresh),
        "over_budget": over * trials,
        "max_runs": max_runs,
    }
    used = {r.trace for r in runs}
    return Blame(components, [t for t in failing if t in used], runs, skipped, cost)
