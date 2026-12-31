"""`fiden improve`: optimize an agent system one component at a time, in the order blame gives.

Each step:

1. blame the failing training runs of the current config (`fiden.blame`; a blame file given for the
   starting config is reused, and the result cache makes repeated swap runs free);
2. rank the components by blame share × fixability: the share of failing runs that swapping the
   component for a known-good one fixed, for components the search space can change
   (`Param(component=...)`); a component with nothing to tune can't be fixed by a search;
3. optimize the top one alone (`fiden optimize --component`): search and validation on its own
   recorded calls, the upstream replayed;
4. gate on that component's test calls plus the end-to-end test set as a guard, which must stay
   non-inferior;
5. ACCEPTED: adopt the change, measure the new config on train and val (its test runs are the
   guard's, already made), and blame again, since fixing one component moves the ranking. Otherwise
   the component is set aside for the current config and the next one is tried;
6. stop when no component is left to try, the agent-run budget (`max_runs`) is spent, the step cap
   is reached, the end-to-end test set has no look left, or the blame is too thin to rank on.

**Thin blame.** A ranking from fewer than `min_failing` failing train runs (default 10) is not trusted.
With 2 failing runs, a share is 0%, 50% or 100% and its interval spans most of the range, so the
"top" component is a coin flip; and the remaining headroom is so small that the component's test
calls have little power to certify a change. Falling back to graph order would spend a test-set look
on a component no evidence points at, so the loop stops (and refuses to start) and says so: record
more failing runs (new traffic, harder cases), or lower `--min-failing` knowingly. Each gate goes
through the one gate path (`fiden.actions.run_gate`), with its result cache, concurrency and early
stopping (`early_stop`).

**Test-set looks.** Every component gate judges one more candidate on the end-to-end test set (the
guard), and a test set judges a limited number of candidates before it must be refreshed
(`GatePolicy.max_test_uses`, counted in the gate ledger by fingerprint). The loop refuses to start
when the looks left can't cover its plan, one per step (`max_steps`), and says how many are left.

Everything is recorded in one experiment record (`history.jsonl`, kind "improve"; `improve.json` and
`report.md` in the output directory): each step's ranking, verdict, change and runs, the looks
before and after, and the system graph's fingerprint at every config."""

from __future__ import annotations

import dataclasses
import json
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from fiden import history
from fiden.blame import Blame, blame
from fiden.components import base_runs, component_params, component_project, seed_base
from fiden.evals.gate import GateLedger, GatePolicy, project_fingerprint
from fiden.graph import SystemGraph
from fiden.optimize.engine import BudgetTooSmall, Optimizer
from fiden.project import Project
from fiden.text import md_code, md_fence, md_text
from fiden.tracing.codec import plain
from fiden.tracing.span import Trace


class ImproveRefused(ValueError):
    """The loop would not start: too few test-set looks or agent runs for its plan."""


@dataclass
class Ranked:
    node: str
    rate: float
    ci: tuple[float, float]
    tried: int
    params: list[str]

    @property
    def score(self) -> float:
        return self.rate if self.params else 0.0

    def to_dict(self) -> dict:
        return {"node": self.node, "rate": round(self.rate, 4), "ci": [round(x, 4) for x in self.ci],
                "tried": self.tried, "params": self.params, "score": round(self.score, 4)}  # fmt: skip


def rank(project: Project, b: Blame, skip: set[str] | None = None) -> list[Ranked]:
    """Components by blame share × fixability, best first; those with no parameter to change, no fixed
    failure, or in `skip` are left out (ties: the narrower interval's lower end first)."""
    skip = skip or set()
    out = []
    for comp, r in b.rates().items():
        params = [p.name for p in component_params(project, comp)]
        if comp in skip or not params or r.fixed <= 0:
            continue
        out.append(Ranked(comp, r.rate, (r.ci_low, r.ci_high), r.tried, params))
    return sorted(out, key=lambda x: (-x.score, -x.ci[0], x.node))


def looks(project: Project, policy: GatePolicy | None = None) -> dict:
    """The end-to-end test set's looks: candidates it has judged and how many it may still judge."""
    policy = policy or GatePolicy()
    fp = project_fingerprint(project, project.splits().test)
    used = GateLedger(project.workdir).uses(fp)
    limit = policy.max_test_uses
    return {
        "fingerprint": fp,
        "used": used,
        "limit": limit,
        "left": None if limit is None else max(0, limit - used),
    }


@dataclass
class Step:
    n: int
    node: str
    ranking: list[dict]
    verdict: str  # ACCEPTED | REJECTED | INCONCLUSIVE | INSUFFICIENT_EVIDENCE | STOPPED
    reason: str = ""
    change: dict = field(default_factory=dict)
    delta: float | None = None
    ci: list[float] | None = None
    guard: dict | None = None  # the end-to-end guard: delta and CI
    runs: int = 0  # agent runs made by this step (search, validation, gate; cached ones are free)
    gated: bool = False  # a gate judged a candidate: one look at the end-to-end test set
    at: float = field(default_factory=time.time)
    report: str | None = None

    def to_dict(self) -> dict:
        return dataclasses.asdict(self)


@dataclass
class ImproveResult:
    project: str
    base_config: dict
    config: dict
    steps: list[Step] = field(default_factory=list)
    stop: str = ""
    runs: dict = field(default_factory=dict)  # made by phase: blame, measure, optimize; and max_runs
    looks: dict = field(default_factory=dict)  # before / after
    graphs: list[dict] = field(default_factory=list)  # fingerprint per config: {"after_step", "fingerprint"}
    blames: list[dict] = field(default_factory=list)  # each blame's rates, in order
    plan: dict = field(default_factory=dict)

    @property
    def gates(self) -> int:
        return sum(s.gated for s in self.steps)

    @property
    def accepted(self) -> list[Step]:
        return [s for s in self.steps if s.verdict == "ACCEPTED"]

    @property
    def change(self) -> dict:
        return {k: v for k, v in self.config.items() if self.base_config.get(k) != v}

    def to_dict(self) -> dict:
        return {
            "project": self.project, "base_config": self.base_config, "config": self.config,
            "change": self.change, "steps": [s.to_dict() for s in self.steps], "stop": self.stop,
            "runs": self.runs, "looks": self.looks, "graphs": self.graphs, "blames": self.blames, "plan": self.plan,
        }  # fmt: skip

    def render(self) -> str:
        lines = [
            f"improve: {len(self.accepted)} of {len(self.steps)} component step(s) accepted; stopped: {self.stop}"
        ]
        for s in self.steps:
            d = f" Δ {s.delta:+.1%} [{s.ci[0]:+.1%}, {s.ci[1]:+.1%}]" if s.delta is not None and s.ci else ""
            g = (
                f"; end-to-end Δ {s.guard['delta']:+.1%}"
                if s.guard and s.guard.get("delta") is not None
                else ""
            )
            what = ", ".join(sorted(s.change)) or "no change"
            lines.append(f"  {s.n}. {s.node}: {s.verdict}{d}{g} ({what}; {s.runs} runs)"
                         + (f" - {s.reason}" if s.reason and s.verdict != "ACCEPTED" else ""))  # fmt: skip
        r = self.runs
        lines.append(f"  runs made: {r.get('total', 0)} (blame {r.get('blame', 0)}, measuring {r.get('measure', 0)}, "
                     f"optimizing {r.get('optimize', 0)})" + (f" of --max-runs {r['max_runs']}" if r.get("max_runs") else ""))  # fmt: skip
        lb, la = self.looks.get("before") or {}, self.looks.get("after") or {}
        if lb:
            lines.append(f"  test set {lb['fingerprint']}: {lb['used']} looks used before, {la.get('used', lb['used'])} after "
                         f"(limit {lb['limit']})")  # fmt: skip
        return "\n".join(lines)

    def markdown(self) -> str:
        """One report for one pull request: the accepted component changes, in the order they were made."""
        out = [f"# fiden improve: {self.project}", ""]
        acc = self.accepted
        out.append(f"{len(acc)} component change(s) accepted, of {len(self.steps)} tried, in the order blame ranked "
                   "them. Each was searched on its own component's cases with the upstream replayed, then gated on "
                   "that component's test calls with the end-to-end test set as a guard.")  # fmt: skip
        out.append("")
        out.append(f"Stopped: {self.stop}.")
        out.append("")
        out.append(
            "| step | component | verdict | component Δ (95% CI) | end-to-end Δ (95% CI) | changed | runs |"
        )
        out.append("|---|---|---|---|---|---|---|")
        for s in self.steps:
            d = f"{s.delta:+.1%} [{s.ci[0]:+.1%}, {s.ci[1]:+.1%}]" if s.delta is not None and s.ci else "–"
            g = s.guard or {}
            gd = (
                f"{g['delta']:+.1%} [{g['ci'][0]:+.1%}, {g['ci'][1]:+.1%}]"
                if g.get("delta") is not None
                else "–"
            )
            ch = ", ".join(md_code(k, 60) for k in sorted(s.change)) or "–"
            out.append(f"| {s.n} | {md_text(s.node, 60)} | {s.verdict} | {d} | {gd} | {ch} | {s.runs} |")
        for s in acc:
            out += ["", f"## Step {s.n}: {md_text(s.node, 80)}", ""]
            for k, v in sorted(s.change.items()):
                before = self.base_config.get(k)
                out += [
                    f"{md_code(k, 80, table=False)}:",
                    "",
                    *md_fence("\n".join(_diff(before, v)), "diff"),
                    "",
                ]
            if s.report:
                out.append(f"Full report: `{s.report}`")
        out += ["", "## Ranking at each step", ""]
        for s in self.steps:
            rows = ", ".join(
                f"{md_text(r['node'], 60)} {r['rate']:.0%} [{r['ci'][0]:.0%}, {r['ci'][1]:.0%}]"
                for r in s.ranking
            )
            out.append(f"- step {s.n}: {rows or '(none)'}")
        r, lb, la = self.runs, self.looks.get("before") or {}, self.looks.get("after") or {}
        out += ["", "## Cost and test-set use", "",
                f"- agent runs made: {r.get('total', 0)} (blame {r.get('blame', 0)}, measuring new configs "
                f"{r.get('measure', 0)}, component searches and gates {r.get('optimize', 0)})"]  # fmt: skip
        if lb:
            out.append(f"- end-to-end test set `{lb['fingerprint']}`: {lb['used']} of {lb['limit']} looks used before, "
                       f"{la.get('used', lb['used'])} after")  # fmt: skip
        if self.graphs:
            out.append(
                "- system graph: " + ", ".join(f"`{g['fingerprint']}` ({g['config']})" for g in self.graphs)
            )
        return "\n".join(out) + "\n"


def _diff(before: Any, after: Any) -> list[str]:
    import difflib

    a = before if isinstance(before, str) else json.dumps(before, indent=1, default=str)
    b = after if isinstance(after, str) else json.dumps(after, indent=1, default=str)
    lines = list(difflib.unified_diff(a.splitlines(), b.splitlines(), "before", "after", lineterm="", n=1))
    return lines[2:] if len(lines) > 2 else [f"- {a}", f"+ {b}"]


def _with_base(project: Project, config: dict) -> Project:
    p = dataclasses.replace(project, base_config=dict(config))
    p.workdir = project.workdir
    return p


def _train(project: Project, traces: list[Trace]) -> list[Trace]:
    ids = {c.id for c in project.splits().train}
    return [t for t in traces if t.case_id in ids]


class _Null:
    """A stand-in scorer for planning: building a component project to count its cases needs one."""

    scorer_version = "plan"

    def __call__(self, *a, **k):  # pragma: no cover - never scores
        raise RuntimeError("planning only")


MIN_FAILING = 10


def component_scorers(project: Project, judge, rubrics: dict | None = None,
                      log: Callable[[str], None] = print) -> Callable[[str], Any]:  # fmt: skip
    """component -> its judge, made once: the rubric in `rubrics[component]`, else the component's rubric
    file (drafted by `judge` the first time, then fixed: say so, so a person reviews it)."""
    from fiden.components import component_judge, load_rubric, rubric_file

    scorers: dict[str, Any] = {}

    def scorer_for(node: str):
        if node not in scorers:
            path = (rubrics or {}).get(node) or rubric_file(project, node)
            try:
                criteria, drafted = load_rubric(path, judge, project, node)
            except ValueError as exc:
                raise ValueError(f"{node}: {exc}") from None
            if drafted:
                log(
                    f"[fiden] drafted the {node} judge's rubric in {path}; review it (it is fixed from now on):"
                )
                for line in criteria:
                    log(f"[fiden]   - {line}")
            scorers[node] = component_judge(judge, node, criteria, policy=project.behavior)
        return scorers[node]

    return scorer_for


def tunable(project: Project) -> list[str]:
    """The components the search space can change (`Param(component=...)`): what `fiden improve` steps over."""
    return sorted({p.component for p in project.space.params if p.component})


def thin(failing: int, minimum: int) -> str | None:
    """Why a blame of `failing` failing runs is too thin to rank components on, or None."""
    if 0 < failing < minimum:
        return (f"the blame ranking is too thin: {failing} failing train run(s), fewer than the "
                f"{minimum} (--min-failing) it takes to rank components; each share's interval spans "
                "most of 0-100%, and a gate on that ranking would spend a test-set look on a guess")  # fmt: skip
    return None


@dataclass
class Improver:
    project: Project
    traces: list[Trace]  # the base config's runs on every split
    scorer_for: Callable[[str], Any]  # component -> scorer of its own output (a component judge)
    proposers_for: Callable[[], list]  # fresh proposers for each step
    max_runs: int | None = None
    max_steps: int | None = None  # component gates at most; default: the components ranked at the start
    rounds: int = 5
    max_candidates: int = 4
    calls: str = "each"
    blame_kw: dict = field(default_factory=dict)  # sources, stronger, fixtures, match, trials, control
    blame_runs: int | None = None  # swap runs per blame at most (within max_runs)
    policy: GatePolicy = field(default_factory=GatePolicy)
    preflight: str = "stop"  # a component whose test calls can't certify any change is not searched
    # fewer failing train runs than this and blame's shares say too little to spend a test-set look on
    min_failing: int = MIN_FAILING
    early_stop: str = "exact"  # how each step's gate may stop early (fiden.evals.sequential)
    design: str = "paired-v2"  # each step's gate design (fiden.evals.design): "paired-v2" or "paired-v1"
    paired: Any = None  # fiden.evals.design.PairedV2: paired-v2's settings ([gate] in fiden.toml)
    usage_wait: Any = None
    progress: bool = False
    out: str | Path | None = None
    log: Callable[[str], None] = print
    check_stop: Callable[[], None] | None = None  # called before each step; may raise to stop (fiden worker)
    made: dict = field(default_factory=lambda: {"blame": 0, "measure": 0, "optimize": 0})

    # -- budget ---------------------------------------------------------------------------------
    @property
    def spent(self) -> int:
        return sum(self.made.values())

    def left(self) -> int | None:
        return None if self.max_runs is None else max(0, self.max_runs - self.spent)

    # -- pieces ---------------------------------------------------------------------------------
    def _blame(self, project: Project, traces: list[Trace], dry_run: bool = False) -> Blame:
        cap = self.left()
        if self.blame_runs is not None:
            cap = self.blame_runs if cap is None else min(cap, self.blame_runs)
        b = blame(project, _train(project, traces), max_runs=cap, usage_wait=self.usage_wait,
                  progress=self.progress, dry_run=dry_run, **self.blame_kw)  # fmt: skip
        if not dry_run:
            self.made["blame"] += int(b.cost.get("made", 0))
        return b

    def _component(self, project: Project, node: str, traces: list[Trace], scorer) -> Project:
        return component_project(project, node, traces, scorer, calls=self.calls)

    def _optimizer(self, cp: Project, proposers: list) -> Optimizer:
        return Optimizer(
            cp,
            proposers,
            rounds=self.rounds,
            max_candidates=self.max_candidates,
            max_runs=self.left(),
            policy=self.policy,
            early_stop=self.early_stop,
            design=self.design,
            paired=self.paired,
            preflight=self.preflight,
            verbose=self.progress,
            progress=self.progress,
            usage_wait=self.usage_wait,
        )

    def _cached(self, opt: Optimizer, cp: Project, guards_only: bool = False) -> int:
        """The base config's runs of a component step already in the result cache: its own cases on
        every split (the recorded runs, once seeded) and the end-to-end guard's."""
        if opt.cache is None:
            return 0
        keys = [] if guards_only else [(cp.primary, part) for part in cp.splits() if part]
        keys += [(g, g.cases) for g in cp.guards]
        return sum(len(opt.cache.lookup(cp, suite, cp.base_config, cases)[0]) for suite, cases in keys)

    def _free_bound(self, opt: Optimizer, cp: Project) -> int:
        """At most how many of a step's base-config runs cost nothing: every component case's recorded
        run (seeded), and the cached end-to-end guard runs."""
        return len(cp.cases) * (cp.trials or 1) + self._cached(opt, cp, guards_only=True)

    def _measure(self, project: Project) -> list[Trace]:
        """The new base config's runs on every split (its test runs are the end-to-end guard's, from
        the result cache)."""
        opt = Optimizer(project, [], verbose=False, progress=self.progress, usage_wait=self.usage_wait)
        out: list[Trace] = []
        s = project.splits()
        for part in (s.train, s.val, s.test):
            before = opt.evaluations
            out += opt.run_suite(project.primary, project.base_config, part).traces
            self.made["measure"] += opt.evaluations - before
        return out

    def _graph(self, traces: list[Trace], b: Blame | None, label: str) -> dict:
        g = SystemGraph.from_traces(traces)
        if b is not None:
            g.attach_blame(b)
        return {"config": label, "fingerprint": g.fingerprint(), "runs": g.runs}

    # -- the plan ---------------------------------------------------------------------------------
    def plan(self, start_blame: Blame | None = None) -> dict:
        """What the loop would do, before any run: the ranking (from the given blame, else what a blame
        would cost), the first step's run estimate, the looks it needs and has. Makes no model call."""
        project = self.project
        traces, other = base_runs(project, self.traces)
        lk = looks(project, self.policy)
        out: dict[str, Any] = {"looks": lk, "runs_left_out": other, "max_runs": self.max_runs}
        if start_blame is not None:
            ranking = rank(project, start_blame)
            comps = list(start_blame.components)
            out["blame"] = {"source": "given", "failing": len(start_blame.failing)}
        else:
            dry = self._blame(project, traces, dry_run=True)
            comps = list(dry.components)
            out["blame"] = {"source": "to run", "failing": len(dry.failing), "cost": dry.cost}
            ranking = []
        out["ranking"] = [r.to_dict() for r in ranking]
        fixable = [c for c in comps if component_params(project, c)]
        out["fixable"] = fixable
        steps = self.max_steps if self.max_steps is not None else max(1, len(ranking) or len(fixable))
        out["steps"] = steps
        if ranking:
            try:
                cp = self._component(project, ranking[0].node, traces, _Null())
                est = Optimizer(
                    cp,
                    [],
                    rounds=self.rounds,
                    max_candidates=self.max_candidates,
                    cache=False,
                    design=self.design,
                    paired=self.paired,
                    early_stop=self.early_stop,
                ).estimate()
                out["first_step"] = {
                    "node": ranking[0].node,
                    "recorded": len(cp.cases) * (cp.trials or 1),
                    **est,
                }
            except ValueError as exc:
                out["first_step"] = {"node": ranking[0].node, "error": str(exc)}
        out["refusal"] = thin(out["blame"]["failing"], self.min_failing) or self._refusal(
            lk, steps, out.get("first_step")
        )
        return out

    def _refusal(self, lk: dict, steps: int, first: dict | None) -> str | None:
        if lk["left"] is not None and lk["left"] < steps:
            return (f"the end-to-end test set {lk['fingerprint']} has {lk['left']} look(s) left ({lk['used']} of "
                    f"{lk['limit']} used) and this plan may spend up to {steps}, one per component gate: "
                    f"pass --max-steps {lk['left']} or fewer, or add fresh test cases" if lk["left"] else
                    f"the end-to-end test set {lk['fingerprint']} has no look left ({lk['used']} of {lk['limit']} "
                    "used): add fresh test cases before gating anything on it")  # fmt: skip
        if first and "base" in first and self.max_runs is not None:
            need = first["base"] + first["gate"] - first["recorded"]
            if need > self.max_runs:
                return (f"--max-runs {self.max_runs} can't pay for the first step on {first['node']}: its base "
                        f"config and gate need up to {need} runs besides the recorded ones")  # fmt: skip
        return None

    # -- the loop ---------------------------------------------------------------------------------
    def run(self, start_blame: Blame | None = None) -> ImproveResult:
        project = self.project
        traces, other = base_runs(project, self.traces)
        if other:
            self.log(f"[fiden] {other} runs used another config than the base: left out")
        plan = self.plan(start_blame)
        if plan["refusal"]:
            raise ImproveRefused(plan["refusal"])
        steps_cap = plan["steps"]
        res = ImproveResult(project.name, dict(project.base_config), dict(project.base_config), plan=plan)
        res.looks["before"] = plan["looks"]
        current = project
        b = start_blame if start_blame is not None else self._blame(current, traces)
        res.blames.append({"after_step": 0, "failing": len(b.failing),
                           "rates": {k: [r.rate, r.ci_low, r.ci_high] for k, r in b.rates().items()}})  # fmt: skip
        res.graphs.append(self._graph(traces, b, "base"))
        tried: set[str] = set()
        while True:
            if self.check_stop is not None:
                self.check_stop()
            if res.gates >= steps_cap:
                res.stop = f"step cap reached ({steps_cap} gates)"
                break
            ranking = rank(current, b, tried)
            if not ranking:
                res.stop = "no component left to improve (each was tried, has no parameter, or no blame)"
                break
            lk = looks(current, self.policy)
            if lk["left"] is not None and lk["left"] < 1:
                res.stop = f"the end-to-end test set has no look left ({lk['used']} of {lk['limit']})"
                break
            node = ranking[0].node
            step = Step(len(res.steps) + 1, node, [r.to_dict() for r in ranking], "STOPPED")
            self.log(f"[fiden] step {step.n}: {node} (blame {ranking[0].rate:.0%}, "
                     f"CI {ranking[0].ci[0]:.0%}-{ranking[0].ci[1]:.0%}); ranking: "
                     + ", ".join(f"{r.node} {r.rate:.0%}" for r in ranking))  # fmt: skip
            try:
                cp = self._component(current, node, traces, self.scorer_for(node))
                opt = self._optimizer(cp, self.proposers_for())
                # the budget is runs made: the recorded runs seeded as the base side, and the base
                # config's end-to-end test runs already cached, are free (the optimizer counts them)
                opt.max_runs = None
                if self.left() is not None:
                    est = opt.estimate()
                    if est["base"] + est["gate"] > self.left() + self._free_bound(opt, cp):
                        raise BudgetTooSmall(
                            f"{self.left()} agent runs left; the {node} step needs up to {est['base'] + est['gate']} "
                            f"for its base config and gate, of which at most {self._free_bound(opt, cp)} are recorded or cached"
                        )
                seed_base(opt, cp, traces)
                free = self._cached(opt, cp)
                if self.left() is not None:
                    opt.max_runs = self.left() + free
                    opt.check_budget()
            except BudgetTooSmall as exc:
                res.stop = f"budget: {exc}"
                break
            except ValueError as exc:
                step.verdict, step.reason = "SKIPPED", str(exc)
                res.steps.append(step)
                tried.add(node)
                continue
            report = opt.run()
            step.runs = opt.evaluations
            self.made["optimize"] += opt.evaluations
            g = report.gate
            if self.out is not None:
                from fiden.ship import write_outputs

                step.report = str(
                    write_outputs(report, Path(self.out) / f"step-{step.n}-{node}", opt.gate_run)["report"]
                )
            if g is None:
                step.verdict, step.reason = "STOPPED", report.stopped or "no candidate reached the gate"
            else:
                step.verdict, step.gated = g.verdict, True
                step.delta, step.ci = g.primary.delta, [g.primary.ci_low, g.primary.ci_high]
                guard = g.guards.get("end-to-end")
                if guard is not None:
                    step.guard = {"delta": guard.delta, "ci": [guard.ci_low, guard.ci_high],
                                  "base": guard.baseline, "candidate": guard.candidate}  # fmt: skip
                step.reason = "; ".join(f"{c.name}: {c.detail}" for c in g.checks if not c.passed)
            step.change = {k: v for k, v in report.best_config.items() if current.base_config.get(k) != v}
            res.steps.append(step)
            self.log(f"[fiden] step {step.n}: {node} {step.verdict}"
                     + (f" ({step.reason})" if step.reason and step.verdict != "ACCEPTED" else ""))  # fmt: skip
            if step.verdict != "ACCEPTED":
                tried.add(node)
                if report.stopped and "budget" in report.stopped:
                    res.stop = f"budget: {report.stopped}"
                    break
                continue
            # adopt, measure, blame again
            current = _with_base(project, report.best_config)
            res.config = dict(current.base_config)
            tried = set()
            if res.gates >= steps_cap:
                res.stop = f"step cap reached ({steps_cap} gates)"
                break
            need = sum(len(x) for x in (current.splits().train, current.splits().val)) * current.trials
            if self.left() is not None and self.left() < need:
                res.stop = (f"budget: {self.left()} runs left, the new config needs up to {need} on train and val "
                            "before blame can rank again")  # fmt: skip
                break
            traces = [t for t in self._measure(current) if plain(t.meta.get("config")) == current.base_config]
            b = self._blame(current, traces)
            res.blames.append({"after_step": step.n, "failing": len(b.failing),
                               "rates": {k: [r.rate, r.ci_low, r.ci_high] for k, r in b.rates().items()}})  # fmt: skip
            res.graphs.append(self._graph(traces, b, f"after step {step.n}"))
            if why := thin(len(b.failing), self.min_failing):
                res.blames[-1]["thin"] = True
                res.stop = why
                break
            if not b.rates():
                res.stop = (
                    "blame found nothing left to fix"
                    if not b.failing
                    else "budget: no swap run could be made"
                )
                break
        res.looks["after"] = looks(project, self.policy)
        res.runs = {**self.made, "total": self.spent, "max_runs": self.max_runs}
        return res


def record(result: ImproveResult, workdir: str | Path) -> dict | None:
    """The single experiment record of an improve run, in the project's history."""
    return history.record(
        workdir, "improve", project=result.project, stop=result.stop,
        steps=[{k: s.to_dict()[k] for k in ("n", "node", "verdict", "delta", "ci", "guard", "change", "runs", "gated", "at")}
               for s in result.steps],
        change=result.change, runs=result.runs, looks=result.looks, graphs=result.graphs,
    )  # fmt: skip


def write(result: ImproveResult, out: str | Path) -> dict[str, Path]:
    from fiden.provenance import output_dir

    out = output_dir(out)
    paths = {"json": out / "improve.json", "report": out / "report.md", "config": out / "config.json"}
    paths["json"].write_text(json.dumps(result.to_dict(), indent=1, default=str))
    paths["report"].write_text(result.markdown())
    paths["config"].write_text(json.dumps(result.config, indent=2, default=str) + "\n")
    return paths
