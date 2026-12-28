"""The operations behind `fiden eval`, `fiden gate` and `fiden power`, as functions that return data.

The command line prints what they return and the MCP server (`fiden mcp`) sends it as JSON, so an
agent calling a tool gets the same verdict, by the same procedure, as a person running the command:

- `run_gate`: the held-out gate for one candidate config, including the decisions made before the
  candidate runs (a changed test set fails at once; more runs than `max_runs` allows is INCONCLUSIVE
  with nothing run, results already cached being free; a split that could not accept any change is
  INSUFFICIENT_EVIDENCE without running the candidate). Writes the history record. `fiden gate`, the
  MCP server and `fd.assert_gate` all call it. With `head`, the candidate is a code change: its config
  runs on the head's own code (`fiden gate --base/--head`, see `fiden.certify`).
- `run_eval`: score a config on a split, optionally re-running failures, and sort failures into types.
- `power_check`: could a gate on this project accept anything? From an earlier gate's base results,
  else from cached base-config runs on train and validation, else from the split sizes alone. Never
  runs the agent.
- `optimize_estimate`: the most agent runs an optimization could take, and what a run costs, from
  cached runs. Never runs the agent or a model.

None of them print: progress lines, when asked for, go to stderr."""

from __future__ import annotations

import dataclasses
import json
from dataclasses import dataclass, field
from pathlib import Path

from fiden import history
from fiden.cluster import Cluster, cluster_failures, failure_rates
from fiden.evals.gate import (
    Check,
    GateLedger,
    GatePolicy,
    GateResult,
    changed_parts,
    fingerprint_parts,
    gate,
    project_fingerprint,
)
from fiden.evals.power import Power, best_case, needed_groups
from fiden.evals.runner import Progress, RunResult
from fiden.evals.runtime import EvalRuntime, config_text
from fiden.evals.scoring import check_scale, scale_of
from fiden.evals.sequential import MODES, EarlyStop, GroupSequential
from fiden.evals.timing import Timing
from fiden.limits import UsageWait
from fiden.optimize.engine import Optimizer
from fiden.project import Project, load_project
from fiden.tracing.span import Trace

VERDICT_EXIT = {"ACCEPTED": 0, "REJECTED": 1, "INCONCLUSIVE": 2, "INSUFFICIENT_EVIDENCE": 3}


def configured_project(settings, spec: str | None = None, fresh: bool = False) -> Project:
    """The project `spec` names, else the one fiden.toml names, with fiden.toml's work dir. `fresh`
    re-imports the project file, so a long-running process sees edited cases and configs."""
    named = spec or settings.project
    if not named:
        raise ValueError("no project: pass PROJECT (module:attr) or set `project` in fiden.toml")
    project = load_project(named, fresh=fresh)
    conc = getattr(settings, "concurrency", None) or {}
    if conc:  # fiden.toml's [concurrency]: agent runs at once, and model calls at once per provider
        from fiden import concurrency

        concurrency.configure(conc)
        if conc.get("runs"):
            project.workers = int(conc["runs"])
    if settings.path is not None and spec is None:
        project.workdir = str(settings.workdir)  # the project file says where the work dir is
        for scorer in [project.scorer, *(g.scorer for g in project.guards)]:
            bind = getattr(scorer, "bind_workdir", None)
            if bind is not None:
                bind(project.workdir)
    return project


def full_config(project: Project, changes: dict) -> dict:
    """A candidate given as only its changes, completed with the base config and checked against the
    search space (ValueError when it changes something undeclared or out of range)."""
    config = {**project.base_config, **changes}
    project.space.validate(config, project.base_config)
    return config


def change_of(project: Project, config: dict) -> dict:
    return {k: v for k, v in config.items() if project.base_config.get(k) != v}


def fingerprint_beside(candidate_file: str | Path) -> str | None:
    """The fingerprint in run.json next to a candidate from `fiden optimize --out`, if there is one:
    the test set that candidate was searched against."""
    run_file = Path(candidate_file).with_name("run.json")
    if not run_file.exists():
        return None
    return json.loads(run_file.read_text()).get("fingerprint")


def _sanity(traces) -> list[str]:
    from fiden.evals.sanity import scorer_warnings

    return scorer_warnings(traces)


# -- the gate -------------------------------------------------------------------------------------
def gate_runs(project: Project) -> int:
    """The agent runs a gate takes at most: base and candidate on every test case and guard case."""
    t = project.trials
    return 2 * t * len(project.splits().test) + 2 * sum(
        (g.trials or t) * len(g.cases) for g in project.guards
    )


@dataclass
class GateRun:
    verdict: str  # ACCEPTED, REJECTED, INCONCLUSIVE or INSUFFICIENT_EVIDENCE
    candidate: dict  # the full config judged
    change: dict  # what it changes from the base config
    fingerprint: str  # the test set, scorer and guards it was judged on
    expected_fingerprint: str | None = None
    result: GateResult | None = None  # None when the verdict was decided before the candidate ran
    power: Power | None = None
    checks: list[Check] = field(default_factory=list)
    not_run: int = 0  # candidate and guard runs skipped because the verdict was already decided
    runs: int = 0  # agent runs the gate made (cached ones excluded)
    cached: int = 0  # runs the gate read from the result cache
    warnings: list[str] = field(default_factory=list)
    record: dict | None = None  # the history record
    stopped: str | None = None  # "fingerprint", "budget" or "power": why nothing (more) was run
    headline: str | None = None  # why it stopped, short
    note: str | None = None  # what stopping means and what to do about it
    confidence: float = 0.95
    diff: dict | None = None  # a code change's base and head, files and detected changes (fiden.certify)
    base_run: RunResult | None = field(default=None, repr=False)
    candidate_run: RunResult | None = field(default=None, repr=False)
    guard_runs: dict = field(default_factory=dict, repr=False)  # guard name -> (base run, candidate run)
    early: EarlyStop | None = None  # how the candidate's test groups were run, and whether it stopped early
    timing: dict = field(
        default_factory=dict
    )  # per phase: wall time, runs made/reused, judge calls, concurrency

    @property
    def accepted(self) -> bool:
        return self.verdict == "ACCEPTED"

    @property
    def failed_checks(self) -> list[Check]:
        return [c for c in self.checks if not c.passed]

    @property
    def reasons(self) -> list[str]:
        """Why the candidate was not accepted: each failed check, then what stopping meant."""
        return [f"{c.name}: {c.detail}" for c in self.failed_checks] + ([self.note] if self.note else [])

    @property
    def line(self) -> str:
        """The verdict with the test change and its confidence interval, in one line (pytest's summary)."""
        r = self.result
        if r is None:
            return f"{self.verdict}: {self.headline or '; '.join(self.reasons)}"
        p = r.primary
        if p.n == 0:
            return f"{self.verdict}: no test case was scored on both sides"
        line = (
            f"{self.verdict}: test {p.baseline:.1%} -> {p.candidate:.1%}, Δ {p.delta:+.3f}, {self.confidence:.0%} "
            f"CI [{p.ci_low:+.3f}, {p.ci_high:+.3f}] over {p.n} case groups; {p.wins} better, {p.losses} worse"
        )
        if self.early is not None and self.early.stopped:
            line += f" (stopped early after {self.early.groups_run} of {self.early.total_groups} groups)"
        return line

    @property
    def exit_code(self) -> int:
        return VERDICT_EXIT[self.verdict]

    def payload(self) -> dict:
        """What `fiden gate --out` writes to gate.json."""
        if self.result is not None:
            return self.result.to_dict()
        out: dict = {"accepted": False, "verdict": self.verdict}
        if self.power is not None and self.verdict == "INSUFFICIENT_EVIDENCE":
            out["power"] = self.power.to_dict()
        else:
            out["checks"] = [c.__dict__ for c in self.checks]
        if self.stopped == "budget":
            out["reason"] = self.note
        return out

    def report(self) -> dict:
        """What `fiden gate --out` writes to gate.json: the payload, the one-line summary, and the code
        change when the candidate is one."""
        return {**self.payload(), "summary": self.summary(), **({"diff": self.diff} if self.diff else {})}

    def summary(self) -> str:
        if self.result is None and self.verdict == "INSUFFICIENT_EVIDENCE" and self.power is not None:
            return f"INSUFFICIENT_EVIDENCE: {self.power.summary()}; the candidate was not run"
        if self.result is None and self.headline and self.stopped == "budget":
            return f"{self.verdict}: {self.headline}"
        if self.result is None:
            failed = next((c for c in self.checks if not c.passed), None)
            return f"{self.verdict}: {failed.name}: {failed.detail}" if failed else self.verdict
        p = self.result.primary
        line = (
            f"{self.verdict}: test mean {p.baseline:.3f} -> {p.candidate:.3f} "
            f"(delta {p.delta:+.3f}, 95% CI {p.ci_low:+.3f} to {p.ci_high:+.3f}, {p.n} groups)"
        )
        failed = [c.name for c in self.result.checks if not c.passed]
        line += f"; failed: {', '.join(failed)}" if failed else ""
        return line + (f"; {self.result.reason}" if self.result.reason else "")

    def to_dict(self) -> dict:
        return {
            **self.payload(),
            "verdict": self.verdict,
            "change": self.change,
            "fingerprint": self.fingerprint,
            "expected_fingerprint": self.expected_fingerprint,
            "fingerprint_checked": self.expected_fingerprint is not None,
            "not_run": self.not_run,
            "runs": self.runs,
            "cached": self.cached,
            "warnings": self.warnings,
            "summary": self.summary(),
            **({"early_stop": self.early.to_dict()} if self.early is not None else {}),
            **({"timing": self.timing} if self.timing else {}),
            **({"diff": self.diff} if self.diff else {}),
        }


def planned_runs(opt: EvalRuntime, project: Project, suites: list[tuple]) -> int:
    """Agent runs the (suite, config, cases[, runtime]) would make: every distinct run (by its run
    key: a guard with other cases is other runs, whatever it is called), less those the result cache
    answers. A fourth item is the runtime whose project runs them (a code change's head)."""
    keys: set[str] = set()
    for suite, config, cases, *side in suites:
        rt = side[0] if side else opt
        trials = suite.trials or rt.project.trials
        keys |= set(rt._keying.keys(rt.project, rt.scoring_suite(suite), config, cases, trials).values())
    if opt.cache is None:
        return len(keys)
    return len(keys) - len(opt.cache.has_many(sorted(keys)))


def gate_need(
    opt: EvalRuntime,
    cand: EvalRuntime,
    candidate: dict,
    test: list,
    policy: GatePolicy,
    mode: str,
    seed: int,
    scale: tuple[float, float] = (0.0, 1.0),
) -> int:
    """Agent runs a gate would make at most, the result cache's runs not counted. With the base
    config's test runs all cached, the early stop is replayed on the candidate's cached runs (the
    order and the rule are deterministic): a gate run before needs no new run even when it stopped
    early, and one that stopped part-way needs at most the rest."""
    project, side = opt.project, cand.project
    side_guards = {g.name: g for g in side.guards}
    suites = [(project.primary, project.base_config, test)]
    suites += [s for g in project.guards for s in ((g, project.base_config, g.cases),
                                                   (side_guards[g.name], candidate, g.cases, cand))]  # fmt: skip
    need = planned_runs(opt, project, suites)
    trials = project.primary.trials or project.trials
    cache = opt.cache
    base = opt.cached(project.primary, project.base_config, test) if cache else None
    if mode == "off" or base is None or not test:
        return planned_runs(opt, project, [*suites, (side.primary, candidate, test, cand)])
    if side is project and config_text(candidate) == config_text(project.base_config):
        return need
    hits, _ = cache.lookup(side, cand.scoring_suite(side.primary), candidate, test, trials)
    seq = GroupSequential(base.scores(), {c.id: c.group for c in test}, policy, mode=mode,
                          batch=opt.race_chunk, seed=seed, scale=scale)  # fmt: skip
    seen: list = []
    for i, ids in enumerate(seq.batches()):
        jobs = [(c, k) for c in ids for k in range(trials)]
        if any(j not in hits for j in jobs):  # from here on nothing is known: every remaining run
            return need + sum((c, k) not in hits for b in seq.batches()[i:] for c in b for k in range(trials))
        seen += [hits[j] for j in jobs]
        if seq.look(RunResult(candidate, seen).scores()) is not None:
            if seq.state.decision == "reject":  # the guards would not run
                return planned_runs(opt, project, suites[:1])
            return need
    return need


def run_gate(
    project: Project,
    candidate: dict,
    *,
    expected_fingerprint: str | None = None,
    run_anyway: bool = False,
    policy: GatePolicy | None = None,
    trials: int | None = None,
    max_runs: int | None = None,
    usage_wait: UsageWait | None = None,
    progress: bool = False,
    run_id: str | None = None,
    early_stop: str = "exact",
    seed: int = 0,
    concurrency: int | None = None,
    runtime: EvalRuntime | None = None,
    optimizer: EvalRuntime | None = None,
    record: bool = True,
    head: Project | None = None,
) -> GateRun:
    """Judge `candidate` (the full config or only its changes) against the base config on the test
    cases and every guard suite, and write the history record (under `run_id`, if given). `trials`
    overrides the project's runs per case; `max_runs` caps the agent runs the gate may make (results
    already in the result cache are free): a gate that needs more runs nothing and is INCONCLUSIVE.

    The base config's runs come from the result cache whenever an earlier gate, eval or optimizer made
    them (same cases, trials, config, code, recordings and scorer). The candidate then runs a batch of
    test groups at a time, in a random order fixed by `seed`, and `early_stop` says when it may stop
    before the last group (`fiden.evals.sequential`): "exact" (default) only once the fixed gate's
    verdict is already certain, so the verdict is the fixed gate's; "sequential" also on the evidence
    so far, with a group-sequential sign test at the same alpha; "off" runs every group. However many
    batches it takes, a gate is at most one look at the test set; a gate whose candidate runs were
    all counted by an earlier look (an unchanged candidate re-gated from the cache) is none
    (`fiden.evals.evidence`). `concurrency` sets the agent runs in flight (default:
    `project.workers`). `runtime` runs the gate inside an optimization (its cache accounting and
    timing; `optimizer` is its earlier name), and `record=False` writes no history record.

    Scores are on the scale the scorer declares (`fiden.evals.scoring.declare`); without one, [0, 1]
    with a warning, and a score outside the scale raises ScaleError.

    `head` makes the candidate a code change: `project` is the base side as its commit has it, `head`
    the same project as the change has it (its build, guards and code; `candidate` completes and is
    checked against the head's config). The test set is the base's: a head whose test cases, scorer
    (with everything it imports) or guards differ is REJECTED before anything runs, whatever
    `run_anyway` says, and the head's outputs are scored by the base side's scorer."""
    if early_stop not in MODES:
        raise ValueError(f"early_stop is one of {MODES}, not {early_stop!r}")
    runtime = runtime or optimizer
    if trials:
        project = dataclasses.replace(project, trials=trials)
        head = dataclasses.replace(head, trials=trials) if head is not None else None
    if concurrency:
        project = dataclasses.replace(project, workers=concurrency)
        head = dataclasses.replace(head, workers=concurrency) if head is not None else None
    side = head or project  # whose code the candidate runs on
    candidate = full_config(side, candidate)
    policy = policy or GatePolicy()
    test = project.splits().test
    actual = project_fingerprint(project, test)
    change = change_of(project, candidate)
    code = {"code_change": {"base": project.code(), "head": head.code()}} if head else {}
    run = GateRun("REJECTED", candidate, change, actual, expected_fingerprint, confidence=policy.confidence)
    store = GateLedger(project.workdir)
    looks: dict[str, int] = {}

    def history_record(**kw) -> dict | None:
        if not record:
            return None
        if run.timing:
            kw["timing"] = run.timing
        rec = history.record(
            project.workdir, "gate", run_id=run_id, project=project.name, change=change, **code, **kw
        )
        if rec is not None:  # the evidence store keeps every gate, beside the runs and looks it used
            store.record_gate({**rec, "fingerprint": actual, "candidate": _candidate_name(candidate, head)},
                              actual, looks.get(actual))  # fmt: skip
        return rec

    head_fp = project_fingerprint(head, head.splits().test) if head is not None else actual
    if head_fp != actual:  # the change edits the tests that would judge it: never run, never overridden
        what = changed_parts(fingerprint_parts(project, test), fingerprint_parts(head, head.splits().test))
        run.checks = [
            Check("tests untouched", False, f"the change's test set is {head_fp}, the base's is {actual}"
                  + (f" (changed: {', '.join(what)})" if what else ""))
        ]  # fmt: skip
        run.not_run = gate_runs(project)
        run.stopped, run.headline = "fingerprint", "the change edits its own test set; no test case was run"
        run.note = ("the head changes the test cases, the scorer (or code it imports) or a guard suite, so "
                    "a verdict would be about tests the change chose. Land the test change on its own first, "
                    "then gate this change against it")  # fmt: skip
        run.record = history_record(verdict="REJECTED", checks=[c.__dict__ for c in run.checks])
        return run
    if head is not None and expected_fingerprint is None:
        run.expected_fingerprint = actual  # checked above: the head's tests are the base's
    if expected_fingerprint is not None and expected_fingerprint != actual and not run_anyway:
        # decided before any run: a gate on different tests can only fail "tests untouched"
        run.checks = [Check("tests untouched", False, f"fingerprint {actual} != {expected_fingerprint}")]
        run.not_run = gate_runs(project)
        run.stopped, run.headline = "fingerprint", "the tests changed; no test case was run"
        run.note = ("the test cases, scorer or a guard suite differ from the ones this candidate is judged "
                    "against; no test case was run")  # fmt: skip
        run.record = history_record(verdict="REJECTED", checks=[c.__dict__ for c in run.checks])
        return run
    scale, declared = scale_of(project.scorer)
    if not declared:
        run.warnings.append("the scorer declares no scale: the gate assumes scores in [0, 1] (declare it with "
                            "fiden.evals.scoring.declare(scorer, scale=(lo, hi)))")  # fmt: skip
    opt = runtime or EvalRuntime(project, progress=progress, usage_wait=usage_wait)
    cand_opt = opt
    if head is not None:  # the head's code runs the candidate, the base's scorer scores it
        cand_opt = EvalRuntime(head, progress=progress, usage_wait=usage_wait, race_chunk=opt.race_chunk,
                               scorers=project, reference=False)  # fmt: skip
        cand_opt.timing = opt.timing
    side_guards = {g.name: g for g in side.guards}  # the same suites (the fingerprints agree), head's code
    started = len(opt.timing.phases)
    if (
        max_runs is not None
        and (need := gate_need(opt, cand_opt, candidate, test, policy, early_stop, seed, scale)) > max_runs
    ):
        run.verdict, run.stopped, run.not_run = "INCONCLUSIVE", "budget", need
        run.headline = f"the gate needs {need} agent runs and max_runs is {max_runs}; nothing was run"
        run.note = (f"{run.headline}. Results already in the result cache are free: allow more runs "
                    "(max_runs, --fiden-max-runs), or run the gate once without a cap")  # fmt: skip
        run.record = history_record(verdict="INCONCLUSIVE", reason=run.note)
        return run

    def finish_timing() -> None:
        phases = list(opt.timing.phases.values())[started:]
        run.timing = Timing({p.name: p for p in phases}).to_dict()
        total = run.timing["total"]
        run.runs, run.cached = total["runs_made"], total["runs_reused"]

    groups = {c.id: c.group for c in test}
    with opt.timing.phase("gate: base"):
        base_run = opt.run_suite(project.primary, project.base_config, test, "gate:base")
    check_scale(base_run.traces, scale, "the base config's test runs")
    run.base_run = base_run
    run.power = best_case(base_run.scores(), groups, policy, top=scale[1])
    complete = {c.id for c in test} <= set(base_run.scores())
    if complete:  # the base config's own test results: what `fiden optimize` checks before searching
        store.save_base(actual, project.base_config, base_run.scores(), project.code())
    guard_runs = sum(len(g.cases) * (g.trials or project.trials) for g in project.guards)
    if run.power.possible is False and complete and not run_anyway:
        run.verdict, run.stopped = "INSUFFICIENT_EVIDENCE", "power"
        run.headline = f"{run.power.summary()}; the candidate was not run"
        run.note = ("on this test split no change could be accepted, so a verdict would say nothing about "
                    "the candidate: add test cases the base config fails")  # fmt: skip
        run.not_run = len(test) * project.trials + guard_runs
        finish_timing()
        run.record = history_record(verdict="INSUFFICIENT_EVIDENCE", power=run.power.to_dict())
        return run
    if run.power.possible is False:  # run anyway on a split that cannot decide: show every candidate run
        early_stop = "off"
    # every candidate run on a test set below counts toward one look at it, however many batches
    with cand_opt.looking("gate") as session, opt.timing.phase("gate: candidate"):
        cand_run, early = _candidate_runs(cand_opt, side, candidate, test, base_run, policy, early_stop, seed,
                                          complete, scale)  # fmt: skip
        run.candidate_run = cand_run
        guards = {}
        if early is not None and early.decision == "reject":
            # the verdict is decided: the rest of the test groups and the guards could not change it
            trials_ = project.trials
            run.not_run = len(test) * trials_ - len(cand_run.traces) + 2 * guard_runs
        elif project.guards:
            with opt.timing.phase("gate: guards"):
                guards = {
                    g.name: (opt.run_suite(g, project.base_config, name=f"gate:{g.name}"),
                             cand_opt.run_suite(side_guards[g.name], candidate, name=f"gate:{g.name}"), g.cases)
                    for g in project.guards
                }  # fmt: skip
            for g in project.guards:
                b, c, _ = guards[g.name]
                check_scale(b.traces + c.traces, scale_of(g.scorer)[0], f"guard suite {g.name}")
        looks.update(session)
    run.guard_runs = {k: (b, c) for k, (b, c, _) in guards.items()}
    # the looks at the test set (and at every guard that is a test set itself) so far, this one included
    uses = max([store.uses(actual), *(store.uses(g.ledger) for g in project.guards if g.ledger)])
    with opt.timing.phase("gate: statistics"):
        result = gate(base_run, cand_run, test, policy, guards=guards, test_uses=uses,
                      expected_fingerprint=run.expected_fingerprint, actual_fingerprint=head_fp, early=early,
                      trials=project.primary.trials or project.trials, scale=scale)  # fmt: skip
        if early is not None and early.decision == "reject" and project.guards:
            result.checks.append(
                Check("guards", True, "not run: the test checks had already decided the verdict")
            )
    run.result, run.verdict, run.checks, run.power = result, result.verdict, result.checks, result.power
    run.early = early
    finish_timing()
    result.timing = run.timing
    run.warnings += _sanity(base_run.traces + cand_run.traces)
    from fiden.graph import fingerprint_of

    run.record = history_record(
        graph={"base": fingerprint_of(base_run.traces), "candidate": fingerprint_of(cand_run.traces)},
        verdict=result.verdict,
        base_mean=result.primary.baseline,
        cand_mean=result.primary.candidate,
        delta=result.primary.delta,
        ci=[result.primary.ci_low, result.primary.ci_high],
        groups=result.primary.n,
        checks=[{"name": c.name, "passed": c.passed, "detail": c.detail} for c in result.checks],
        looks=dict(looks),
        **({"early_stop": early.to_dict()} if early is not None else {}),
    )
    return run


def _candidate_name(candidate: dict, head: Project | None) -> str:
    from fiden.evals.evidence import candidate_id

    return candidate_id(candidate, head.code() if head is not None else None)


def _candidate_runs(
    opt: EvalRuntime,
    project: Project,
    candidate: dict,
    test: list,
    base_run: RunResult,
    policy: GatePolicy,
    mode: str,
    seed: int,
    base_complete: bool,
    scale: tuple[float, float] = (0.0, 1.0),
) -> tuple[RunResult, EarlyStop | None]:
    """The candidate's test runs, a batch of groups at a time in the gate's random order, stopping
    when `mode` allows (see `run_gate`). Without the base config's every test score there is nothing
    to stop on: every group runs."""
    trials = project.primary.trials or project.trials
    bar = (
        Progress("gate:candidate", len(test) * trials, wait=opt.usage_wait) if opt.progress and test else None
    )
    if mode == "off" or not base_complete or not test:
        result = opt.run_suite(project.primary, candidate, test, "gate:candidate", progress=bar)
        if bar is not None:
            bar.done()
        return result, None
    seq = GroupSequential(base_run.scores(), {c.id: c.group for c in test}, policy, mode=mode,
                          batch=opt.race_chunk, seed=seed, scale=scale)  # fmt: skip
    by_id = {c.id: c for c in test}
    traces = []
    for ids in seq.batches():
        part = opt.run_suite(
            project.primary, candidate, [by_id[i] for i in ids], "gate:candidate", progress=bar
        )
        traces += part.traces
        so_far = RunResult(candidate, traces)
        unscored = any(t.outcome.get("unavailable") or t.outcome.get("scorer_error") for t in traces)
        if seq.look(so_far.scores(), unscored) is not None:
            break
    if bar is not None:
        bar.done()
    return RunResult(candidate, traces, partial=seq.state.stopped), seq.state


# -- evaluation -----------------------------------------------------------------------------------
@dataclass
class EvalRun:
    split: str
    config: dict
    result: RunResult  # the config on the split's cases
    traces: list[Trace]  # those, plus the re-runs of failing cases
    rates: dict[str, tuple[int, int]]  # case -> (failed runs, runs), when failures were re-run
    clusters: list[Cluster]
    runs: int = 0
    cached: int = 0
    record: dict | None = None
    looks: list[dict] = field(default_factory=list)  # looks at the test set this evaluation spent
    test_uses: int | None = None  # the test set's looks so far, when this evaluation spent one

    @property
    def passed(self) -> int:
        return sum(bool(t.passed) for t in self.result.scored)

    @property
    def n(self) -> int:
        return len(self.result.scored)

    @property
    def flaky(self) -> list[str]:
        return sorted(k for k, (f, r) in self.rates.items() if f / r < 0.5)

    @property
    def repeating(self) -> list[str]:
        return sorted(k for k, (f, r) in self.rates.items() if f / r >= 0.5)


def run_eval(
    project: Project,
    config: dict | None = None,
    split: str = "val",
    *,
    repeat_failures: int = 0,
    cache: bool = True,
    on_trace=None,
    usage_wait: UsageWait | None = None,
    progress: bool = False,
    run_id: str | None = None,
    allow_test: bool = False,
) -> EvalRun:
    """Score `config` (the base config when None; a dict of changes is completed with it) on a split
    (default: validation). With `repeat_failures`, each failing case runs that many more times, never
    from the cache, and failure types keep only the cases that fail at least half their runs.

    The test split ("test", or "all", which includes it) is the gate's: looking at it needs
    `allow_test`, and a candidate config's test runs spend one look at the test set, as a gate does
    (`EvalRun.looks`; the base config's never do)."""
    if split not in ("all", "train", "val", "test"):
        raise ValueError(f"split is one of all, train, val, test, not {split!r}")
    if split in ("all", "test") and not allow_test:
        raise HeldOutSplitError(
            f"split {split!r} includes the test split, which judges candidates at the gate: evaluating a "
            "candidate on it spends one of its looks. Use val (or train), or allow the test split explicitly"
        )
    config = full_config(project, config or {})
    cases = project.cases if split == "all" else project.splits()[split]
    rt = EvalRuntime(project, cache=cache, progress=progress, on_trace=on_trace, usage_wait=usage_wait)
    with rt.looking("eval"):
        result = rt.run_suite(project.primary, config, cases)
        traces = list(result.traces)
        rates: dict = {}
        if repeat_failures:
            failing = {t.case_id for t in result.traces if t.error or t.passed is False}
            again = [c for c in cases if c.id in failing]
            if again:  # never from the cache: the point is a fresh run
                suite = dataclasses.replace(project.primary, trials=repeat_failures)
                extra = rt._evaluate(suite, config, again, "repeat").traces
                rt.count_fresh(project.primary, config, extra)
                traces += extra
                rates = failure_rates(traces)
    clusters = cluster_failures(traces, min_fail_rate=0.5 if rates else None)
    run = EvalRun(split, config, result, traces, rates, clusters, rt.evaluations, rt.reused)
    run.looks = [x for x in rt.looks if x["new"]]
    fp = rt.test_set(project.primary)[0] if run.looks else None
    run.test_uses = rt.store.uses(fp) if fp else None
    run.record = history.record(
        project.workdir,
        "eval",
        run_id=run_id,
        project=project.name,
        split=split,
        n=run.n,
        passed=run.passed,
        mean=result.mean,
        unscored=result.unscored,
        config=config,
        failure_types=[
            {"label": c.label, "size": c.size, "cases": c.case_ids[:20], "fail_rate": c.fail_rate}
            for c in clusters[:30]
        ],
        repeat_failures=repeat_failures,
        flaky=run.flaky,
        **({"test_looks": [x["look"] for x in run.looks]} if run.looks else {}),
    )
    return run


class HeldOutSplitError(ValueError):
    """An evaluation would look at the test split without saying so."""


# -- before spending ------------------------------------------------------------------------------
@dataclass
class PowerCheck:
    power: Power
    source: str  # "earlier gate", "cached base runs" or "split sizes"
    test_groups: int
    total_groups: int
    splits: list[str]
    fingerprint: str
    note: str | None = None

    @property
    def can_decide(self) -> str:
        """no: no change could be accepted. unlikely: under a 5% chance that the test split has room.
        yes: the base config's own test results leave room for a good change. possible: the estimate
        leaves room. unknown: nothing has run yet (only the minimum number of improved groups is known)."""
        if self.power.possible is False:
            return "no"
        if self.power.possible is True:
            return "yes"
        if self.power.unlikely:
            return "unlikely"
        return "possible" if self.power.chance is not None else "unknown"

    @property
    def advice(self) -> str | None:
        if self.can_decide in ("no", "unlikely"):
            return self.power.advice(self.total_groups)
        if self.can_decide == "unknown":
            return "run the base config on train and validation (an eval) to estimate the chance"
        return None

    def summary(self) -> str:
        line = f"can the gate decide? {self.can_decide} ({self.source}): {self.power.summary()}"
        return line + (f"; {self.advice}" if self.advice else "")

    def to_dict(self) -> dict:
        return {
            "can_decide": self.can_decide,
            "source": self.source,
            "test_groups": self.test_groups,
            "total_groups": self.total_groups,
            "splits": self.splits,
            "fingerprint": self.fingerprint,
            "power": self.power.to_dict(),
            "advice": self.advice,
            "note": self.note,
            "summary": self.summary(),
        }


def power_check(project: Project, policy: GatePolicy | None = None) -> PowerCheck:
    """Could a gate on this project accept anything? Reads only what earlier runs left (the gate's
    saved base results, the result cache); runs nothing."""
    opt = Optimizer(project, [], policy=policy, verbose=False, progress=False)
    splits = project.splits()
    test = splits.test
    fp = project_fingerprint(project, test)
    groups = len({c.group for c in test})
    total = len({c.group for c in splits.train + splits.val + test})
    info = dict(test_groups=groups, total_groups=total, splits=splits.summary(), fingerprint=fp)
    known = opt.known_power(fp, test)
    if known is not None:
        return PowerCheck(known, "earlier gate", note=known.known_note, **info)
    train = opt.cached(project.primary, project.base_config, splits.train)
    val = opt.cached(project.primary, project.base_config, splits.val)
    if train is not None and val is not None:
        return PowerCheck(opt.estimated_power(train, val, splits), "cached base runs", **info)
    power = Power(groups, needed_groups(groups, opt.policy), min_delta=opt.policy.min_delta)
    return PowerCheck(power, "split sizes", **info)


def _per_run(traces: list[Trace], price: dict) -> dict:
    from fiden import monitor
    from fiden.evals.costs import run_metrics

    runs = [t for t in traces if not t.outcome.get("unavailable")]
    if not runs:
        return {}
    m = [run_metrics(t) for t in runs]
    out = {
        "from_runs": len(runs),
        "latency_s": sum(r["latency_s"] for r in m) / len(m),
        "llm_calls": sum(r["llm_calls"] for r in m) / len(m),
        "tokens": sum(r["tokens"] for r in m) / len(m),
        "usd": None,
    }
    costs = [c for t in runs if (c := monitor.cost(t)) is not None]
    if costs:
        out["usd"] = sum(costs) / len(costs)
    elif price and out["tokens"]:
        from fiden.evals.costs import span_tokens

        tok = [span_tokens(s) for t in runs for s in t.spans if s.kind == "llm"]
        i, o = sum(x for x, _ in tok) / len(runs), sum(y for _, y in tok) / len(runs)
        out["usd"] = (i * price.get("input", 0) + o * price.get("output", 0)) / 1e6
        out["usd_from"] = "[budget] price"
    return out


SEARCHING = ("gepa", "fewshot")  # proposers that run their own search on train, within max_runs
NEED_LLM = ("reflect", "gepa")


def optimize_estimate(
    project: Project,
    *,
    rounds: int = 3,
    max_candidates: int = 8,
    proposers: list[str] | None = None,
    max_runs: int | None = None,
    settings=None,
) -> dict:
    """The most agent runs `fiden optimize` could take with these settings, the budget that would cap
    it, and per-run cost from cached base-config runs. Runs nothing and calls no model."""
    proposers = proposers or ["sweep"]
    opt = Optimizer(project, [], rounds=rounds, max_candidates=max_candidates, verbose=False, progress=False)
    est = opt.estimate()
    splits = project.splits()
    cap = max_runs or (settings.budget_agent_runs if settings is not None else None)
    seen = [
        r
        for cases in (splits.train, splits.val)
        if (r := opt.cached(project.primary, project.base_config, cases))
    ]
    per_run = _per_run([t for r in seen for t in r.traces], settings.budget_price if settings else {})
    bound = est["max_total"] if cap is None else min(est["max_total"], cap)
    searching = [p for p in proposers if p in SEARCHING]
    out = {
        "agent_runs": {**est, "trials": project.trials},
        "max_runs": cap,
        "runs_at_most": None if searching and cap is None else bound,
        "searching_proposers": searching,
        "model_calls": {
            "proposers_needing_llm": [p for p in proposers if p in NEED_LLM],
            "llm_calls_cap": settings.budget_llm_calls if settings is not None else None,
            "llm_usd_cap": settings.budget_llm_usd if settings is not None else None,
        },
        "per_run": per_run or None,
        "agent_usd_at_most": per_run["usd"] * bound
        if per_run and per_run.get("usd") is not None and bound
        else None,
        "power": power_check(project, opt.policy).to_dict(),
    }
    if cap is not None and est["base"] + est["gate"] > cap:
        out["too_small"] = (
            f"max_runs={cap} is below what the base config ({est['base']}) and the gate ({est['gate']}) need"
        )
    return out
