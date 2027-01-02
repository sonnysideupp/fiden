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
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from fiden import history
from fiden.attribution import breakdown, history_errors, not_scored
from fiden.cluster import Cluster, cluster_failures, failure_rates
from fiden.evals import exclusion
from fiden.evals.cases import Case
from fiden.evals.continuation import (
    GateLooks,
    Look,
    ancestors,
    earlier_gate,
    evidence_digest,
    fixed_size,
    gate_id,
    gate_looks,
    record_continuation,
)
from fiden.evals.design import V1_RECORD, PairedV2, check_design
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
from fiden.evals.identity import Candidate
from fiden.evals.power import Power, best_case, needed_groups
from fiden.evals.runner import Progress, RunResult
from fiden.evals.runtime import EvalRuntime, config_text
from fiden.evals.scoring import check_scale, scale_of
from fiden.evals.sequential import MODES, EarlyStop, GroupSequential
from fiden.evals.timing import Timing
from fiden.exit_codes import VERDICT_EXIT  # the verdicts exit 0 to 3; see fiden.exit_codes
from fiden.limits import UsageWait
from fiden.optimize.engine import Optimizer
from fiden.project import Project, load_project
from fiden.tracing.span import Trace


class WorkdirConflict(ValueError):
    """fiden.toml and the project name different work dirs: fiden will not pick one."""


def _same_project(settings, spec: str) -> bool:
    """Whether `spec` (from the command line) names fiden.toml's own project."""
    if not settings.project:
        return False
    target, sep, attr = spec.partition(":")
    if target.endswith(".py"):
        spec = str(Path(target).resolve()) + sep + attr
    return spec == settings.project


def _holds(workdir: Path) -> str:
    """What a work dir holds that fiden would lose track of, for the conflict message."""
    if (workdir / "cache" / "runs.sqlite").exists():
        return "holds a gate ledger and cached runs (cache/runs.sqlite)"
    return "holds files" if workdir.exists() and any(workdir.iterdir()) else "is empty or absent"


def workdir_of(settings, project: Project, spec: str | None = None) -> Path | None:
    """The one work dir of `project` run under `settings` (None: the project's own, untouched).

    With a fiden.toml, its work dir (its `workdir`, default `.fiden` beside it) is the work dir: the
    gate's ledger, the result cache, the sandbox, monitoring and the sealed gate's state all live
    there, and commands that never load the project (`fiden monitor`, `fiden issues`) read it too. A
    project that names a different one (`Project(workdir=...)`) is refused with `WorkdirConflict`,
    never silently switched: one of them holds the ledger, and reading or purging the other would
    count looks from nothing or delete the wrong runs. A project named on the command line that is not
    fiden.toml's keeps its own work dir; so does any project when there is no fiden.toml."""
    if settings.path is None or (spec is not None and not _same_project(settings, spec)):
        return None
    toml_dir = Path(settings.workdir).resolve()
    own = str(project.workdir)
    if own == Project.__dataclass_fields__["workdir"].default:  # the project names none
        return toml_dir
    root = Path(settings.root)
    if toml_dir in {Path(own).resolve(), (root / own).resolve()}:
        return toml_dir
    theirs = (root / own).resolve() if not Path(own).is_absolute() else Path(own).resolve()
    said = "sets" if getattr(settings, "workdir_set", True) else "does not set workdir, so it defaults to"
    rel = os.path.relpath(theirs, root) if theirs.is_relative_to(root) else str(theirs)
    raise WorkdirConflict(
        f"fiden: two work dirs: {settings.path} {said} {toml_dir} ({_holds(toml_dir)}), but the project "
        f"{project.name} sets workdir = {own!r} ({theirs}: {rel} {_holds(theirs)}). fiden keeps the gate's "
        "ledger, cached runs and sealed state in one work dir and will not choose between them: make them "
        f'agree, e.g. `workdir = "{rel}"` in fiden.toml and no workdir in the project'
    )


def configured_project(settings, spec: str | None = None, fresh: bool = False) -> Project:
    """The project `spec` names, else the one fiden.toml names, with its one work dir (`workdir_of`:
    fiden.toml's; `WorkdirConflict` when the project names another). `fresh` re-imports the project
    file, so a long-running process sees edited cases and configs."""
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
    if project.errors is None and getattr(settings, "errors", None) is not None:
        project.errors = settings.errors  # [errors] in fiden.toml, unless the project sets its own
    workdir = workdir_of(settings, project, spec)
    if workdir is not None:
        project.workdir = str(workdir)
        for scorer in [project.scorer, *(g.scorer for g in project.guards)]:
            bind = getattr(scorer, "bind_workdir", None)
            if bind is not None:
                bind(project.workdir)
    seal(project, settings)
    return project


def seal(project: Project, settings) -> None:
    """A sealed project (fiden.toml's `[sealed]`, `fiden.sealed`): its test split becomes the sealed
    gate set's placeholders, and the cases retired from earlier gate sets join the repository's
    (validation only: they judged candidates, so they are never trained on)."""
    from fiden import sealed as sealed_mod
    from fiden.sealed.store import SealedError

    store = sealed_mod.for_settings(settings)  # a sealed root whose [sealed] was removed raises
    if store is None:
        return
    retired = sealed_mod.retired_file(settings)
    if retired.exists():
        from fiden.evals.cases import load_cases

        have = {c.id for c in project.cases}
        project.cases = [*project.cases, *(c for c in load_cases(retired) if c.id not in have)]
    try:
        sealed_mod.attach(project, store)
    except SealedError:  # the store is not on this machine: nothing can be gated here, the rest works
        project.sealed = sealed_mod.SealedView(store.id, None, [])
        project._splits = None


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
    test_cases: list = field(default_factory=list, repr=False)  # the test cases it was judged on
    base_values: dict = field(default_factory=dict)  # the base config's value of each key `change` sets
    timing: dict = field(
        default_factory=dict
    )  # per phase: wall time, runs made/reused, judge calls, concurrency
    # the gate's identity and looks (fiden.evals.continuation), what it judged, and its next step
    evidence: dict = field(default_factory=dict)
    # local models the change puts in the config (fiden.train.report.models_in), and what serving
    # each cost where the candidate ran it ("test", "guard: NAME" -> spec -> calls, tokens, seconds)
    models: list[dict] = field(default_factory=list)
    local_usage: dict = field(default_factory=dict)
    # the gate's design (fiden.evals.design): its name, every choice planned, and what it found
    design: dict = field(default_factory=dict)
    # the val check before it (fiden.evals.valcheck): set by the callers that make one (`fiden gate`, MCP)
    val_check: dict = field(default_factory=dict)

    @property
    def next_step(self) -> dict | None:
        """The single cheapest way to a verdict, for INSUFFICIENT_EVIDENCE and INCONCLUSIVE."""
        return self.evidence.get("next_step")

    @property
    def accepted(self) -> bool:
        return self.verdict == "ACCEPTED"

    @property
    def failed_checks(self) -> list[Check]:
        return [c for c in self.checks if not c.passed]

    @property
    def reasons(self) -> list[str]:
        """Why the candidate was not accepted: what shows it worse, each failed check, what stopping
        meant, and for a change shown neither better nor worse, what would settle it."""
        r = self.result
        harm = list(r.harm) if r is not None and self.verdict == "REJECTED" else []
        settle = (r.undecided if r is not None else None) or {}
        return (harm + [f"{c.name}: {c.detail}" for c in self.failed_checks] + ([self.note] if self.note else [])
                + list(settle.get("lines") or []))  # fmt: skip

    @property
    def line(self) -> str:
        """The verdict with the test change and its confidence interval, in one line (pytest's summary)."""
        r = self.result
        if r is None:
            return f"{self.verdict}: {self.headline or '; '.join(self.reasons)}"
        p = r.primary
        if p.n == 0:
            return f"{self.verdict}: no test case was scored on both sides"
        from fiden.compare.fmt import pvalue
        from fiden.compare.model import Perm

        perm = Perm.from_design(self.design)
        if perm is not None:  # paired-v2: the statistic the verdict was decided on
            stat = (f"{perm.level} bounds [{perm.low:+.3f}, {perm.high:+.3f}], permutation {pvalue(perm.shown_p)} "
                    f"(one-sided, {perm.side})")  # fmt: skip
        else:
            stat = f"{self.confidence:.0%} CI [{p.ci_low:+.3f}, {p.ci_high:+.3f}]"
        line = (
            f"{self.verdict}: test {p.baseline:.1%} -> {p.candidate:.1%}, Δ {p.delta:+.3f}, {stat} "
            f"over {p.n} case groups; {p.wins} better, {p.losses} worse"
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
        from fiden.evals.gate import finding_of

        out: dict = {"accepted": self.accepted, "verdict": self.verdict, "finding": finding_of(self.verdict)}
        if "carried" in self.evidence:  # an earlier look's ACCEPTED verdict: carried to this code, or why not
            out["carried"] = {**self.evidence["carried"], "why": self.note or ""}
        if self.verdict == "INCONCLUSIVE" or self.stopped == "alpha":  # decided before the candidate ran
            out["inconclusive"] = {"kind": self.stopped or "runs", "why": self.note or self.headline or ""}
        if self.power is not None and self.verdict == "INSUFFICIENT_EVIDENCE":
            out["power"] = self.power.to_dict()
        else:
            out["checks"] = [c.to_dict() for c in self.checks]
        if self.stopped == "budget":
            out["reason"] = self.note
        return out

    def report(self) -> dict:
        """What `fiden gate --out` writes to gate.json: the payload, the one-line summary, and the code
        change when the candidate is one."""
        return {**self.payload(), "summary": self.summary(), **({"diff": self.diff} if self.diff else {}),
                **({"evidence": self.evidence} if self.evidence else {}),
                **({"warnings": self.warnings} if self.warnings else {}),
                **({"next_step": self.next_step} if self.next_step else {}),
                **({"models": self.models, "local_usage": self.local_usage} if self.models else {}),
                **({"design": self.design} if self.design else {}),
                **({"val_check": self.val_check} if self.val_check else {})}  # fmt: skip

    def summary(self) -> str:
        if self.result is None and self.verdict == "INSUFFICIENT_EVIDENCE" and self.power is not None:
            return f"INSUFFICIENT_EVIDENCE: {self.power.summary()}; the candidate was not run"
        if self.result is None and self.headline and self.stopped in ("budget", "carried", "alpha"):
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
        so_far = exclusion.apply(base.traces, seen, [c.id for c in test], bottom=scale[0], trials=trials,
                                 ran={t.case_id for t in seen})  # fmt: skip
        if seq.look(so_far.candidate, bool(so_far.missing.get("candidate"))) is not None:
            if seq.state.decision == "reject":  # the guards would not run
                return planned_runs(opt, project, suites[:1])
            return need
    return need


def test_set_change(base: Project, head: Project, test: list | None = None) -> tuple[str, str | None]:
    """(the head's test-set fingerprint, what differs from the base's or None): the check a code
    change's gate refuses to run past (cases, scorer with the code it imports, guard suites, error
    rules). `test` is the base's test cases (default: its test split)."""
    test = list(test) if test is not None else base.splits().test
    actual = project_fingerprint(base, test)
    head_fp = project_fingerprint(head, head.splits().test)
    if head_fp == actual:
        return head_fp, None
    what = changed_parts(fingerprint_parts(base, test), fingerprint_parts(head, head.splits().test))
    return head_fp, (f"the change's test set is {head_fp}, the base's is {actual}"
                     + (f" (changed: {', '.join(what)})" if what else ""))  # fmt: skip


def _sandbox_state(project: Project) -> dict | None:
    """The project's sandbox's current fidelity, when its recordings are a sandbox (`fiden.sandbox`)."""
    state = getattr(project.cassettes, "fidelity_state", None)
    return state() if callable(state) else None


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
    head_runtime: EvalRuntime | None = None,
    test: list | None = None,
    test_version: str | None = None,
    continuation: dict | None = None,
    trust_unverified_model: bool = False,
    design: str = "paired-v2",
    paired: PairedV2 | None = None,
    effect: float | None = None,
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
    `run_anyway` says, and the head's outputs are scored by the base side's scorer. `head_runtime` is
    the runtime the head's runs are made in (an optimizer's, for a code candidate it searched with;
    default: a new one on `head`, scoring with `project`'s scorers).

    `test` judges on these cases instead of the test split: a test-set version (`test_version`,
    `fiden.evals.testsets`). Every gate records its look (`fiden.evals.continuation`); a candidate
    already judged on a test set this one grew from is not judged again as if for the first time
    (INCONCLUSIVE: continue that gate instead). `continuation` is set by `continue_gate`:
    {"gate": id, "looks": GateLooks, "target_effect": float | None}.

    A local model served at a URL can't have its training data checked: the "training data held out"
    check is UNVERIFIED and the gate can't be ACCEPTED (INCONCLUSIVE when nothing else fails).
    `trust_unverified_model` passes it as TRUSTED, recorded as trusted rather than verified.

    `design` "paired-v2" (the default; its settings in `paired`, default `PairedV2()`) plans each
    case's trials from stored runs, pools stored base runs behind a drift check (opt-in), interleaves
    the two arms' runs and decides with the stratified permutation, per-case and must-pass tests
    (`fiden.evals.design`); `early_stop` "sequential" then means its group-sequential looks, and any
    other mode runs every group. With `head`, the base arm runs in the base side's runtime and the
    candidate arm in the head's (`head_runtime`), interleaved run for run as one schedule, the plan
    made from the base side's stored runs only and every output scored by the base side's scorer.
    "paired-v1", fiden 0.1's default, runs the base config first (from the cache when it can) and the
    candidate a batch of groups at a time, as described above. A continuation uses paired-v1 (its
    e-process counts groups better and worse).

    `effect`: the gain (0..1 points) the candidate showed elsewhere (validation), for a gate that
    settles nothing to say how many groups would settle a gain that size (default: a continuation's
    target effect)."""
    if early_stop not in MODES:
        raise ValueError(f"early_stop is one of {MODES}, not {early_stop!r}")
    v2 = check_design(design) == "paired-v2" and continuation is None
    paired = (paired or PairedV2()) if v2 else None
    runtime = runtime or optimizer
    if trials:
        project = dataclasses.replace(project, trials=trials)
        head = dataclasses.replace(head, trials=trials) if head is not None else None
    if concurrency:
        project = dataclasses.replace(project, workers=concurrency)
        head = dataclasses.replace(head, workers=concurrency) if head is not None else None
    side = head or project  # whose code the candidate runs on
    # this command's own snapshot of the code, as EvalRuntime takes: files edited since the last count
    for proj in {id(project): project, id(side): side}.values():
        proj.__dict__.pop("_code_digest", None)
    candidate = full_config(side, candidate)
    policy = policy or GatePolicy()
    test = list(test) if test is not None else project.splits().test
    actual = project_fingerprint(project, test)
    change = change_of(project, candidate)
    code = {"code_change": {"base": project.code(), "head": head.code()}} if head else {}
    run = GateRun("REJECTED", candidate, change, actual, expected_fingerprint, confidence=policy.confidence)
    store = GateLedger(project.workdir)
    ledger_looks: dict[str, int] = {}  # test-set fingerprint -> the evidence store's look this gate spent
    run.test_cases = list(test)
    run.base_values = {k: project.base_config.get(k) for k in change}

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
                              actual, ledger_looks.get(actual))  # fmt: skip
        return rec

    if head is not None and test_version is not None:
        raise ValueError(
            "a code change (--base/--head) is judged on the base's own test split, not a version"
        )
    head_fp, edited = test_set_change(project, head, test) if head is not None else (actual, None)
    # who the candidate is and whose alpha budget this look spends (fiden.evals.identity): the change
    # from the base config and code, on this test set's generation (a test set as its cases change)
    generation = store.generation(actual, [c.id for c in test])
    who = Candidate(candidate, side.code(), project.base_config, project.code())
    gid = continuation["gate"] if continuation else gate_id(generation, who)
    run.evidence = {"gate": gid, "candidate": candidate, "fingerprint": actual, "test_version": test_version,
                    "groups": len({c.group for c in test}), "generation": generation,
                    "identity": who.id, "code": who.code}  # fmt: skip
    if edited is not None:  # the change edits the tests that would judge it: never run, never overridden
        run.checks = [Check("tests untouched", False, edited)]
        run.not_run = gate_runs(project)
        run.stopped, run.headline = "fingerprint", "the change edits its own test set; no test case was run"
        run.note = ("the head changes the test cases, the scorer (or code it imports) or a guard suite, so "
                    "a verdict would be about tests the change chose. Land the test change on its own first, "
                    "then gate this change against it")  # fmt: skip
        run.record = history_record(verdict="REJECTED", checks=[c.to_dict() for c in run.checks])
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
        run.record = history_record(verdict="REJECTED", checks=[c.to_dict() for c in run.checks])
        return run
    from fiden.train.report import held_out_check, local_usage, models_in

    run.models = models_in(change)
    # None when the change holds no local model; UNVERIFIED (never ACCEPTED) for a model fiden can't see
    trained = held_out_check(run.models, project, trust_unverified=trust_unverified_model)
    if trained is not None and not trained.passed and trained.status != "unverified":
        # decided before any run: a model trained on the cases that judge it can't be judged by them
        run.checks = [trained]
        run.not_run = gate_runs(project)
        run.stopped = "training data"
        run.headline = "the change's model was trained on validation or test cases; no test case was run"
        run.note = ("a model fine-tuned on the cases that judge it would be graded on its own training data. "
                    "Export its rows from the train split only (fiden train export) and train it again")  # fmt: skip
        run.record = history_record(verdict="REJECTED", checks=[c.to_dict() for c in run.checks])
        return run
    budget = continuation_looks(project.workdir, gid, policy.alpha)
    carry = None
    if continuation is None and head is None and budget.looks and not run_anyway:
        carry = _judge_carry(project, store, budget, who, actual)
        if carry is not None and carry.ok:  # an ACCEPTED verdict holds across a commit the runs never read
            return _carried_run(run, carry, budget, who, project, policy, history_record, store, candidate)
        if carry is not None:
            run.warnings.append(f"this candidate's earlier ACCEPTED verdict does not carry to this code: "
                                f"{_carry_why(carry)}; this is a fresh look, at the alpha it has left")  # fmt: skip
    if continuation is not None:
        # a continuation adds groups to the evidence the gate has; it never runs the earlier groups again.
        # On other code it would (the cache keys runs on the code): that is a new look, not a continuation
        codes = {(x.base_code, x.code) for x in budget.looks if x.code is not None and x.rule != "eval"}
        if codes and (who.base_code, who.code) not in codes:
            return _refuse_continuation(
                run, history_record, "the code changed since this gate's earlier looks"
            )
    if continuation is None:
        earlier = earlier_gate(project.workdir, ancestors(project.workdir, actual), gid)
        if earlier is not None:
            run.verdict, run.stopped = "INCONCLUSIVE", "lineage"
            run.headline = ("this candidate was already judged on a test set this one grew from; "
                            "a fresh look would not count the earlier one")  # fmt: skip
            run.note = (f"{run.headline}. Continue that gate instead (fiden gate --continue DIR, gate "
                        f"{earlier}): its looks share one alpha")  # fmt: skip
            run.evidence["earlier_gate"] = earlier
            run.record = history_record(verdict="INCONCLUSIVE", reason=run.note)
            return run
    scale, declared = scale_of(project.scorer)
    opt = runtime or EvalRuntime(project, progress=progress, usage_wait=usage_wait)
    cand_opt = opt
    if head is not None:  # the head's code runs the candidate, the base's scorer scores it
        cand_opt = head_runtime or EvalRuntime(head, progress=progress, usage_wait=usage_wait,
                                               race_chunk=opt.race_chunk, scorers=project, base_code=project.code())  # fmt: skip
        cand_opt.timing = opt.timing
    # The alpha this look is decided at: what the candidate's budget has left, or, when it reads only
    # runs an earlier look saw (a re-gate answered by the cache), the level that look was decided at
    level, reread = (budget.remaining, None) if budget.looks else (policy.alpha, None)
    if continuation is None and budget.looks:
        reread = _reread(opt, cand_opt, side, candidate, test, policy, budget, early_stop, seed, scale)
        if reread is not None:
            level = reread.level
    run.evidence["level"] = level
    left = level if continuation is None else budget.continuation_alpha
    if reread is None and budget.looks and left <= 1e-12 and not run_anyway:
        # earlier looks on fresh evidence spent the whole budget: no new look can accept the candidate
        run.verdict, run.stopped = "INSUFFICIENT_EVIDENCE", "alpha"
        run.not_run = gate_runs(project)
        run.headline = (f"this candidate's earlier looks on this test set spent all of its {policy.alpha:g} alpha; "
                        "the candidate was not run")  # fmt: skip
        what = "a fresh look" if continuation is None else "a continuation"
        run.note = (f"{run.headline}: {what} could not accept it at any evidence, so its runs would say "
                    "nothing. Judge it on a new test set, of cases not grown from this one, or read the earlier look again "
                    "(a re-gate on the same code reuses its runs and its verdict)")  # fmt: skip
        if carry is not None:  # it was ACCEPTED on other code: say what moved and what can be done
            from fiden.evals.carry import blocked_note

            run.headline = ("this candidate was ACCEPTED on earlier code, and that verdict does not carry to this "
                            "code; the candidate was not run")  # fmt: skip
            run.note = blocked_note(carry, policy.alpha)
            run.evidence["carried"] = carry.to_dict()
            run.warnings = [w for w in run.warnings if "does not carry" not in w]  # the note says it
        _record_look(run, project, policy, None, None, test, test_version, continuation)
        run.record = history_record(verdict="INSUFFICIENT_EVIDENCE", reason=run.note)
        return run
    look_policy = policy if continuation is not None else dataclasses.replace(policy, confidence=1 - level)
    side_guards = {g.name: g for g in side.guards}  # the same suites (the fingerprints agree), head's code
    started = len(opt.timing.phases)
    plan = _paired_plan(opt, project, test, paired, early_stop, scale) if paired is not None else None
    run.design = plan.to_dict() if plan is not None else dict(V1_RECORD)
    if max_runs is not None and (
        need := (_paired_need(opt, cand_opt, candidate, test, plan) if plan is not None
                 else gate_need(opt, cand_opt, candidate, test, look_policy, early_stop, seed, scale))
    ) > max_runs:  # fmt: skip
        run.verdict, run.stopped, run.not_run = "INCONCLUSIVE", "budget", need
        run.headline = f"the gate needs {need} agent runs and max_runs is {max_runs}; nothing was run"
        run.note = (f"{run.headline}. Results already in the result cache are free: allow more runs "
                    "(max_runs, --fiden-max-runs), or run the gate once without a cap")  # fmt: skip
        _record_look(run, project, policy, None, None, test, test_version, continuation)
        run.evidence["next_step"] = {"action": f"allow {need} agent runs", "kind": "budget", "amount": need,
                                     "runs": need, "command": "", "line": f"allow {need} agent runs (--max-runs "
                                     f"{need}; cached runs are free)"}  # fmt: skip
        run.record = history_record(verdict="INCONCLUSIVE", reason=run.note)
        return run

    def finish_timing() -> None:
        phases = list(opt.timing.phases.values())[started:]
        run.timing = Timing({p.name: p for p in phases}).to_dict()
        total = run.timing["total"]
        run.runs, run.cached = total["runs_made"], total["runs_reused"]

    groups = {c.id: c.group for c in test}
    guard_runs = sum(len(g.cases) * (g.trials or project.trials) for g in project.guards)
    if plan is not None:  # paired-v2: the base runs with the candidate, interleaved; power from stored runs
        base_run = None
        stored_means = plan.stored_means()
        run.power = best_case(stored_means, groups, look_policy, top=scale[1])
        complete = bool(test) and {c.id for c in test} <= set(stored_means)
    else:
        with opt.timing.phase("gate: base"):
            base_run = opt.run_suite(project.primary, project.base_config, test, "gate:base")
        check_scale(base_run.traces, scale, "the base config's test runs")
        run.base_run = base_run
        run.evidence["base_scores"] = dict(sorted(base_run.scores().items()))
        run.power = best_case(base_run.scores(), groups, look_policy, top=scale[1])
        complete = {c.id for c in test} <= set(base_run.scores())
        if complete:  # the base config's own test results: what `fiden optimize` checks before searching
            store.save_base(actual, project.base_config, base_run.scores(), project.code())
            # and the code it was gated on: the reference other code versions are candidates against
            store.set_reference(generation, project.base_config, project.code())
    if run.power.possible is False and complete and not run_anyway:
        run.verdict, run.stopped = "INSUFFICIENT_EVIDENCE", "power"
        run.headline = f"{run.power.summary()}; the candidate was not run"
        if level < policy.alpha - 1e-12 and continuation is None:
            run.headline = (f"this candidate has {level:.3g} of its {policy.alpha:g} alpha left on this test set "
                            f"(its earlier looks spent the rest): {run.headline}")  # fmt: skip
        run.note = ("on this test split no change could be accepted, so a verdict would say nothing about "
                    "the candidate: add test cases the base config fails")  # fmt: skip
        run.not_run = (plan.alloc.fresh_runs if plan is not None else len(test) * project.trials) + guard_runs
        finish_timing()
        looks = _record_look(run, project, policy, base_run, None, test, test_version, continuation, level=level,
                             code=who.code, base_code=who.base_code)  # fmt: skip
        run.evidence["next_step"] = _next_step(project, policy, base_run, test, looks, None, continuation)
        run.record = history_record(verdict="INSUFFICIENT_EVIDENCE", power=run.power.to_dict())
        return run
    if run.power.possible is False:  # run anyway on a split that cannot decide: show every candidate run
        early_stop = "off"
    paired_args = None
    # every candidate run on a test set below counts toward one look at it, however many batches
    with (
        cand_opt.looking("gate", tests={actual: test}) as session,
        opt.timing.phase("gate: base and candidate, interleaved" if plan is not None else "gate: candidate"),
    ):
        if plan is not None:
            base_run, cand_run, early, paired_args = _paired_runs(opt, cand_opt, project, candidate, test, plan,
                                                                  look_policy, early_stop == "sequential", scale)  # fmt: skip
            check_scale(base_run.traces, scale, "the base config's test runs")
            run.base_run = base_run
            run.evidence["base_scores"] = dict(sorted(base_run.scores().items()))
            run.design = paired_args["plan"]
            if {c.id for c in test} <= set(base_run.scores()):
                store.save_base(actual, project.base_config, base_run.scores(), project.code())
                store.set_reference(generation, project.base_config, project.code())
        else:
            cand_run, early = _candidate_runs(cand_opt, side, candidate, test, base_run, look_policy, early_stop,
                                              seed, complete, scale)  # fmt: skip
        run.candidate_run = cand_run
        guards = {}
        if early is not None and early.decision == "reject":
            # the verdict is decided: the rest of the test groups and the guards could not change it
            planned = plan.alloc.fresh_runs if plan is not None else len(test) * project.trials
            made = len(cand_run.traces) + (paired_args["fresh_base"] if paired_args else 0)
            run.not_run = planned - made + 2 * guard_runs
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
        ledger_looks.update(session)
    run.guard_runs = {k: (b, c) for k, (b, c, _) in guards.items()}
    if continuation is not None and cand_run is not None:
        # the earlier looks' runs must all be in this one's evidence: a run drawn again (the cache
        # cleared, or off) would make this look a fresh chance at the threshold, not a continuation
        before = {r for x in budget.looks if x.rule != "eval" and x.runs for r in x.runs}
        if before - {t.trace_id for t in cand_run.traces}:
            return _refuse_continuation(run, history_record, "the earlier groups' runs were drawn again")
    # the looks at the test set (and at every guard that is a test set itself) so far, this one included
    # (a test-set version holds its parents' cases: their looks are looks at it too)
    lineage = [actual, *ancestors(project.workdir, actual)]
    uses = max([store.uses_generation(generation), *(store.uses(fp) for fp in lineage),
                *(store.uses(g.ledger) for g in project.guards if g.ledger)])  # fmt: skip
    if continuation is not None:  # the e-process over every group so far: looks before this one included
        continuation = {**continuation, "looks": continuation_looks(project.workdir, gid, policy.alpha)}
    with opt.timing.phase("gate: statistics"):
        result = gate(base_run, cand_run, test, policy, guards=guards, test_uses=uses,
                      expected_fingerprint=run.expected_fingerprint, actual_fingerprint=head_fp,
                      early=None if paired_args else early,
                      trials=None if paired_args else project.primary.trials or project.trials, scale=scale,
                      paired=paired_args,
                      errors=project.errors, continuation=continuation,
                      extra_checks=[trained] if trained is not None else None,
                      guard_scales={g.name: scale_of(g.scorer)[0] for g in project.guards},
                      level=None if continuation is not None else level,
                      effect=effect if effect is not None else (continuation or {}).get("target_effect"),
                      fidelity=_sandbox_state(project))  # fmt: skip
        if early is not None and early.decision == "reject" and project.guards:
            result.checks.append(
                Check("guards", True, "not run: the test checks had already decided the verdict")
            )
    run.result, run.verdict, run.checks, run.power = result, result.verdict, result.checks, result.power
    run.early = early
    if result.design:
        run.design = result.design
    reused = sum(p.runs_reused for p in list(opt.timing.phases.values())[started:])
    looks = _record_look(run, project, policy, base_run, cand_run, test, test_version, continuation,
                         ledger_looks.get(actual), level=level, reread=reread, code=who.code,
                         base_code=who.base_code, reused=reused if head is None else None)  # fmt: skip
    if result.verdict in ("INSUFFICIENT_EVIDENCE", "INCONCLUSIVE"):
        run.evidence["next_step"] = _next_step(project, policy, base_run, test, looks, result, continuation)
    finish_timing()
    result.timing = run.timing
    run.warnings += _sanity(base_run.traces + cand_run.traces)
    if not declared and any(
        v not in (0.0, 1.0) for r in (base_run, cand_run) for v in r.scores().values()
    ):  # a pass/fail scorer's scale is not in doubt; a graded one's is
        run.warnings.append("the scorer declares no scale: the gate assumes scores in [0, 1] (declare it with "
                            "fiden.evals.scoring.declare(scorer, scale=(lo, hi)))")  # fmt: skip
    if run.models:  # what serving the local models cost where the candidate ran them
        run.local_usage = {"test": local_usage(cand_run.traces)}
        for k, (_, c) in run.guard_runs.items():
            if used := local_usage(c.traces):
                run.local_usage[f"guard: {k}"] = used
    from fiden.graph import fingerprint_of

    run.record = history_record(
        graph={"base": fingerprint_of(base_run.traces), "candidate": fingerprint_of(cand_run.traces)},
        verdict=result.verdict,
        base_mean=result.primary.baseline,
        cand_mean=result.primary.candidate,
        delta=result.primary.delta,
        ci=[result.primary.ci_low, result.primary.ci_high],
        groups=result.primary.n,
        checks=[c.to_dict() for c in result.checks],
        ledger_looks=dict(ledger_looks),
        errors={side: history_errors(b) for side, b in result.errors.items()},
        **({"early_stop": early.to_dict()} if early is not None else {}),
    )
    return run


def _candidate_name(candidate: dict, head: Project | None) -> str:
    from fiden.evals.evidence import candidate_id

    return candidate_id(candidate, head.code() if head is not None else None)


def _refuse_continuation(run: GateRun, history_record, why: str) -> GateRun:
    """A continuation that would not add to the same runs: inconclusive, and no look."""
    run.verdict, run.stopped = "INCONCLUSIVE", "continuation"
    run.headline = f"not continued: {why}"
    run.note = (f"{run.headline}. A continuation adds groups to the runs the gate's earlier looks saw, on the same "
                "code and with the result cache that holds them. Gate the candidate again instead (fiden gate): a "
                "new look, decided at the alpha this candidate has left on the test set")  # fmt: skip
    run.record = history_record(verdict="INCONCLUSIVE", reason=run.note)
    return run


def _reread(
    opt, cand_opt, side, candidate, test, policy, budget: GateLooks, mode, seed, scale
) -> Look | None:
    """The earlier look this gate would only read again: its runs are all in the cache, the gate at that
    look's level needs no new run, and the candidate's cached runs are among the ones that look saw. A
    re-gate answered by the cache is that look, decided as it was; anything else is fresh evidence."""
    cache = cand_opt.cache
    if cache is None or not test:
        return None
    trials = side.primary.trials or side.trials
    hits, _ = cache.lookup(side, cand_opt.scoring_suite(side.primary), candidate, test, trials)
    look = budget.seen({t.trace_id for t in hits.values()})
    if look is None:
        return None
    if (
        len(hits) == len(test) * trials
    ):  # every candidate run is cached: whatever the gate reads, that look saw
        return look
    at = dataclasses.replace(policy, confidence=1 - look.level)
    return look if gate_need(opt, cand_opt, candidate, test, at, mode, seed, scale) == 0 else None


def continuation_looks(workdir, gid: str, alpha: float) -> GateLooks:
    return gate_looks(workdir, gid, alpha)


def _record_look(
    run: GateRun, project, policy, base_run, cand_run, test, test_version, continuation, ledger_look=None, *,
    level: float | None = None, reread: Look | None = None, code: str | None = None, base_code: str | None = None,
    reused: int | None = None,
) -> GateLooks:  # fmt: skip
    """Record this look of the gate (one per distinct set of test-split evidence) and what it could
    have spent from the candidate's alpha budget: 0 when the candidate did not run or could not have
    been accepted, or when it only read again the runs an earlier look saw (`reread`); the exact size
    of the fixed sign test at the look's `level` (or the alpha the sequential boundaries spent) for a
    gate or a re-gate; for a continuation, all that is left when the first of them runs (its
    e-process holds it from then on: no fresh look can be decided at any alpha after it)."""
    r = run.result
    level = policy.alpha if level is None else level
    wins = r.primary.wins if r is not None else 0
    losses = r.primary.losses if r is not None else 0
    prior = continuation_looks(project.workdir, run.evidence["gate"], policy.alpha)
    if cand_run is None:
        rule, spent = "not run", 0.0
    elif continuation is not None:
        level = prior.continuation_alpha
        rule, spent = "e-process", (level if prior.chain is None else 0.0)
    elif (reread is not None or run.power is not None and run.power.possible is False
          or r is not None and any(c.status == "unverified" for c in r.checks)):  # fmt: skip
        # nothing this look saw could have accepted the candidate: a reread, a test split no change could
        # pass, or a model whose training data is unverified (known before any run): it spends nothing
        rule, spent = "fixed", 0.0
    elif run.design.get("name") == "paired-v2":  # its test (fixed or group-sequential) spends the whole level
        rule, spent = "paired-v2", level
    elif run.early is not None and run.early.mode == "sequential":
        rule, spent = "fixed", run.early.alpha_spent
    else:
        rule, spent = "fixed", fixed_size(wins + losses, level)
    base_scores = base_run.scores() if base_run is not None else {}
    digest = (evidence_digest(base_scores, cand_run.traces) if cand_run is not None
              else f"none:{run.fingerprint}:{evidence_digest(base_scores, [])}")  # fmt: skip
    ev = r.evidence if r is not None else {}
    look = Look(time.time(), run.fingerprint, test_version, len({c.group for c in test}), wins, losses, rule,
                spent, run.verdict, ev.get("e_value"), ev.get("threshold"),
                (continuation or {}).get("target_effect"), digest, level=level, code=code, base_code=base_code,
                runs=sorted(t.trace_id for t in cand_run.traces) if cand_run is not None else None)  # fmt: skip
    if reused is not None and cand_run is not None and run.verdict == "ACCEPTED" and reread is None:
        # what its runs read: whether this verdict can carry to a later commit (fiden.evals.carry)
        from fiden import footprint
        from fiden.evals.carry import footprint_of
        from fiden.provenance import recordings_digest

        look.footprint = footprint_of(project, footprint.observed(), reused)
        look.recordings = recordings_digest(project)
    looks = record_continuation(project.workdir, run.evidence["gate"], look, policy.alpha, ledger_look)
    run.evidence["looks"] = looks.to_dict()
    return looks


def _judge_carry(project, store, budget: GateLooks, who: Candidate, fingerprint: str):
    """Whether this candidate's earlier ACCEPTED verdict carries to the code as it is now
    (`fiden.evals.carry`), or None when there is no such verdict to carry."""
    import contextlib
    import sqlite3

    from fiden.evals.carry import judge
    from fiden.provenance import code_manifest, recordings_digest

    if project.code_version is None:
        manifest = code_manifest(project)
        if manifest is not None:
            with contextlib.suppress(sqlite3.Error, OSError):  # a read-only work dir: nothing to name later
                store.save_manifest(project.code(), manifest)
    return judge(
        budget, code=who.code, fingerprint=fingerprint, recordings=recordings_digest(project), store=store
    )


def _carry_why(carry) -> str:
    if carry.read:
        return (
            "files the runs read changed: "
            + ", ".join(carry.read[:5])
            + (" ..." if len(carry.read) > 5 else "")
        )
    return carry.why


def _carried_run(run: GateRun, carry, budget: GateLooks, who: Candidate, project, policy, history_record, store,
                 candidate: dict) -> GateRun:  # fmt: skip
    """An earlier ACCEPTED verdict, carried to this code: nothing run, nothing spent, and said so."""
    from datetime import UTC, datetime

    from fiden.evals.carry import DECIDING, carried_look

    latest = [x for x in budget.looks if x.rule in DECIDING][-1]
    look = carried_look(carry.look, latest, code=who.code, base_code=who.base_code, at=time.time())
    looks = record_continuation(project.workdir, run.evidence["gate"], look, policy.alpha)
    when = datetime.fromtimestamp(carry.look.at, UTC).strftime("%Y-%m-%d %H:%M UTC")
    moved = carry.moved[0] if carry.moved else "files the runs did not read"
    earlier = next((g for g in reversed(store.gates(run.fingerprint)) if g.get("verdict") == "ACCEPTED"
                    and g.get("candidate") == _candidate_name(candidate, None) and g.get("delta") is not None), None)  # fmt: skip
    # its size, not its interval: the statistic it was decided on is in that gate's own report
    shown = f" (Δ {earlier['delta']:+.3f} over {earlier.get('groups')} groups)" if earlier is not None else ""
    run.verdict, run.stopped = "ACCEPTED", "carried"
    # the design whose verdict it carries
    run.design = {"name": "paired-v2" if carry.look.rule == "paired-v2" else "paired-v1"}
    run.headline = (f"carried from this candidate's ACCEPTED look of {when}{shown}: what moved since ({moved}) is "
                    "nothing its runs read; nothing was run")  # fmt: skip
    run.note = (f"{run.headline}. The verdict is that look's, on code {carry.look.code}: the test set, recordings and "
                f"fiden version are the same, and every file that moved since is one the agent's and scorer's runs "
                f"did not open, import or list (fiden.evals.carry). It spends no alpha")  # fmt: skip
    run.evidence["carried"] = carry.to_dict()
    run.evidence["looks"] = looks.to_dict()
    run.record = history_record(verdict="ACCEPTED", reason=run.note, carried=carry.to_dict())
    return run


def _next_step(project, policy, base_run, test, looks: GateLooks, result, continuation) -> dict | None:
    """The cheapest next step for a gate without a verdict, and its cost in agent runs."""
    from fiden.evals.plan import make_plan, profile

    if result is not None and result.inconclusive:
        why = result.reason or ""
        no_verdict = [c for c in result.checks if not c.passed and c.status != "unverified"]
        if not no_verdict and any(c.status == "unverified" for c in result.checks):
            # only an unverifiable model stood in the way: more runs would not help
            served = any("served at a URL" in c.detail for c in result.checks if c.status == "unverified")
            fix = ("register the local model (fiden train register NAME --base MODEL [--adapter DIR]) so fiden "
                   "can check its training data" if served else "train the adapter with fiden train run, which "
                   "records what it was trained on")  # fmt: skip
            return {"action": "register the model, or trust it", "kind": "unverified", "amount": None, "runs": 0,
                    "command": "", "line": f"{fix}, then re-run the gate; or re-run it with "
                    "--trust-unverified-model to accept it unverified (no agent runs needed for the base)"}  # fmt: skip
        if "replay fidelity" in why:
            return {"action": "record the tool calls that ran live", "kind": "replay", "amount": None,
                    "runs": None, "command": "", "line": "record the tool calls that ran live (no more groups "
                    "would help: the runs measured live tools), then re-run the gate"}  # fmt: skip
        if "infra noise" in why:  # not evidence either way: the same groups, once the provider recovers
            spoiled = sum(int(side.get("infra") or 0) for side in (result.errors or {}).values())
            runs = max(1, spoiled)
            return {"action": "re-run the runs an infra error spoiled", "kind": "infra", "amount": None,
                    "runs": runs, "command": "fiden gate --continue {gate}",
                    "line": f"re-run the {runs} runs an infra error spoiled (rate limits, outages: no more groups "
                    "would help), once the provider recovers: fiden gate --continue {gate}"}  # fmt: skip
        missing = sum(len(test) - len(set(r.scores()) & {c.id for c in test})
                      for r in (base_run,) if r is not None)  # fmt: skip
        runs = max(1, missing) * (project.trials or 1)
        return {"action": "re-run the unscored cases", "kind": "unscored", "amount": None, "runs": runs,
                "command": "fiden gate --continue {gate}",
                "line": f"re-run the unscored cases (~{runs} runs): fiden gate --continue {{gate}}"}  # fmt: skip
    settle = result.undecided if result is not None else None
    if settle is not None and settle.get("kind") == "guard":
        # the test split showed the change better; only guard suites too small to rule out harm stand in the
        # way: more of their cases decide it, and the re-gate reads the test split's cached runs again
        trials = {g.name: g.trials or project.trials or 1 for g in project.guards}
        more = {k: v["more"] for k, v in settle["guards"].items() if v.get("more")}
        runs = sum(2 * n * trials.get(k, 1) for k, n in more.items())
        return {"action": "add guard cases", "kind": "guard", "amount": sum(more.values()) or None,
                "runs": runs or None, "command": "", "line": settle["next_step"]}  # fmt: skip
    if base_run is None or not base_run.scores():
        return None
    if looks.continuation_alpha <= 1e-12:  # paired-v2's test spends the whole level: nothing to continue with
        return {"action": "judge it on a fresh test set", "kind": "alpha", "amount": None, "runs": None,
                "command": "", "line": "this gate decided at its whole significance level in one look, so adding "
                "cases here and looking again cannot accept the candidate (that would be peeking): judge it "
                "on a new test set, of cases not grown from this one"}  # fmt: skip
    groups = {c.id: c.group for c in test}
    runs = _base_repeats(project, test, _per_run_scores(base_run))
    prof = profile(base_run.scores(), groups, project.trials, runs)
    observed = (result.primary.wins, result.primary.losses) if result is not None else None
    target = (continuation or {}).get("target_effect")
    cmd = {"targeted groups": "fiden tests generate --to-power --gate {gate} && fiden gate --continue {gate}",
           "groups like these": "add cases of the current mix to the project, then fiden gate --continue {gate}",
           "trials": "fiden gate --continue {gate} --trials {n}"}  # fmt: skip
    plan = make_plan(prof, policy, rule="continue", alpha=looks.continuation_alpha, observed=observed, effect=target,
                     commands=cmd, allow_trials=not looks.candidate_ran)  # fmt: skip
    step = plan.next_step()
    if step is None:
        return {"action": "none", "kind": "none", "amount": None, "runs": None, "command": "",
                "line": "no amount of added evidence reaches 80% power for this change under the gate's rule "
                "(see fiden power --plan)", "plan": plan.to_dict()}  # fmt: skip
    if step["kind"] == "trials":
        step["command"] = step["command"].replace("{n}", str(step["amount"]))
        step["line"] = step["line"].replace("{n}", str(step["amount"]))
    step["plan"] = plan.to_dict()
    return step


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
        Progress("gate:candidate", len(test) * trials, wait=opt.usage_wait, workers=opt.project.workers)
        if opt.progress and test
        else None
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
        # the candidate's scores as the gate will compare them: a case its runs were kept out of by
        # an infra error counts at the bottom of the scale (fiden.evals.exclusion)
        so_far = exclusion.apply(base_run.traces, traces, [c.id for c in test], bottom=scale[0], trials=trials,
                                 ran={t.case_id for t in traces})  # fmt: skip
        if seq.look(so_far.candidate, bool(so_far.missing.get("candidate"))) is not None:
            break
    if bar is not None:
        bar.done()
    return RunResult(candidate, traces, partial=seq.state.stopped), seq.state


@dataclass
class _PairedPlan:
    """paired-v2's plan for one gate, made before any of its runs (`fiden.evals.design`)."""

    design: PairedV2
    alloc: object  # fiden.evals.design.Allocation
    order: list[str]  # groups in run order
    blocks: list[list[str]]  # the groups of each look (one block without --sequential)
    sequential: bool
    stored: dict[str, list[float]]  # case -> scores of the stored base runs with this gate's run key
    history: int  # stored base runs (any code version) that classified the cases

    def stored_means(self) -> dict[str, float]:
        return {c: sum(v) / len(v) for c, v in self.stored.items() if v}

    def to_dict(self) -> dict:
        return {"name": "paired-v2", "settings": self.design.to_dict(),
                "planned": "before any run of this gate, from stored base runs only",
                "allocation": self.alloc.to_dict(), "group_order": list(self.order),
                "looks": [len(b) for b in self.blocks], "sequential": self.sequential,
                "history_runs": self.history,
                "schedule": "each case's base and candidate runs interleaved run for run, the arm that goes first "
                "alternating from case to case; groups in a seeded random order, must-pass groups first"}  # fmt: skip


def _paired_plan(opt: EvalRuntime, project: Project, test: list, design: PairedV2, early_stop: str,
                 scale: tuple[float, float]) -> _PairedPlan:  # fmt: skip
    """Allocate, order and block the gate from stored runs (never from this gate's): see
    `fiden.evals.design`."""
    import sqlite3

    from fiden.evals.design import allocate, blocks, group_order
    from fiden.optimize import ResultCache

    suite = opt.scoring_suite(project.primary)
    cache = opt.cache or ResultCache(project.workdir)
    history: dict[str, list[float]] = {}
    stored_trials: dict[str, list[int]] = {}
    stored: dict[str, list[float]] = {}
    try:
        history = cache.repeats(project, suite, project.base_config, test)
        if design.pool and opt.cache is not None:
            stored_trials = cache.stored_trials(project, suite, project.base_config, test)
            by_id = {c.id: c for c in test}
            jobs = [(by_id[cid], k) for cid, ks in stored_trials.items() for k in ks]
            keys = cache.job_keys(project, suite, project.base_config, jobs)
            found = cache.get_many(sorted(keys.values()))
            for (cid, _k), key in sorted(keys.items()):
                t = found.get(key)
                if t is not None and exclusion.has_score(t):
                    stored.setdefault(cid, []).append(float(t.outcome["score"]))
    except (sqlite3.Error, OSError):  # a cache it cannot read: nothing stored, every base run fresh
        history, stored_trials, stored = {}, {}, {}
    finally:
        if opt.cache is None:
            cache.close()
    # a stored run either classifies its case or is pooled into the base, never both: an allocation
    # that read the runs it then compares against would favour whichever way they happened to fall
    classify = {cid: _without(v, stored.get(cid, [])) for cid, v in history.items()}
    alloc = allocate(test, classify, stored_trials, design, project.trials, scale)
    order = group_order(test, design, alloc)
    sequential = early_stop == "sequential"
    looks = max(1, min(design.looks, len(order))) if sequential else 1
    return _PairedPlan(design, alloc, order, blocks(order, looks), sequential, stored,
                       sum(len(v) for v in classify.values()))  # fmt: skip


def _without(scores: list[float], taken: list[float]) -> list[float]:
    """`scores` less one occurrence of each of `taken` (a multiset difference)."""
    rest = list(scores)
    for v in taken:
        if v in rest:
            rest.remove(v)
    return rest


def _paired_need(opt: EvalRuntime, cand: EvalRuntime, candidate: dict, test: list, plan: _PairedPlan) -> int:
    """Agent runs a paired-v2 gate makes at most: its scheduled runs of either arm that the cache does
    not have (a re-gate on the same code reads them all), and the guards' (`gate_need`)."""
    from fiden.evals.design import schedule

    project, side = opt.project, cand.project
    by_id = {c.id: c for c in test}
    jobs: dict[str, list] = {"base": [], "candidate": []}
    scheduled = 0
    for blk in plan.blocks:
        for arm, cid, k in schedule(plan.alloc, blk, test, start=scheduled):
            jobs[arm].append((by_id[cid], k))
        scheduled += sum(1 for c in test if c.group in set(blk))

    def missing(rt: EvalRuntime, proj: Project, config: dict, todo: list) -> int:
        keys = set(rt._keying.job_keys(proj, rt.scoring_suite(proj.primary), config, todo).values())
        return len(keys - (rt.cache.has_many(sorted(keys)) if rt.cache is not None else set()))

    side_guards = {g.name: g for g in side.guards}
    guards = [s for g in project.guards for s in ((g, project.base_config, g.cases),
                                                  (side_guards[g.name], candidate, g.cases, cand))]  # fmt: skip
    return (
        missing(opt, project, project.base_config, jobs["base"])
        + missing(cand, side, candidate, jobs["candidate"])
        + (planned_runs(opt, project, guards) if guards else 0)
    )


def _paired_runs(
    opt: EvalRuntime,
    cand_opt: EvalRuntime,
    project: Project,
    candidate: dict,
    test: list,
    plan: _PairedPlan,
    policy: GatePolicy,
    sequential: bool,
    scale: tuple[float, float],
) -> tuple[RunResult, RunResult, EarlyStop | None, dict]:
    """paired-v2's test runs: the stored base runs read, then each block of groups run interleaved
    (`fiden.evals.design.schedule`, `EvalRuntime.run_schedule`), the drift check after the first block,
    and with `sequential` a look after each block. The base arm runs in `opt`, the candidate arm in
    `cand_opt` (the head's runtime for a code change; else `opt` itself). Returns (the base runs
    compared, the candidate's runs, the early stop when sequential, `gate`'s `paired`)."""
    from fiden.evals.design import Drift, compare, drift_check, group_diffs, schedule
    from fiden.evals.gate import _trial_scores
    from fiden.evals.paired import PermSequential, group_nulls
    from fiden.evals.runtime import Arm
    from fiden.evals.sequential import Look as SeqLook

    design, alloc = plan.design, plan.alloc
    by_id = {c.id: c for c in test}
    groups = {c.id: c.group for c in test}
    tags = {c.id: list(c.tags) for c in test}
    base_arm = Arm(project.primary, project.base_config)
    arms = {"base": base_arm, "candidate": Arm(cand_opt.project.primary, candidate, cand_opt)}
    stored_jobs = [("base", by_id[cid], k) for cid, cp in sorted(alloc.cases.items()) for k in cp.stored]
    stored_run = (opt.run_schedule({"base": base_arm}, stored_jobs, name="gate")[0]["base"] if stored_jobs
                  else RunResult(project.base_config))  # fmt: skip
    bar = (Progress("gate:paired", alloc.fresh_runs, wait=opt.usage_wait, workers=opt.project.workers)
           if opt.progress and test else None)  # fmt: skip
    seq = (PermSequential(len(plan.order), looks=len(plan.blocks), alpha=policy.alpha, margin=policy.min_delta,
                          draws=design.draws, seed=design.seed, futility=design.futility)
           if sequential else None)  # fmt: skip
    fresh: list = []
    cand: list = []
    ran: set[str] = set()
    pool_stats: list[dict] = []
    drift: Drift | None = None
    decision = None
    early_looks: list = []
    scheduled = 0
    sentinels = {cid: cp.sentinel for cid, cp in alloc.cases.items() if cp.sentinel is not None}

    def compared_base() -> list:
        # the sentinels are never compared (see fiden.evals.design); drift: the fresh runs only
        kept = [t for t in fresh if sentinels.get(t.case_id) != int(t.meta.get("trial", 0) or 0)]
        return kept if drift is not None and drift.drifted else list(stored_run.traces) + kept

    for i, blk in enumerate(plan.blocks):
        jobs = schedule(alloc, blk, test, start=scheduled)
        scheduled += sum(1 for c in test if c.group in set(blk))
        res, st = opt.run_schedule(arms, [(a, by_id[c], k) for a, c, k in jobs], name="gate", progress=bar)
        pool_stats.append(st)
        fresh += res["base"].traces
        cand += res["candidate"].traces
        ran |= {c.id for c in test if c.group in set(blk)}
        if drift is None:  # decided once, on the first block's sentinels (every case without --sequential)
            if plan.stored and sentinels:
                st_scores = {c: v for c, v in plan.stored.items() if c in ran}
                sent = {t.case_id: float(t.outcome["score"]) for t in fresh
                        if sentinels.get(t.case_id) == int(t.meta.get("trial", 0) or 0) and exclusion.has_score(t)}  # fmt: skip
                drift = drift_check(st_scores, sent, design.drift_alpha, draws=4000, seed=design.seed)
            else:
                drift = Drift(False, alpha=design.drift_alpha)
        if seq is None:
            continue
        base_traces = compared_base()
        applied = exclusion.apply(base_traces, cand, [c.id for c in test], bottom=scale[0], ran=ran)
        b = _trial_scores(base_traces, set(applied.base))
        c = _trial_scores(cand, set(applied.candidate))
        for cid in applied.as_losses:
            c[cid] = [scale[0]] * max(1, sum(1 for t in cand if t.case_id == cid))
        d = group_diffs(b, c, groups)
        nulls = group_nulls(b, c, groups, design.draws, design.seed)
        seen = plan.order[: sum(len(x) for x in plan.blocks[: i + 1])]
        look = seq.look([nulls.get(g) for g in seen])
        decision = look.decision
        wins = sum(1 for g in seen if (d.get(g) or 0) > 1e-9)
        losses = sum(1 for g in seen if (d.get(g) or 0) < -1e-9)
        last = i == len(plan.blocks) - 1
        if decision is None and not last and design.must_pass:
            out = compare(b, c, groups, tags, design, policy.alpha, policy.min_delta, scale)
            if out.must_pass_failed:  # rejecting early never adds a false accept
                decision = "reject"
        early_looks.append(SeqLook(len(seen), wins, losses, None, decision))
        if decision is not None and not last:
            break
    base_run = RunResult(project.base_config, compared_base())
    early = None
    stopped = decision is not None and len(early_looks) < len(plan.blocks)
    if seq is not None:
        why = {"accept": "the sum of the groups' differences crossed this look's group-sequential boundary "
               "(stratified permutation, O'Brien-Fleming spending)", "futility": "futility: z at or below the look's bound "
               "(non-binding)", "reject": "a must-pass case regressed significantly"}  # fmt: skip
        early = EarlyStop("paired-v2 sequential", len(plan.order), len(plan.blocks[0]), design.seed, list(plan.order),
                          early_looks, ("accept" if decision == "accept" else "reject") if stopped else None,
                          why.get(decision, "") if stopped else "",
                          final_decision=None if stopped else decision,
                          alpha_spent=seq.history[-1].spent if seq.history else 0.0)  # fmt: skip
    cand_run = RunResult(candidate, cand, partial=stopped)
    record = plan.to_dict()
    record["drift"] = drift.to_dict() if drift is not None else Drift(False).to_dict()
    record["base"] = {"stored": len(stored_run.traces), "fresh": len(fresh), "compared": len(base_run.traces),
                      "reused": sum(x.get("reused_by_arm", {}).get("base", 0) for x in pool_stats),
                      "pooled": bool(stored_run.traces) and not (drift is not None and drift.drifted),
                      "sentinels": len(sentinels)}  # fmt: skip
    record["pool"] = {"blocks": pool_stats, "throttled": sum(x.get("throttled", 0) for x in pool_stats),
                      "gave_up": sum(x.get("gave_up", 0) for x in pool_stats),
                      "peak": max((x.get("peak", 0) for x in pool_stats), default=0)}  # fmt: skip
    args = {"design": design, "plan": record, "tags": tags, "sequential": seq, "decision": decision,
            "ran": ran if stopped else None, "fresh_base": len(fresh)}  # fmt: skip
    return base_run, cand_run, early, args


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
    errors: dict = field(default_factory=dict)  # error classes of the split's runs (fiden.attribution)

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
    reference = generation = None
    if split in ("all", "test"):
        # the reference is the base config on the code it was last gated on (or, before any gate, the
        # code it has now): any other code version on the test split is a candidate and spends a look
        test = project.splits().test
        store = GateLedger(project.workdir)
        generation = store.generation(
            project_fingerprint(project, test), [c.id for c in test], register=False
        )
        reference = store.reference(generation, project.base_config)  # None: this code is the reference
    rt = EvalRuntime(project, cache=cache, progress=progress, on_trace=on_trace, usage_wait=usage_wait,
                     base_code=reference)  # fmt: skip
    with rt.looking("eval"):
        result = rt.run_suite(project.primary, config, cases)
        traces = list(result.traces)
        rates: dict = {}
        if repeat_failures:
            failing = {
                t.case_id for t in result.traces if not not_scored(t) and (t.error or t.passed is False)
            }
            again = [c for c in cases if c.id in failing]
            if again:  # never from the cache: the point is a fresh run
                suite = dataclasses.replace(project.primary, trials=repeat_failures)
                extra = rt._evaluate(suite, config, again, "repeat").traces
                rt.count_fresh(project.primary, config, extra)
                traces += extra
                rates = failure_rates(traces)
    clusters = cluster_failures(traces, min_fail_rate=0.5 if rates else None, errors=project.errors)
    run = EvalRun(split, config, result, traces, rates, clusters, rt.evaluations, rt.reused,
                  errors=breakdown(result.traces, project.errors))  # fmt: skip
    run.looks = [x for x in rt.looks if x["new"]]
    fp = rt.test_set(project.primary)[0] if run.looks else None
    run.test_uses = rt.store.uses_generation(generation) if fp and generation else None
    if generation is not None and (run.looks or rt.store.path.exists()):
        test = project.splits().test
        rt.store.generation(project_fingerprint(project, test), [c.id for c in test])
        rt.store.set_reference(generation, project.base_config, project.code(), only_if_unset=True)
        if run.looks:
            _spend_eval_look(project, rt, config, generation, result)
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
        errors=history_errors(run.errors),
        config=config,
        failure_types=[
            {"label": c.label, "size": c.size, "cases": c.case_ids[:20], "fail_rate": c.fail_rate}
            for c in clusters[:30]
        ],
        repeat_failures=repeat_failures,
        flaky=run.flaky,
        **({"test_looks": [x["look"] for x in run.looks]} if run.looks else {}),
    )
    if split == "val":  # what the gate's val check reads (fiden.evals.valcheck)
        from fiden.evals import valcheck

        valcheck.record(project, config, result, "eval")
    return run


def looked_before(project: Project, config: dict) -> bool:
    """Whether the candidate `config` (a config change on this code) has had a look at the project's
    test set (its generation) already: a gate of it now reads or carries that look, or spends only
    the alpha it has left, rather than opening a fresh one. Reads only; False before any run."""
    from fiden.evals.continuation import gate_id
    from fiden.evals.identity import Candidate

    test = project.splits().test
    store = GateLedger(project.workdir)
    if not test or not store.path.exists():
        return False
    generation = store.generation(project_fingerprint(project, test), [c.id for c in test], register=False)
    who = Candidate(config, project.code(), project.base_config, project.code())
    return bool(continuation_looks(project.workdir, gate_id(generation, who), GatePolicy().alpha).looks)


def val_check_base(project: Project, config: dict, **eval_kw) -> EvalRun | None:
    """After a candidate's evaluation on validation: the base config's, when the val check
    (`fiden.evals.valcheck`) has none recorded on this code, so the check can compare the two
    (its runs usually come from the result cache). None when there is nothing to run."""
    from fiden.evals import valcheck

    if not project.splits().val or valcheck.config_id(config) == valcheck.config_id(project.base_config):
        return None
    if valcheck.latest(project, dict(project.base_config)) is not None:
        return None
    return run_eval(project, dict(project.base_config), "val", **eval_kw)


def _spend_eval_look(
    project: Project, rt: EvalRuntime, config: dict, generation: str, result: RunResult
) -> None:
    """A candidate's test results shown by `fiden eval` are a look its alpha budget pays for: what is
    left of it, all of it (an evaluation has no verdict to size the spend by, and whoever reads the
    results may gate on them). A gate that later reads exactly these runs is this look, decided at
    the level it had (`_reread`); a gate on fresh runs gets what is left, nothing here."""
    policy = GatePolicy()
    who = rt.candidate(config)
    gid = gate_id(generation, who)
    budget = continuation_looks(project.workdir, gid, policy.alpha)
    ids = {c.id for c in project.splits().test}
    traces = [t for t in result.traces if t.case_id in ids and exclusion.evidence(t)]
    runs = {t.trace_id for t in traces}
    if not runs or budget.seen(runs) is not None:
        return
    level = budget.remaining
    look = Look(time.time(), project_fingerprint(project), None, len({c.group for c in project.splits().test}),
                0, 0, "eval", level, "EVAL", evidence=evidence_digest({}, traces), level=level, code=who.code,
                runs=sorted(runs))  # fmt: skip
    record_continuation(project.workdir, gid, look, policy.alpha)


class HeldOutSplitError(ValueError):
    """An evaluation would look at the test split without saying so."""


# -- before spending ------------------------------------------------------------------------------
@dataclass
class PowerCheck:
    power: Power
    source: str  # "earlier gate", "cached base test runs", "cached base runs" or "split sizes"
    test_groups: int
    total_groups: int
    splits: list[str]
    fingerprint: str
    note: str | None = None
    pinned: bool = False  # the cases pin their splits: no fractions to suggest
    # what each guard suite can absorb before it fails non-inferiority (`fiden.evals.guards.tolerance`)
    guards: list = field(default_factory=list)

    @property
    def tight_guards(self) -> list:
        """Guard suites one worse group (and none better) fails: too small to rule out harm for a
        candidate that changes their cases (the gate is then INCONCLUSIVE, never REJECTED for them)."""
        return [g for g in self.guards if g.tight]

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
            return self.power.advice(self.total_groups, self.pinned)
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
            "guards": [g.to_dict() for g in self.guards],
            "summary": self.summary(),
        }


def power_check(project: Project, policy: GatePolicy | None = None, design: str | None = None) -> PowerCheck:
    """Could a gate on this project accept anything, and what gain would it detect? Reads only what
    earlier runs left (the gate's saved base results, the result cache); runs nothing."""
    from fiden.evals.guards import tolerance

    check = _power_check(project, policy)
    _detection(check.power, project, policy or GatePolicy(), design)
    check.guards = [
        tolerance(g.name, len({c.group for c in g.cases}), policy or GatePolicy()) for g in project.guards
    ]
    return check


def _detection(power: Power, project: Project, policy: GatePolicy, design: str | None) -> None:
    """Fill in the smallest gain a gate of `design` detects 80% of the time, from the base config's
    runs and how flaky they show the cases to be (`plan_power`): fiden 0.1 reported only the
    noise-free number, which on the calibration study's flaky agents was about half the real one.
    Nothing to plan from leaves it the floor `Power.detectable`."""
    from fiden.evals.design import DEFAULT_DESIGN, check_design

    power.design = check_design(design or DEFAULT_DESIGN)
    if power.possible is False or power.needed is None:
        return
    try:
        plan = plan_power(project, policy, design=power.design)
    except ValueError:  # no base runs to plan from
        return
    power.mde = plan.mde
    power.flakiness = "measured" if plan.profile.measured else "not measured"
    if not plan.profile.measured:
        power.flaky_mde = plan.mde_if_flaky
        test = len(project.splits().test)
        power.measure = (f"a second base run on the test cases, fiden eval --split test --spend-test-look "
                         f"--trials 2 (~{test} runs)")  # fmt: skip


def _power_check(project: Project, policy: GatePolicy | None = None) -> PowerCheck:
    opt = Optimizer(project, [], policy=policy, verbose=False, progress=False)
    splits = project.splits()
    test = splits.test
    fp = project_fingerprint(project, test)
    groups = len({c.group for c in test})
    total = len({c.group for c in splits.train + splits.val + test})
    info: dict[str, Any] = dict(test_groups=groups, total_groups=total, splits=splits.summary(), fingerprint=fp,
                pinned=splits.pinned)  # fmt: skip
    known = opt.known_power(fp, test)
    if known is not None:
        return PowerCheck(known, "earlier gate", note=known.known_note, **info)
    cached = opt.cached_test_power(test)
    if cached is not None:
        return PowerCheck(cached, "cached base test runs", **info)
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
    cap = max_runs or (settings.budget_agent_runs if settings is not None else None)
    opt = Optimizer(project, [], rounds=rounds, max_candidates=max_candidates, max_runs=cap, verbose=False,
                    progress=False)  # fmt: skip
    est = opt.estimate()
    splits = project.splits()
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


# -- more evidence: plan, generate, continue ------------------------------------------------------
def read_gate_dir(gate_dir: str | Path) -> dict:
    """gate.json from `fiden gate --out DIR`, with its evidence block (what continuing needs)."""
    path = Path(gate_dir) / "gate.json"
    if not path.exists():
        raise ValueError(f"{gate_dir}: no gate.json (run the gate with --out {gate_dir})")
    data = json.loads(path.read_text())
    if not data.get("evidence", {}).get("gate"):
        raise ValueError(f"{path}: no evidence block; it was written by an older fiden: re-run the gate")
    return data


def plan_power(
    project: Project,
    policy: GatePolicy | None = None,
    *,
    gate_dir: str | Path | None = None,
    fix: float | None = None,
    effect: float | None = None,
    design: str | None = None,
):
    """`fiden power --plan`: what it would take for a gate to reach 80% power, from the base
    config's results on the test set (or, before any test run, on train and validation), for a fresh
    gate of `design` (None: the default, paired-v2). With `gate_dir`, the plan is for continuing that
    gate: its e-process and the alpha it has left, and the candidate's better/worse counts so far when
    it ran. Runs nothing."""
    from fiden.evals.plan import Rule, make_plan, profile

    policy = policy or GatePolicy()
    fresh = Rule.for_design(policy, design).kind
    if gate_dir is not None:
        data = read_gate_dir(gate_dir)
        ev = data["evidence"]
        looks = gate_looks(project.workdir, ev["gate"], policy.alpha)
        scores = {k: float(v) for k, v in (ev.get("base_scores") or {}).items()}
        if not scores:  # decided before the base ran (a budget stop): the test split's earlier results
            return plan_power(project, policy, fix=fix, effect=effect, design=design)
        from fiden.evals import testsets

        cases = testsets.test_cases(project, ev.get("test_version"))
        groups = {c.id: c.group for c in cases}
        runs = _base_repeats(project, [c for c in cases if c.id in scores])
        prof = profile(scores, groups, project.trials, runs, source=f"gate {ev['gate']}")
        prim = data.get("primary")
        observed = (prim["wins"], prim["losses"]) if prim and looks.candidate_ran else None
        g = str(gate_dir)
        cmd = {"targeted groups": f"fiden tests generate --to-power --gate {g} && fiden gate --continue {g}",
               "groups like these": f"add cases of the current mix to the project, then fiden gate --continue {g}",
               "trials": f"fiden gate --continue {g} --trials N"}  # fmt: skip
        return make_plan(prof, policy, fix=fix, effect=effect, rule="continue", alpha=looks.continuation_alpha,
                         observed=observed, commands=cmd, allow_trials=not looks.candidate_ran)  # fmt: skip
    opt = Optimizer(project, [], policy=policy, verbose=False, progress=False)
    splits = project.splits()
    test = splits.test
    fp = project_fingerprint(project, test)
    groups = {c.id: c.group for c in project.cases}
    cmd = {"targeted groups": "fiden tests generate --to-power, then fiden gate --candidate C --test-set VERSION",
           "groups like these": "add cases of the current mix to the project's test split",
           "trials": "fiden gate --candidate C --trials N"}  # fmt: skip
    known = GateLedger(project.workdir).base_results(fp, project.base_config).get("scores") or {}
    if test and {c.id for c in test} <= set(known):
        prof = profile({c.id: float(known[c.id]) for c in test}, groups, project.trials,
                       _base_repeats(project, test), source="earlier gate")  # fmt: skip
        return make_plan(prof, policy, fix=fix, effect=effect, commands=cmd, rule=fresh)
    run = opt.cached(project.primary, project.base_config, test) if test else None
    if run is not None:
        runs = _base_repeats(project, test, _per_run_scores(run))
        prof = profile(run.scores(), groups, project.trials, runs, source="cached test runs")
        return make_plan(prof, policy, fix=fix, effect=effect, commands=cmd, rule=fresh)
    seen = [
        r
        for cases in (splits.train, splits.val)
        if (r := opt.cached(project.primary, project.base_config, cases))
    ]
    if not seen:
        raise ValueError("no base-config results to plan from: run a gate, or an eval of the base config on "
                         "train and validation")  # fmt: skip
    scores = {k: v for r in seen for k, v in r.scores().items()}
    runs = {k: v for r in seen for k, v in _per_run_scores(r).items()}
    runs = _base_repeats(project, [c for c in splits.train + splits.val if c.id in scores], runs)
    prof = profile(scores, groups, project.trials, runs, source="train + validation (test not run yet)")
    cmd["measure"] = "fiden eval --split train --trials 2 && fiden eval --trials 2"
    return make_plan(prof, policy, fix=fix, effect=effect, commands=cmd, rule=fresh,
                     groups_now=len({c.group for c in test}))  # fmt: skip


def _base_repeats(
    project: Project, cases: list[Case], runs: dict[str, list[float]] | None = None
) -> dict[str, list[float]]:
    """Per case, every scored run of the base config the result cache holds (its trials here, and the
    runs of earlier gates and evals: `ResultCache.repeats`), or the runs in `runs` where those are
    more: what the power plan measures how flaky the cases are from."""
    import sqlite3

    from fiden.optimize import ResultCache

    out = {k: list(v) for k, v in (runs or {}).items()}
    cache = ResultCache(project.workdir)
    try:
        stored = cache.repeats(project, project.primary, project.base_config, cases)
    except (sqlite3.Error, OSError):  # a cache it cannot read: plan from the runs at hand
        stored = {}
    finally:
        cache.close()
    for cid, v in stored.items():
        if len(v) > len(out.get(cid, [])):
            out[cid] = v
    return out


def _per_run_scores(run: RunResult) -> dict[str, list[float]]:
    out: dict[str, list[float]] = {}
    for t in run.scored:
        out.setdefault(t.case_id, []).append(float(t.outcome.get("score") or 0.0))
    return out


def generate_for_power(
    project: Project,
    llm,
    *,
    gate_dir: str | Path | None = None,
    groups: int | None = None,
    accept: bool = False,
    llm_name: str = "",
    fix: float | None = None,
    effect: float | None = None,
    policy: GatePolicy | None = None,
    log=lambda s: None,
):
    """`fiden tests generate --to-power`: as many new held-out cases as the plan's targeted option
    needs (or `groups`), aimed at the base config's failure types, into a new test-set version on
    the gate's test set (or the project's). Returns (the plan or None, `testsets.Generated`)."""
    from fiden.evals import testsets

    policy = policy or GatePolicy()
    if gate_dir is not None:
        ev = read_gate_dir(gate_dir)["evidence"]
        _refuse_spent(project, ev, policy, gate_dir)  # cases for a continuation that could never accept
        parent_fp, parent_version = ev["fingerprint"], ev.get("test_version")
    else:
        parent_version = None
        parent_fp = project_fingerprint(project, project.splits().test)
    parent = testsets.test_cases(project, parent_version)
    plan = None
    if groups is None:
        plan = plan_power(project, policy, gate_dir=gate_dir, fix=fix, effect=effect)
        opt = next((o for o in plan.options if o.kind == "targeted groups"), None)
        if opt is None or opt.amount is None:
            raise ValueError("the plan has no number of targeted groups that reaches 80% power ("
                             + "; ".join(o.line() for o in plan.options) + "); pass --groups N to generate anyway")  # fmt: skip
        if opt.amount == 0:
            raise ValueError("the test set already has the power the plan asks for: no case to add")
        groups = opt.amount
    opt = Optimizer(project, [], policy=policy, verbose=False, progress=False)
    splits = project.splits()
    traces = []
    for cases in (splits.train, splits.val, parent):
        hits, _ = (
            opt.cache.lookup(project, project.primary, project.base_config, cases)
            if opt.cache and cases
            else ({}, {})
        )
        traces += list(hits.values())
    every = {c.id: c for c in [*project.cases, *parent]}
    aims = testsets.aims_from_traces(traces, every, project.case_text or testsets.case_text)
    gen = testsets.generate_to_power(project, llm, groups, parent_fp, parent_version, aims, accept=accept,
                                     plan=plan.to_dict() if plan else None, gate=str(gate_dir) if gate_dir else None,
                                     llm_name=llm_name, log=log)  # fmt: skip
    return plan, gen


def _refuse_spent(project: Project, ev: dict, policy: GatePolicy, gate_dir: str | Path) -> None:
    """A gate whose looks spent all of its alpha (a paired-v2 look decides at the whole level) can't
    accept on any further evidence: say so before cases are generated or runs made for it."""
    looks = gate_looks(project.workdir, ev["gate"], policy.alpha)
    if looks.looks and looks.continuation_alpha <= 1e-12:
        raise ValueError(f"the gate in {gate_dir} spent all of its {policy.alpha:g} alpha on its looks (a paired-v2 "
                         "look decides at the whole level), so no continuation could accept the candidate: judge it "
                         "on a new test set, of cases that are not this one's and not grown from it")  # fmt: skip


def continue_gate(
    project: Project,
    gate_dir: str | Path,
    *,
    version: str | None = None,
    trials: int | None = None,
    target_effect: float | None = None,
    policy: GatePolicy | None = None,
    max_runs: int | None = None,
    usage_wait: UsageWait | None = None,
    progress: bool = False,
    trust_unverified_model: bool = False,
) -> GateRun:
    """`fiden gate --continue DIR`: judge the gate's candidate again on its test set grown by a
    test-set version (the newest one made on it, or `version`), or with more trials when the
    candidate has not run yet, or again when the last look was INCONCLUSIVE. The looks share one
    alpha (`fiden.evals.continuation`); the gate's id and its looks carry over."""
    from fiden.evals import testsets
    from fiden.evals.continuation import link_testsets

    policy = policy or GatePolicy()
    data = read_gate_dir(gate_dir)
    ev, verdict = data["evidence"], data.get("verdict")
    if verdict not in ("INSUFFICIENT_EVIDENCE", "INCONCLUSIVE"):
        raise ValueError(f"the gate in {gate_dir} is {verdict}: only an INSUFFICIENT_EVIDENCE or INCONCLUSIVE "
                         "gate can be continued (continuing a decided gate would be re-running until it passes)")  # fmt: skip
    if (data.get("inconclusive") or {}).get("kind") == "guard":
        raise ValueError(f"the gate in {gate_dir} showed the change better on its test split; only a guard suite too "
                         f"small to rule out harm left it INCONCLUSIVE: {data['inconclusive'].get('next_step', '')}. "
                         "Add the guard cases and run fiden gate again (a continuation grows the test split, "
                         "not a guard)")  # fmt: skip
    looks = gate_looks(project.workdir, ev["gate"], policy.alpha)
    if not looks.looks:
        raise ValueError(
            f"the gate {ev['gate']} has no recorded look in {project.workdir}: is this its work dir?"
        )
    _refuse_spent(project, ev, policy, gate_dir)
    if trials and looks.candidate_ran:
        raise ValueError("more trials on groups the candidate already ran would re-measure evidence already "
                         "counted; add groups instead (fiden tests generate --to-power)")  # fmt: skip
    v = testsets.get_version(project.workdir, version) if version else testsets.latest_child(
        project.workdir, ev["fingerprint"])  # fmt: skip
    if v is not None and v.manifest.get("parent_fingerprint") != ev["fingerprint"]:
        raise ValueError(f"test set {v.id} was not made on this gate's test set {ev['fingerprint']}")
    if v is not None and not v.confirmed():
        raise ValueError(f"{v.summary()}: review them first (fiden review --tests {v.tests_file}), or "
                         "generate with --accept")  # fmt: skip
    # the same runs again finish a gate whose runs were left unscored; a gate whose evidence settled
    # nothing needs more of it (judging the same evidence again would be re-running until it passes)
    rerun = verdict == "INCONCLUSIVE" and (data.get("inconclusive") or {}).get("kind") != "evidence"
    if v is None and not trials and not rerun:
        raise ValueError(
            f"nothing new to continue on: fiden tests generate --to-power --gate {gate_dir} first"
        )
    vid = v.id if v is not None else ev.get("test_version")
    test = testsets.test_cases(project, vid)
    fp = project_fingerprint(project, test)
    if fp != ev["fingerprint"]:
        link_testsets(project.workdir, fp, ev["fingerprint"])
    cont = {"gate": ev["gate"], "looks": looks, "target_effect": target_effect}
    return run_gate(project, ev["candidate"], test=test, test_version=vid, continuation=cont, trials=trials,
                    policy=policy, max_runs=max_runs, usage_wait=usage_wait, progress=progress,
                    early_stop="off", trust_unverified_model=trust_unverified_model)  # fmt: skip
