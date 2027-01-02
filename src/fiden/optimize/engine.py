"""The optimization loop.

1. Split cases (by group, near-duplicates kept together) into train, validation and test.
   Fingerprint the test cases and the scorer.
2. Score the base config on train and validation.
3. Each round: proposers suggest candidates from the current best and its *training* failures; each
   candidate is raced on train against the current best (abandoned early once clearly worse). The
   ones that improve train are scored on validation, and the one that improves validation most
   becomes the new best. A candidate that improves train but not validation is fitting the training
   cases, not the task; it is logged and dropped.
4. Simplify: ablate the final best on validation, one step at a time. When it carries few-shot demos,
   first drop every demo, then keep only the demos (instructions back to base): two runs that say
   whether demos or instructions did the work. Then revert each changed parameter to its base value.
   A step that scores no lower on validation is kept, so the change that ships carries only the parts
   that earn their place (a smaller diff to review, fewer prompt tokens, less to overfit). Each step
   costs at most one validation run of the config (stopped early once clearly worse); the steps the
   budget leaves no room for are skipped and logged with what they would cost.
5. Gate the final best against the base config, once, on the test cases and on every guard suite.
   The test set never influences a choice; it only accepts or rejects the final one.

Every agent run is cached on disk by (case, trial, config, code version, suite, scorer;
`fiden.optimize.cache`), so a re-run, another optimizer, or the gate in CI never pays for the same
run again: the gate's base side in particular is made once per test set and base config.

The run budget (`max_runs`) counts every run the search uses, whether it was made now or read from the
cache: what the search may do does not depend on what an earlier command left in the cache. Two
optimizers run one after the other on the same budget therefore get the same search, though the second
one pays for less (the base config's runs, the gate's base runs). `cost` reports both: `runs` were
made, `cached` were reused, and `charged` (their sum) is what counted against `max_runs`.

What a proposer sees. `propose(state)` gets a training-only view of the search: the current best and
the history with every validation result removed, and `state.train`, a `TrainAccess` that runs a config
on training cases (and only those) charged to the run budget. A proposer that only reads (sweep,
reflect) ignores it; one that searches on its own (GEPA's candidate pool, the few-shot search) runs
minibatches through it and returns its finalists. A finalist it ran on every training case skips the
race (its result is reused) and goes straight to the same validation selection and the same gate as
any other candidate. Runs are attributed to whoever caused them (`cost["by_proposer"]`).

Code candidates. A candidate with `code` set (`fiden.optimize.code`) is a commit: its runs are made
from that commit's own checkout (`fiden.certify.Checkouts`: a worktree, the project loaded there, each
run in a subprocess inside it) and every output is scored by this project's scorer, as
`fiden gate --base/--head` does. Racing, validation, simplification (which can also try the winner's
config without its code) and the gate treat it like any other candidate, and its runs count against
the same budget. The optimizer opens the checkouts for its run and removes every worktree at the end;
the commits stay, each under `refs/fiden/code/<sha>`."""

from __future__ import annotations

import contextlib
import dataclasses
import hashlib
import itertools
import time
from collections.abc import Callable
from dataclasses import dataclass, field

from fiden.evals.cases import Case, Splits
from fiden.evals.gate import GateLedger, GatePolicy, GateResult, project_fingerprint
from fiden.evals.power import Power, best_case, estimate
from fiden.evals.runner import RunResult
from fiden.evals.runtime import EvalRuntime
from fiden.evals.scoring import scale_of
from fiden.evals.stats import paired_compare, sequential_decision
from fiden.limits import UsageWait
from fiden.optimize.cache import ResultCache  # noqa: F401 - exported (__all__)
from fiden.optimize.proposers import Candidate, Proposer, candidate_key
from fiden.optimize.space import SearchSpace, config_key
from fiden.optimize.text import EXAMPLES, block, with_block
from fiden.project import Project
from fiden.tracing.span import Trace


class BudgetTooSmall(ValueError):
    """`max_runs` can't pay for the base config's runs and the gate."""


@dataclass
class Evaluated:
    candidate: Candidate
    result: RunResult  # on the training cases
    pruned: bool = False
    vs_parent: dict | None = None  # paired comparison with the best at the time, on train
    val: RunResult | None = None  # on the validation cases, if it got that far
    vs_parent_val: dict | None = None

    @property
    def config(self) -> dict:
        return self.candidate.config

    @property
    def key(self) -> str:
        return self.candidate.key


@dataclass
class OptState:
    space: SearchSpace
    base_config: dict
    best: Evaluated
    history: list[Evaluated] = field(default_factory=list)
    messages: list[str] = field(default_factory=list)
    verbose: bool = True
    behavior: str | None = None  # the project's intended behavior, for proposers
    train: TrainAccess | None = None  # running configs on training cases, for proposers that search

    def log(self, msg: str) -> None:
        self.messages.append(msg)
        if self.verbose:
            print(f"[fiden] {msg}", flush=True)

    def seen(self, key: str) -> bool:
        return any(e.key == key for e in self.history)

    def for_proposers(self, train: TrainAccess | None = None) -> OptState:
        """What proposers see: the same search with every validation result removed. Logging still
        reaches this state's messages."""
        return dataclasses.replace(
            self,
            best=_train_only(self.best),
            history=[_train_only(e) for e in self.history],
            train=train,
        )


def _train_only(e: Evaluated) -> Evaluated:
    return dataclasses.replace(e, val=None, vs_parent_val=None)


class TrainAccess:
    """Runs configs on the training cases for a proposer that searches (GEPA, few-shot), and nothing
    else: a case outside the training split is refused, every run counts against `max_runs`, and the
    runs the gate and the validation of the proposer's finalists need are kept back.

    Results are kept per (config, case), so a config run on a minibatch and later on every training
    case pays for each case once. A config run on every training case is remembered by the optimizer:
    returned as a candidate, it skips the race and reuses that result."""

    def __init__(self, opt: Optimizer, train: list[Case], reserve: int, val_runs: int):
        self._opt = opt
        self.cases = list(train)
        self.ids = frozenset(c.id for c in train)
        self._by_id = {c.id: c for c in train}
        self._reserve = reserve
        self.val_runs = val_runs  # runs one candidate's validation takes (a count, nothing about val)
        self.trials = opt.project.primary.trials or opt.project.trials
        self._traces: dict[str, dict[str, list[Trace]]] = {}  # candidate key -> case id -> traces
        self.used = 0  # agent runs charged through this access (made, or reused from the cache)
        self.code: str | None = None  # the commit the current best runs on: configs are run there too

    @property
    def space(self) -> SearchSpace:
        return self._opt.project.space

    def runs(self, n_cases: int) -> int:
        return n_cases * self.trials

    def affordable(self, runs: int, keep: int = 0) -> bool:
        """`runs` more runs leave the gate's runs and `keep` more (e.g. validating finalists) in budget."""
        return self._opt._affordable(runs, self._reserve + keep)

    def remaining(self, keep: int = 0) -> int | None:
        if self._opt.max_runs is None:
            return None
        return max(0, self._opt.max_runs - self._opt.charged - self._reserve - keep)

    def run(self, config: dict, cases: list[Case] | list[str]) -> RunResult:
        """`config` on these training cases (Case objects or ids)."""
        ids = [c if isinstance(c, str) else c.id for c in cases]
        outside = sorted(set(ids) - self.ids)
        if outside:
            raise ValueError(f"not training cases: {outside[:5]}")
        self.space.validate(config, self._opt.project.base_config)
        key = candidate_key(config, self.code)
        have = self._traces.setdefault(key, {})
        missing = [self._by_id[i] for i in dict.fromkeys(ids) if i not in have]
        if missing:
            before = self._opt.charged
            fresh = self._opt.run_candidate(Candidate(config, "search", code=self.code), missing)
            self.used += self._opt.charged - before
            for t in fresh.traces:
                have.setdefault(t.case_id, []).append(t)
        traces = [t for i in dict.fromkeys(ids) for t in have.get(i, [])]
        result = RunResult(config, traces)
        if set(ids) == self.ids:
            self._opt._full_train[key] = result
        return result

    def full(self, config: dict) -> RunResult:
        """`config` on every training case."""
        return self.run(config, [c.id for c in self.cases])

    def seed(self, result: RunResult) -> None:
        """Results the optimizer already has for a config on training cases (the current best's)."""
        have = self._traces.setdefault(candidate_key(result.config, self.code), {})
        for t in result.traces:
            if t.case_id in self.ids and t.case_id not in have:
                have.setdefault(t.case_id, []).append(t)


@dataclass
class OptimizationReport:
    project: str
    base_config: dict
    best_config: dict
    train_ids: list[str]
    val_ids: list[str]
    test_ids: list[str]
    history: list[Evaluated]
    baseline_test: RunResult | None
    best_test: RunResult | None
    gate: GateResult | None
    guards: dict[str, tuple[RunResult, RunResult]]
    fingerprint: str
    messages: list[str]
    elapsed_s: float
    split_summary: list[str] = field(default_factory=list)
    cost: dict = field(default_factory=dict)  # runs and judge calls made vs. an exhaustive search
    power: Power | None = None  # before the search: could the gate accept anything on this test split?
    stopped: str | None = None  # why the search stopped without a verdict (no runs possible, no power)
    proposers: dict = field(default_factory=dict)  # what each searching proposer did (its summary())
    # the best candidate's code change, when it is one (`Candidate.meta["code"]`: commit, ref, base,
    # files, ..., plus "patch", its diff from the base commit); None: the project's own code
    best_code: dict | None = None

    @property
    def improved(self) -> bool:
        return self.best_config != self.base_config or self.best_code is not None

    @property
    def best_key(self) -> str:
        """The best candidate's key in `history` (its config, and its commit for a code change)."""
        return candidate_key(self.best_config, (self.best_code or {}).get("commit"))

    def best(self) -> Evaluated | None:
        """The best candidate's entry in `history`."""
        return next((e for e in self.history if e.key == self.best_key), None)


class Optimizer(EvalRuntime):
    def __init__(
        self,
        project: Project,
        proposers: list[Proposer],
        rounds: int = 3,
        max_candidates: int = 8,
        patience: int | None = None,  # rounds in a row without a win before stopping (see below)
        race_chunk: int | None = None,  # case groups per look; default max(4, workers)
        policy: GatePolicy | None = None,
        cache: bool = True,
        verbose: bool = True,
        on_trace: Callable[[Trace], None] | None = None,
        settle_after: int = 3,
        audit_share: float = 0.1,
        simplify: bool = True,
        max_runs: int | None = None,  # agent runs for the whole optimization, the gate's runs reserved
        preflight: str = "warn",  # "stop": don't search when the gate most likely can't accept anything
        progress: bool | None = None,  # a progress line per suite evaluation on stderr (default: verbose)
        usage_wait: UsageWait | None = None,  # wait out usage limits that say when they reset
        score_workers: int | None = None,  # scorer calls at once (default: project.workers)
        early_stop: str = "exact",  # how the final gate may stop early (fiden.evals.sequential)
        seed: int = 0,  # the final gate's random order of test groups
        checkouts=None,  # fiden.certify.Checkouts, for code candidates (default: a proposer's `checkouts`)
        design: str = "paired-v2",  # the final gate's design (fiden.evals.design): "paired-v2" or "paired-v1"
        paired=None,  # fiden.evals.design.PairedV2: paired-v2's settings (default: PairedV2())
        gate: bool = True,  # False: search only; no test run is made, and `fiden gate` gives the verdict later
    ):
        super().__init__(
            project,
            cache=cache,
            max_runs=max_runs,  # agent runs for the whole optimization, the gate's runs reserved
            progress=verbose if progress is None else progress,
            usage_wait=usage_wait,
            score_workers=score_workers,
            on_trace=on_trace,
            race_chunk=race_chunk,
        )
        self.proposers = proposers
        self.rounds = rounds
        # A round with no win ends the search unless a proposer learns from earlier rounds (`learns`:
        # the code proposer reads its earlier proposals and how they did): then every round runs.
        learns = any(getattr(prop, "learns", False) for prop in proposers)
        self.patience = max(1, patience if patience is not None else (rounds if learns else 1))
        self.max_candidates = max_candidates
        # a sealed test split (fiden.sealed) is not in this process: the search ends at validation, and
        # `fiden gate` judges its result in the sealed gate's own process
        self.sealed = getattr(self.project, "sealed", None) is not None and not self.project.sealed.opened
        self.gate = gate and not self.sealed
        self.policy = policy or GatePolicy()
        self.verbose = verbose
        self.gate_run = (
            None  # the final gate's GateRun (fiden.actions), for gate.json and `fiden gate --continue`
        )
        self.skipped = 0  # training runs skipped because the case was settled
        self.settle_after = settle_after  # configs that must agree before a training case is skipped
        self.audit_share = audit_share  # share of settled cases still run, to catch a candidate breaking them
        self.observed: dict[str, dict[str, float]] = {}  # case id -> config key -> score
        self.simplify = simplify  # drop changed params that don't earn their place (see module doc)
        if preflight not in ("warn", "stop", "off"):
            raise ValueError(f"preflight must be 'warn', 'stop' or 'off', not {preflight!r}")
        self.preflight = preflight
        self.early_stop, self.seed = early_stop, seed
        from fiden.evals.design import PairedV2, check_design

        self.design = check_design(design)
        self.paired = (paired or PairedV2()) if design == "paired-v2" else None
        self._full_train: dict[str, RunResult] = {}  # candidate key -> result on every training case
        self.checkouts = checkouts or next(
            (c for c in (getattr(prop, "checkouts", None) for prop in proposers) if c is not None), None
        )
        self._heads: dict[str, EvalRuntime] = {}  # commit -> the runtime of a code candidate's checkout

    def _cost(self, state: OptState, train, val, test, gated: bool) -> dict:
        """What this search ran, against an exhaustive search that runs every candidate on every
        training and validation case and judges every output."""
        p = self.project
        t = p.trials
        exhaustive = t * len(state.history) * (len(train) + len(val))
        # runs a proposer made in its own search (GEPA's pool, the few-shot search) count on both sides
        exhaustive += sum(v.get("search", 0) for v in self.by_proposer.values())
        if gated:
            exhaustive += 2 * t * len(test) + 2 * sum((g.trials or t) * len(g.cases) for g in p.guards)
        return {
            "runs": self.evaluations,  # made in this optimization
            "cached": self.reused,  # reused from the result cache
            "charged": self.charged,  # both: what counted against max_runs
            "max_runs": self.max_runs,
            "exhaustive_runs": exhaustive,
            "judged": self.judged,
            "verdicts_reused": self.verdict_hits,
            "settled_skipped": self.skipped,
            "by_proposer": {k: dict(v) for k, v in self.by_proposer.items()},  # charged runs
            "cached_by_proposer": dict(self.cached_by_proposer),
            "timing": self.timing.to_dict(),  # per phase: wall time, runs made/reused, judge calls, concurrency
        }

    # -- code candidates ---------------------------------------------------------------------------
    def head(self, cand: Candidate):
        """The project as a code candidate's commit has it (loaded from its own checkout)."""
        if self.checkouts is None:
            raise ValueError("a code candidate runs from its commit's checkout: pass Optimizer(checkouts=...) "
                             "(fiden.certify.Checkouts)")  # fmt: skip
        return self.checkouts.project(cand.code, self.project)

    def runtime(self, cand: Candidate) -> EvalRuntime:
        """Where `cand` runs: this optimizer, or for a code candidate a runtime on its checkout that
        scores with this project's scorer and shares this one's cache, timing and charges."""
        if cand.code is None:
            return self
        rt = self._heads.get(cand.code)
        if rt is None:
            rt = EvalRuntime(self.head(cand), cache=self.cache is not None, progress=self.progress,
                             usage_wait=self.usage_wait, score_workers=self.score_workers, on_trace=self.on_trace,
                             race_chunk=self.race_chunk, scorers=self.project, base_code=self.project.code())  # fmt: skip
            rt.timing, rt.by_proposer, rt.cached_by_proposer = (
                self.timing,
                self.by_proposer,
                self.cached_by_proposer,
            )
            rt._charged_keys = self._charged_keys
            self._heads[cand.code] = rt
        return rt

    def run_candidate(self, cand: Candidate, cases: list[Case], name: str | None = None) -> RunResult:
        """`cand` on these cases of the primary suite, where it runs (`runtime`), charged here."""
        rt = self.runtime(cand)
        if rt is self:
            return self.run_suite(self.project.primary, cand.config, cases, name)
        rt._charge = self._charge
        before = (rt.evaluations, rt.reused, rt.judged, rt.verdict_hits)
        try:
            result = rt.run_suite(rt.project.primary, cand.config, cases, name)
        finally:
            with self._count:
                self.evaluations += rt.evaluations - before[0]
                self.reused += rt.reused - before[1]
                self.judged += rt.judged - before[2]
                self.verdict_hits += rt.verdict_hits - before[3]
        self._observe(result, cand.key)
        return result

    @staticmethod
    def _on_best_code(cand: Candidate, best: Candidate) -> None:
        """A config proposer's candidate is a change to the current best: once a code change won, it
        runs on that commit too (a code proposer's candidates name their own)."""
        if cand.code is None and best.code is not None and cand.origin != "code":
            cand.code = best.code
            if "code" in best.meta:
                cand.meta.setdefault("code", best.meta["code"])

    def _all_cached(self, cand: Candidate, cases: list[Case]) -> bool:
        rt = self.runtime(cand)
        return rt.all_cached(rt.project.primary, cand.config, cases)

    # -- spending less ---------------------------------------------------------------------------
    def _observe(self, result: RunResult, key: str | None = None) -> None:
        key = key or config_key(result.config)
        for cid, v in result.scores().items():
            self.observed.setdefault(cid, {})[key] = v

    def settled(self, case_id: str) -> float | None:
        """1.0 if at least `settle_after` distinct configs all fully passed this training case: it says
        little about which candidate is better, so racing skips it (except a random audit share).
        Cases every config fails are never settled: they are what new candidates try to fix, and
        skipping them would hide exactly the improvements being looked for. A candidate that breaks a
        skipped case is still caught by the audit, by validation (never skipped) and by the test gate."""
        seen = self.observed.get(case_id, {})
        return 1.0 if len(seen) >= self.settle_after and all(v >= 1.0 for v in seen.values()) else None

    def _audit(self, cand: Candidate, case_id: str) -> bool:
        h = hashlib.sha256(f"{cand.key}:{case_id}".encode()).digest()
        return h[0] / 256 < self.audit_share

    @staticmethod
    def _group_diffs(
        inc: dict[str, float], cand: dict[str, float], groups: dict[str, str], done_groups
    ) -> list:
        """Per-group mean differences over the groups whose cases are all scored by both."""
        diffs = []
        for ids in done_groups.values():
            shared = [i for i in ids if i in inc and i in cand]
            if shared:
                diffs.append(sum(cand[i] - inc[i] for i in shared) / len(shared))
        return diffs

    def sequential(
        self,
        cand: Candidate,
        cases: list[Case],
        incumbent: RunResult,
        name: str,
        stop_on_win: bool,
    ) -> tuple[RunResult, str | None]:
        """Run `cand` group by group (in a fixed random order) and stop as soon as an anytime-valid
        sequential test on the paired differences reaches a decision: 'loss' once it is clearly worse,
        'win' once clearly better (if `stop_on_win`). Returns the (possibly partial) result and the
        decision, or None when the cases ran out first."""
        suite = self.project.primary
        inc = incumbent.scores()
        by_group: dict[str, list[Case]] = {}
        for c in cases:
            by_group.setdefault(c.group, []).append(c)
        order = sorted(by_group, key=lambda g: hashlib.sha256(f"{name}:{g}".encode()).hexdigest())
        groups = {c.id: c.group for c in cases}
        done: list[Trace] = []
        done_groups: dict[str, list[str]] = {}
        alpha = 1 - self.policy.confidence
        (lo, hi), _ = scale_of(suite.scorer)
        scale = max([hi - lo, *(abs(v) for v in inc.values())])
        for i in range(0, len(order), self.race_chunk):
            chunk_groups = order[i : i + self.race_chunk]
            chunk = [c for g in chunk_groups for c in by_group[g]]
            done.extend(self.run_candidate(cand, chunk, name).traces)
            for g in chunk_groups:
                done_groups[g] = [c.id for c in by_group[g]]
            if i + self.race_chunk >= len(order):
                break
            so_far = RunResult(cand.config, list(done)).scores()
            scale = max([scale, *(abs(v) for v in so_far.values())])
            decision = sequential_decision(self._group_diffs(inc, so_far, groups, done_groups), alpha, scale)
            if decision == "loss" or (decision == "win" and stop_on_win):
                return RunResult(cand.config, done, partial=True), decision
        return RunResult(cand.config, done), None

    def race(self, cand: Candidate, cases: list[Case], incumbent: RunResult) -> tuple[RunResult, bool]:
        """Score `cand` on the training cases, skipping settled cases (except a random audit share),
        and abandon it once it is clearly worse than the incumbent."""
        suite = self.project.primary
        known = self._full_train.get(cand.key)
        if known is not None and {c.id for c in cases} <= {t.case_id for t in known.traces}:
            # a proposer already ran it on every training case: reuse that, don't race it again
            return known, False
        settled = {c.id: self.settled(c.id) for c in cases}
        run_cases = [c for c in cases if settled[c.id] is None or self._audit(cand, c.id)]
        imputed = {c.id: settled[c.id] for c in cases if c not in run_cases}
        self.skipped += len(imputed) * (suite.trials or self.project.trials)
        if self._all_cached(cand, run_cases):  # all of it ran before: reuse it, whole
            hit = self.run_candidate(cand, run_cases, "race")
            hit.imputed = imputed
            return hit, False
        result, decision = self.sequential(cand, run_cases, incumbent, "race", stop_on_win=False)
        result.imputed = imputed
        return result, decision == "loss"

    def validate(
        self, cand: Candidate, val: list[Case], incumbent: RunResult
    ) -> tuple[RunResult, str | None]:
        """Score `cand` on validation, stopping early once the outcome is clear either way."""
        if self._all_cached(cand, val):
            return self.run_candidate(cand, val, "val"), None
        return self.sequential(cand, val, incumbent, "val", stop_on_win=True)

    @staticmethod
    def _record_val(p, config: dict, result: RunResult | None) -> None:
        """A config's result on the whole validation split, for the gate's val check
        (`fiden.evals.valcheck`): a partial one (validation stopped early) is not recorded."""
        from fiden.evals import valcheck

        valcheck.record(p, config, result, "optimize")

    def complete(self, cand: Evaluated, val: list[Case]) -> None:
        """A partial validation run that won becomes the incumbent: finish it, so later candidates are
        compared against every validation case."""
        if cand.val is None or not cand.val.partial:
            return
        have = {t.case_id for t in cand.val.traces}
        rest = [c for c in val if c.id not in have]
        extra = self.run_candidate(cand.candidate, rest, "val") if rest else RunResult(cand.config)
        cand.val = RunResult(cand.config, cand.val.traces + extra.traces)

    def _new_demos(self, config: dict, name: str) -> bool:
        """`name` holds few-shot demos the base config doesn't: a `<param>__examples` holder, or an
        `[fiden:examples]` block in the text."""
        base = self.project.base_config
        value = config.get(name)
        if value == base.get(name) or not isinstance(value, str):
            return False
        if name.endswith("__examples"):
            return bool(value.strip())
        return block(value, EXAMPLES) not in (None, block(str(base.get(name) or ""), EXAMPLES))

    def _without_demos(self, config: dict) -> dict:
        base = self.project.base_config
        out = dict(config)
        for k in self.project.space.names:
            if self._new_demos(config, k):
                out[k] = base.get(k) if k.endswith("__examples") else with_block(
                    config[k], EXAMPLES, block(str(base.get(k) or ""), EXAMPLES) or ""
                )  # fmt: skip
        return out

    def _only_demos(self, config: dict) -> dict:
        """The base config plus `config`'s demos (each in the same place), every other change undone."""
        base = self.project.base_config
        out = dict(base)
        for k in self.project.space.names:
            if self._new_demos(config, k):
                out[k] = config[k] if k.endswith("__examples") else with_block(
                    str(base.get(k) or ""), EXAMPLES, block(config[k], EXAMPLES) or ""
                )  # fmt: skip
        return {**config, **{k: out.get(k) for k in self.project.space.names}}

    def _simplify_steps(
        self, best: dict, base: dict | None = None
    ) -> list[tuple[str, Callable[[dict], dict]]]:
        """What simplification tries, in order (each applied to the best so far). `base`: the config a
        reverted parameter goes back to (default: the base config; a code candidate's own commit's)."""
        base = self.project.base_config if base is None else base
        space = self.project.space
        steps: list[tuple[str, Callable[[dict], dict]]] = []
        demos = [k for k in space.names if self._new_demos(best, k)]
        if demos:
            steps.append((f"drop every few-shot demo ({', '.join(demos)})", self._without_demos))
            if self._only_demos(best) != best:
                steps.append(
                    ("keep only the demos (instructions and other changes back to base)", self._only_demos)
                )
        changed = [k for k in space.names if best.get(k) != base.get(k)]
        for name in sorted(changed, key=lambda k: not space[k].text):
            steps.append((f"revert {name} to the base value", lambda cfg, n=name: {**cfg, n: base.get(n)}))
        return steps

    def _without_code(self, cand: Candidate) -> dict:
        """A code candidate's config changes (from its commit's own config) on the base config."""
        own = self.head(cand).base_config
        return {**self.project.base_config,
                **{k: v for k, v in cand.config.items() if k in self.project.space.names and own.get(k) != v}}  # fmt: skip

    def _simplify(self, state: OptState, val, vgroups, reserve: int) -> None:
        """Ablate the best on validation one step at a time (see the module doc) and keep each step that
        scores no lower than the best so far. A step whose config is the best already or the base config
        (that would undo the whole change, which the search already measured) is skipped. A code
        candidate that also changed the config first tries its config without the code."""
        base = self.project.base_config
        base_key = candidate_key(base)
        trials = self.project.primary.trials or self.project.trials
        cost = trials * len(val)  # at most: validation stops early once a step is clearly worse
        first = state.best.candidate
        reference = self.head(first).base_config if first.code else base

        def config_step(f):
            return lambda c: (f(c.config), c.code)

        steps: list[tuple[str, Callable[[Candidate], tuple[dict, str | None]]]] = [
            (what, config_step(f)) for what, f in self._simplify_steps(first.config, reference)
        ]
        if first.code:
            steps.insert(0, ("revert the code change (keep the config change)",
                             lambda c: (self._without_code(c), None) if c.code else (c.config, c.code)))  # fmt: skip
        for n, (what, apply) in enumerate(steps):
            best = state.best
            cfg, code = apply(best.candidate)
            if candidate_key(cfg, code) in (best.key, base_key):
                continue
            try:
                if code is None:
                    self.project.space.validate(cfg, base)
                else:
                    head = self.head(best.candidate)
                    head.space.validate(cfg, head.base_config)
            except ValueError as exc:
                state.log(f"simplify: {what} -> not a legal config ({exc}); skipped")
                continue
            if not self._affordable(cost, reserve):
                rest = [w for w, _ in steps[n:]]
                state.log(
                    f"budget: simplification stopped after {n} of {len(steps)} steps; the {len(rest)} left "
                    f"({'; '.join(rest)}) need up to {cost} validation runs each; `fiden simplify "
                    "--candidate CONFIG --max-runs N` runs them on their own"
                )
                return
            meta = {"code": best.candidate.meta["code"]} if code and "code" in best.candidate.meta else {}
            cand = Candidate(cfg, "simplify", what, best.key, meta, code=code)
            ev = Evaluated(cand, RunResult(cfg))  # validation only: no training runs
            state.history.append(ev)
            ev.val, decision = self.validate(cand, val, best.val)
            vcmp = paired_compare(best.val.scores(), ev.val.scores(), vgroups)
            ev.vs_parent_val = {**vcmp.to_dict(), "decision": decision}
            head = f"simplify: {what} -> val Δ {vcmp.delta:+.3f}"
            if decision == "loss" or (decision is None and vcmp.delta < 0):
                cand.meta["simplify"] = "needed"
                state.log(head + (", clearly worse" if decision == "loss" else "") + ": kept the change")
                continue
            cand.meta["simplify"] = "not needed"
            self.complete(ev, val)
            state.best = ev
            state.log(head + ": not needed, reverted")

    def simplify_config(self, config: dict) -> OptState:
        """Simplification alone, for a config found earlier (a run whose budget had no room for it):
        the config on the validation cases (cached if that run made them), then the steps of `_simplify`
        while `max_runs` lasts. Never runs a training or test case; gate the result separately."""
        p = self.project
        config = {**p.base_config, **config}
        p.space.validate(config, p.base_config)
        val = p.splits().val
        state = OptState(p.space, dict(p.base_config), None, verbose=self.verbose, behavior=p.behavior)  # type: ignore[arg-type]
        self._charge = ("simplify", "val")
        start = Candidate(config, "candidate", "the config to simplify")
        state.best = Evaluated(start, RunResult(config), val=self.run_suite(p.primary, config, val))
        state.history.append(state.best)
        state.log(f"candidate: val {_pct(state.best.val)}")
        self._charge = ("simplify", "simplify")
        if config != p.base_config:
            self._simplify(state, val, {c.id: c.group for c in val}, reserve=0)
        return state

    # -- budget ---------------------------------------------------------------------------------
    def estimate(self) -> dict:
        """Upper bounds on agent runs, before anything runs. Cached results, racing (dropping a
        candidate once it is clearly worse) and settled training cases make the real count lower."""
        p = self.project
        train, val, test = p.splits()
        t = p.trials
        per = t * (len(train) + len(val))
        guards = 2 * sum((g.trials or t) * len(g.cases) for g in p.guards)
        gate_runs = 2 * t * len(test) + guards if self.gate else 0
        if (
            self.gate and self.paired is not None and test
        ):  # paired-v2 plans the gate's test runs from stored base runs
            from fiden.actions import _paired_plan

            plan = _paired_plan(self, p, test, self.paired, self.early_stop, scale_of(p.scorer)[0])
            gate_runs = plan.alloc.fresh_runs + guards
        # a round evaluates at most max_candidates, and no more than its proposers can make: each one's
        # `per_round` cap (the code proposer's max_proposals), when every proposer has one
        per_round = self.max_candidates
        caps = [getattr(prop, "per_round", None) for prop in self.proposers]
        if caps and all(isinstance(c, int) and not isinstance(c, bool) for c in caps):
            per_round = min(per_round, sum(caps))
        cands = self.rounds * per_round
        if self.max_runs is not None and per > 0:  # the base and the gate are paid first
            cands = min(cands, max(0, (self.max_runs - per - gate_runs) // per))
        # validation runs per step: every param reverted, plus the two demo ablations
        simplify = t * len(val) * (len(p.space.params) + 2) if self.simplify else 0
        total = per * (1 + cands) + simplify + gate_runs
        return {
            "base": per,
            "per_candidate": per,
            "max_candidates": cands,
            "simplify": simplify,
            "gate": gate_runs,
            "max_total": total if self.max_runs is None else min(total, self.max_runs),
        }

    def check_budget(self) -> None:
        """Raise BudgetTooSmall when `max_runs` can't pay for the base config and the gate (cached runs
        count, as they do during the run). Cheap: call it before any expensive setup."""
        est = self.estimate()
        if self.max_runs is not None and est["base"] + est["gate"] > self.max_runs:
            raise BudgetTooSmall(
                f"budget.agent_runs={self.max_runs} is too small: the base config needs {est['base']} runs "
                f"and the gate {est['gate']} (cached runs count too)"
            )

    # -- the loop ---------------------------------------------------------------------------------
    def run(self) -> OptimizationReport:
        with contextlib.ExitStack() as stack:
            if self.checkouts is not None:  # every worktree a code candidate made is removed at the end
                stack.enter_context(self.checkouts)
            try:
                return self._run()
            finally:
                self._heads.clear()

    def _run(self) -> OptimizationReport:
        started = time.time()
        p = self.project
        p.space.validate(p.base_config, p.base_config)
        splits: Splits = p.splits()
        train, val, test = splits
        if not (train and val and test):
            raise ValueError(
                f"need cases in every split (train={len(train)}, val={len(val)}, test={len(test)}); "
                "add cases or change Project.fractions"
            )
        fp = project_fingerprint(p, test)
        est = self.estimate()
        reserve = est["gate"]  # the gate's runs are set aside: a verdict on half a test set is no verdict
        self.check_budget()
        tgroups = {c.id: c.group for c in train}
        vgroups = {c.id: c.group for c in val}
        base = Candidate(dict(p.base_config), "base")
        state = OptState(p.space, dict(p.base_config), None, verbose=self.verbose, behavior=p.behavior)  # type: ignore[arg-type]
        for line in splits.summary():
            state.log(line)
        state.log(f"test fingerprint {fp}")
        power = self.known_power(fp, test) if self.preflight != "off" else None
        if power is not None and power.possible is False:
            why = f"the gate can't accept any change ({self._known_why(power)})"
            if self.preflight == "stop":
                return self._stopped(
                    state, splits, fp, started,
                    f"stopped before searching: {why}. Proceed anyway with preflight='warn' (CLI: --anyway)",
                    power,
                )  # fmt: skip
            state.log(f"WARNING: {why}; searching anyway")
        elif power is not None:
            note = f" ({power.known_note})" if power.known_note else ""
            state.log(f"power, from the gate run on {power.known_from}: {power.summary()}{note}")
        with self.timing.phase("base (train + val)"):
            state.best = Evaluated(
                base,
                self.run_suite(p.primary, base.config, train),
                val=self.run_suite(p.primary, base.config, val),
            )
        state.history.append(state.best)
        base_runs = state.best.result.traces + state.best.val.traces
        if base_runs and not [t for t in base_runs if not t.outcome.get("unavailable")]:
            reason = str(base_runs[-1].outcome.get("detail", "")).removeprefix("not run: ")
            return self._stopped(
                state, splits, fp, started, f"no base run could be made: {reason}. Re-run to resume; "
                "finished runs are cached"
            )  # fmt: skip
        state.log(f"base config: train {_pct(state.best.result)}, val {_pct(state.best.val)}")
        self._record_val(p, base.config, state.best.val)
        if self.preflight != "off" and power is None:  # no earlier gate to go by: estimate from train + val
            power = self.estimated_power(state.best.result, state.best.val, splits)
            if power.unlikely:
                state.log(f"WARNING: the gate most likely can't accept any change: {power.summary()}")
                state.log(
                    f"WARNING: {power.advice(len({c.group for c in train + val + test}), splits.pinned)}"
                )
                if self.preflight == "stop":
                    return self._stopped(
                        state, splits, fp, started,
                        "stopped before searching: the gate most likely can't accept any change "
                        f"({power.summary()}). Proceed anyway with preflight='warn' (CLI: --anyway)",
                        power,
                    )  # fmt: skip
            else:
                state.log(f"power: {power.summary()}")

        trials = p.primary.trials or p.trials
        access = TrainAccess(self, train, reserve, trials * len(val))
        access.seed(state.best.result)
        self._full_train.setdefault(base.key, state.best.result)
        self.timing.switch("search (train + val)")
        misses = 0  # rounds in a row without a win
        budget_stop = nothing_new = False  # why the search ended, when it did before the last round
        for rnd in range(1, self.rounds + 1):
            # Interleave proposers before capping, so a prolific one (a sweep) can't starve the others.
            access.code = state.best.candidate.code  # after a code change won, configs run on its commit
            access.seed(state.best.result)
            view = state.for_proposers(access)
            queues = []
            for prop in self.proposers:
                # the least one of its candidates needs: a candidate a proposer ran on all of train
                # needs only val; a new commit needs a candidate's full runs
                need = est["per_candidate"] if getattr(prop, "fresh_candidates", False) else trials * len(val)
                if not self._affordable(need, reserve):
                    state.log(f"budget: round {rnd}: {prop.name} proposer skipped: "
                              f"{max(0, self.max_runs - self.charged - reserve)} agent runs are left after the {reserve} kept for the gate, "
                              f"and one of its candidates needs up to {need}")  # fmt: skip
                    continue
                self._charge = (prop.name, "search")
                queues.append(list(prop.propose(view)))
            if not queues:
                budget_stop = True
                break
            cands: list[Candidate] = []
            for c in (c for group in itertools.zip_longest(*queues) for c in group if c is not None):
                self._on_best_code(c, state.best.candidate)
                if (
                    len(cands) < self.max_candidates
                    and not state.seen(c.key)
                    and all(c.key != x.key for x in cands)
                ):
                    cands.append(c)
            if not cands:
                state.log(f"round {rnd}: no new candidates")
                nothing_new = True
                break
            round_best: Evaluated | None = None
            out_of_budget = False
            for c in cands:
                # at most every train case and every val case (validating, then completing a win, together
                # run each val case once); a candidate a proposer ran on all of train needs only val
                need = trials * len(val) if c.key in self._full_train else est["per_candidate"]
                if not self._affordable(need, reserve):
                    state.log(
                        f"budget: stopping the search after {self.charged} of {self.max_runs} agent runs; "
                        f"{reserve} are kept for the gate, and the next candidate needs up to {need}"
                    )
                    out_of_budget = budget_stop = True
                    break
                self._charge = (c.origin, "race")
                res, pruned = self.race(c, train, state.best.result)
                if (why := _unmade(res)) is not None:
                    return self._stopped(state, splits, fp, started, why, power)
                self._observe(res, c.key)
                cmp = paired_compare(state.best.result.scores(), res.scores(), tgroups)
                ev = Evaluated(c, res, pruned, cmp.to_dict())
                state.history.append(ev)
                head = f"round {rnd}: [{c.origin}] {c.rationale[:90]} -> "
                if pruned or cmp.delta <= 0:
                    state.log(head + ("pruned" if pruned else f"train {res.mean:.1%} (Δ {cmp.delta:+.3f})"))
                    continue
                self._charge = (c.origin, "val")
                ev.val, decision = self.validate(c, val, state.best.val)
                if (why := _unmade(ev.val)) is not None:
                    return self._stopped(state, splits, fp, started, why, power)
                vcmp = paired_compare(state.best.val.scores(), ev.val.scores(), vgroups)
                ev.vs_parent_val = {**vcmp.to_dict(), "decision": decision}
                better = decision == "win" or (decision is None and vcmp.delta > 0)
                early = f", stopped early: clear {decision}" if decision else ""
                note = "" if better else "  (train only: overfitting, dropped)"
                state.log(
                    head + f"train {res.mean:.1%} (Δ {cmp.delta:+.3f}), val Δ {vcmp.delta:+.3f} "
                    f"on {vcmp.n} groups{early}{note}"
                )
                if better and (round_best is None or vcmp.delta > round_best.vs_parent_val["delta"]):
                    round_best = ev
            if round_best is None:
                misses += 1
                if out_of_budget:
                    break
                if misses >= self.patience:
                    state.log(f"round {rnd}: nothing beat the current best on validation; stopping")
                    break
                state.log(f"round {rnd}: nothing beat the current best on validation; trying again "
                          f"({misses} of {self.patience} rounds without a win)")  # fmt: skip
                continue
            misses = 0
            self._charge = (round_best.candidate.origin, "val")
            self.complete(round_best, val)
            state.best = round_best
            state.log(
                f"round {rnd}: new best: val {round_best.val.mean:.1%} ({round_best.candidate.rationale[:80]})"
            )
            if out_of_budget:
                break

        self._charge = ("simplify", "simplify")
        self.timing.switch("simplify (val)")
        if not self.simplify:
            state.log("simplify: skipped (simplify is off)")
        elif state.best.key == base.key:
            state.log(
                "simplify: skipped: the best config is still the base config, so there is nothing to simplify"
            )
        else:
            self._simplify(state, val, vgroups, reserve)
        self.timing.switch(None)

        best_cfg = state.best.config
        best_code = self._code_record(state.best.candidate)
        if state.best.key != base.key and state.best.candidate.code is None:
            self._record_val(
                p, best_cfg, state.best.val
            )  # so `fiden gate --candidate` on it passes its val check
        base_test = best_test = gate_result = None
        guard_runs: dict[str, tuple[RunResult, RunResult]] = {}
        self._charge = ("gate", "gate")
        if state.best.key != base.key and not self.gate:
            why = "the test split is sealed" if self.sealed else "--no-gate"
            state.log(f"test gate: not run ({why}): no test case was run; `fiden gate` gives the verdict")
        elif state.best.key != base.key:
            from fiden.actions import run_gate  # the one gate: `fiden gate`, MCP and assert_gate run it too

            # run_anyway: a search that got here gates its result even on a split with no room, so the
            # report shows the candidate's test runs; the fingerprint is re-taken against `fp`. A code
            # change is gated as `fiden gate --base/--head` gates one: its runs on its own checkout
            code = state.best.candidate.code is not None
            rt = self.runtime(state.best.candidate)
            if code:
                rt._charge = self._charge
            counts = (rt.evaluations, rt.reused, rt.judged, rt.verdict_hits)
            g = run_gate(p, best_cfg, expected_fingerprint=fp, run_anyway=True, policy=self.policy,
                         early_stop=self.early_stop, seed=self.seed, optimizer=self, record=False,
                         head=rt.project if code else None, head_runtime=rt if code else None,
                         design=self.design, paired=self.paired, effect=_val_gain(state, p))  # fmt: skip
            if code:  # the head's gate runs were made in its runtime: charge them here too
                self.evaluations += rt.evaluations - counts[0]
                self.reused += rt.reused - counts[1]
                self.judged += rt.judged - counts[2]
                self.verdict_hits += rt.verdict_hits - counts[3]
            self.gate_run = g
            base_test, best_test, gate_result = g.base_run, g.candidate_run, g.result
            guard_runs = dict(g.guard_runs)
            verdict = gate_result.verdict
            pr = gate_result.primary  # the same per-group average the verdict and its report use
            state.log(f"test gate: {verdict} ({gate_line(pr, base_test, best_test)})")
            if g.design:  # what the design planned (paired-v2: from stored base runs) and found
                from fiden.evals.design import design_lines

                for line in design_lines(g.design):
                    state.log(f"test gate: design {line}")
            if gate_result.reason:
                state.log(f"test gate: no verdict: {gate_result.reason}")
        elif not any(e.candidate.origin != "base" and e.result.traces for e in state.history):
            if nothing_new and not budget_stop:
                state.log(
                    "no candidate was evaluated: "
                    + (
                        "the proposers proposed nothing new"
                        if state.best.result.failures()
                        else "the current best has no training failures for the proposers to learn from, "
                        "so nothing was proposed"
                    )
                )
            else:
                short = est["per_candidate"] + reserve + self.charged
                state.log(
                    "no candidate was evaluated: the budget ran out before the first one"
                    + (f" (--max-runs {short} would evaluate one)" if self.max_runs is not None else "")
                )
        else:
            state.log("no candidate beat the base config on validation")
        return OptimizationReport(
            p.name,
            dict(p.base_config),
            best_cfg,
            [c.id for c in train],
            [c.id for c in val],
            [c.id for c in test],
            state.history,
            base_test,
            best_test,
            gate_result,
            guard_runs,
            fp,
            state.messages,
            time.time() - started,
            splits.summary(),
            self._cost(state, train, val, test, gated=gate_result is not None),
            power,
            proposers=self._summaries(),
            best_code=best_code,
        )

    def _code_record(self, cand: Candidate) -> dict | None:
        """What the report says about a code winner: its `meta["code"]`, and its diff from the base
        commit (`patch`, `stat`)."""
        if cand.code is None:
            return None
        from fiden.certify import _git

        rec = {
            k: v for k, v in (cand.meta.get("code") or {}).items() if k != "config"
        }  # the config is best_config
        rec["commit"] = cand.code
        if self.checkouts is not None:
            base = rec.get("base") or self.checkouts.base()
            rec["base"] = base
            repo = self.checkouts.repo
            rec["patch"] = _git(repo, "diff", "--no-color", "--no-ext-diff", base, cand.code).stdout
            rec["stat"] = _git(repo, "diff", "--stat", "--no-color", base, cand.code).stdout.rstrip()
            rec["files"] = _git(repo, "diff", "--name-only", base, cand.code).stdout.split()
        return rec

    def _summaries(self) -> dict:
        return {
            prop.name: prop.summary() for prop in self.proposers if callable(getattr(prop, "summary", None))
        }

    def estimated_power(self, base_train: RunResult, base_val: RunResult, splits: Splits) -> Power:
        """Before any test run: what the gate could certify, from the base config's cached runs on the
        test split when there are any (`cached_test_power`), else from its train and validation
        scores (the test outcomes are not read)."""
        cached = self.cached_test_power(splits.test)
        if cached is not None:
            return cached
        seen = {**base_train.scores(), **base_val.scores()}
        groups = {c.id: c.group for c in splits.train + splits.val}
        (_, top), _ = scale_of(self.project.scorer)
        return estimate(len({c.group for c in splits.test}), seen, groups, self.policy, top=top)

    def cached_test_power(self, test: list[Case]) -> Power | None:
        """What the gate could certify, from the base config's runs on the test split that the result
        cache holds (an earlier eval or gate made them), or None when it holds none. Covering every
        test case, they give the base config's real headroom (`best_case`); covering some, the share
        of those test groups that fail predicts the rest (`estimate`), which train and validation
        predict less well. Only the base config's outcomes are read; the gate runs it on them anyway."""
        p = self.project
        if self.cache is None or not test or not self.cache.cacheable(p.base_config):
            return None
        hits, _ = self.cache.lookup(p, self.scoring_suite(p.primary), p.base_config, test)
        scores = RunResult(dict(p.base_config), list(hits.values())).scores()
        if not scores:
            return None
        groups = {c.id: c.group for c in test}
        (_, top), _ = scale_of(p.scorer)
        if set(scores) >= set(groups):
            power = best_case(scores, groups, self.policy, top=top)
            power.basis = "its cached runs on the test split"
            return power
        covered = len({groups[cid] for cid in scores})
        power = estimate(len(set(groups.values())), scores, groups, self.policy, top=top)
        power.share_of = f"the {covered} test groups it has cached runs on"
        return power

    def known_power(self, fp: str, test: list[Case]) -> Power | None:
        """What the gate could certify, from the base config's own test results in an earlier gate on
        this same test set (same fingerprint) with this same base config, if one saved them. Only
        the base config's outcomes are read; the gate runs them again anyway."""
        known = GateLedger(self.project.workdir).base_results(fp, self.project.base_config)
        scores = known.get("scores") or {}
        if not test or not {c.id for c in test} <= set(scores):
            return None
        scores = {c.id: float(scores[c.id]) for c in test}
        (_, top), _ = scale_of(self.project.scorer)
        power = best_case(scores, {c.id: c.group for c in test}, self.policy, top=top)
        power.known_from = time.strftime("%Y-%m-%d", time.localtime(known.get("at") or 0))
        then, now = known.get("code_version"), self.project.code()
        if then and then != now:
            power.known_note = f"the agent's code has changed since ({then} -> {now})"
        return power

    @staticmethod
    def _known_why(power: Power) -> str:
        if power.needed is None:
            return power.summary()
        why = (
            f"based on the earlier gate run on {power.known_from}: the base config fails {power.headroom} of "
            f"{power.groups} test groups, "
        )
        if power.headroom is not None and power.headroom < power.needed:
            why += f"and the gate needs at least {power.needed} to improve"
        else:  # partial credit: enough groups fall short, but not by enough
            why += f"and even a perfect change would get a CI low of only {power.best_ci_low:+.3f}"
        return why + (f"; {power.known_note}" if power.known_note else "")

    def _stopped(self, state: OptState, splits: Splits, fp: str, started: float, why: str, power=None):
        state.log(why)
        train, val, test = splits
        return OptimizationReport(
            self.project.name, dict(self.project.base_config), dict(self.project.base_config),
            [c.id for c in train], [c.id for c in val], [c.id for c in test], state.history,
            None, None, None, {}, fp, state.messages, time.time() - started, splits.summary(),
            self._cost(state, train, val, test, gated=False), power, why,
        )  # fmt: skip


def _unmade(run: RunResult) -> str | None:
    """Why a candidate's evaluation can't be judged: some of its runs could not be made (a usage limit, a
    server the agent needs is down). Judged on the rest, an outage would prune it, or a candidate could
    leave out its own failures; stopping keeps neither, and a re-run resumes (finished runs are cached)."""
    missing = [t for t in run.traces if t.outcome.get("unavailable")]
    if not missing:
        return None
    detail = str(missing[-1].outcome.get("detail", "")).removeprefix("not run: ")
    return (f"{len(missing)} of {len(run.traces)} of a candidate's runs could not be made ({detail[:300]}); no "
            "candidate is judged on part of its runs. Re-run to resume; finished runs are cached")  # fmt: skip


def _pct(run: RunResult) -> str:
    """A mean over scored runs; never "0.0%" for runs that did not happen."""
    if not run.scores() and not run.imputed:
        return f"n/a ({run.unavailable} of {len(run.traces)} runs could not be made)"
    return f"{run.mean:.1%}"


def optimize(project: Project, proposers: list[Proposer], **kw) -> OptimizationReport:
    return Optimizer(project, proposers, **kw).run()


__all__ = [
    "Evaluated",
    "OptState",
    "OptimizationReport",
    "Optimizer",
    "ResultCache",
    "config_key",
    "optimize",
]


def not_run(*runs) -> tuple[int, int, str]:
    """(runs that could not be run, all runs, the latest reason) across RunResults."""
    traces = [t for r in runs if r is not None for t in r.traces]
    missing = [t for t in traces if t.outcome.get("unavailable")]
    reason = str(missing[-1].outcome.get("detail", "")).removeprefix("not run: ") if missing else ""
    return len(missing), len(traces), reason


def gate_line(pr, *runs) -> str:
    """The gate's numbers, or, when nothing could be compared, why: never "0.0% -> 0.0%" for runs that
    did not happen."""
    missing, total, reason = not_run(*runs)
    if pr.n == 0:
        why = (
            f"{missing} of {total} test runs could not be run: {reason}"
            if missing
            else "no test case was scored"
        )
        return f"nothing to compare: {why}"
    line = f"{pr.baseline:.1%} -> {pr.candidate:.1%}, averaged over {pr.n} case groups"
    return line + (f"; {missing} of {total} test runs could not be run: {reason}" if missing else "")


def _val_gain(state, project) -> float | None:
    """The best candidate's gain over the base config on the validation split, in points of the
    scorer's scale (0..1): what an undecided gate says how many test groups would settle."""
    from fiden.evals.scoring import scale_of
    from fiden.evals.stats import paired_compare

    base = next((e.val for e in state.history if e.candidate.origin == "base" and e.val is not None), None)
    best = state.best.val if state.best is not None else None
    if base is None or best is None or not base.scores() or not best.scores():
        return None
    (lo, hi), _ = scale_of(project.scorer)
    groups = {c.id: c.group for c in project.splits().val}
    return paired_compare(base.scores(), best.scores(), groups).delta / ((hi - lo) or 1.0)
