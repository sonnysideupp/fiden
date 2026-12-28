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

Every evaluation is cached on disk by (config, cases, scorer, code version), so a re-run, or the gate
in CI, does not pay for the baseline again.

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
any other candidate. Runs are attributed to whoever caused them (`cost["by_proposer"]`)."""

from __future__ import annotations

import dataclasses
import hashlib
import itertools
import json
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

from fiden.evals.cases import Case, Splits
from fiden.evals.gate import GateLedger, GatePolicy, GateResult, fingerprint, gate, project_fingerprint
from fiden.evals.power import Power, best_case, estimate
from fiden.evals.runner import Progress, RunResult, evaluate
from fiden.evals.stats import paired_compare, sequential_decision
from fiden.limits import UsageWait
from fiden.optimize.proposers import Candidate, Proposer
from fiden.optimize.space import SearchSpace, config_key
from fiden.optimize.text import EXAMPLES, block, with_block
from fiden.project import Project, Suite
from fiden.tracing.span import Trace


class BudgetTooSmall(ValueError):
    """`max_runs` can't pay for the base config's runs and the gate."""


class ResultCache:
    def __init__(self, root: str | Path):
        self.root = Path(root) / "cache"

    def key(self, project: Project, suite: Suite, config: dict, cases: list[Case]) -> str:
        h = hashlib.sha256()
        h.update(json.dumps(config, sort_keys=True, default=str).encode())
        h.update(fingerprint(cases, suite.scorer).encode())
        # A suite that runs the project's own build with nothing replayed gives the same runs whatever
        # it is called: an end-to-end guard reuses the end-to-end evaluation of the same cases.
        plain = suite.build is None and suite.cassettes is None and not suite.replay
        name = "primary" if plain else suite.name
        h.update(f"{project.code_version}|{name}|{suite.trials or project.trials}".encode())
        return h.hexdigest()[:20]

    def get(self, key: str) -> RunResult | None:
        path = self.root / f"{key}.jsonl"
        if not path.exists():
            return None
        lines = path.read_text().splitlines()
        config = json.loads(lines[0])
        return RunResult(config, [Trace.from_dict(json.loads(x)) for x in lines[1:] if x])

    def put(self, key: str, result: RunResult) -> None:
        self.root.mkdir(parents=True, exist_ok=True)
        body = [json.dumps(result.config, default=str)] + [
            json.dumps(t.to_dict(), default=str) for t in result.traces
        ]
        tmp = self.root / f"{key}.tmp"
        tmp.write_text("\n".join(body) + "\n")
        tmp.replace(self.root / f"{key}.jsonl")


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
        self._traces: dict[str, dict[str, list[Trace]]] = {}  # config key -> case id -> traces
        self.used = 0  # agent runs charged through this access (made, or reused from the cache)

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
        have = self._traces.setdefault(config_key(config), {})
        missing = [self._by_id[i] for i in dict.fromkeys(ids) if i not in have]
        if missing:
            before = self._opt.charged
            fresh = self._opt.run_suite(self._opt.project.primary, config, missing)
            self.used += self._opt.charged - before
            for t in fresh.traces:
                have.setdefault(t.case_id, []).append(t)
        traces = [t for i in dict.fromkeys(ids) for t in have.get(i, [])]
        result = RunResult(config, traces)
        if set(ids) == self.ids:
            self._opt._full_train[config_key(config)] = result
        return result

    def full(self, config: dict) -> RunResult:
        """`config` on every training case."""
        return self.run(config, [c.id for c in self.cases])

    def seed(self, result: RunResult) -> None:
        """Results the optimizer already has for a config on training cases (the current best's)."""
        have = self._traces.setdefault(config_key(result.config), {})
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

    @property
    def improved(self) -> bool:
        return self.best_config != self.base_config


class Optimizer:
    def __init__(
        self,
        project: Project,
        proposers: list[Proposer],
        rounds: int = 3,
        max_candidates: int = 8,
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
    ):
        self.project = project
        self.proposers = proposers
        self.rounds = rounds
        self.max_candidates = max_candidates
        self.race_chunk = race_chunk or max(4, project.workers)
        self.policy = policy or GatePolicy()
        self.cache = ResultCache(project.workdir) if cache else None
        self.verbose = verbose
        self.on_trace = on_trace
        self.evaluations = 0  # target runs actually executed (cache hits excluded)
        self.reused = 0  # runs read from the result cache: charged to max_runs like fresh ones
        self._charged_keys: set[str] = set()  # cache entries already charged in this optimization
        self.judged = 0  # scorer calls that ran (cache_verdicts scorers only)
        self.verdict_hits = 0  # verdicts reused from the verdict cache
        self.skipped = 0  # training runs skipped because the case was settled
        self.settle_after = settle_after  # configs that must agree before a training case is skipped
        self.audit_share = audit_share  # share of settled cases still run, to catch a candidate breaking them
        self.observed: dict[str, dict[str, float]] = {}  # case id -> config key -> score
        self.max_runs = max_runs
        self.simplify = simplify  # drop changed params that don't earn their place (see module doc)
        if preflight not in ("warn", "stop", "off"):
            raise ValueError(f"preflight must be 'warn', 'stop' or 'off', not {preflight!r}")
        self.preflight = preflight
        self.progress = verbose if progress is None else progress
        self.usage_wait = usage_wait
        self.by_proposer: dict[str, dict[str, int]] = {}  # origin -> phase -> agent runs charged
        self.cached_by_proposer: dict[str, int] = {}  # origin -> runs of those reused from the cache
        self._charge: tuple[str, str] = ("base", "base")
        self._full_train: dict[str, RunResult] = {}  # config key -> result on every training case

    # -- evaluation -------------------------------------------------------------------------------
    def run_suite(self, suite: Suite, config: dict, cases: list[Case] | None = None) -> RunResult:
        cases = suite.cases if cases is None else cases
        key = None
        if self.cache is not None:
            key = self.cache.key(self.project, suite, config, cases)
            hit = self.cache.get(key)
            if hit is not None:
                # Runs that never happened (budget, outage) or were never scored are retried, not reused.
                redo = {
                    t.case_id
                    for t in hit.traces
                    if t.outcome.get("unavailable") or t.outcome.get("scorer_error")
                }
                if not redo:
                    self._reuse(key, len(hit.traces))
                    self._observe(hit)
                    return hit
                kept = [t for t in hit.traces if t.case_id not in redo]
                self._reuse(key, len(kept))
                fresh = self._evaluate(suite, config, [c for c in cases if c.id in redo], suite.name)
                result = RunResult(config, kept + fresh.traces)
                self._observe(result)
                self._put(key, result)
                return result
        result = self._evaluate(suite, config, cases, suite.name)
        self._observe(result)
        if key is not None:
            self._put(key, result)
        return result

    @property
    def charged(self) -> int:
        """Runs counted against `max_runs`: made now, or reused from the cache (see the module doc)."""
        return self.evaluations + self.reused

    def _put(self, key: str, result: RunResult) -> None:
        self.cache.put(key, result)
        self._charged_keys.add(key)  # its runs were charged as they were made

    def _reuse(self, key: str, n: int) -> None:
        """Charge `n` runs read from the cache, once per cache entry per optimization."""
        if key in self._charged_keys or not n:
            return
        self._charged_keys.add(key)
        self.reused += n
        who, phase = self._charge
        spent = self.by_proposer.setdefault(who, {})
        spent[phase] = spent.get(phase, 0) + n
        self.cached_by_proposer[who] = self.cached_by_proposer.get(who, 0) + n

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
        }

    # -- spending less ---------------------------------------------------------------------------
    def _observe(self, result: RunResult) -> None:
        key = config_key(result.config)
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

    def _evaluate(self, suite: Suite, config: dict, cases: list[Case], name: str) -> RunResult:
        trials = suite.trials or self.project.trials
        progress = (
            Progress(name, len(cases) * trials, wait=self.usage_wait) if self.progress and cases else None
        )
        if self.project.runner is not None:  # elsewhere: the project's own checkout (fiden.certify)
            part = self.project.runner(suite, config, cases, trials=trials, name=f"{self.project.name}:{name}",
                                       on_trace=self._on_trace(progress), wait=self.usage_wait)  # fmt: skip
        else:
            part = evaluate(
                suite.build or self.project.build,
                config,
                cases,
                suite.scorer,
                trials=trials,
                workers=self.project.workers,
                cassettes=suite.cassettes,
                name=f"{self.project.name}:{name}",
                on_trace=self._on_trace(progress),
                replay=suite.replay,
                wait=self.usage_wait,
            )
        if progress is not None:
            progress.done()
        self.evaluations += len(part.traces)
        who, phase = self._charge
        spent = self.by_proposer.setdefault(who, {})
        spent[phase] = spent.get(phase, 0) + len(part.traces)
        self.judged += sum(t.meta.get("verdict") == "judged" for t in part.traces)
        self.verdict_hits += sum(t.meta.get("verdict") == "cached" for t in part.traces)
        return part

    def _on_trace(self, progress: Progress | None):
        if progress is None:
            return self.on_trace

        def both(t: Trace) -> None:
            progress.tick(t)
            if self.on_trace is not None:
                self.on_trace(t)

        return both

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
        for i in range(0, len(order), self.race_chunk):
            chunk_groups = order[i : i + self.race_chunk]
            chunk = [c for g in chunk_groups for c in by_group[g]]
            done.extend(self._evaluate(suite, cand.config, chunk, name).traces)
            for g in chunk_groups:
                done_groups[g] = [c.id for c in by_group[g]]
            if i + self.race_chunk >= len(order):
                break
            so_far = RunResult(cand.config, list(done))
            decision = sequential_decision(
                self._group_diffs(inc, so_far.scores(), groups, done_groups), alpha
            )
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
        if self.cache is not None:
            key = self.cache.key(self.project, suite, cand.config, run_cases)
            hit = self.cache.get(key)
            if hit is not None:
                self._reuse(key, len(hit.traces))
                hit.imputed = imputed
                return hit, False
        result, decision = self.sequential(cand, run_cases, incumbent, "race", stop_on_win=False)
        result.imputed = imputed
        if decision == "loss":
            return result, True
        if self.cache is not None:
            self._put(self.cache.key(self.project, suite, cand.config, run_cases), result)
        return result, False

    def validate(
        self, cand: Candidate, val: list[Case], incumbent: RunResult
    ) -> tuple[RunResult, str | None]:
        """Score `cand` on validation, stopping early once the outcome is clear either way."""
        suite = self.project.primary
        if self.cache is not None:
            key = self.cache.key(self.project, suite, cand.config, val)
            hit = self.cache.get(key)
            if hit is not None:
                self._reuse(key, len(hit.traces))
                return hit, None
        result, decision = self.sequential(cand, val, incumbent, "val", stop_on_win=True)
        if decision is None and self.cache is not None:
            self._put(self.cache.key(self.project, suite, cand.config, val), result)
        return result, decision

    def complete(self, cand: Evaluated, val: list[Case]) -> None:
        """A partial validation run that won becomes the incumbent: finish it, so later candidates are
        compared against every validation case."""
        if cand.val is None or not cand.val.partial:
            return
        have = {t.case_id for t in cand.val.traces}
        rest = [c for c in val if c.id not in have]
        extra = (
            self._evaluate(self.project.primary, cand.config, rest, "val") if rest else RunResult(cand.config)
        )
        cand.val = RunResult(cand.config, cand.val.traces + extra.traces)
        if self.cache is not None:
            self._put(self.cache.key(self.project, self.project.primary, cand.config, val), cand.val)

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

    def _simplify_steps(self, best: dict) -> list[tuple[str, Callable[[dict], dict]]]:
        """What simplification tries, in order (each applied to the best so far)."""
        base = self.project.base_config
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

    def _simplify(self, state: OptState, val, vgroups, reserve: int) -> None:
        """Ablate the best on validation one step at a time (see the module doc) and keep each step that
        scores no lower than the best so far. A step whose config is the best already or the base config
        (that would undo the whole change, which the search already measured) is skipped."""
        base = self.project.base_config
        trials = self.project.primary.trials or self.project.trials
        cost = trials * len(val)  # at most: validation stops early once a step is clearly worse
        steps = self._simplify_steps(state.best.config)
        for n, (what, apply) in enumerate(steps):
            best = state.best
            cfg = apply(best.config)
            if cfg == best.config or cfg == base:
                continue
            try:
                self.project.space.validate(cfg, base)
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
            cand = Candidate(cfg, "simplify", what, best.key)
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
        gate_runs = 2 * t * len(test) + 2 * sum((g.trials or t) * len(g.cases) for g in p.guards)
        cands = self.rounds * self.max_candidates
        # validation runs per step: every param reverted, plus the two demo ablations
        simplify = t * len(val) * (len(p.space.params) + 2) if self.simplify else 0
        return {
            "base": per,
            "per_candidate": per,
            "max_candidates": cands,
            "simplify": simplify,
            "gate": gate_runs,
            "max_total": per * (1 + cands) + simplify + gate_runs,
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

    def _affordable(self, runs: int, reserve: int) -> bool:
        return self.max_runs is None or self.charged + runs + reserve <= self.max_runs

    # -- the loop ---------------------------------------------------------------------------------
    def run(self) -> OptimizationReport:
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
        if self.preflight != "off" and power is None:  # no earlier gate to go by: estimate from train + val
            power = self.estimated_power(state.best.result, state.best.val, splits)
            if power.unlikely:
                state.log(f"WARNING: the gate most likely can't accept any change: {power.summary()}")
                state.log(f"WARNING: {power.advice(len({c.group for c in train + val + test}))}")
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
        for rnd in range(1, self.rounds + 1):
            # Interleave proposers before capping, so a prolific one (a sweep) can't starve the others.
            access.seed(state.best.result)
            view = state.for_proposers(access)
            queues = []
            for prop in self.proposers:
                self._charge = (prop.name, "search")
                queues.append(list(prop.propose(view)))
            cands: list[Candidate] = []
            for c in (c for group in itertools.zip_longest(*queues) for c in group if c is not None):
                if (
                    len(cands) < self.max_candidates
                    and not state.seen(c.key)
                    and all(c.key != x.key for x in cands)
                ):
                    cands.append(c)
            if not cands:
                state.log(f"round {rnd}: no new candidates")
                break
            round_best: Evaluated | None = None
            out_of_budget = False
            for c in cands:
                # the run, plus completing a win; a candidate a proposer ran on all of train needs only val
                need = trials * len(val) if c.key in self._full_train else 2 * est["per_candidate"]
                if not self._affordable(need, reserve):
                    state.log(
                        f"budget: stopping the search after {self.charged} of {self.max_runs} agent runs; "
                        f"{reserve} are kept for the gate"
                    )
                    out_of_budget = True
                    break
                self._charge = (c.origin, "race")
                res, pruned = self.race(c, train, state.best.result)
                self._observe(res)
                cmp = paired_compare(state.best.result.scores(), res.scores(), tgroups)
                ev = Evaluated(c, res, pruned, cmp.to_dict())
                state.history.append(ev)
                head = f"round {rnd}: [{c.origin}] {c.rationale[:90]} -> "
                if pruned or cmp.delta <= 0:
                    state.log(head + ("pruned" if pruned else f"train {res.mean:.1%} (Δ {cmp.delta:+.3f})"))
                    continue
                self._charge = (c.origin, "val")
                ev.val, decision = self.validate(c, val, state.best.val)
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
                if not out_of_budget:
                    state.log(f"round {rnd}: nothing beat the current best on validation; stopping")
                break
            self._charge = (round_best.candidate.origin, "val")
            self.complete(round_best, val)
            state.best = round_best
            state.log(
                f"round {rnd}: new best: val {round_best.val.mean:.1%} ({round_best.candidate.rationale[:80]})"
            )
            if out_of_budget:
                break

        self._charge = ("simplify", "simplify")
        if self.simplify and state.best.config != p.base_config:
            self._simplify(state, val, vgroups, reserve)

        best_cfg = state.best.config
        base_test = best_test = gate_result = None
        guard_runs: dict[str, tuple[RunResult, RunResult]] = {}
        self._charge = ("gate", "gate")
        if best_cfg != p.base_config:
            base_test = self.run_suite(p.primary, p.base_config, test)
            best_test = self.run_suite(p.primary, best_cfg, test)
            guards = {}
            for g in p.guards:
                gb, gc = self.run_suite(g, p.base_config), self.run_suite(g, best_cfg)
                guards[g.name] = (gb, gc, g.cases)
                guard_runs[g.name] = (gb, gc)
            ledger = GateLedger(p.workdir)
            if {c.id for c in test} <= set(base_test.scores()):  # complete: what the next preflight reads
                ledger.save_base(fp, p.base_config, base_test.scores(), p.code_version)
            uses = record_uses(ledger, fp, best_cfg, p.guards)
            gate_result = gate(
                base_test, best_test, test, self.policy, guards, fp, p.scorer, uses,
                actual_fingerprint=project_fingerprint(p, test),  # re-taken: did anything change since?
            )  # fmt: skip
            verdict = gate_result.verdict
            pr = gate_result.primary  # the same per-group average the verdict and its report use
            state.log(f"test gate: {verdict} ({gate_line(pr, base_test, best_test)})")
            if gate_result.reason:
                state.log(f"test gate: no verdict: {gate_result.reason}")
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
        )

    def _summaries(self) -> dict:
        return {
            prop.name: prop.summary() for prop in self.proposers if callable(getattr(prop, "summary", None))
        }

    def estimated_power(self, base_train: RunResult, base_val: RunResult, splits: Splits) -> Power:
        """Before any test run: what the gate could certify, from the base config's train and
        validation scores (the test outcomes are not read)."""
        seen = {**base_train.scores(), **base_val.scores()}
        groups = {c.id: c.group for c in splits.train + splits.val}
        return estimate(len({c.group for c in splits.test}), seen, groups, self.policy)

    def cached(self, suite: Suite, config: dict, cases: list[Case]) -> RunResult | None:
        """The cached result of `config` on `cases`, if every run in it was made and scored; never
        runs anything and charges nothing."""
        if self.cache is None:
            return None
        hit = self.cache.get(self.cache.key(self.project, suite, config, cases))
        if hit is None or any(
            t.outcome.get("unavailable") or t.outcome.get("scorer_error") for t in hit.traces
        ):
            return None
        return hit

    def known_power(self, fp: str, test: list[Case]) -> Power | None:
        """What the gate could certify, from the base config's own test results in an earlier gate on
        this same test set (same fingerprint) with this same base config, if one saved them. Only
        the base config's outcomes are read; the gate runs them again anyway."""
        known = GateLedger(self.project.workdir).base_results(fp, self.project.base_config)
        scores = known.get("scores") or {}
        if not test or not {c.id for c in test} <= set(scores):
            return None
        scores = {c.id: float(scores[c.id]) for c in test}
        power = best_case(
            scores, {c.id: c.group for c in test}, self.policy, top=max([1.0, *scores.values()])
        )
        power.known_from = time.strftime("%Y-%m-%d", time.localtime(known.get("at") or 0))
        then = known.get("code_version")
        if then and self.project.code_version and then != self.project.code_version:
            power.known_note = f"the agent's code has changed since ({then} -> {self.project.code_version})"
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


def record_uses(
    ledger: GateLedger, fp: str, config: dict, guards: list[Suite], code: str | None = None
) -> int:
    """Record that `config` (run on `code`, when the candidate is a code change) is judged on this
    test set, and on every guard that is itself a test set (`Suite.ledger`); the most uses any of
    them has had."""
    uses = ledger.record(fp, config, code)
    for g in guards:
        if g.ledger:
            uses = max(uses, ledger.record(g.ledger, config, code))
    return uses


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
