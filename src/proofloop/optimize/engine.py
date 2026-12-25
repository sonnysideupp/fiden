"""The optimization loop.

1. Split cases (by group) into a training half the optimizer may look at and a held-out half it never
   sees. Fingerprint the held-out cases and the scorer.
2. Score the base config on the training cases.
3. Each round: proposers suggest candidates from the current best and its failures; each candidate is
   raced on the training cases against the current best (abandoned early once it is clearly worse);
   the best surviving candidate becomes the new best if it is better on paired comparison.
4. Gate the final best against the base config on the held-out cases and on every guard suite.

Every evaluation is cached on disk by (config, cases, scorer, code version), so a re-run, or the gate
in CI, does not pay for the baseline again."""

from __future__ import annotations

import hashlib
import itertools
import json
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

from proofloop.evals.cases import Case, split
from proofloop.evals.gate import GatePolicy, GateResult, fingerprint, gate
from proofloop.evals.runner import RunResult, evaluate
from proofloop.evals.stats import paired_compare
from proofloop.optimize.proposers import Candidate, Proposer
from proofloop.optimize.space import SearchSpace, config_key
from proofloop.project import Project, Suite
from proofloop.tracing.span import Trace


class ResultCache:
    def __init__(self, root: str | Path):
        self.root = Path(root) / "cache"

    def key(self, project: Project, suite: Suite, config: dict, cases: list[Case]) -> str:
        h = hashlib.sha256()
        h.update(json.dumps(config, sort_keys=True, default=str).encode())
        h.update(fingerprint(cases, suite.scorer).encode())
        h.update(f"{project.code_version}|{suite.name}|{suite.trials or project.trials}".encode())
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
    result: RunResult
    pruned: bool = False
    vs_parent: dict | None = None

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

    def log(self, msg: str) -> None:
        self.messages.append(msg)
        if self.verbose:
            print(f"[proofloop] {msg}", flush=True)

    def seen(self, key: str) -> bool:
        return any(e.key == key for e in self.history)


@dataclass
class OptimizationReport:
    project: str
    base_config: dict
    best_config: dict
    train_ids: list[str]
    heldout_ids: list[str]
    history: list[Evaluated]
    baseline_heldout: RunResult | None
    best_heldout: RunResult | None
    gate: GateResult | None
    guards: dict[str, tuple[RunResult, RunResult]]
    fingerprint: str
    messages: list[str]
    elapsed_s: float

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
        race_chunk: int = 10,
        policy: GatePolicy | None = None,
        cache: bool = True,
        verbose: bool = True,
        on_trace: Callable[[Trace], None] | None = None,
    ):
        self.project = project
        self.proposers = proposers
        self.rounds = rounds
        self.max_candidates = max_candidates
        self.race_chunk = race_chunk
        self.policy = policy or GatePolicy()
        self.cache = ResultCache(project.workdir) if cache else None
        self.verbose = verbose
        self.on_trace = on_trace
        self.evaluations = 0  # target runs actually executed (cache hits excluded)

    # -- evaluation -------------------------------------------------------------------------------
    def run_suite(self, suite: Suite, config: dict, cases: list[Case] | None = None) -> RunResult:
        cases = suite.cases if cases is None else cases
        key = None
        if self.cache is not None:
            key = self.cache.key(self.project, suite, config, cases)
            hit = self.cache.get(key)
            if hit is not None:
                return hit
        result = evaluate(
            suite.build or self.project.build,
            config,
            cases,
            suite.scorer,
            trials=suite.trials or self.project.trials,
            workers=self.project.workers,
            cassettes=suite.cassettes,
            name=f"{self.project.name}:{suite.name}",
            on_trace=self.on_trace,
            replay=suite.replay,
        )
        self.evaluations += len(result.traces)
        if key is not None:
            self.cache.put(key, result)
        return result

    def race(self, cand: Candidate, cases: list[Case], incumbent: RunResult) -> tuple[RunResult, bool]:
        """Score `cand` chunk by chunk; stop once its paired CI against the incumbent is entirely below 0."""
        suite = self.project.primary
        if self.cache is not None:
            hit = self.cache.get(self.cache.key(self.project, suite, cand.config, cases))
            if hit is not None:
                return hit, False
        done: list[Trace] = []
        inc = incumbent.scores()
        groups = {c.id: c.group for c in cases}
        for i in range(0, len(cases), self.race_chunk):
            chunk = cases[i : i + self.race_chunk]
            part = evaluate(
                self.project.build,
                cand.config,
                chunk,
                suite.scorer,
                trials=suite.trials or self.project.trials,
                workers=self.project.workers,
                cassettes=suite.cassettes,
                name=f"{self.project.name}:race",
                on_trace=self.on_trace,
                replay=suite.replay,
            )
            self.evaluations += len(part.traces)
            done.extend(part.traces)
            so_far = RunResult(cand.config, done)
            if i + len(chunk) < len(cases) and len(done) >= 2 * self.race_chunk:
                cmp = paired_compare(inc, so_far.scores(), groups, resamples=1000)
                if cmp.ci_high < 0:
                    return so_far, True
        result = RunResult(cand.config, done)
        if self.cache is not None:
            self.cache.put(self.cache.key(self.project, suite, cand.config, cases), result)
        return result, False

    # -- the loop ---------------------------------------------------------------------------------
    def run(self) -> OptimizationReport:
        started = time.time()
        p = self.project
        p.space.validate(p.base_config, p.base_config)
        train, held = split(p.cases, p.holdout)
        if not train or not held:
            raise ValueError(
                f"need cases on both sides of the split (train={len(train)}, held-out={len(held)})"
            )
        fp = fingerprint(held, p.scorer)
        base = Candidate(dict(p.base_config), "base")
        state = OptState(p.space, dict(p.base_config), None, verbose=self.verbose)  # type: ignore[arg-type]
        state.log(f"{p.name}: {len(train)} training cases, {len(held)} held-out (fingerprint {fp})")
        base_train = self.run_suite(p.primary, base.config, train)
        state.best = Evaluated(base, base_train)
        state.history.append(state.best)
        state.log(f"base config: train score {base_train.mean:.1%}")

        for rnd in range(1, self.rounds + 1):
            # Interleave proposers before capping, so a prolific one (a sweep) can't starve the others.
            queues = [list(prop.propose(state)) for prop in self.proposers]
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
            for c in cands:
                res, pruned = self.race(c, train, state.best.result)
                cmp = paired_compare(state.best.result.scores(), res.scores(), {x.id: x.group for x in train})
                ev = Evaluated(c, res, pruned, cmp.to_dict())
                state.history.append(ev)
                tag = "pruned" if pruned else f"{res.mean:.1%}"
                state.log(f"round {rnd}: [{c.origin}] {c.rationale[:90]} -> {tag} (Δ {cmp.delta:+.3f})")
                if (
                    not pruned
                    and cmp.delta > 0
                    and (round_best is None or cmp.delta > round_best.vs_parent["delta"])
                ):
                    round_best = ev
            if round_best is None:
                state.log(f"round {rnd}: nothing beat the current best; stopping")
                break
            state.best = round_best
            state.log(
                f"round {rnd}: new best {round_best.result.mean:.1%} ({round_best.candidate.rationale[:80]})"
            )

        best_cfg = state.best.config
        base_held = best_held = gate_result = None
        guard_runs: dict[str, tuple[RunResult, RunResult]] = {}
        if best_cfg != p.base_config:
            base_held = self.run_suite(p.primary, p.base_config, held)
            best_held = self.run_suite(p.primary, best_cfg, held)
            guards = {}
            for g in p.guards:
                gb, gc = self.run_suite(g, p.base_config), self.run_suite(g, best_cfg)
                guards[g.name] = (gb, gc, g.cases)
                guard_runs[g.name] = (gb, gc)
            gate_result = gate(base_held, best_held, held, self.policy, guards, fp, p.scorer)
            verdict = "ACCEPTED" if gate_result.accepted else "REJECTED"
            state.log(f"held-out gate: {verdict} ({base_held.mean:.1%} -> {best_held.mean:.1%})")
        else:
            state.log("no candidate beat the base config on training cases")
        return OptimizationReport(
            p.name,
            dict(p.base_config),
            best_cfg,
            [c.id for c in train],
            [c.id for c in held],
            state.history,
            base_held,
            best_held,
            gate_result,
            guard_runs,
            fp,
            state.messages,
            time.time() - started,
        )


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
