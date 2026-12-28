"""Check `fiden power --plan` (`fiden.evals.plan`) against simulated gates that use the real rule.

Two tables:

1. Power formula vs the gate. For a population of test groups (each one case whose base pass
   probability is drawn from a mix) and a change that fixes a share of the base's failing runs, the
   plan's exact formula predicts the chance of acceptance at n groups. Each prediction is compared
   with `--sims` simulated gates decided by the gate's own code: `fixed_rule` (paired bootstrap CI,
   exact one-sided sign test, few regressions) for a fresh gate, and the continuation rule (mixture
   e-value at alpha, the same bootstrap CI and loss check) for `fiden gate --continue`.
2. The plan's recommendation. A small pilot test set is drawn and the base config's runs on it are
   observed; the plan is made from that pilot alone (as `fiden power --plan` does), and its
   recommended number of added groups is then tried in a simulated gate. Over `--pilots` pilots the
   accept rate is the power the recommendation really delivers, estimation noise included.

    uv run python scripts/power_plan_sim.py              # the tables in docs/guides/to-a-verdict.md
    uv run python scripts/power_plan_sim.py --sims 4000 --pilots 1000

Deterministic: every simulated gate has its own seed."""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass

from fiden.evals.continuation import mixture_evalue
from fiden.evals.gate import GatePolicy
from fiden.evals.plan import Rule, group_outcome, make_plan, mix, power, profile
from fiden.evals.sequential import fixed_rule
from fiden.evals.stats import bootstrap_interval, paired_diffs, wilson


@dataclass(frozen=True)
class Population:
    name: str
    mix: tuple[tuple[float, float], ...]  # (share, base pass probability)
    trials: int
    fix: float  # the change fixes this share of the base's failing runs

    def draw(self, rng: random.Random, hard_only: bool = False) -> float:
        parts = [m for m in self.mix if m[1] < 0.5] if hard_only else list(self.mix)
        total = sum(s for s, _ in parts)
        u = rng.random() * total
        for share, p in parts:
            u -= share
            if u <= 0:
                return p
        return parts[-1][1]

    def outcome(self, hard_only: bool = False):
        parts = [m for m in self.mix if m[1] < 0.5] if hard_only else list(self.mix)
        total = sum(s for s, _ in parts)
        # a weighted mix: repeat each component in proportion to its share (shares are multiples of 0.05)
        outs = []
        for share, p in parts:
            outs += [group_outcome((p,), self.fix, self.trials)] * round(share / total * 20)
        return mix(outs)


POPULATIONS = [
    Population("low base (CrewAI-like)", ((0.75, 0.05), (0.25, 0.8)), 2, 0.5),
    Population("mostly passing (pydantic-ai-like)", ((0.85, 0.98), (0.15, 0.2)), 1, 0.6),
    Population("middling, flaky", ((0.5, 0.3), (0.5, 0.9)), 2, 0.4),
]
SIZES = (10, 20, 40, 80)


def _runs(rng: random.Random, p: float, trials: int) -> float:
    return sum(rng.random() < p for _ in range(trials)) / trials


def _gate_data(pop: Population, n: int, seed: int, hard: int = 0):
    """n groups from the population (the last `hard` from its hard part), base and candidate scores."""
    rng = random.Random(seed)
    base, cand = {}, {}
    for i in range(n):
        p = pop.draw(rng, hard_only=i >= n - hard)
        q = p + pop.fix * (1 - p)
        base[f"g{i:04d}"] = _runs(rng, p, pop.trials)
        cand[f"g{i:04d}"] = _runs(rng, q, pop.trials)
    return base, cand


def continuation_rule(base: dict, cand: dict, policy: GatePolicy, alpha: float) -> bool:
    _, diffs, _, _ = paired_diffs(base, cand, {})
    wins = sum(d > 1e-9 for d in diffs)
    losses = sum(d < -1e-9 for d in diffs)
    if losses > policy.max_loss_share * len(diffs) or mixture_evalue(wins, losses) < 1 / alpha:
        return False
    return bootstrap_interval(diffs, confidence=policy.confidence)[0] > policy.min_delta


def _one_gate(args) -> tuple[bool, bool]:
    pop, n, seed = args
    policy = GatePolicy()
    base, cand = _gate_data(pop, n, seed)
    return fixed_rule(base, cand, {}, policy), continuation_rule(base, cand, policy, policy.alpha)


def _one_pilot(args) -> dict:
    """A pilot of n0 groups: plan from its base runs, then one gate at the recommended size."""
    pop, n0, seed = args
    policy = GatePolicy()
    rng = random.Random(seed)
    scores = {f"g{i:04d}": _runs(rng, pop.draw(rng), pop.trials) for i in range(n0)}
    plan = make_plan(profile(scores, {}, pop.trials), policy, fix=pop.fix, allow_trials=False)
    out = {}
    for opt in plan.options:
        if opt.amount is None:
            out[opt.kind] = None
            continue
        hard = opt.amount if opt.kind == "targeted groups" else 0
        base, cand = _gate_data(pop, n0 + opt.amount, seed + 7_919, hard=hard)
        out[opt.kind] = (opt.amount, fixed_rule(base, cand, {}, policy), "fragile" in opt.note)
    return out


def table_power(sims: int, processes: int) -> list[dict]:
    policy = GatePolicy()
    rows = []
    with ProcessPoolExecutor(processes) as pool:
        for pop in POPULATIONS:
            o = pop.outcome()
            for n in SIZES:
                t0 = time.time()
                res = list(
                    pool.map(_one_gate, [(pop, n, 1_000_003 * n + i) for i in range(sims)], chunksize=32)
                )
                fixed = sum(r[0] for r in res)
                cont = sum(r[1] for r in res)
                row = {
                    "population": pop.name, "trials": pop.trials, "fix": pop.fix, "groups": n, "sims": sims,
                    "fixed_predicted": power(Rule.of(policy), o, n), "fixed_simulated": fixed / sims,
                    "fixed_ci": wilson(fixed, sims),
                    "continue_predicted": power(Rule.of(policy, "continue"), o, n),
                    "continue_simulated": cont / sims, "continue_ci": wilson(cont, sims),
                }  # fmt: skip
                rows.append(row)
                print(f"  ({pop.name} n={n}: {time.time() - t0:.0f}s)", file=sys.stderr, flush=True)
    return rows


def table_plan(pilots: int, n0: int, processes: int) -> list[dict]:
    rows = []
    with ProcessPoolExecutor(processes) as pool:
        for pop in POPULATIONS:
            res = list(pool.map(_one_pilot, [(pop, n0, 5_000_011 + i) for i in range(pilots)], chunksize=8))
            for kind in ("targeted groups", "groups like these"):
                every = [r[kind] for r in res if r.get(kind)]
                for flagged in (False, True):
                    got = [g for g in every if g[2] is flagged]
                    if not got:
                        continue
                    amounts = sorted(a for a, _, _ in got)
                    acc = sum(ok for _, ok, _ in got)
                    rows.append({
                        "population": pop.name, "pilot_groups": n0, "option": kind, "fragile": flagged,
                        "pilots": len(got), "unreachable": sum(1 for r in res if kind in r and r[kind] is None),
                        "median_added": amounts[len(amounts) // 2],
                        "achieved_power": acc / len(got), "achieved_ci": wilson(acc, len(got)),
                    })  # fmt: skip
    return rows


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--sims", type=int, default=1000)
    ap.add_argument("--pilots", type=int, default=400)
    ap.add_argument("--pilot-groups", type=int, default=10)
    ap.add_argument("--processes", type=int, default=4)
    ap.add_argument("--only-plan", action="store_true", help="only the second table")
    ap.add_argument("--json")
    a = ap.parse_args(argv)
    t1 = [] if a.only_plan else table_power(a.sims, a.processes)
    print("| population | trials | fix | groups | fresh gate: predicted | simulated (95% CI) | "
          "continuation: predicted | simulated (95% CI) |")  # fmt: skip
    print("|---|---|---|---|---|---|---|---|")
    for r in t1:
        print(f"| {r['population']} | {r['trials']} | {r['fix']:.0%} | {r['groups']} | {r['fixed_predicted']:.1%} | "
              f"{r['fixed_simulated']:.1%} ({r['fixed_ci'][0]:.1%}–{r['fixed_ci'][1]:.1%}) | "
              f"{r['continue_predicted']:.1%} | {r['continue_simulated']:.1%} "
              f"({r['continue_ci'][0]:.1%}–{r['continue_ci'][1]:.1%}) |")  # fmt: skip
    t2 = table_plan(a.pilots, a.pilot_groups, a.processes)
    print()
    print("| population | pilot groups | option | flagged fragile | pilots | plan unreachable | median groups added | "
          "achieved power (95% CI) |")  # fmt: skip
    print("|---|---|---|---|---|---|---|---|")
    for r in t2:
        print(f"| {r['population']} | {r['pilot_groups']} | {r['option']} | {'yes' if r['fragile'] else 'no'} | "
              f"{r['pilots']} | {r['unreachable']} | "
              f"{r['median_added']} | {r['achieved_power']:.1%} ({r['achieved_ci'][0]:.1%}–{r['achieved_ci'][1]:.1%}) |")  # fmt: skip
    if a.json:
        with open(a.json, "w") as f:
            json.dump({"power": t1, "plan": t2}, f, indent=1)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
