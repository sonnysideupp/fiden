"""Does continuing a gate on added groups keep the false-accept rate at alpha? (`fiden gate --continue`)

Each simulated gate starts on a small test set and, whenever it has not accepted, adds a batch of new
groups and looks again, up to `looks` times: the most aggressive use of continuation (an honest
user would stop on a rejection; here every non-accept is continued). Two ways to decide at each look:

- naive: re-run the fixed gate (paired bootstrap CI, exact one-sided sign test at alpha, few
  regressions: `fixed_rule`) on everything so far, as if each bigger test set were a fresh one;
- fiden: look 1 is the fixed gate; every later look accepts only when the mixture e-value over all
  groups so far reaches 1 / (alpha - alpha_1), alpha_1 being the exact size of what look 1 could
  have accepted (0 when it could not accept at all), and the same CI and regression checks pass
  (`fiden.evals.continuation`).

Groups are one case each, run `trials` times per side; the base passes a case with probability 0.05
(a share `hard` of cases) or 0.8. The candidate fixes each failing run with probability `effect` and
breaks a passing one with probability `harm`. `effect = harm = 0` is an A/A test and `harm > 0` with
no effect a harmful change: every accept is false.

    uv run python scripts/continuation_sim.py           # the table in docs/guides/to-a-verdict.md
    uv run python scripts/continuation_sim.py --sims 20000

Deterministic: every gate's data comes from its own seed."""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass

from fiden.evals.continuation import GateLooks, Look, decide, fixed_size
from fiden.evals.gate import GatePolicy
from fiden.evals.power import best_case
from fiden.evals.sequential import fixed_rule
from fiden.evals.stats import bootstrap_interval, paired_diffs, wilson


@dataclass(frozen=True)
class Scenario:
    name: str
    first: int  # groups at look 1
    add: int  # groups added per continuation
    looks: int  # looks in all, the first included
    effect: float = 0.0
    harm: float = 0.0
    trials: int = 2
    hard: float = 0.75


SCENARIOS = [
    Scenario("A/A, start 4 (INSUFFICIENT), +8 x 6", 4, 8, 7),
    Scenario("A/A, start 12, +12 x 9", 12, 12, 10),
    Scenario("A/A, start 20, +5 x 20", 20, 5, 21),
    Scenario("harmful (harm 0.2), start 12, +12 x 9", 12, 12, 10, harm=0.2),
    Scenario("effect 0.35, start 4, +8 x 6", 4, 8, 7, effect=0.35),
    Scenario("effect 0.5, start 4, +8 x 6", 4, 8, 7, effect=0.5),
    Scenario("effect 0.35, start 12, +12 x 9", 12, 12, 10, effect=0.35),
]


def _group(rng: random.Random, s: Scenario) -> tuple[float, float]:
    p = 0.05 if rng.random() < s.hard else 0.8
    b = sum(rng.random() < p for _ in range(s.trials)) / s.trials
    c = 0
    for _ in range(s.trials):
        ok = rng.random() < p
        if not ok and rng.random() < s.effect:
            ok = True
        elif ok and rng.random() < s.harm:
            ok = False
        c += ok
    return b, c / s.trials


def one(args: tuple[Scenario, int]) -> dict:
    s, seed = args
    policy = GatePolicy()
    alpha = policy.alpha
    rng = random.Random(seed)
    base: dict[str, float] = {}
    cand: dict[str, float] = {}
    naive_at = fiden_at = None
    looks = GateLooks("sim", alpha)
    for k in range(s.looks):
        for _ in range(s.first if k == 0 else s.add):
            g = f"g{len(base):04d}"
            base[g], cand[g] = _group(rng, s)
        n = len(base)
        if naive_at is None and fixed_rule(base, cand, {}, policy):
            naive_at = n
        if fiden_at is not None:
            continue
        _, diffs, _, _ = paired_diffs(base, cand, {})
        wins = sum(d > 1e-9 for d in diffs)
        losses = sum(d < -1e-9 for d in diffs)
        if k == 0:  # the ordinary gate: what it could have spent
            possible = best_case(base, {}, policy).possible is not False
            if possible and fixed_rule(base, cand, {}, policy):
                fiden_at = n
            spent = fixed_size(wins + losses, alpha) if possible else 0.0
            looks.looks.append(Look(0, "", None, n, wins, losses, "fixed", spent, ""))
            continue
        few = losses <= policy.max_loss_share * n
        ci = bootstrap_interval(diffs, confidence=policy.confidence) if few else (0.0, 0.0)
        if decide(wins, losses, looks, ci, few, policy.min_delta, None).decision == "accept":
            fiden_at = n
    return {"naive": naive_at, "fiden": fiden_at, "alpha_1": looks.fixed_alpha, "max_groups": len(base)}


def run(s: Scenario, sims: int, processes: int) -> dict:
    jobs = [(s, 7_000_003 * (i + 1)) for i in range(sims)]
    with ProcessPoolExecutor(processes) as pool:
        rows = list(pool.map(one, jobs, chunksize=32))
    n = len(rows)
    out = {"scenario": s.name, "sims": n, "null": s.effect == 0}
    for m in ("naive", "fiden"):
        acc = [r[m] for r in rows if r[m] is not None]
        out[f"{m}_accept"] = len(acc) / n
        out[f"{m}_upper"] = wilson(len(acc), n)[1]
        out[f"{m}_groups"] = sum(acc) / len(acc) if acc else None
    out["alpha_1"] = sum(r["alpha_1"] for r in rows) / n
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--sims", type=int, default=2000)
    ap.add_argument("--processes", type=int, default=4)
    ap.add_argument("--json")
    a = ap.parse_args(argv)
    print("| scenario | gates | naive rerun: accepts (95% upper) | fiden --continue: accepts (95% upper) | "
          "mean alpha_1 | groups at accept: naive / fiden |")  # fmt: skip
    print("|---|---|---|---|---|---|")
    rows = []
    for s in SCENARIOS:
        t0 = time.time()
        r = run(s, a.sims, a.processes)
        rows.append(r)

        def g(x):
            return "–" if x is None else f"{x:.0f}"

        print(f"| {r['scenario']} | {r['sims']:,} | {r['naive_accept']:.2%} ({r['naive_upper']:.2%}) | "
              f"{r['fiden_accept']:.2%} ({r['fiden_upper']:.2%}) | {r['alpha_1']:.4f} | "
              f"{g(r['naive_groups'])} / {g(r['fiden_groups'])} |", flush=True)  # fmt: skip
        print(f"  ({time.time() - t0:.0f}s)", file=sys.stderr, flush=True)
    if a.json:
        with open(a.json, "w") as f:
            json.dump(rows, f, indent=1)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
