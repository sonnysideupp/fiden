"""Simulate the gate's early stopping against the fixed gate (`fiden.evals.sequential`).

Each simulated gate has N test groups of one case each, run `trials` times per side (pass/fail per
run; a case scores the mean). The base config passes a case with probability drawn from a mix of
hard cases (5%) and easy ones (80%); the candidate fixes each failing run with probability `effect`
and breaks a passing one with probability `harm`. `effect = harm = 0` is an A/A test: the candidate
is the base config, so every accept is a false accept.

For every scenario it reports, over `--sims` gates:
- the accept rate of the fixed gate (every group), of `exact` early stopping and of `sequential`;
- disagreements with the fixed gate on the same data: sequential accepts the fixed gate rejects,
  and the reverse;
- the mean share of the candidate's test groups each early-stopping mode ran.

    uv run python scripts/sequential_sim.py                 # the table in docs/guides/fast-gates.md
    uv run python scripts/sequential_sim.py --sims 20000 --scenario aa
    uv run python scripts/sequential_sim.py --json out.json

Deterministic: every gate's data comes from its own seed. Runs on `--processes` cores."""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass

from fiden.evals.gate import GatePolicy
from fiden.evals.sequential import GroupSequential, fixed_rule
from fiden.evals.stats import paired_compare, shows_improvement, wilson


@dataclass(frozen=True)
class Scenario:
    name: str
    groups: int
    effect: float = 0.0
    harm: float = 0.0
    trials: int = 2
    hard: float = 0.75  # share of hard cases (the base config passes 5% of their runs)


SCENARIOS = {
    "aa": [Scenario(f"A/A n={n}", n) for n in (10, 20, 37, 80)],
    "power": [
        Scenario(f"effect {e:.2f} n={n}", n, effect=e)
        for n in (20, 37, 80)
        for e in (0.1, 0.2, 0.35, 0.5, 0.7)
    ],
    "harm": [Scenario(f"harm {h:.2f} n={n}", n, harm=h) for n in (37,) for h in (0.2, 0.5)],
    "mixed": [Scenario(f"effect 0.35 harm 0.2 n={n}", n, effect=0.35, harm=0.2) for n in (37, 80)],
}


def _data(s: Scenario, seed: int) -> tuple[dict, dict, dict]:
    rng = random.Random(seed)
    base, cand = {}, {}
    for i in range(s.groups):
        p = 0.05 if rng.random() < s.hard else 0.8
        b = [rng.random() < p for _ in range(s.trials)]
        c = []
        for _ in range(s.trials):
            ok = rng.random() < p
            if not ok and rng.random() < s.effect:
                ok = True
            elif ok and rng.random() < s.harm:
                ok = False
            c.append(ok)
        base[f"c{i}"] = sum(b) / s.trials
        cand[f"c{i}"] = sum(c) / s.trials
    return base, cand, {k: k for k in base}


def _early(mode: str, base, cand, groups, policy, seed: int, batch: int) -> tuple[bool, int]:
    """(accepted, groups run) of an early-stopping gate on this data."""
    g = GroupSequential(base, groups, policy, mode=mode, batch=batch, seed=seed)
    seen: dict[str, float] = {}
    for ids in g.batches():
        seen.update({c: cand[c] for c in ids})
        decision = g.look(seen)
        if decision is not None:
            return decision == "accept", g.state.groups_run
    st = g.state
    if mode == "sequential":
        return st.final_decision == "accept", st.groups_run
    return fixed_rule(base, cand, groups, policy), st.groups_run


def one(args: tuple[Scenario, int, int]) -> dict:
    s, seed, batch = args
    policy = GatePolicy()
    base, cand, groups = _data(s, seed)
    fixed = fixed_rule(base, cand, groups, policy)
    ci_sign = fixed or shows_improvement(
        paired_compare(base, cand, groups), policy.min_delta, policy.confidence
    )
    ex, ex_n = _early("exact", base, cand, groups, policy, seed, batch)
    sq, sq_n = _early("sequential", base, cand, groups, policy, seed, batch)
    return {"fixed": fixed, "ci_sign": ci_sign, "exact": ex, "exact_n": ex_n, "seq": sq, "seq_n": sq_n}


def run(s: Scenario, sims: int, batch: int, processes: int, seed0: int = 0) -> dict:
    jobs = [(s, seed0 + i, batch) for i in range(sims)]
    if processes > 1:
        with ProcessPoolExecutor(processes) as pool:
            rows = list(pool.map(one, jobs, chunksize=64))
    else:
        rows = [one(j) for j in jobs]
    n = len(rows)
    seq_accepts = sum(r["seq"] for r in rows)
    return {
        "scenario": s.name,
        "groups": s.groups,
        "effect": s.effect,
        "harm": s.harm,
        "trials": s.trials,
        "sims": n,
        "batch": batch,
        "fixed_accept": sum(r["fixed"] for r in rows) / n,
        "exact_accept": sum(r["exact"] for r in rows) / n,
        "exact_disagree": sum(r["exact"] != r["fixed"] for r in rows),
        "exact_groups": sum(r["exact_n"] for r in rows) / n / s.groups,
        "seq_accept": seq_accepts / n,
        "seq_accept_upper": wilson(seq_accepts, n)[1],  # 95% upper bound on the true accept rate
        "seq_accept_fixed_reject": sum(r["seq"] and not r["fixed"] for r in rows) / n,
        "seq_accept_ci_sign_reject": sum(r["seq"] and not r["ci_sign"] for r in rows) / n,
        "seq_reject_fixed_accept": sum(r["fixed"] and not r["seq"] for r in rows) / n,
        "seq_groups": sum(r["seq_n"] for r in rows) / n / s.groups,
    }


COLUMNS = [
    ("scenario", "scenario", "{}"),
    ("sims", "gates", "{:,}"),
    ("fixed_accept", "fixed accepts", "{:.2%}"),
    ("exact_accept", "exact accepts", "{:.2%}"),
    ("exact_disagree", "exact ≠ fixed", "{}"),
    ("exact_groups", "exact: groups run", "{:.0%}"),
    ("seq_accept", "sequential accepts", "{:.2%}"),
    ("seq_accept_upper", "(95% upper)", "{:.2%}"),
    ("seq_accept_fixed_reject", "seq accepts, fixed rejects", "{:.2%}"),
    ("seq_accept_ci_sign_reject", "… of which CI + sign test reject", "{:.2%}"),
    ("seq_reject_fixed_accept", "seq rejects, fixed accepts", "{:.2%}"),
    ("seq_groups", "seq: groups run", "{:.0%}"),
]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--sims", type=int, default=10_000)
    ap.add_argument("--scenario", action="append", choices=sorted(SCENARIOS), help="default: all")
    ap.add_argument("--batch", type=int, default=4, help="test groups per look")
    ap.add_argument("--processes", type=int, default=2)
    ap.add_argument("--json", help="also write the rows here")
    a = ap.parse_args(argv)
    rows = []
    print("| " + " | ".join(title for _, title, _ in COLUMNS) + " |")
    print("|" + "---|" * len(COLUMNS))
    for key in a.scenario or list(SCENARIOS):
        for s in SCENARIOS[key]:
            t0 = time.time()
            r = run(s, a.sims, a.batch, a.processes)
            rows.append(r)
            print("| " + " | ".join(fmt.format(r[k]) for k, _, fmt in COLUMNS) + " |", flush=True)
            print(f"  ({time.time() - t0:.0f}s)", file=sys.stderr, flush=True)
            if a.json:
                with open(a.json, "w") as f:
                    json.dump(rows, f, indent=1)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
