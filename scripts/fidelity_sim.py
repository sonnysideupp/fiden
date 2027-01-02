"""Simulate the gate's "sandbox fidelity" check: how often a sandbox passes it, by the kind of agent,
how wrong the sandbox is, the case groups measured and whether production's run-to-run variation
was measured (`retest`), through fiden's own code (`fiden.sandbox.fidelity.estimate` and `check`).

Each simulated measurement draws, for every case, the agent's pass probability p in production
(deterministic: 0 or 1, 60% passing; p = 0.7 on every case; or p ~ beta(.5, .5), mostly near 0 or 1)
and q in the sandbox:

- perfect: q = p;
- slightly wrong (10%) / badly wrong (40%): that share of cases is broken, the sandbox handing the
  agent an input that pushes it to the other outcome (q = 0.05 where p >= 0.5, else 0.95);
- biased, small (-10 pts): every case a little worse, q = max(p - 0.10, 0) (deterministic: a
  passing case fails one time in six): little squared error per case, all of it in one direction.

Production ran each case once (its recorded run) plus `retest` real-tool runs, and each recorded run
is replayed twice (`fiden sandbox fidelity`'s default repeats). A measurement passes "before" when
the fidelity's lower bound reaches the 0.8 floor (`GatePolicy.min_fidelity`), and "after" when the
check (`fiden.sandbox.fidelity.check`) passes with the pass-rate shift's interval also within
±max_shift, for each of `--limits`.

    python scripts/fidelity_sim.py --sims 200 --processes 3
    python scripts/fidelity_sim.py --sims 10 --sizes 50 --only perfect    # quick

Deterministic: measurement i of a cell uses a seed from i and the cell."""

from __future__ import annotations

import argparse
import itertools
import json
import multiprocessing
import random
import sys
import time
import zlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from fiden.evals.stats import wilson
from fiden.sandbox.fidelity import CaseOutcomes, check, estimate
from fiden.tracing import Trace

AGENTS = ("deterministic", "p=0.7", "beta(.5,.5)")
SANDBOXES = ("perfect", "slightly wrong (10%)", "badly wrong (40%)", "biased, small (-10 pts)")
BROKEN = {"slightly wrong (10%)": 0.10, "badly wrong (40%)": 0.40}
FLOOR = 0.8
SIMULATED_RATE = 0.05


def _p(agent: str, r: random.Random) -> float:
    if agent == "deterministic":
        return float(r.random() < 0.6)
    if agent == "p=0.7":
        return 0.7
    return r.betavariate(0.5, 0.5)


def _q(agent: str, sandbox: str, p: float, r: random.Random) -> float:
    if sandbox in BROKEN:
        if r.random() >= BROKEN[sandbox]:
            return p
        q = 0.05 if p >= 0.5 else 0.95
        return float(round(q)) if agent == "deterministic" else q
    if sandbox.startswith("biased"):
        if agent == "deterministic":
            return 0.0 if p == 1.0 and r.random() < 1 / 6 else p
        return max(p - 0.10, 0.0)
    return p


def one(cell: tuple, seed: int, limits: tuple[float, ...]) -> dict:
    agent, sandbox, n, retest = cell
    r = random.Random(seed)
    rows, d, moved = [], [], []
    for i in range(n):
        p = _p(agent, r)
        q = _q(agent, sandbox, p, r)
        d.append((p - q) ** 2)
        moved.append(q - p)
        rec = r.random() < p
        prod = [rec] + [r.random() < p for _ in range(retest)]
        reps = [r.random() < q for _ in range(2)]
        rows.append(CaseOutcomes(f"c{i}", f"c{i}", prod, [(rec, reps)], pass_fail=True))
    est = estimate(rows)
    score = {"share": est.share, "low": est.low, "high": est.high, "cases": est.cases, "groups": est.groups,
             "shift": est.shift, "measured_at": "sim"}  # fmt: skip
    run = [Trace("t", "run", {}, meta={"fidelity": {"backends": {"fake": 1}}})]
    state = {"score": score, "stale": []}
    after = {m: check(run, state, FLOOR, SIMULATED_RATE, m)[0] for m in limits}
    return {"true_fidelity": 1 - sum(d) / n, "true_shift": sum(moved) / n, "low": est.low,
            "shift": est.shift["mean"], "shift_low": est.shift["low"], "shift_high": est.shift["high"],
            "before": est.low >= FLOOR, "after": after}  # fmt: skip


def _chunk(cell: tuple, seeds: list[int], limits: tuple[float, ...]) -> list[dict]:
    return [one(cell, s, limits) for s in seeds]


def _seed(cell: tuple, i: int) -> int:
    return zlib.crc32(repr(cell).encode()) * 10_000 + i


def run_rows(sims: int, sizes: list[int], retests: list[int], limits: tuple[float, ...], processes: int,
             only: str | None = None, out=None) -> list[dict]:  # fmt: skip
    out = out or sys.stdout
    cells = [c for c in itertools.product(AGENTS, SANDBOXES, sizes, retests) if not only or only in c[1]]
    heads = " | ".join(f"after ±{m:.0%}" for m in limits)
    print(f"| agent | sandbox | cases | retest | true fidelity | true shift | before | {heads} |", file=out)
    print("|---|---|---|---|---|---|---|" + "---|" * len(limits), file=out)
    rows = []
    pool = (
        ProcessPoolExecutor(processes, mp_context=multiprocessing.get_context("spawn"))
        if processes > 1
        else None
    )
    try:
        for cell in cells:
            t0 = time.time()
            seeds = [_seed(cell, i) for i in range(sims)]
            parts = [seeds[k::processes] for k in range(processes)] if pool else [seeds]
            if pool:
                res = [
                    x
                    for part in pool.map(_chunk, [cell] * len(parts), parts, [limits] * len(parts))
                    for x in part
                ]
            else:
                res = _chunk(cell, seeds, limits)

            def rate(k: int) -> dict:
                lo, hi = wilson(k, sims)
                return {"rate": round(k / sims, 3), "low": round(lo, 3), "high": round(hi, 3)}

            def mean(key: str, res: list[dict] = res) -> float:
                return round(sum(x[key] for x in res) / sims, 3)

            row = {"agent": cell[0], "sandbox": cell[1], "cases": cell[2], "retest": cell[3], "sims": sims,
                   "true_fidelity": mean("true_fidelity"), "true_shift": mean("true_shift"),
                   "mean_low": mean("low"), "mean_shift": mean("shift"),
                   "mean_shift_halfwidth": round(sum(x["shift_high"] - x["shift_low"] for x in res) / 2 / sims, 3),
                   "before": rate(sum(x["before"] for x in res)),
                   "after": {f"{m:g}": rate(sum(x["after"][m] for x in res)) for m in limits},
                   "seconds": round(time.time() - t0, 1)}  # fmt: skip
            rows.append(row)
            cells_out = " | ".join(f"{row['after'][f'{m:g}']['rate']:.1%}" for m in limits)
            print(f"| {cell[0]} | {cell[1]} | {cell[2]} | {cell[3]} | {row['true_fidelity']:.3f} | "
                  f"{row['true_shift']:+.3f} | {row['before']['rate']:.1%} | {cells_out} |", file=out, flush=True)  # fmt: skip
    finally:
        if pool:
            pool.shutdown()
    return rows


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--sims", type=int, default=200, help="measurements per cell")
    ap.add_argument("--sizes", type=int, nargs="+", default=[50, 150], help="cases (one per group) measured")
    ap.add_argument("--retests", type=int, nargs="+", default=[0, 1], help="real-tool runs per case")
    ap.add_argument("--limits", type=float, nargs="+", default=[0.05, 0.10, 0.15, 0.20, 0.25],
                    help="max_shift values to decide at")  # fmt: skip
    ap.add_argument("--processes", type=int, default=1)
    ap.add_argument("--only", help="the sandboxes whose name contains this")
    ap.add_argument("--json", type=Path)
    a = ap.parse_args(argv)
    import fiden

    print(f"fiden at {Path(fiden.__file__).parent}; fidelity floor {FLOOR}\n")
    rows = run_rows(a.sims, a.sizes, a.retests, tuple(a.limits), a.processes, a.only)
    if a.json:
        a.json.write_text(json.dumps({"rows": rows, "floor": FLOOR, "limits": a.limits}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
