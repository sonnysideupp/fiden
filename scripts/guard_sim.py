"""Simulate gates with a guard suite: what the verdict says when the guard is unchanged, churned, or
broken, at several guard sizes, through the gate's own decision code (`fiden.evals.gate.gate`, the
paired-v2 design).

Each simulated gate draws pass/fail runs from per-case rates: the test split is gate_v2_sim's
synthetic profile (101 cases in 79 groups, most always or never passing; 2 trials a case and arm),
and the guard suite has `n` cases of the same mix (1 trial a case and arm, as `fiden gate` runs a
guard). The candidate's test rates are the base's (A/A) or fix a share of each case's failing runs;
its guard rates are the base's ("guard unchanged"), break a share of each guard case's passing runs
("guard broken b": a planted guard regression), or break and fix equal shares ("guard churn").

The table counts ACCEPTED, REJECTED and INCONCLUSIVE. Run it against the code before the guard rule
changed and after (`PYTHONPATH=<other checkout>/src python scripts/guard_sim.py ...`): only the
gate's verdict is read, so the same script measures both.

    python scripts/guard_sim.py --sims 1000 --processes 4
    python scripts/guard_sim.py --sims 20 --sizes 8    # quick

Deterministic: gate i of a scenario uses seed i."""

from __future__ import annotations

import argparse
import json
import multiprocessing
import random
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

from fiden.evals.cases import Case
from fiden.evals.design import PairedV2
from fiden.evals.gate import gate
from fiden.evals.runner import RunResult
from fiden.evals.stats import wilson
from fiden.tracing import Trace


def _profile() -> tuple[list, dict[str, float]]:
    """gate_v2_sim's synthetic test profile (scripts/gate_v2_sim.py, loaded by path)."""
    import importlib.util

    if "gate_v2_sim" not in sys.modules:
        spec = importlib.util.spec_from_file_location(
            "gate_v2_sim", Path(__file__).with_name("gate_v2_sim.py")
        )
        module = importlib.util.module_from_spec(spec)
        sys.modules["gate_v2_sim"] = module
        spec.loader.exec_module(module)
    prof = sys.modules["gate_v2_sim"].synthetic()
    return prof.cases, prof.base


def guard_rates(n: int, seed: int = 11) -> dict[str, float]:
    """n guard cases with the test profile's mix: 45% nearly always pass, 25% nearly never, the rest between."""
    rng = random.Random(seed)
    out = {}
    for i in range(n):
        r = rng.random()
        out[f"g{i:04d}"] = (rng.uniform(0.93, 0.99) if r < 0.45 else rng.uniform(0.01, 0.07) if r < 0.7
                            else rng.uniform(0.2, 0.8))  # fmt: skip
    return out


@dataclass(frozen=True)
class Scenario:
    name: str
    fix: float  # share of each test case's failing runs the candidate fixes (0: A/A on the test split)
    brk: float = 0.0  # share of each guard case's passing runs the candidate breaks
    gfix: float = 0.0  # share of each guard case's failing runs it fixes


SCENARIOS = [
    Scenario("test A/A, guard unchanged", 0.0),
    Scenario("test +fix 0.35, guard unchanged", 0.35),
    Scenario("test +fix 0.35, guard churn (break 0.1, fix 0.1)", 0.35, 0.1, 0.1),
    Scenario("test +fix 0.35, guard broken 0.1", 0.35, 0.1),
    Scenario("test +fix 0.35, guard broken 0.3", 0.35, 0.3),
    Scenario("test A/A, guard broken 0.3", 0.0, 0.3),
]


def _runs(rng: random.Random, rates: dict[str, float], trials: int, side: str) -> RunResult:
    traces = []
    for cid, p in rates.items():
        for k in range(trials):
            s = 1.0 if rng.random() < p else 0.0
            traces.append(Trace(f"{side}-{cid}-{k}", "run", {}, case_id=cid, meta={"trial": k},
                                outcome={"score": s, "passed": s >= 1}))  # fmt: skip
    return RunResult({"side": side}, traces)


def one_gate(job: tuple, seed: int) -> str:
    cases, base, n, sc, draws = job
    rng = random.Random(seed)
    cand = {c: p + sc.fix * (1 - p) for c, p in base.items()}
    gb = guard_rates(n)
    gc = {c: p * (1 - sc.brk) + (1 - p) * sc.gfix for c, p in gb.items()}
    test = [Case(c.id, {}, meta={"group": c.group}) for c in cases]
    g_cases = [Case(c, {}) for c in gb]
    guards = {"guard": (_runs(rng, gb, 1, "gb"), _runs(rng, gc, 1, "gc"), g_cases)}
    paired = {"design": PairedV2(draws=draws), "plan": {}, "tags": {c.id: [] for c in test}}
    r = gate(_runs(rng, base, 2, "b"), _runs(rng, cand, 2, "c"), test, guards=guards, paired=paired, trials=2)
    return r.verdict


def _chunk(job: tuple, seeds: list[int]) -> list[str]:
    return [one_gate(job, s) for s in seeds]


def run_rows(sims: int, sizes: list[int], draws: int, processes: int, only: str | None = None, out=None):
    out = out or sys.stdout
    cases, base = _profile()
    rows = []
    print("| scenario | guard cases | gates | ACCEPTED | REJECTED | INCONCLUSIVE |", file=out)
    print("|---|---|---|---|---|---|", file=out)
    for sc in SCENARIOS:
        if only and only not in sc.name:
            continue
        for n in sizes:
            t0 = time.time()
            job = (cases, base, n, sc, draws)
            chunks = [list(range(i, sims, processes)) for i in range(processes)]
            if processes > 1:
                with ProcessPoolExecutor(processes, mp_context=multiprocessing.get_context("spawn")) as pool:
                    verdicts = [v for part in pool.map(_chunk, [job] * processes, chunks) for v in part]
            else:
                verdicts = _chunk(job, chunks[0])
            counts = {v: verdicts.count(v) for v in ("ACCEPTED", "REJECTED", "INCONCLUSIVE")}
            counts["INCONCLUSIVE"] += verdicts.count("INSUFFICIENT_EVIDENCE")

            def cell(k: int) -> str:
                lo, hi = wilson(k, sims)
                return f"{k / sims:.1%} ({lo:.1%}-{hi:.1%})"

            rows.append({"scenario": sc.name, "guard_cases": n, "gates": sims, **counts,
                         "seconds": round(time.time() - t0, 1)})  # fmt: skip
            print(f"| {sc.name} | {n} | {sims:,} | {cell(counts['ACCEPTED'])} | {cell(counts['REJECTED'])} | "
                  f"{cell(counts['INCONCLUSIVE'])} |", file=out, flush=True)  # fmt: skip
    return rows


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--sims", type=int, default=1000, help="gates per scenario and guard size")
    ap.add_argument("--sizes", type=int, nargs="+", default=[8, 30, 100, 300], help="guard suite sizes")
    ap.add_argument("--draws", type=int, default=1000, help="relabellings per permutation test")
    ap.add_argument("--processes", type=int, default=1)
    ap.add_argument("--only", help="the scenarios whose name contains this")
    ap.add_argument("--json", type=Path)
    a = ap.parse_args(argv)
    import fiden

    print(f"fiden at {Path(fiden.__file__).parent}; {a.draws} relabellings per test\n")
    rows = run_rows(a.sims, a.sizes, a.draws, a.processes, a.only)
    if a.json:
        a.json.write_text(json.dumps({"rows": rows, "draws": a.draws}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
