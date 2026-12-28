"""How much the gate's stratified bootstrap shrinks the CI on a test-set version, and whether it
stays valid (`fiden.evals.testsets`, `fiden.evals.stats.bootstrap_interval`).

A test-set version is the parent test set (one stratum) plus a fixed quota of new cases per aimed
failure type (one stratum each). Each simulated gate draws it: `original` groups from the usual mix
(the base passes a case with probability 0.05 or 0.8), and the aimed groups from two failure types
the base passes 5% and 30% of the time. The candidate fixes each failing run with probability `fix`.
Three intervals per gate:

- plain: the paired cluster bootstrap the gate always used;
- design strata: resampled within the parent set and each aim (what fiden uses on a version);
- own-run strata: resampled within "the base passed this group" / "it did not", from the gate's own
  base runs (a CUPED-style adjustment on the same runs would do the same). Not used by fiden: the
  strata depend on the outcomes being compared, and the column shows the interval then covers the
  true effect less often than 95%.

Coverage is of the design's true mean difference (the stratum means weighted by the fixed quotas).
`fix = 0` is an A/A test: there the accept rates are false accepts (gate rule: sign test + CI).

    uv run python scripts/stratified_sim.py
"""

from __future__ import annotations

import argparse
import json
import random
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass

from fiden.evals.gate import GatePolicy
from fiden.evals.stats import bootstrap_interval, sign_test_greater, wilson


@dataclass(frozen=True)
class Design:
    name: str
    original: int
    aims: tuple[tuple[int, float], ...]  # (groups, base pass probability) per aim
    fix: float
    trials: int = 2


DESIGNS = [
    Design("A/A, 12 + 2 x 12", 12, ((12, 0.05), (12, 0.3)), 0.0),
    Design("fix 0.3, 12 + 2 x 12", 12, ((12, 0.05), (12, 0.3)), 0.3),
    Design("fix 0.5, 12 + 2 x 12", 12, ((12, 0.05), (12, 0.3)), 0.5),
    Design("A/A, 30 + 2 x 20", 30, ((20, 0.05), (20, 0.3)), 0.0),
    Design("fix 0.3, 30 + 2 x 20", 30, ((20, 0.05), (20, 0.3)), 0.3),
]


def _draw(d: Design, seed: int):
    rng = random.Random(seed)
    rows = []  # (stratum, base pass probability)
    for _ in range(d.original):
        rows.append(("original", 0.05 if rng.random() < 0.75 else 0.8))
    for k, (n, p) in enumerate(d.aims):
        rows += [(f"aim{k}", p)] * n
    diffs, design, own, true = [], [], [], 0.0
    for stratum, p in rows:
        q = p + d.fix * (1 - p)
        b = sum(rng.random() < p for _ in range(d.trials)) / d.trials
        c = sum(rng.random() < q for _ in range(d.trials)) / d.trials
        diffs.append(c - b)
        design.append(stratum)
        own.append("base passed" if b > 0 else "base failed")
    # the design's estimand: the original stratum's mean over its population mix, aims exactly
    mu = {"original": d.fix * (0.75 * 0.95 + 0.25 * 0.2)}
    mu.update({f"aim{k}": d.fix * (1 - p) for k, (_, p) in enumerate(d.aims)})
    true = sum(mu[s] for s in design) / len(design)
    return diffs, design, own, true


def one(args) -> dict:
    d, seed = args
    diffs, design, own, true = _draw(d, seed)
    policy = GatePolicy()
    wins = sum(x > 1e-9 for x in diffs)
    losses = sum(x < -1e-9 for x in diffs)
    sign = sign_test_greater(wins, losses) <= policy.alpha + 1e-12 and losses <= policy.max_loss_share * len(
        diffs
    )
    out = {}
    for name, strata in (("plain", None), ("design", design), ("own", own)):
        lo, hi = bootstrap_interval(diffs, resamples=2000, strata=strata)
        out[name] = (hi - lo, lo <= true <= hi, sign and lo > policy.min_delta)
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--sims", type=int, default=1000)
    ap.add_argument("--processes", type=int, default=4)
    ap.add_argument("--json")
    a = ap.parse_args(argv)
    print("| design | gates | CI width: plain | design strata | (ratio) | coverage: plain | design strata | "
          "own-run strata | accepts: plain | design strata |")  # fmt: skip
    print("|---|---|---|---|---|---|---|---|---|---|")
    rows = []
    with ProcessPoolExecutor(a.processes) as pool:
        for d in DESIGNS:
            res = list(pool.map(one, [(d, 9_000_011 * (i + 1)) for i in range(a.sims)], chunksize=16))
            n = len(res)
            row = {"design": d.name, "sims": n}
            for m in ("plain", "design", "own"):
                row[f"{m}_width"] = sum(r[m][0] for r in res) / n
                row[f"{m}_cover"] = sum(r[m][1] for r in res) / n
                acc = sum(r[m][2] for r in res)
                row[f"{m}_accept"], row[f"{m}_accept_upper"] = acc / n, wilson(acc, n)[1]
            rows.append(row)
            print(f"| {d.name} | {n:,} | {row['plain_width']:.3f} | {row['design_width']:.3f} | "
                  f"({row['design_width'] / row['plain_width']:.2f}) | {row['plain_cover']:.1%} | "
                  f"{row['design_cover']:.1%} | {row['own_cover']:.1%} | {row['plain_accept']:.1%} | "
                  f"{row['design_accept']:.1%} |", flush=True)  # fmt: skip
    if a.json:
        with open(a.json, "w") as f:
            json.dump(rows, f, indent=1)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
