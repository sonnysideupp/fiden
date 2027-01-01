"""Simulate the Issues inbox's "caused by deploy" test (`fiden.issues.caused`): how often it names a deploy
the issue's rate did not rise at, and how often it names the right one when a deploy did it.

Each simulated fortnight has `days` of traffic (`per_day` scored runs a day, spread evenly), `deploys`
releases arriving at random times (at least `gap_h` hours apart), each rolled out over `rollout_h` hours
(the old build keeps serving a falling share meanwhile). A run fails with the issue's failure at rate
`p`; scenarios change that:

- `null`: nothing changes. Every naming is false.
- `outage`: the rate rises to `p_after` at a time at least `far_h` hours from every deploy (a provider
  outage, a traffic shift). Every naming is false: the deploys did not do it.
- `deploy`: the rate rises to `p_after` on the runs of deploy number `culprit` (by the build that served
  them). Naming it is right; naming another is false.

The test is looked at after every `look` runs (the monitor looks on every run), and a fortnight counts as
a false naming if any look ever names a deploy it should not: the per-issue error the test bounds by
alpha per week (so by 2 alpha per fortnight, and in practice far less).

    uv run python scripts/issues_sim.py                  # the table in docs/concepts/issues.md
    uv run python scripts/issues_sim.py --sims 2000 --scenario null

Deterministic: each fortnight's data comes from its own seed."""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass

from fiden.issues import caused

HOUR = 3600.0


@dataclass(frozen=True)
class Scenario:
    name: str
    kind: str = "null"  # null | outage | deploy
    p: float = 0.04
    p_after: float = 0.12
    days: int = 14
    per_day: int = 200
    deploys: int = 7
    gap_h: float = 30.0
    rollout_h: float = 3.0
    culprit: int = 4
    far_h: float = 30.0
    look: int = 10
    hours: float = 48.0
    alpha: float = 0.05
    min_runs: int = 20


SCENARIOS = {
    "null": [Scenario("null, 200 runs/day"), Scenario("null, 60 runs/day", per_day=60),
             Scenario("null, p=0.20", p=0.20)],
    "outage": [Scenario("outage 4% -> 12%", kind="outage")],
    "deploy": [Scenario("deploy 4% -> 12%", kind="deploy"), Scenario("deploy 4% -> 8%", kind="deploy", p_after=0.08),
               Scenario("deploy 4% -> 12%, 60 runs/day", kind="deploy", per_day=60),
               Scenario("deploy 0% -> 6% (a new failure)", kind="deploy", p=0.0, p_after=0.06)],
}  # fmt: skip


def _deploy_times(s: Scenario, rng: random.Random) -> list[float]:
    span = s.days * 24 * HOUR
    while True:
        ts = sorted(rng.uniform(12 * HOUR, span - 12 * HOUR) for _ in range(s.deploys))
        if all(b - a >= s.gap_h * HOUR for a, b in zip(ts, ts[1:], strict=False)):
            return ts


def one(args: tuple[Scenario, int]) -> dict:
    s, seed = args
    rng = random.Random(seed)
    deploys = _deploy_times(s, rng)
    change = None
    if s.kind == "outage":
        span = s.days * 24 * HOUR
        for _ in range(1000):
            t = rng.uniform(24 * HOUR, span - 24 * HOUR)
            if all(abs(t - d) >= s.far_h * HOUR for d in deploys):
                change = t
                break
    names = ["r0", *[f"r{i + 1}" for i in range(len(deploys))]]
    runs: list[caused.Run] = []
    n = s.days * s.per_day
    step = 24 * HOUR / s.per_day
    known: dict[str, dict] = {}
    frozen: dict[str, dict] = {}
    false = right = False
    first_right = None
    for i in range(n):
        at = i * step + rng.uniform(0, step)
        # the build that served it: the latest deploy, or during a rollout sometimes the one before
        k = sum(1 for d in deploys if d <= at)
        if (
            k
            and at - deploys[k - 1] < s.rollout_h * HOUR
            and rng.random() > (at - deploys[k - 1]) / (s.rollout_h * HOUR)
        ):
            k -= 1
        rel = names[k]
        rate = s.p
        if s.kind == "outage" and change is not None and at >= change:
            rate = s.p_after
        if s.kind == "deploy" and k >= s.culprit:
            rate = s.p_after
        runs.append(caused.Run(at, rel, rng.random() < rate))
        if (i + 1) % s.look:
            continue
        bounds = caused.boundaries(runs, s.hours, known)
        live = [b for b in bounds if b.at + s.hours * HOUR >= at - step * s.look or b.release not in frozen]
        for t in caused.test(runs, live, s.hours, s.alpha, s.min_runs, now=at, frozen=frozen, p_values=False):
            if not t.named:
                continue
            if s.kind == "deploy" and t.boundary.release == names[s.culprit]:
                right = True
                if first_right is None:
                    first_right = sum(1 for r in runs if r.release == t.boundary.release)
            else:
                false = True
    return {"false": false, "right": right, "runs_to_name": first_right}


def run(s: Scenario, sims: int, processes: int) -> dict:
    jobs = [(s, 1_000_003 * k + 17) for k in range(sims)]
    if processes > 1:
        with ProcessPoolExecutor(processes) as ex:
            out = list(ex.map(one, jobs, chunksize=max(1, sims // (processes * 8))))
    else:
        out = [one(j) for j in jobs]
    delays = sorted(r["runs_to_name"] for r in out if r["runs_to_name"] is not None)
    return {"scenario": s.name, "kind": s.kind, "sims": sims, "false_naming": sum(r["false"] for r in out) / sims,
            "named_right": sum(r["right"] for r in out) / sims if s.kind == "deploy" else None,
            "median_runs_to_name": delays[len(delays) // 2] if delays else None}  # fmt: skip


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--sims", type=int, default=1000)
    ap.add_argument("--scenario", choices=[*SCENARIOS, "all"], default="all")
    ap.add_argument("--processes", type=int, default=4)
    ap.add_argument("--json", help="also write the results here")
    a = ap.parse_args(argv)
    started = time.time()
    rows = []
    for name, group in SCENARIOS.items():
        if a.scenario not in ("all", name):
            continue
        for s in group:
            r = run(s, a.sims, a.processes)
            rows.append(r)
            right = "" if r["named_right"] is None else f"  named the deploy {r['named_right']:.1%}"
            med = (
                ""
                if r["median_runs_to_name"] is None
                else f" (median {r['median_runs_to_name']} of its runs)"
            )
            print(f"{r['scenario']:<36} false naming {r['false_naming']:.2%}{right}{med}", flush=True)
    print(
        f"{a.sims} fortnights per scenario, alpha 0.05 per issue and week, {time.time() - started:.0f}s",
        file=sys.stderr,
    )
    if a.json:
        with open(a.json, "w") as f:
            json.dump(rows, f, indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
