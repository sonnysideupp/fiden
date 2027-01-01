"""Simulate `fiden monitor`'s drift test (`fiden.drift`): false alarms under repeated looks, and detection.

Each simulated epoch has a frozen reference window of `ref` scored runs and a recent window that grows to
`recent` runs, looked at every `every` runs (as `fiden monitor` looks on every run). Runs pass with
probability `p`; a failing run fails with one of several failure types (shares in `TYPES`); some runs also
carry two component verdicts. A/A scenarios draw both windows from the same process, so every alarm is a
false one. Drift scenarios change the process after `change_at` recent runs.

For each scenario, over `--sims` epochs:
- `any alarm`: share of epochs with at least one alarm on any metric (A/A: the family-wise false-alarm
  rate, which the test keeps at most alpha);
- for the pass rate alone, the same test against a naive one: a fixed-sample two-proportion z-test at
  the same alpha, re-run at every look;
- drift: the share of epochs that alarmed on the changed metric, and the median runs from the change to
  the alarm.

    uv run python scripts/drift_sim.py              # the tables in the README
    uv run python scripts/drift_sim.py --sims 4000 --scenario aa
    uv run python scripts/drift_sim.py --json out.json

Deterministic: each epoch's data comes from its own seed. Runs on `--processes` cores."""

from __future__ import annotations

import argparse
import json
import math
import multiprocessing
import random
import statistics
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field

from fiden.drift import DriftPolicy, Observation, Tracker, counts

# failure types' shares of failing runs (the rest fail with a type of their own, rarely seen twice)
TYPES = {"wrong-tool": 0.35, "missing-fact": 0.25, "refused": 0.15, "format": 0.1, "timeout": 0.05}
COMPONENTS = ("planner", "writer")


@dataclass(frozen=True)
class Scenario:
    name: str
    p: float = 0.8  # pass rate
    ref: int = 400
    recent: int = 2000
    every: int = 25  # runs between looks
    drop: float = 0.0  # pass rate falls by this after change_at
    new_type: float = 0.0  # a failure type absent from the reference takes this share of runs after change_at
    change_at: int = 0
    components: bool = True
    types: dict = field(default_factory=lambda: dict(TYPES))


SCENARIOS = {
    "aa": [
        Scenario("A/A p=0.80"),
        Scenario("A/A p=0.95", p=0.95),
        Scenario("A/A p=0.50", p=0.5),
        Scenario("A/A p=0.80, small ref", ref=100),
        Scenario("A/A p=0.80, 5000 recent", recent=5000, every=50),
    ],
    "drop": [
        Scenario(f"pass rate -{d * 100:.0f} pts, change at {c}", drop=d, change_at=c)
        for d in (0.03, 0.05, 0.1)
        for c in (0, 500)
    ]
    + [
        Scenario(f"pass rate -{d * 100:.0f} pts, ref 1500", drop=d, ref=1500) for d in (0.03, 0.05)
    ],  # fmt: skip
    "new": [
        Scenario(f"new failure type at {r:.0%} of runs", new_type=r, change_at=200)
        for r in (0.01, 0.02, 0.05)
    ]
    + [
        Scenario(f"new failure type at {r:.0%}, ref 1500", new_type=r, change_at=200, ref=1500)
        for r in (0.01, 0.02)
    ],
}


def _run(s: Scenario, rng: random.Random, after: bool) -> Observation:
    p = s.p - (s.drop if after else 0.0)
    if after and s.new_type and rng.random() < s.new_type:
        return Observation(0.0, "trace", False, "new-bug", {})
    passed = rng.random() < p
    ftype = None
    if not passed:
        u, acc = rng.random(), 0.0
        for k, share in s.types.items():
            acc += share
            if u < acc:
                ftype = k
                break
        else:
            ftype = f"rare-{rng.randrange(10**6)}"
    comps = {}
    if s.components:
        comps = {"planner": passed or rng.random() < 0.6, "writer": passed or rng.random() < 0.3}
    return Observation(0.0, "trace", passed, ftype, comps)


def _naive(ref: tuple[int, int], now: tuple[int, int], alpha: float) -> bool:
    """A fixed-sample one-sided two-proportion z-test: recent pass rate below the reference's."""
    (x1, n1), (x2, n2) = ref, now
    if not n1 or not n2:
        return False
    pooled = (x1 + x2) / (n1 + n2)
    se = math.sqrt(pooled * (1 - pooled) * (1 / n1 + 1 / n2))
    if se == 0:
        return False
    z = (x2 / n2 - x1 / n1) / se
    return z < -statistics.NormalDist().inv_cdf(1 - alpha)


def one(args: tuple[Scenario, int, float]) -> dict:
    s, seed, alpha = args
    rng = random.Random(seed)
    policy = DriftPolicy(alpha=alpha, min_samples=50, min_effect=0.0)
    ref_obs = [_run(s, rng, False) for _ in range(s.ref)]
    comps = list(COMPONENTS) if s.components else []
    epoch = {"number": 1, "start": 0.0, "reason": "sim", "alpha": alpha, "components": comps,
             "groups": ["pass_rate", *(["components"] if comps else []), "failure_types"],
             "reference": {"from": 0, "to": 0, "counts": counts(ref_obs, comps)}}  # fmt: skip
    tracker = Tracker(epoch, policy)
    ref_pass = (sum(o.passed for o in ref_obs), len(ref_obs))
    first: dict[str, int] = {}  # metric -> the look it first alarmed (a regression)
    improved: dict[str, int] = {}
    naive_alarm = None
    for i in range(1, s.recent + 1):
        tracker.add(_run(s, rng, i > s.change_at))
        if i % s.every and i != s.recent:
            continue
        if (
            naive_alarm is None
            and i >= policy.min_samples
            and _naive(ref_pass, (tracker.passed, tracker.n), alpha)
        ):
            naive_alarm = i
        for c in tracker.comparisons():
            if c.status == "alarm" and c.key not in first:
                first[c.key] = i
            if c.status == "improved" and c.key not in improved:
                improved[c.key] = i
    return {"first": first, "improved": improved, "naive": naive_alarm}


def run(s: Scenario, sims: int, alpha: float, processes: int) -> dict:
    jobs = [(s, 1_000_003 * k + 17, alpha) for k in range(sims)]
    # spawn, not Linux's default fork: forking a multi-threaded process can deadlock the child.
    with ProcessPoolExecutor(processes, mp_context=multiprocessing.get_context("spawn")) as ex:
        res = list(ex.map(one, jobs, chunksize=max(1, sims // (processes * 8))))
    any_alarm = sum(bool(r["first"]) for r in res) / sims
    pr = sum("pass_rate" in r["first"] for r in res) / sims
    naive = sum(r["naive"] is not None for r in res) / sims
    out = {"scenario": s.name, "sims": sims, "alpha": alpha, "any_alarm": any_alarm, "pass_rate_alarm": pr,
           "naive_pass_rate_alarm": naive, "any_improved": sum(bool(r["improved"]) for r in res) / sims}  # fmt: skip
    target = "pass_rate" if s.drop else "failure:new-bug" if s.new_type else None
    if target:
        hits = [r["first"][target] - s.change_at for r in res if target in r["first"]]
        out["detected"] = len(hits) / sims
        out["median_delay"] = statistics.median(hits) if hits else None
        others = sum(any(k != target for k in r["first"]) for r in res) / sims
        out["other_alarms"] = others
    return out


def se(p: float, n: int) -> float:
    return math.sqrt(max(p * (1 - p), 1e-12) / n)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--sims", type=int, default=2000)
    ap.add_argument("--alpha", type=float, default=0.05)
    ap.add_argument("--scenario", choices=[*SCENARIOS, "all"], default="all")
    ap.add_argument("--processes", type=int, default=8)
    ap.add_argument("--json")
    a = ap.parse_args(argv)
    names = list(SCENARIOS) if a.scenario == "all" else [a.scenario]
    rows = []
    t0 = time.time()
    for name in names:
        for s in SCENARIOS[name]:
            r = run(s, a.sims, a.alpha, a.processes)
            rows.append(r)
            line = (f"{r['scenario']:<38} any alarm {r['any_alarm']:6.2%} (±{2 * se(r['any_alarm'], a.sims):.2%})  "
                    f"pass rate: this test {r['pass_rate_alarm']:6.2%}, naive z-test every look "
                    f"{r['naive_pass_rate_alarm']:6.2%}")  # fmt: skip
            if "detected" in r:
                d = r["median_delay"]
                line += f"  | detected {r['detected']:6.1%}, median delay {d if d is not None else '-'} runs"
            print(line, flush=True)
    print(f"{a.sims} epochs per scenario, alpha {a.alpha}, {time.time() - t0:.0f}s", file=sys.stderr)
    if a.json:
        with open(a.json, "w") as f:
            json.dump(rows, f, indent=1)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
