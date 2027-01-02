"""Simulate the paired-v2 gate design against the default one, on a stored eval's own runs.

The per-case truth comes from stored runs: with `--hof DIR` (a fiden work dir with `cache/runs.sqlite`
and a gate's `gate_run.json`), each test case's base pass rate is the empirical-Bayes posterior mean
of every stored run of the gate's base config on it, and the candidate's of the candidate's runs.
The cache is opened read-only (`mode=ro`) and nothing is written anywhere. Without `--hof`, a
synthetic profile shaped like that eval (101 cases in 79 groups, most of them always or never
passing) is used, which is what the tests run.

Each simulated gate draws pass/fail runs from those rates (a parametric bootstrap: cases seen
passing every time still fail now and then, as the posterior says) and decides it three ways:

- `default T=k`: the default design (fiden.evals.sequential.fixed_rule: one-sided sign test at alpha,
  the bootstrap CI's lower bound above 0 and at most 10% of groups worse) on k fresh trials per arm;
- `paired-v2`: allocation from `--history` stored base runs per case of an earlier code version, and
  `--stored` more under the gate's own run key, pooled (fiden.evals.design);
  fresh runs as planned, the drift check on the sampled sentinels, then the stratified permutation test, the
  Benjamini-Hochberg regression rule and the must-pass strata (`compare`);
- `paired-v2 seq`: the same with three group-sequential looks (fiden.evals.paired.PermSequential).

Scenarios (`SCENARIOS`): A/A (the candidate is the base: every accept is a false accept), with
stored runs that classify and pooled ones, only pooled ones, or none; "fix f" (the candidate fixes
a share f of each case's failing runs); the real candidate's rates (from its stored runs); and
"drifted" (the stored base runs come from a base that passed every case `--drift` less often).
For the real gate it also prints what paired-v2 would have planned from the runs stored before it, and
replays the gate's own runs through the paired-v2 statistic.

    python scripts/gate_v2_sim.py --hof ~/Desktop/hof-fiden/data/frozen/fiden --gate gate-luna-t3
    python scripts/gate_v2_sim.py --sims 300                     # synthetic profile
    python scripts/gate_v2_sim.py --sims 300 --margin 0.02       # the sealed gate's margin (fiden.sealed)

Deterministic: gate i of a scenario uses seed i. Monte Carlo tests use `--draws` sign vectors (any
number gives a valid p-value; fewer only lose a little power)."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sqlite3
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, replace
from pathlib import Path
from types import SimpleNamespace as NS

from fiden.evals.design import PairedV2, allocate, blocks, compare, drift_check, group_order
from fiden.evals.gate import GatePolicy
from fiden.evals.paired import PermSequential, group_nulls
from fiden.evals.plan import STEADY_PRIOR, _prior_strength
from fiden.evals.sequential import fixed_rule
from fiden.evals.stats import wilson


# -- the profile ---------------------------------------------------------------------------------------
@dataclass
class Profile:
    cases: list  # NS(id, group, tags)
    base: dict[str, float]  # case -> true pass rate of the base config
    cand: dict[str, float]  # case -> true pass rate of the candidate (the "real" scenario)
    source: str
    base_runs: dict[str, list[float]] | None = None  # stored runs it was estimated from (HOF only)
    cand_runs: dict[str, list[float]] | None = None


def eb_rates(runs: dict[str, list[float]]) -> dict[str, float]:
    """Empirical-Bayes posterior means of per-case pass rates (as fiden.evals.design.allocate)."""
    known = {c: v for c, v in runs.items() if v}
    pooled = sum(sum(v) / len(v) for v in known.values()) / len(known)
    k = _prior_strength([(sum(v), len(v)) for v in known.values()], pooled) or STEADY_PRIOR
    return {c: (sum(v) + k * pooled) / (len(v) + k) for c, v in known.items()}


def synthetic(seed: int = 1) -> Profile:
    """101 cases in 79 groups; 45% nearly always pass, 25% nearly never, the rest in between."""
    rng = random.Random(seed)
    cases, base, cand = [], {}, {}
    for i in range(101):
        cid = f"c{i:03d}"
        cases.append(NS(id=cid, group=f"g{min(i, 78) if i < 79 else rng.randrange(79):02d}",
                        tags=["category:adversarial"] if i in (3, 40) else []))  # fmt: skip
        r = rng.random()
        p = (
            rng.uniform(0.93, 0.99)
            if r < 0.45
            else rng.uniform(0.01, 0.07)
            if r < 0.7
            else rng.uniform(0.2, 0.8)
        )
        base[cid] = p
        cand[cid] = min(1.0, p + 0.3 * (1 - p)) if rng.random() < 0.5 else p
    return Profile(cases, base, cand, f"synthetic (seed {seed})")


def _config_hash(config) -> str:
    return hashlib.sha256(json.dumps(config, sort_keys=True, default=str).encode()).hexdigest()


def load_hof(root: Path, gate: str) -> tuple[Profile, dict]:
    """The test cases, groups and tags of `root/gate/gate_run.json`, and every stored run of its base
    config and its candidate on them (`root/cache/runs.sqlite`, read-only)."""
    from fiden.tracing.codec import decode

    record = json.loads((root / gate / "gate_run.json").read_text())
    cand_cfg = record["candidate"]
    base_cfg = {**cand_cfg, **record["base_values"]}
    want = {_config_hash(base_cfg): "base", _config_hash(cand_cfg): "cand"}
    cases = [NS(id=cid, group=c["group"], tags=list(c["tags"])) for cid, c in sorted(record["cases"].items())]
    ids = {c.id for c in cases}
    gate_traces = {r["trace"] for side in record["runs"].values() for r in side}
    first = min(r["start"] for side in record["runs"].values() for r in side)
    runs = {"base": {}, "cand": {}}
    before = {}  # base runs made before this gate started: what paired-v2 could have planned from
    db = sqlite3.connect(f"file:{root / 'cache' / 'runs.sqlite'}?mode=ro", uri=True)
    try:
        for cid, body in db.execute("SELECT case_id, trace FROM runs"):
            if cid not in ids:
                continue
            t = json.loads(body)
            side = want.get(_config_hash(decode(t["meta"].get("config"))))
            score = (t.get("outcome") or {}).get("score")
            if side is None or score is None:
                continue
            runs[side].setdefault(cid, []).append(float(score))
            if side == "base" and t["trace_id"] not in gate_traces and t["start"] < first:
                before.setdefault(cid, []).append(float(score))
    finally:
        db.close()
    gate_runs = {side: {} for side in ("baseline", "candidate")}
    for side, rows in record["runs"].items():
        for r in rows:
            if r.get("score") is not None and not r.get("unscored"):
                gate_runs[side].setdefault(r["case"], []).append(float(r["score"]))
    prof = Profile(cases, eb_rates(runs["base"]), eb_rates(runs["cand"]), f"{root} ({gate})",
                   runs["base"], runs["cand"])  # fmt: skip
    return prof, {"record": record, "before": before, "gate_runs": gate_runs}


# -- one gate -------------------------------------------------------------------------------------------
def _runs(rng: random.Random, p: float, n: int) -> list[float]:
    return [1.0 if rng.random() < p else 0.0 for _ in range(n)]


def default_gate(prof: Profile, cand: dict[str, float], trials: int, seed: int, alpha: float) -> bool:
    rng = random.Random(seed)
    groups = {c.id: c.group for c in prof.cases}
    b = {c.id: sum(_runs(rng, prof.base[c.id], trials)) / trials for c in prof.cases}
    k = {c.id: sum(_runs(rng, cand[c.id], trials)) / trials for c in prof.cases}
    return fixed_rule(b, k, groups, GatePolicy(confidence=1 - alpha))


def paired_gate(
    prof: Profile, cand: dict[str, float], design: PairedV2, stored_n: int, seed: int, alpha: float,
    sequential: bool = False, drift: float = 0.0, history_n: int = 3, trials: int = 2, margin: float = 0.0,
) -> tuple[bool, int, bool]:  # fmt: skip
    """(accepted, fresh runs made, drift detected) for one simulated paired-v2 gate. Each case has
    `history_n` stored runs of an earlier code version (they classify it) and `stored_n` under the
    gate's own run key (they are pooled, from a base `drift` worse when it drifted)."""
    rng = random.Random(seed)
    cases = prof.cases
    groups = {c.id: c.group for c in cases}
    tags = {c.id: c.tags for c in cases}
    history = {c.id: _runs(rng, max(0.0, prof.base[c.id] - drift), history_n) for c in cases}
    stored = (
        {c.id: _runs(rng, max(0.0, prof.base[c.id] - drift), stored_n) for c in cases} if stored_n else {}
    )
    alloc = allocate(cases, history, {c: list(range(stored_n)) for c in stored}, design, trials=trials)
    fresh = {c.id: _runs(rng, prof.base[c.id], len(alloc.cases[c.id].fresh)) for c in cases}
    made = {c.id: _runs(rng, cand[c.id], alloc.cases[c.id].candidate) for c in cases}
    sampled = [c.id for c in cases if alloc.cases[c.id].sentinel is not None]
    order = group_order(cases, design, alloc)
    blks = blocks(order, design.looks) if sequential else [order]
    first = set(blks[0])
    check = [c for c in sampled if groups[c] in first]
    found = drift_check({c: stored[c] for c in check}, {c: fresh[c][0] for c in check}, design.drift_alpha,
                        draws=1000, seed=seed)  # fmt: skip

    def base_of(cid: str) -> list[float]:  # the sentinel (a sampled case's first fresh run) never compared
        kept = fresh[cid][1:] if alloc.cases[cid].sentinel is not None else fresh[cid]
        return kept if found.drifted else stored.get(cid, []) + kept

    base = {c.id: base_of(c.id) for c in cases}
    if not sequential:
        out = compare(base, made, groups, tags, design, alpha, margin)
        ok = out.improved and not out.too_many_regressions and not out.must_pass_failed
        return ok, alloc.fresh_runs, found.drifted
    seq = PermSequential(
        len(order), looks=len(blks), alpha=alpha, margin=margin, draws=design.draws, seed=design.seed
    )
    ran: set[str] = set()
    runs = 0
    by_group: dict[str, list[str]] = {}
    for c in cases:
        by_group.setdefault(c.group, []).append(c.id)
    for i, blk in enumerate(blks):
        for g in blk:
            for cid in by_group[g]:
                ran.add(cid)
                runs += alloc.cases[cid].runs
        b = {c: base[c] for c in ran}
        k = {c: made[c] for c in ran}
        nulls = group_nulls(b, k, groups, design.draws, design.seed)
        look = seq.look([nulls.get(g) for g in order[: sum(len(x) for x in blks[: i + 1])]])
        if look.decision is None:
            continue
        if look.decision == "accept":
            out = compare(b, k, groups, tags, design, alpha, margin)
            return not out.too_many_regressions and not out.must_pass_failed, runs, found.drifted
        return False, runs, found.drifted
    return False, runs, found.drifted


# -- scenarios ----------------------------------------------------------------------------------------
def fix(prof: Profile, f: float) -> dict[str, float]:
    return {c: p + f * (1 - p) for c, p in prof.base.items()}


@dataclass(frozen=True)
class Scenario:
    name: str
    cand: str  # "base" (A/A), "fix F", "real"
    gates: str = "power"  # "aa": --sims gates, else --power-sims
    drift: float = 0.0  # the stored base runs come from a base this much worse
    history: int = 3  # stored runs per case of an earlier code version (they classify)
    stored: int = 3  # stored runs per case under the gate's run key (they are pooled)


SCENARIOS = [
    Scenario("A/A", "base", "aa"),
    Scenario("A/A, only pooled runs stored (nothing classifies)", "base", "aa", history=0),
    Scenario("A/A, nothing stored", "base", history=0, stored=0),
    Scenario("A/A, stored base drifted", "base", drift=0.15),
    Scenario("fix 0.2 of failing runs", "fix 0.2"),
    Scenario("fix 0.35 of failing runs", "fix 0.35"),
    Scenario("the real candidate's rates", "real"),
]


def _cand(prof: Profile, spec: str) -> dict[str, float]:
    if spec == "base":
        return dict(prof.base)
    if spec == "real":
        return dict(prof.cand)
    return fix(prof, float(spec.split()[1]))


def _chunk(job: tuple, seeds: list[int]) -> dict:
    prof, cand, design, stored, alpha, drift, history, trials, margin = job
    kw = dict(drift=drift, history_n=history, trials=trials, margin=margin)
    return {"d1": sum(default_gate(prof, cand, 1, s, alpha) for s in seeds),
            "dk": sum(default_gate(prof, cand, trials, s, alpha) for s in seeds),
            "fixed": [paired_gate(prof, cand, design, stored, s, alpha, **kw) for s in seeds],
            "seq": [paired_gate(prof, cand, design, stored, s, alpha, sequential=True, **kw) for s in seeds]}  # fmt: skip


def run_rows(prof: Profile, sims: int, power_sims: int, design: PairedV2, alpha: float, trials: int,
             drift: float, only: str | None = None, processes: int = 1, out=None,
             margin: float = 0.0) -> list[dict]:  # fmt: skip
    out = out or sys.stdout
    rows = []
    n_cases = len(prof.cases)
    print(f"| scenario | gates | default T=1 ({2 * n_cases} runs) | default T={trials} ({2 * trials * n_cases} runs) "
          "| paired-v2 | paired-v2 runs | paired-v2 seq | seq runs | drift found |", file=out)  # fmt: skip
    print("|---|---|---|---|---|---|---|---|---|", file=out)
    for sc in SCENARIOS:
        if only and only not in sc.name:
            continue
        n = sims if sc.gates == "aa" else power_sims
        dr = drift if sc.drift else 0.0
        cand = _cand(prof, sc.cand)
        t0 = time.time()
        job = (prof, cand, design, sc.stored, alpha, dr, sc.history, trials, margin)
        chunks = [list(range(i, n, processes)) for i in range(processes)]
        if processes > 1:
            import multiprocessing

            with ProcessPoolExecutor(processes, mp_context=multiprocessing.get_context("spawn")) as pool:
                parts = list(pool.map(_chunk, [job] * processes, chunks))
        else:
            parts = [_chunk(job, chunks[0])]
        d1 = sum(p["d1"] for p in parts)
        dk = sum(p["dk"] for p in parts)
        fixed = [x for p in parts for x in p["fixed"]]
        seq = [x for p in parts for x in p["seq"]]

        def cell(k: int, n: int = n) -> str:
            lo, hi = wilson(k, n)
            return f"{k / n:.2%} ({lo:.1%}-{hi:.1%})"

        name = sc.name + (f" {dr:+.2f}" if sc.drift else "")
        row = {"scenario": name, "gates": n, "default_t1": d1 / n, f"default_t{trials}": dk / n,
               "paired_v2": sum(a for a, _, _ in fixed) / n, "paired_v2_seq": sum(a for a, _, _ in seq) / n,
               "v2_runs": sum(r for _, r, _ in fixed) / n, "v2_seq_runs": sum(r for _, r, _ in seq) / n,
               "drift_found": sum(f for _, _, f in fixed) / n, "seconds": round(time.time() - t0, 1)}  # fmt: skip
        rows.append(row)
        print(f"| {name} | {n:,} | {cell(d1)} | {cell(dk)} | {cell(sum(a for a, _, _ in fixed))} | "
              f"{row['v2_runs']:.0f} | {cell(sum(a for a, _, _ in seq))} | {row['v2_seq_runs']:.0f} | "
              f"{row['drift_found']:.1%} |", file=out, flush=True)  # fmt: skip
    return rows


def real_gate(prof: Profile, extra: dict, design: PairedV2, alpha: float, out=None) -> dict:
    """What paired-v2 would have planned for the real gate from the runs stored before it, and its
    statistic on the gate's own runs."""
    out = out or sys.stdout
    before = extra["before"]
    cases = prof.cases
    n_cases = len(cases)
    trials = max(len(v) for v in extra["gate_runs"]["baseline"].values())
    no_pool = allocate(cases, before, {}, design, trials=trials)
    pooled = allocate(
        cases, before, {c: list(range(len(v))) for c, v in before.items()}, design, trials=trials
    )
    groups = {c.id: c.group for c in cases}
    tags = {c.id: c.tags for c in cases}
    b, k = extra["gate_runs"]["baseline"], extra["gate_runs"]["candidate"]
    own = compare(b, k, groups, tags, design, alpha)
    pool = compare({c: b.get(c, []) + before.get(c, []) for c in b}, k, groups, tags, design, alpha)
    rec = extra["record"]
    res = {"default_runs": sum(len(v) for v in b.values()) + sum(len(v) for v in k.values()),
           "default_verdict": rec["verdict"], "default_primary": rec["primary"],
           "stored_before": sum(len(v) for v in before.values()),
           "cases_with_stored": sum(1 for v in before.values() if v),
           "v2_no_pool": {"fresh_runs": no_pool.fresh_runs, "classes": no_pool.counts(),
                          "candidate": no_pool.candidate_runs, "base": no_pool.base_runs},
           "v2_pooled": {"fresh_runs": pooled.fresh_runs, "classes": pooled.counts(),
                         "candidate": pooled.candidate_runs, "base": pooled.base_runs},
           "replay_own_runs": {"p": own.test.p, "low": own.test.low, "high": own.test.high, "mean": own.test.mean,
                               "flagged": own.regressions, "accept": own.improved and not own.too_many_regressions},
           "replay_pooled_base": {"p": pool.test.p, "low": pool.test.low, "mean": pool.test.mean,
                                  "flagged": pool.regressions,
                                  "accept": pool.improved and not pool.too_many_regressions}}  # fmt: skip
    print(
        f"\nThe real gate: {n_cases} cases, {len(set(groups.values()))} groups, {trials} trials per arm: "
        f"{res['default_runs']} runs, {rec['verdict']} (sign test p={rec['primary']['p_better']:.3g}).",
        file=out,
    )
    print(
        f"- runs stored before it: {res['stored_before']} on {res['cases_with_stored']} cases (another code "
        "version: paired-v2 classifies with them but pools only runs with the gate's own run key)",
        file=out,
    )
    for key, label in (("v2_no_pool", "paired-v2 as it was (nothing to pool)"),
                       ("v2_pooled", "paired-v2 had those runs matched the key (pooled)")):  # fmt: skip
        x = res[key]
        print(f"- {label}: {x['fresh_runs']} fresh runs ({x['candidate']} candidate, {x['base']} base); "
              f"classes {x['classes']}", file=out)  # fmt: skip
    r = res["replay_own_runs"]
    print(f"- paired-v2's statistic on the gate's own runs: mean {r['mean']:+.3f}, permutation p={r['p']:.3g}, "
          f"bounds [{r['low']:+.3f}, {r['high']:+.3f}], BH-flagged {r['flagged']} -> "
          f"{'ACCEPT' if r['accept'] else 'REJECT'}", file=out)  # fmt: skip
    r = res["replay_pooled_base"]
    print(f"- ... with the earlier base runs pooled: mean {r['mean']:+.3f}, p={r['p']:.3g}, lower {r['low']:+.3f}, "
          f"BH-flagged {r['flagged']} -> {'ACCEPT' if r['accept'] else 'REJECT'}", file=out)  # fmt: skip
    return res


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--hof", type=Path, help="a fiden work dir (cache/runs.sqlite, GATE/gate_run.json)")
    ap.add_argument("--gate", default="gate-luna-t3")
    ap.add_argument("--sims", type=int, default=2000, help="A/A gates per design")
    ap.add_argument("--power-sims", type=int, default=500)
    ap.add_argument(
        "--trials",
        type=int,
        default=3,
        help="the default design's trials per arm (and the paired-v2 trials of a case nothing classifies)",
    )
    ap.add_argument("--drift", type=float, default=0.15)
    ap.add_argument("--draws", type=int, default=1000)
    ap.add_argument("--only", help="the scenarios whose name contains this")
    ap.add_argument("--processes", type=int, default=1)
    ap.add_argument(
        "--no-pool",
        action="store_true",
        help="paired-v2's default: pool no stored base runs "
        "(the tables pool them, to measure pooling and its drift check)",
    )
    ap.add_argument("--budget", type=int, default=10**9, help="paired-v2's fresh-run budget (default: none; "
                    "paired-v2's own default is the default design's runs)")  # fmt: skip
    ap.add_argument(
        "--sentinels", type=int, default=30, help="cases whose extra fresh base run checks for drift"
    )
    ap.add_argument("--alpha", type=float, default=0.05)
    ap.add_argument("--margin", type=float, default=0.0, help="the improvement paired-v2 must show (the sealed "
                    "gate's default: 0.02; the default design's rule has none)")  # fmt: skip
    ap.add_argument("--json", type=Path)
    a = ap.parse_args(argv)
    if a.hof:
        prof, extra = load_hof(a.hof.expanduser(), a.gate)
    else:
        prof, extra = synthetic(), None
    must = ("category:adversarial",) if any("category:adversarial" in c.tags for c in prof.cases) else ()
    design = PairedV2(draws=a.draws, must_pass=must, sentinels=a.sentinels, pool=not a.no_pool,
                      budget=a.budget)  # fmt: skip
    rates = list(prof.base.values())
    print(f"profile: {prof.source}: {len(prof.cases)} cases, {len({c.group for c in prof.cases})} groups, base "
          f"mean {sum(rates) / len(rates):.3f}, candidate mean {sum(prof.cand.values()) / len(rates):.3f}; "
          f"{sum(1 for p in rates if p * (1 - p) < design.steady_variance)} steady by the posterior; "
          f"must-pass {list(must)}; {a.draws} relabellings per test\n")  # fmt: skip
    rows = run_rows(
        prof, a.sims, a.power_sims, design, a.alpha, a.trials, a.drift, a.only, a.processes, margin=a.margin
    )
    res = {"profile": prof.source, "design": design.to_dict(), "margin": a.margin, "rows": rows}
    if extra is not None:
        res["real"] = real_gate(prof, extra, replace(design, draws=20_000), a.alpha)
    if a.json:
        a.json.write_text(json.dumps(res, indent=2, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
