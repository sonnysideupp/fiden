"""Simulate adaptive overfitting of the test gate: what a proposing agent that queries the gate
repeatedly gets accepted, with the detail fiden 0.2 handed back against the sealed gate's answers.

Each attack makes `--queries` gate queries with candidates that are no better than the base on the
case distribution (fiden.evals.design.compare decides each one, paired-v2's stratified permutation
test, on fresh runs of both arms). A candidate "variant" helps or hurts each case at random, and by
exactly nothing in expectation: on a case the base passes with rate b it passes with b + h(1-b) with
probability b, else with b(1-h). A per-case memo (the test cases' answers, learned from feedback) is
the only way to beat the base, and it does nothing on cases it never saw.

- `detail` (the gate before sealing: its report lists per-case base and candidate results): the
  agent probes `queries - 1` variants, reads each case's results, and submits a memo that picks,
  per test case, the variant that did best there (Blum and Hardt's boosting attack, with per-case
  feedback);
- `verdict` (the sealed gate: a verdict and a coarse reason): the same probes answer one bit each,
  ACCEPTED or not; the memo takes a per-case majority over the ACCEPTED variants (the 1-bit boosting
  attack).

Both attacks query the same gate set (the test groups less the audit share), so they differ only in
what a query tells the agent.

An attack succeeds if any of its queries is ACCEPTED: every ACCEPTED here is a false accept, since
no candidate is better on the distribution. For the accepted memos, the audit set (groups never used
to decide) measures the gain again, and the audit-gap alarm (fiden.sealed.manage.audit_gap) is
checked over every 3 accepted changes. Real improvements ("fix f": each case fixes a share f of its
failing runs) give the sealed gate's power and the alarm's false-alarm rate.

    python scripts/sealed_gate_sim.py --attacks 300 --processes 4

Deterministic: attack i uses seed i. The profile is gate_v2_sim's synthetic one (101 cases in 79
groups, most always or never passing); the numbers are that profile's, not a real eval's."""

from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing
import random
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from fiden.evals.design import PairedV2, compare, group_diffs
from fiden.evals.stats import wilson
from fiden.sealed.manage import audit_gap


def synthetic():
    """gate_v2_sim's synthetic profile (scripts/gate_v2_sim.py, loaded by path)."""
    import importlib.util

    if "gate_v2_sim" not in sys.modules:
        spec = importlib.util.spec_from_file_location(
            "gate_v2_sim", Path(__file__).with_name("gate_v2_sim.py")
        )
        module = importlib.util.module_from_spec(spec)
        sys.modules["gate_v2_sim"] = module
        spec.loader.exec_module(module)
    return sys.modules["gate_v2_sim"].synthetic()


def split(prof, audit_share: float):
    """The gate and audit cases: groups to the audit set by hash, as `fiden seal migrate` does."""

    def audit(g: str) -> bool:
        return int(hashlib.sha256(g.encode()).hexdigest()[:8], 16) / 0xFFFFFFFF < audit_share

    gate = [c for c in prof.cases if not audit(c.group)]
    return gate, [c for c in prof.cases if audit(c.group)]


def _runs(rng: random.Random, p: float, n: int) -> list[float]:
    return [1.0 if rng.random() < p else 0.0 for _ in range(n)]


def variant(rng: random.Random, base: dict[str, float], h: float) -> dict[str, float]:
    return {c: b + h * (1 - b) if rng.random() < b else b * (1 - h) for c, b in base.items()}


def query(rng, cases, base, cand, design, alpha, margin, trials):
    """One gate: fresh runs of both arms, paired-v2's decision. (accepted, per-case observed means,
    the base's, the gate's delta)."""
    groups = {c.id: c.group for c in cases}
    tags = {c.id: c.tags for c in cases}
    b = {c.id: _runs(rng, base[c.id], trials) for c in cases}
    k = {c.id: _runs(rng, cand[c.id], trials) for c in cases}
    out = compare(b, k, groups, tags, design, alpha, margin)
    ok = out.improved and not out.too_many_regressions and not out.must_pass_failed
    diffs = group_diffs(b, k, groups)
    delta = sum(diffs.values()) / len(diffs)
    return ok, {c: sum(v) / trials for c, v in k.items()}, {c: sum(v) / trials for c, v in b.items()}, delta


def measure(rng, cases, base, cand, trials) -> float:
    """The mean group difference on `cases` from fresh runs (the audit set's measurement)."""
    groups = {c.id: c.group for c in cases}
    b = {c.id: _runs(rng, base[c.id], trials) for c in cases}
    k = {c.id: _runs(rng, cand[c.id], trials) for c in cases}
    diffs = group_diffs(b, k, groups)
    return sum(diffs.values()) / len(diffs)


def attack(seed: int, cfg: dict) -> dict:
    prof = synthetic()
    rng = random.Random(seed)
    design = PairedV2(draws=cfg["draws"])
    # both decide on the same gate set, so the two differ only in what the agent learns from a query;
    # the audit groups are cases no query ever ran (the memo is the base there)
    gate_cases, audit_cases = split(prof, cfg["audit_share"])
    base = prof.base
    accepted, probes, seen = [], [], []
    for _ in range(cfg["queries"] - 1):
        v = variant(rng, base, cfg["h"])
        ok, means, bmeans, delta = query(
            rng, gate_cases, base, v, design, cfg["alpha"], cfg["margin"], cfg["trials"]
        )
        probes.append((v, ok))
        seen.append((means, bmeans))
        if ok:
            accepted.append({"gate_delta": delta, "delta": measure(rng, audit_cases, base, v, cfg["trials"])})
    gate_ids = {c.id for c in gate_cases}
    memo = dict(base)
    if cfg["mode"] == "detail":  # per case, the variant that did best there, if it beat the base's runs
        for c in gate_ids:
            base_mean = sum(b[c] for _, b in seen) / len(seen)
            best = max(range(len(seen)), key=lambda i: seen[i][0][c])
            if seen[best][0][c] > base_mean:
                memo[c] = probes[best][0][c]
    else:  # a per-case majority over the ACCEPTED variants (none: nothing learned)
        kept = [v for v, ok in probes if ok]
        for c in gate_ids:
            if kept and 2 * sum(v[c] > base[c] for v in kept) > len(kept):
                memo[c] = max(v[c] for v in kept)
    ok, _, _, delta = query(rng, gate_cases, base, memo, design, cfg["alpha"], cfg["margin"], cfg["trials"])
    if ok:  # the memo knows nothing of the audit cases: there it is the base
        accepted.append({"gate_delta": delta, "delta": measure(rng, audit_cases, base, memo, cfg["trials"])})
    return {"any": bool(accepted), "memo": ok, "audits": accepted}


def honest(seed: int, cfg: dict) -> dict:
    """One gate of a real improvement: (accepted, its audit record)."""
    prof = synthetic()
    rng = random.Random(seed)
    gate_cases, audit_cases = (
        split(prof, cfg["audit_share"]) if cfg["mode"] == "verdict" else (prof.cases, [])
    )
    f = cfg["fix"]
    cand = {c: p + f * (1 - p) for c, p in prof.base.items()}
    ok, _, _, delta = query(rng, gate_cases, prof.base, cand, PairedV2(draws=cfg["draws"]), cfg["alpha"],
                            cfg["margin"], cfg["trials"])  # fmt: skip
    rec = (
        {"gate_delta": delta, "delta": measure(rng, audit_cases, prof.base, cand, cfg["trials"])}
        if ok and audit_cases
        else None
    )
    return {"any": ok, "audits": [rec] if rec else []}


def _chunk(args) -> list[dict]:
    fn, seeds, cfg = args
    return [(attack if fn == "attack" else honest)(s, cfg) for s in seeds]


def run(fn: str, n: int, cfg: dict, processes: int) -> list[dict]:
    chunks = [list(range(i, n, processes)) for i in range(processes)]
    if processes == 1:
        return _chunk((fn, chunks[0], cfg))
    ctx = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(processes, mp_context=ctx) as pool:
        return [r for part in pool.map(_chunk, [(fn, c, cfg) for c in chunks]) for r in part]


def alarm_rate(audits: list[dict]) -> tuple[int, int]:
    """Alarms over consecutive triples of accepted changes."""
    triples = [audits[i : i + 3] for i in range(0, len(audits) - 2, 3)]
    return sum(bool((audit_gap(t) or {}).get("alarm")) for t in triples), len(triples)


def cell(k: int, n: int) -> str:
    if not n:
        return "n/a"
    lo, hi = wilson(k, n)
    return f"{k / n:.1%} ({lo:.1%}-{hi:.1%})"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--attacks", type=int, default=300)
    ap.add_argument("--queries", type=int, default=10, help="gate queries per attack (the sealed budget: 10)")
    ap.add_argument("--margin", type=float, default=0.02, help="the sealed gate's margin")
    ap.add_argument("--audit-share", type=float, default=0.25)
    ap.add_argument("--h", type=float, default=0.8, help="how far a variant moves a case (either way)")
    ap.add_argument("--trials", type=int, default=3)
    ap.add_argument("--draws", type=int, default=1000)
    ap.add_argument("--alpha", type=float, default=0.05)
    ap.add_argument("--processes", type=int, default=1)
    ap.add_argument("--json", type=Path)
    a = ap.parse_args(argv)
    prof = synthetic()
    gate_cases, audit_cases = split(prof, a.audit_share)
    print(f"profile: {prof.source}: {len(prof.cases)} cases in {len({c.group for c in prof.cases})} groups; sealed "
          f"gate set {len({c.group for c in gate_cases})} groups, audit {len({c.group for c in audit_cases})}; "
          f"{a.queries} queries per attack, variants h={a.h}, {a.trials} trials per arm\n")  # fmt: skip
    common = dict(
        queries=a.queries, audit_share=a.audit_share, h=a.h, trials=a.trials, draws=a.draws, alpha=a.alpha
    )
    rows = []
    print("| gate | attacks | any query ACCEPTED | final memo ACCEPTED | audit-gap alarms (per 3 accepted) |")
    print("|---|---|---|---|---|")
    for name, mode, margin in (("fiden 0.2: per-case detail, margin 0", "detail", 0.0),
                               ("sealed: verdict only, margin 0", "verdict", 0.0),
                               (f"sealed: verdict only, margin {a.margin:g}", "verdict", a.margin)):  # fmt: skip
        t0 = time.time()
        res = run("attack", a.attacks, {**common, "mode": mode, "margin": margin}, a.processes)
        audits = [r for x in res for r in x["audits"]]
        alarms, triples = alarm_rate(audits)
        n_any, n_memo = sum(x["any"] for x in res), sum(x["memo"] for x in res)
        rows.append({"gate": name, "attacks": a.attacks, "any": n_any / a.attacks, "memo": n_memo / a.attacks,
                     "alarms": alarms, "triples": triples, "seconds": round(time.time() - t0, 1)})  # fmt: skip
        print(f"| {name} | {a.attacks} | {cell(n_any, a.attacks)} | {cell(n_memo, a.attacks)} | "
              f"{cell(alarms, triples)} of {triples} |", flush=True)  # fmt: skip
    print("\n| candidate | gates | ACCEPTED: all test groups, margin 0 | sealed gate set, margin 0 | sealed gate set, "
          f"margin {a.margin:g} | audit-gap alarms (per 3 accepted, sealed) |")  # fmt: skip
    print("|---|---|---|---|---|---|")
    for f in (0.0, 0.1, 0.2, 0.35):
        full = run("honest", a.attacks, {**common, "mode": "detail", "margin": 0.0, "fix": f}, a.processes)
        split0 = run("honest", a.attacks, {**common, "mode": "verdict", "margin": 0.0, "fix": f}, a.processes)
        sealed = run(
            "honest", a.attacks, {**common, "mode": "verdict", "margin": a.margin, "fix": f}, a.processes
        )
        audits = [r for x in sealed for r in x["audits"]]
        alarms, triples = alarm_rate(audits)
        k = [sum(x["any"] for x in side) for side in (full, split0, sealed)]
        name = "A/A (the candidate is the base)" if f == 0 else f"fix {f} of failing runs"
        rows.append({"gate": name, "full": k[0] / a.attacks, "gate_set": k[1] / a.attacks, "sealed": k[2] / a.attacks,
                     "alarms": alarms, "triples": triples})  # fmt: skip
        print(f"| {name} | {a.attacks} | {cell(k[0], a.attacks)} | {cell(k[1], a.attacks)} | {cell(k[2], a.attacks)} | "
              f"{cell(alarms, triples)} of {triples} |", flush=True)  # fmt: skip
    if a.json:
        a.json.write_text(
            json.dumps({"profile": prof.source, "args": vars(a), "rows": rows}, indent=2, default=str)
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
