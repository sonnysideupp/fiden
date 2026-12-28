"""The annotation queue: which judged production outputs a person should label next, and why.

People's labels are what the judge is checked against (`fiden judge calibrate`, the judge-corrected pass
rate), so they are spent where they tell the most, without biasing any estimate:

1. A **random slice** (`random_share` of the queue) is drawn uniformly from every candidate output. Its
   labels are random-sample labels (`Label.sampled == "random"`): they feed calibration, kappa and the
   prediction-powered pass rate exactly as `fiden judge label`'s do.
2. Every candidate falls in one **stratum**, the first that fits:
   - `new_cluster`: it failed with a failure type that is new in production, alarming, or not covered by
     the test set (`fiden monitor`'s report);
   - `disagreement`: people have disagreed with the judge on outputs like it (same verdict and failure
     type) more often than on the rest: the posterior mean of the disagreement rate in its cell, with a
     Beta(1, 1) prior, is at least `disagreement_rate` and above the overall rate;
   - `uncertain`: the judge was unsure (its confidence under `confidence_below`, or a score strictly
     between 0 and 1), the judge's verdict on the run and a component judge's verdict disagree, or a
     reference judge's votes were split;
   - `other`: the rest.
3. The rest of the queue is shared between the strata by `shares` (a stratum with fewer outputs gives
   its unused share to the others), each drawn uniformly within its stratum.

Because every draw is uniform within its stratum and the stratum sizes are recorded, the queue is a
stratified sample (the same `Plan` as `fiden judge plan` writes): `fiden judge agreement` estimates any
grader's agreement with people over all outputs from it without the oversampling of hard cases biasing
it. The judge's verdict is never shown to the person labeling."""

from __future__ import annotations

import random
import time
from collections.abc import Iterable
from dataclasses import dataclass, field

from fiden.judge.triage import Plan, PlanItem, Votes, key_of
from fiden.tracing.span import Trace

STRATA = ("new_cluster", "disagreement", "uncertain", "other")


@dataclass
class QueuePolicy:
    n: int = 30
    random_share: float = 0.2
    shares: dict = field(default_factory=lambda: {"new_cluster": 0.3, "disagreement": 0.2, "uncertain": 0.3,
                                                  "other": 0.2})  # fmt: skip
    confidence_below: float = 0.75
    disagreement_rate: float = 0.2
    seed: int = 0


def cell(t: Trace, failure_type: str | None = None) -> str:
    """Outputs that are alike for the judge: its verdict, and for a failure the failure type."""
    passed = t.outcome.get("passed")
    if passed:
        return "pass"
    ft = failure_type or (t.outcome.get("labels") or {}).get("failure_type") or "fail"
    return f"fail:{ft}"


def disagreement_by_cell(traces: Iterable[Trace], labels: dict) -> dict[str, tuple[int, int]]:
    """(disagreements, labels) per cell, from people's labels on judged outputs."""
    out: dict[str, list[int]] = {}
    for t in traces:
        lab = labels.get(key_of(t))
        if lab is None or t.outcome.get("passed") is None:
            continue
        c = out.setdefault(cell(t), [0, 0])
        c[0] += bool(t.outcome["passed"]) != lab.passed
        c[1] += 1
    return {k: (v[0], v[1]) for k, v in out.items()}


def uncertain_reasons(t: Trace, policy: QueuePolicy, votes: Votes | None = None) -> list[str]:
    out = []
    labels = t.outcome.get("labels") or {}
    conf = labels.get("judge_confidence")
    if isinstance(conf, int | float) and not isinstance(conf, bool) and conf < policy.confidence_below:
        out.append(f"the judge was unsure (confidence {conf:.2f})")
    score = t.outcome.get("score")
    if isinstance(score, int | float) and not isinstance(score, bool) and 0 < score < 1:
        out.append(f"a partial score ({score:.2f})")
    comps = t.outcome.get("components") or {}
    passed = t.outcome.get("passed")
    for name, c in comps.items():
        if (
            isinstance(c, dict)
            and c.get("passed") is not None
            and passed is not None
            and bool(c["passed"]) != bool(passed)
        ):
            out.append(f"the {name} judge says {'pass' if c['passed'] else 'fail'}, the run's judge "
                       f"{'pass' if passed else 'fail'}")  # fmt: skip
    if votes is not None and votes.split:
        out.append(f"the reference judge's votes split ({sum(votes.verdicts)} of {len(votes.verdicts)} pass)")
    return out


def build_queue(
    traces: Iterable[Trace],
    labels: dict,
    flagged_types: dict[str, str] | None = None,
    policy: QueuePolicy | None = None,
    votes: dict[str, Votes] | None = None,
    history: Iterable[Trace] | None = None,
) -> Plan:
    """The queue over `traces` (judged outputs; one per distinct output). `labels` maps output keys to
    labels (labeled outputs are left out, but still counted in their stratum's size); `flagged_types` maps
    a failure type key to why it is flagged ("new in production", "not covered by the test set", ...);
    `history` (default `traces`) is where people's earlier labels are matched to find the cells where
    they disagree with the judge."""
    policy = policy or QueuePolicy()
    flagged = flagged_types or {}
    votes = votes or {}
    pool: list[Trace] = []
    seen: set[str] = set()
    for t in traces:
        if t.outcome.get("passed") is None or t.output is None:
            continue
        k = key_of(t)
        if k in seen:
            continue
        seen.add(k)
        pool.append(t)
    cells = disagreement_by_cell(history if history is not None else pool, labels)
    total_d = sum(d for d, _ in cells.values())
    total_n = sum(n for _, n in cells.values())
    overall = (total_d + 1) / (total_n + 2)
    hot = {
        c for c, (d, n) in cells.items() if (d + 1) / (n + 2) >= max(policy.disagreement_rate, overall) and d
    }

    strata: dict[str, list[tuple[Trace, list[str]]]] = {s: [] for s in STRATA}
    for t in pool:
        ft = (t.outcome.get("labels") or {}).get("failure_type")
        if t.outcome.get("passed") is False and ft and ft in flagged:
            strata["new_cluster"].append((t, [f"failure type {flagged[ft]}"]))
            continue
        c = cell(t)
        if c in hot:
            d, n = cells[c]
            strata["disagreement"].append(
                (t, [f"people disagreed with the judge on {d} of {n} outputs like it"])
            )
            continue
        why = uncertain_reasons(t, policy, votes.get(t.trace_id))
        if why:
            strata["uncertain"].append((t, why))
            continue
        strata["other"].append((t, []))
    sizes = {s: len(v) for s, v in strata.items()}
    of = {t.trace_id: s for s, v in strata.items() for t, _ in v}
    why = {t.trace_id: w for v in strata.values() for t, w in v}

    rng = random.Random(policy.seed)
    unlabeled = [t for t in pool if key_of(t) not in labels]
    n_random = min(len(unlabeled), round(policy.n * policy.random_share))
    rnd = rng.sample(unlabeled, n_random) if n_random else []
    taken = {t.trace_id for t in rnd}
    left = policy.n - len(rnd)
    avail = {
        s: [t for t, _ in strata[s] if t.trace_id not in taken and key_of(t) not in labels] for s in STRATA
    }
    want = _share(left, {s: len(v) for s, v in avail.items()}, policy.shares)
    chosen: dict[str, list[Trace]] = {}
    for s in STRATA:
        pool_s = list(avail[s])
        rng.shuffle(pool_s)
        chosen[s] = pool_s[: want[s]]
    # weights: N_h over the labels planned in the stratum (its own draws plus random ones that fell in it)
    planned = {s: len(chosen[s]) + sum(of[t.trace_id] == s for t in rnd) for s in STRATA}
    items: list[PlanItem] = []
    order = [s for s in STRATA]
    for s in order:
        for t in chosen[s]:
            items.append(PlanItem(t.trace_id, key_of(t), s, sizes[s] / max(1, planned[s]), False, why[t.trace_id],
                                  str((t.meta or {}).get("unit") or "trace")))  # fmt: skip
    rnd_items = [PlanItem(t.trace_id, key_of(t), of[t.trace_id], sizes[of[t.trace_id]] / max(1, planned[of[t.trace_id]]),
                          True, ["drawn at random: checks the judge on ordinary traffic", *why[t.trace_id]],
                          str((t.meta or {}).get("unit") or "trace"))
                 for t in rnd]  # fmt: skip
    # random items spread through the queue, so random labels accrue at a steady pace
    merged: list[PlanItem] = []
    step = max(1, round(len(items) / max(1, len(rnd_items))) + 1) if rnd_items else 0
    ri = iter(rnd_items)
    for i, it in enumerate(items):
        if step and i % step == 0:
            nxt = next(ri, None)
            if nxt is not None:
                merged.append(nxt)
        merged.append(it)
    merged.extend(ri)
    return Plan(merged, sizes, "queue", time.time())


def _share(n: int, avail: dict[str, int], shares: dict[str, float]) -> dict[str, int]:
    """n draws split by `shares`; a stratum with fewer outputs than its share gives the rest to the others,
    in proportion to their shares."""
    want = dict.fromkeys(avail, 0)
    left, open_ = n, {s for s in avail if avail[s] > 0}
    while left > 0 and open_:
        weight = sum(shares.get(s, 0.0) or 0.0 for s in open_) or len(open_)
        give = {s: (shares.get(s, 0.0) or (weight / len(open_))) / weight * left for s in open_}
        progressed = False
        for s in sorted(open_, key=lambda s: -give[s]):
            k = min(avail[s] - want[s], max(1, round(give[s])), left)
            if k > 0:
                want[s] += k
                left -= k
                progressed = True
            if left <= 0:
                break
        open_ = {s for s in open_ if want[s] < avail[s]}
        if not progressed:
            break
    return want


def queue_view(plan: Plan, labels: dict) -> dict:
    """Counts for reports: waiting items per stratum, labeled, random labels."""
    waiting = [i for i in plan.items if i.key not in labels]
    by: dict[str, int] = {}
    for i in waiting:
        by[i.stratum] = by.get(i.stratum, 0) + 1
    return {"kind": plan.kind, "queue": len(waiting), "labeled": len(plan.items) - len(waiting),
            "target": len(plan.items), "strata": by,
            "random_waiting": sum(i.random for i in waiting)}  # fmt: skip
