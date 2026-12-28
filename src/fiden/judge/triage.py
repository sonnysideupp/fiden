"""Fewer labels, spent where they tell the most: a reference judge, then a stratified label plan.

People's labels are the ground truth for every judge, so they cannot be skipped, only aimed. Most outputs
are ones every grader agrees on; a label there says little. The plan:

1. A **reference judge** (the strongest model you can afford, ideally another family from the agent's, shown
   the whole run) grades every output, `samples` times; a split vote gets `tiebreak` more.
2. Each output falls in a stratum: **disputed** when the reference votes split, the reference disagrees with
   the production verdict, or a code check (e.g. a quoted number in no tool result) disagrees with it;
   **agreed** otherwise.
3. The plan labels most of its budget from *disputed* and a little from *agreed*, each sample uniform within
   its stratum, and records the stratum weight N_h / n_h.
4. `agreement` estimates any grader's agreement with people over **all** outputs from the weighted labels
   (a stratified estimate with its standard error), so the oversampling of hard cases does not bias it.

When the reference judge agrees with people well (kappa >= 0.8), it can grade going forward, with a small
random spot-check each week."""

from __future__ import annotations

import contextlib
import json
import math
import random
from collections.abc import Callable, Iterable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

from fiden import jsonl
from fiden.judge import output_key
from fiden.tracing.span import Trace

Grader = Callable[
    [Trace], "tuple[bool | None, str]"
]  # trace -> (passed, reason); None when it could not tell


def key_of(t: Trace) -> str:
    return output_key(t.case_id or t.trace_id, t.output)


# -- the reference judge ------------------------------------------------------------------------------
@dataclass
class Votes:
    trace_id: str
    key: str
    verdicts: list[bool] = field(default_factory=list)
    reasons: list[str] = field(default_factory=list)

    @property
    def majority(self) -> bool | None:
        if not self.verdicts:
            return None
        p = sum(self.verdicts)
        return None if 2 * p == len(self.verdicts) else 2 * p > len(self.verdicts)

    @property
    def split(self) -> bool:
        return 0 < sum(self.verdicts) < len(self.verdicts)


def load_votes(path: str | Path) -> dict[str, Votes]:
    out: dict[str, Votes] = {}
    for line in jsonl.lines(Path(path)):
        v = Votes(**json.loads(line))
        out[v.trace_id] = v
    return out


def run_reference(
    traces: Iterable[Trace],
    grade: Grader,
    path: str | Path,
    samples: int = 2,
    tiebreak: int = 1,
    workers: int = 4,
    on_done: Callable[[int, int], None] | None = None,
) -> dict[str, Votes]:
    """Grade each trace `samples` times (plus `tiebreak` more on a split vote); resumable: votes already in
    `path` are kept and only the missing ones are asked for. A grader that raises or cannot tell counts as
    no vote."""
    path = Path(path)
    have = load_votes(path)
    todo = [t for t in traces if t.outcome.get("passed") is not None or t.output is not None]

    def one(t: Trace) -> Votes:
        v = have.get(t.trace_id) or Votes(t.trace_id, key_of(t))
        want = samples
        while len(v.verdicts) < want:
            try:
                passed, reason = grade(t)
            except Exception as exc:  # noqa: BLE001 - one bad call must not stop the run
                passed, reason = None, f"grader error: {str(exc)[:200]}"
            if passed is None:
                break
            v.verdicts.append(bool(passed))
            v.reasons.append(str(reason)[:2000])
            if len(v.verdicts) == samples and v.split:
                want = samples + tiebreak
        return v

    done = 0
    out = dict(have)
    pending = [t for t in todo if len(have.get(t.trace_id, Votes("", "")).verdicts) < samples]
    with ThreadPoolExecutor(max(1, workers)) as ex:
        for v in ex.map(one, pending):
            out[v.trace_id] = v
            jsonl.append(path, v.__dict__)
            done += 1
            if on_done:
                on_done(done, len(pending))
    return out


# -- the plan -----------------------------------------------------------------------------------------
@dataclass
class PlanItem:
    trace_id: str
    key: str
    stratum: str
    weight: float  # N_h / n_h: how many outputs this label stands for
    random: bool = (
        False  # drawn uniformly from all outputs (not only its stratum): its label is a random-sample label
    )
    reasons: list = field(default_factory=list)  # why it is in the queue, for the person labeling
    unit: str = "trace"  # "trace" or "session"

    def sampled(self) -> str:
        """What a label on this item is, for `Label.sampled`: "random" (feeds calibration and the
        prediction-powered estimates) or "triage:<stratum>" (weighted, for `agreement`)."""
        return "random" if self.random else f"triage:{self.stratum}"


@dataclass
class Plan:
    items: list[PlanItem]
    strata: dict[str, int]  # N_h: outputs in each stratum
    kind: str = "triage"  # "triage" (fiden judge plan) or "queue" (fiden judge queue / fiden monitor)
    built_at: float | None = None

    def save(self, path: str | Path) -> None:
        """Write the plan to `path`. The plan it replaces keeps its items in `replaced_items(path)`:
        labels given on them elsewhere (fiden cloud's annotation page) while it was being replaced
        still find their outputs."""
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with contextlib.suppress(OSError, ValueError, KeyError, TypeError):
            old = Plan.load(path)
            mine = {i.key for i in self.items}
            if old is not None and old.items:
                _remember(path, [i for i in old.items if i.key not in mine], old.built_at)
        body = {"kind": self.kind, "built_at": self.built_at, "strata": self.strata,
                "items": [i.__dict__ for i in self.items]}  # fmt: skip
        tmp = Path(path).with_suffix(".tmp")
        tmp.write_text(json.dumps(body, indent=1))
        tmp.replace(path)

    @classmethod
    def load(cls, path: str | Path) -> Plan | None:
        p = Path(path)
        if not p.exists():
            return None
        d = json.loads(p.read_text())
        known = set(PlanItem.__dataclass_fields__)
        items = [PlanItem(**{k: v for k, v in i.items() if k in known}) for i in d["items"]]
        return cls(
            items, {k: int(v) for k, v in d["strata"].items()}, d.get("kind", "triage"), d.get("built_at")
        )


REPLACED_ITEMS = 5000  # items of replaced plans kept, newest first


def _replaced_path(path: str | Path) -> Path:
    return Path(path).with_name(Path(path).stem + ".replaced.jsonl")


def _remember(path: str | Path, items: list[PlanItem], built_at: float | None) -> None:
    if not items:
        return
    out = _replaced_path(path)
    with jsonl.locked(out) as fd:
        jsonl.write(fd, [{**i.__dict__, "plan_built_at": built_at} for i in items])
    lines = list(jsonl.lines(out))
    if len(lines) > 2 * REPLACED_ITEMS:  # bounded: the oldest are forgotten
        tmp = out.with_suffix(".tmp")
        tmp.write_text("".join(x if x.endswith("\n") else x + "\n" for x in lines[-REPLACED_ITEMS:]))
        tmp.replace(out)


def replaced_items(path: str | Path) -> list[PlanItem]:
    """The items of the plans that `Plan.save` replaced at `path`, newest first."""
    out = _replaced_path(path)
    if not out.exists():
        return []
    known = set(PlanItem.__dataclass_fields__)
    items = []
    for line in reversed(list(jsonl.lines(out))):
        with contextlib.suppress(json.JSONDecodeError, TypeError):
            d = json.loads(line)
            if isinstance(d, dict) and isinstance(d.get("key"), str) and isinstance(d.get("trace_id"), str):
                items.append(PlanItem(**{k: v for k, v in d.items() if k in known}))
    return items


def stratum(t: Trace, votes: Votes | None, check: bool | None) -> str:
    ref = votes.majority if votes else None
    prod = t.outcome.get("passed")
    if votes is None or not votes.verdicts or votes.split or ref is None:
        return "disputed"
    if prod is not None and bool(prod) != ref:
        return "disputed"
    if check is not None and check != ref:
        return "disputed"
    return "agreed"


def make_plan(
    traces: Iterable[Trace],
    votes: dict[str, Votes],
    n: int = 30,
    disputed_share: float = 0.7,
    checks: dict[str, bool | None] | None = None,
    seed: int = 0,
    labeled: Iterable[str] = (),
) -> Plan:
    """Up to `n` outputs to label: `disputed_share` of them from the disputed stratum, the rest from the
    agreed one (a stratum smaller than its share gives the rest to the other), each uniform within its
    stratum. Already-labeled outputs are not drawn again but still count toward N_h."""
    checks = checks or {}
    done = set(labeled)
    groups: dict[str, list[Trace]] = {"disputed": [], "agreed": []}
    seen: set[str] = set()
    for t in traces:
        k = key_of(t)
        if k in seen or t.output is None:
            continue
        seen.add(k)
        groups[stratum(t, votes.get(t.trace_id), checks.get(t.trace_id))].append(t)
    sizes = {s: len(g) for s, g in groups.items()}
    want_d = min(sizes["disputed"], round(n * disputed_share))
    want_a = min(sizes["agreed"], n - want_d)
    want_d = min(sizes["disputed"], n - want_a)
    rng = random.Random(seed)
    items: list[PlanItem] = []
    for s, want in (("disputed", want_d), ("agreed", want_a)):
        pool = list(groups[s])
        rng.shuffle(pool)
        chosen = pool[:want]
        for t in chosen:
            items.append(PlanItem(t.trace_id, key_of(t), s, sizes[s] / max(1, want)))
    rng.shuffle(items)  # labelers should not see the strata in order
    items = [i for i in items if i.key not in done] + [i for i in items if i.key in done]
    return Plan(items, sizes)


# -- estimates from the weighted labels ---------------------------------------------------------------
@dataclass
class Agreement:
    grader: str
    n: int  # labels used
    value: float  # estimated agreement with people over all outputs
    ci: tuple[float, float]
    kappa: float  # from the weighted 2x2 table
    false_pass: float  # of outputs people fail, share this grader passes (weighted)
    false_fail: float

    def render(self) -> str:
        return (
            f"{self.grader}: agrees with people on {self.value:.0%} of all outputs "
            f"(95% CI {self.ci[0]:.0%}-{self.ci[1]:.0%}; kappa {self.kappa:.2f}; "
            f"false pass {self.false_pass:.0%}, false fail {self.false_fail:.0%}; {self.n} labels)"
        )


def agreement(
    plan: Plan, human: dict[str, bool], grader: dict[str, bool | None], name: str
) -> Agreement | None:
    """Stratified estimate: sum_h W_h p_h with W_h = N_h / N, variance sum_h W_h^2 p_h (1 - p_h) / n_h.
    `human` and `grader` map trace_id to a verdict; outputs either lacks are left out of their stratum."""
    total = sum(plan.strata.values())
    by: dict[str, list[tuple[bool, bool]]] = {}
    for it in plan.items:
        h, g = human.get(it.trace_id), grader.get(it.trace_id)
        if h is None or g is None:
            continue
        by.setdefault(it.stratum, []).append((g, h))
    if not by or not total:
        return None
    est = var = 0.0
    cell = {(g, h): 0.0 for g in (True, False) for h in (True, False)}
    for s, pairs in by.items():
        w = plan.strata[s] / total
        p = sum(g == h for g, h in pairs) / len(pairs)
        est += w * p
        var += w * w * p * (1 - p) / len(pairs)
        for g, h in pairs:
            cell[(g, h)] += w / len(pairs)
    covered = sum(plan.strata[s] for s in by) / total  # strata with no labels are not estimated
    est, se = est / covered, math.sqrt(var) / covered
    tot = sum(cell.values())
    pg, ph = (
        (cell[(True, True)] + cell[(True, False)]) / tot,
        (cell[(True, True)] + cell[(False, True)]) / tot,
    )
    chance = pg * ph + (1 - pg) * (1 - ph)
    kappa = (est - chance) / (1 - chance) if chance < 1 else 0.0
    hf, hp = cell[(True, False)] + cell[(False, False)], cell[(True, True)] + cell[(False, True)]
    return Agreement(
        name,
        sum(len(p) for p in by.values()),
        est,
        (max(0.0, est - 1.96 * se), min(1.0, est + 1.96 * se)),
        kappa,
        cell[(True, False)] / hf if hf else 0.0,
        cell[(False, True)] / hp if hp else 0.0,
    )


def human_pass_rate(plan: Plan, human: dict[str, bool]) -> tuple[float, tuple[float, float]] | None:
    """The share of all outputs people would pass, from the weighted labels."""
    total = sum(plan.strata.values())
    by: dict[str, list[bool]] = {}
    for it in plan.items:
        if it.trace_id in human:
            by.setdefault(it.stratum, []).append(human[it.trace_id])
    if not by or not total:
        return None
    covered = sum(plan.strata[s] for s in by) / total
    est = sum(plan.strata[s] / total * sum(v) / len(v) for s, v in by.items()) / covered
    var = sum(
        (plan.strata[s] / total) ** 2 * (p := sum(v) / len(v)) * (1 - p) / len(v) for s, v in by.items()
    )
    se = math.sqrt(var) / covered
    return est, (max(0.0, est - 1.96 * se), min(1.0, est + 1.96 * se))


@dataclass
class AgreementReport:
    """Every grader's estimated agreement with people, from the labels on a plan's outputs."""

    planned: int  # outputs in the plan
    labeled: int  # of those, labeled by people
    graders: dict[str, Agreement | None]  # None: the grader decided none of the labeled outputs
    human_pass_rate: tuple[float, tuple[float, float]] | None = None

    def to_dict(self) -> dict:
        pr = self.human_pass_rate
        return {
            "planned": self.planned,
            "labeled": self.labeled,
            "graders": {
                name: None if ag is None else {**ag.__dict__, "ci": list(ag.ci)}
                for name, ag in self.graders.items()
            },
            "human_pass_rate": None if pr is None else {"value": pr[0], "ci": list(pr[1])},
        }


def agreement_report(
    plan: Plan,
    traces: dict[str, Trace],
    labels: dict,
    votes: dict[str, Votes],
    check: Callable[[Trace], bool | None] | None = None,
) -> AgreementReport:
    """The production judge (the traces' own verdicts), the reference judge (`votes`) and, with
    `check`, a code check, each against people's `labels` (output key -> Label) on `plan`."""
    human = {i.trace_id: labels[i.key].passed for i in plan.items if i.key in labels}
    report = AgreementReport(len(plan.items), len(human), {})
    if not human:
        return report
    graders = {
        "production judge": {
            k: (None if t.outcome.get("passed") is None else bool(t.outcome["passed"]))
            for k, t in traces.items()
        },  # fmt: skip
        "reference judge": {k: v.majority for k, v in votes.items()},
    }
    if check is not None:
        graders["code check (where it decides)"] = {
            i.trace_id: check(traces[i.trace_id]) for i in plan.items if i.trace_id in traces
        }
    report.graders = {name: agreement(plan, human, verdicts, name) for name, verdicts in graders.items()}
    report.human_pass_rate = human_pass_rate(plan, human)
    return report
