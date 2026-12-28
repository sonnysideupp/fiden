"""`fiden verify A B`: is experiment B better than experiment A, or does it only look better?

A dashboard compares two experiments by their averages. Each average carries the noise of every case
in it, and a few cases flipping either way moves it by points, so "+6 pts" is often nothing. fiden
pairs the two experiments case by case (the same dataset item, or the same input), and computes on
the per-case differences exactly what its gate computes (`fiden.evals.stats`): the paired bootstrap
confidence interval of the mean difference, the exact sign test on cases better against cases worse,
and the gate's rule for "shown to help" (`shows_improvement`: the interval's lower bound above zero
and the one-sided sign test significant). It also says how many paired cases a change of the
observed size would need to be shown at 80% power (`fiden.evals.power.cases_needed`).

Each side is `platform:experiment` (see `fiden.onboard.platforms`) or a local file: per-case scores as
CSV, JSON or JSON Lines (an id column, optionally an input column, and score columns), a fiden traces
file, or any export `fiden import` reads. Several runs of one case (repetitions) are averaged into
that case's score. A run that crashed without a score counts as 0 on every metric (a dashboard that
leaves crashes out reports a different number)."""

from __future__ import annotations

import contextlib
import csv
import hashlib
import json
import math
import time
from collections import defaultdict
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from fiden.evals.gate import GatePolicy
from fiden.evals.power import cases_needed, outcome_of
from fiden.evals.stats import PairedResult, paired_compare, paired_diffs, shows_improvement, sign_test_greater
from fiden.onboard import platforms as registry
from fiden.onboard.platforms import Window
from fiden.tracing.codec import plain
from fiden.tracing.span import Trace

ID_KEYS = ("id", "case_id", "case", "item_id", "dataset_item_id", "example_id", "example", "item")
INPUT_KEYS = ("input", "inputs", "question", "query", "prompt", "request")
NOT_SCORES = ("repetition", "repetition_number", "trial", "run", "n", "index", "rank")
_NOT_SCORE_PREFIXES = ("latency", "duration", "cost", "tokens", "prompt_tokens", "completion_tokens", "time")


class VerifyError(ValueError):
    pass


@dataclass
class Run:
    """One run of one case on one side."""

    item: str | None  # the dataset item / example / case id it ran
    input_key: str | None  # a hash of its input
    scores: dict[str, float]
    crashed: bool = False


@dataclass
class Side:
    spec: str
    what: str  # "Langfuse experiment 'prompt v5'", "file a.csv"
    runs: list[Run]

    def metrics(self) -> set[str]:
        return {m for r in self.runs for m in r.scores}


def input_key(value: Any) -> str | None:
    value = plain(value)
    if value in (None, "", {}, []):
        return None
    text = value if isinstance(value, str) else json.dumps(value, sort_keys=True, default=str)
    return hashlib.sha256(" ".join(text.split()).encode()).hexdigest()[:16]


def _number(v: Any) -> float | None:
    if isinstance(v, bool):
        return float(v)
    if isinstance(v, (int, float)):
        return float(v) if math.isfinite(v) else None
    if isinstance(v, str):
        s = v.strip().lower()
        if s in ("true", "pass", "passed", "yes"):
            return 1.0
        if s in ("false", "fail", "failed", "no"):
            return 0.0
        try:
            f = float(s.rstrip("%")) / (100 if s.endswith("%") else 1)
        except ValueError:
            return None
        return f if math.isfinite(f) else None
    return None


# -- reading a side ---------------------------------------------------------------------------------------


def runs_from_traces(traces: list[Trace]) -> list[Run]:
    out = []
    for t in traces:
        if t.outcome.get("unavailable") or t.meta.get("status") in ("cancelled", "interrupted", "pending"):
            continue  # never ran to the end: no evidence either way
        exp = t.meta.get("experiment") if isinstance(t.meta.get("experiment"), dict) else {}
        ds = t.meta.get("dataset")
        record = ds.get("record") if isinstance(ds, dict) else None  # a Braintrust dataset record
        item = exp.get("item") or exp.get("example") or record or t.meta.get("reference_example") or t.case_id
        scores = {k: float(v) for k, v in (t.outcome.get("feedback") or {}).items() if _number(v) is not None}
        if not scores and isinstance(t.outcome.get("score"), (int, float)):
            scores = {"score": float(t.outcome["score"])}
        elif not scores and t.outcome.get("passed") is not None:
            scores = {"passed": float(t.outcome["passed"])}
        out.append(Run(str(item) if item else None, input_key(t.inputs), scores, crashed=bool(t.error)))
    return out


def _row_run(row: dict) -> Run:
    lower = {str(k).strip().lower(): v for k, v in row.items()}
    item = next((lower[k] for k in ID_KEYS if lower.get(k) not in (None, "")), None)
    inp = next((lower[k] for k in INPUT_KEYS if lower.get(k) not in (None, "")), None)
    if isinstance(inp, str):
        with contextlib.suppress(ValueError):  # a CSV cell holding JSON
            inp = json.loads(inp)
    scores: dict[str, float] = {}
    nested = lower.get("scores")
    if isinstance(nested, dict):
        scores = {str(k): f for k, v in nested.items() if (f := _number(v)) is not None}
    else:
        skip = set(ID_KEYS) | set(INPUT_KEYS) | set(NOT_SCORES) | {"error", "output", "expected", "reference"}
        for k, v in row.items():
            key = str(k).strip()
            if key.lower() in skip or key.lower().startswith(_NOT_SCORE_PREFIXES):
                continue
            if (f := _number(v)) is not None:
                scores[key] = f
    crashed = lower.get("error") not in (None, "", False, "false", "null", "None")
    return Run(str(item) if item is not None else None, input_key(inp), scores, crashed)


def read_file(path: Path) -> tuple[str, list[Run]]:
    if path.suffix.lower() == ".csv":
        with path.open(newline="", encoding="utf-8-sig") as f:
            return "CSV", [_row_run(r) for r in csv.DictReader(f)]
    from fiden.tracing.importers import detect, import_file, read_json_records

    records = read_json_records(path)
    try:
        fmt = detect(records)
    except ValueError:
        fmt = None
    if fmt is not None:  # traces: fiden's own, or an export `fiden import` reads
        fmt, traces = import_file(path, fmt)
        return f"{fmt} traces", runs_from_traces(traces)
    if (
        len(records) == 1
        and isinstance(records[0], dict)
        and records[0]
        and all(_number(v) is not None for v in records[0].values())
    ):  # {"case-1": 1, "case-2": 0, ...}
        return "scores", [Run(str(k), None, {"score": _number(v)}) for k, v in records[0].items()]  # type: ignore[dict-item]
    rows = [r for r in records if isinstance(r, dict)]
    if not rows:
        raise VerifyError(f"{path}: no per-case rows (expected objects with an id and scores)")
    return "scores", [_row_run(r) for r in rows]


def load_side(spec: str, window: Window) -> Side:
    """`platform:experiment`, or a path (also as `file:path`)."""
    path = Path(spec.removeprefix("file:"))
    if spec.startswith("file:") or path.exists():
        if not path.exists():
            raise VerifyError(f"no such file: {path}")
        what, runs = read_file(path)
        return Side(spec, f"{what} in {path}", runs)
    name, sep, rest = spec.partition(":")
    platform = registry.get(name) if sep else None
    if platform is None:
        known = ", ".join(p.experiment_syntax for p in registry.platforms() if p.experiment)
        raise VerifyError(f"{spec!r} is neither a file nor platform:experiment ({known})")
    if platform.experiment is None:
        raise VerifyError(f"fiden cannot read {platform.title} experiments yet")
    if not rest:
        raise VerifyError(f"name the experiment: {platform.experiment_syntax}")
    traces = platform.experiment(rest, window)
    return Side(spec, f"{platform.title} experiment {rest!r}", runs_from_traces(traces))


# -- pairing and the verdict ------------------------------------------------------------------------------


@dataclass
class Pairing:
    by: str  # "id" or "input"
    a: dict[str, list[Run]]
    b: dict[str, list[Run]]

    @property
    def shared(self) -> list[str]:
        return sorted(set(self.a) & set(self.b))


def _group(runs: list[Run], by: str) -> dict[str, list[Run]]:
    out: dict[str, list[Run]] = defaultdict(list)
    for r in runs:
        key = r.item if by == "id" else r.input_key
        if key is not None:
            out[key].append(r)
    return dict(out)


def pair(a: Side, b: Side, by: str = "auto") -> Pairing:
    """Cases matched across the two sides: by dataset item id when both sides name items and share
    most of them, else by a hash of the input."""
    if by == "auto":
        ga, gb = _group(a.runs, "id"), _group(b.runs, "id")
        shared = len(set(ga) & set(gb))
        named = all(sum(r.item is not None for r in s.runs) >= 0.8 * len(s.runs) for s in (a, b))
        by = "id" if named and shared and shared >= 0.5 * min(len(ga), len(gb)) else "input"
    p = Pairing(by, _group(a.runs, by), _group(b.runs, by))
    if not p.shared:
        how = "dataset item id" if by == "id" else "input"
        raise VerifyError(f"no case is in both experiments (matched by {how}); try --pair "
                          f"{'input' if by == 'id' else 'id'}, or check that they ran the same dataset")  # fmt: skip
    return p


def _mean(runs: list[Run], metric: str) -> float | None:
    """The mean of `metric` over `runs`; a crashed run without the score counts as 0."""
    vals = [r.scores.get(metric, 0.0) for r in runs if metric in r.scores or r.crashed]
    return sum(vals) / len(vals) if vals else None


@dataclass
class MetricVerdict:
    metric: str
    naive_a: float | None  # each side's mean over all its runs: what a dashboard shows
    naive_b: float | None
    result: PairedResult
    helps: bool
    hurts: bool
    unit: str  # "pts" for scores on [0, 1] shown as points, else ""
    scale: float
    needed: int | None = None  # paired cases to show a change this size at 80% power
    only_a: int = 0
    only_b: int = 0
    crashed: int = 0
    repeated: bool = False  # some case ran more than once on a side (its runs are averaged)
    max_loss_share: float = GatePolicy.max_loss_share  # the gate's limit on the share of cases worse

    @property
    def too_many_worse(self) -> bool:
        return self.result.losses > self.max_loss_share * max(self.result.n, 1) + 1e-9

    @property
    def naive_delta(self) -> float | None:
        if self.naive_a is None or self.naive_b is None:
            return None
        return self.naive_b - self.naive_a

    @property
    def verdict(self) -> str:
        if self.helps:
            return "shown to help"
        if self.hurts:
            return "shown to hurt"
        if self.result.delta > 1e-12:
            return "not shown to help"
        if self.result.delta < -1e-12:
            return "not shown to hurt"
        return "no difference shown"

    @property
    def code(self) -> int:
        return 0 if self.helps else 1 if self.hurts else 2

    def fmt(self, x: float, signed: bool = True) -> str:
        v = x * self.scale
        text = f"{v:+.1f}" if signed else f"{v:.1f}"
        return text.replace("-", "−")

    def to_dict(self) -> dict:
        return {
            "metric": self.metric,
            "verdict": self.verdict,
            "dashboard": {"a": self.naive_a, "b": self.naive_b, "delta": self.naive_delta},
            "paired": self.result.to_dict(),
            "helps": self.helps,
            "hurts": self.hurts,
            "cases_needed_80": self.needed,
            "too_many_worse": self.too_many_worse,
            "only_a": self.only_a,
            "only_b": self.only_b,
            "crashed_runs": self.crashed,
            "repetitions_averaged": self.repeated,
            "unit": self.unit or None,
        }


def judge_metric(p: Pairing, metric: str, confidence: float = 0.95) -> MetricVerdict | None:
    a = {k: s for k, runs in p.a.items() if (s := _mean(runs, metric)) is not None}
    b = {k: s for k, runs in p.b.items() if (s := _mean(runs, metric)) is not None}
    shared = set(a) & set(b)
    if not shared:
        return None
    r = paired_compare(a, b, confidence=confidence)
    alpha = 1 - confidence
    hurts = r.ci_high < 0 and sign_test_greater(r.losses, r.wins) <= alpha + 1e-12
    values = list(a.values()) + list(b.values())
    unit, scale = ("pts", 100.0) if all(0.0 <= v <= 1.0 for v in values) else ("", 1.0)
    all_a = [x for runs in p.a.values() for x in runs]
    all_b = [x for runs in p.b.values() for x in runs]
    v = MetricVerdict(
        metric,
        _mean(all_a, metric),
        _mean(all_b, metric),
        r,
        shows_improvement(r, 0.0, confidence) and r.losses <= GatePolicy.max_loss_share * r.n + 1e-9,
        hurts,
        unit,
        scale,
        only_a=len(set(a) - shared),
        only_b=len(set(b) - shared),
        crashed=sum(x.crashed and metric not in x.scores for x in all_a + all_b),
        repeated=any(len(p.a.get(k, [])) > 1 or len(p.b.get(k, [])) > 1 for k in shared),
    )
    if r.delta > 0 and not v.helps:
        _, diffs, _, _ = paired_diffs(a, b)
        v.needed = cases_needed(r.wins / r.n, r.losses / r.n, confidence=confidence, group=outcome_of(diffs))
    return v


@dataclass
class Verification:
    a: Side
    b: Side
    pairing: Pairing
    metrics: list[MetricVerdict]
    confidence: float = 0.95
    elapsed: float = 0.0
    notes: list[str] = field(default_factory=list)

    @property
    def code(self) -> int:
        codes = {m.code for m in self.metrics}
        return 1 if 1 in codes else 2 if 2 in codes else 0

    def render(self) -> str:
        how = "id (dataset item, example or case)" if self.pairing.by == "id" else "input"
        n_a, n_b = len(self.pairing.a), len(self.pairing.b)
        shared = len(self.pairing.shared)
        lines = [f"fiden verify: A = {self.a.what}, B = {self.b.what}"]
        unpaired = ""
        if shared < max(n_a, n_b):
            unpaired = f" ({n_a - shared} only in A, {n_b - shared} only in B: left out)"
        lines.append(f"  {shared} cases in both, matched by {how}{unpaired}")
        for m in self.metrics:
            r = m.result
            pct = int(round(self.confidence * 100))
            lines.append("")
            lines.append(f"  {m.metric}" + (" (scores on 0-1, shown as points)" if m.unit else ""))
            unit = f" {m.unit}" if m.unit else ""
            if m.naive_delta is not None:
                lines.append(f"    your dashboard says {m.fmt(m.naive_delta)}{unit} "
                             f"({m.fmt(m.naive_a, False)} -> {m.fmt(m.naive_b, False)}, every run)")  # fmt: skip
            ci = f"{pct}% CI [{m.fmt(r.ci_low)}, {m.fmt(r.ci_high)}]"
            p = r.p_better if r.delta >= 0 else sign_test_greater(r.losses, r.wins)
            lines.append(f"    fiden: {m.verdict} ({m.fmt(r.delta)}{unit}, {ci}, sign test p = {p:.2g})")
            same = r.n - r.wins - r.losses
            lines.append(f"    {r.wins} cases better, {r.losses} worse, {same} the same, of {r.n} paired")
            if m.needed is not None:
                lines.append(f"    to show a change this size at 80% power: about {m.needed:,} paired cases "
                             f"(you have {r.n})")  # fmt: skip
            elif r.delta > 0 and not m.helps and r.losses / max(r.n, 1) >= m.max_loss_share - 1e-9:
                lines.append(f"    {r.losses / r.n:.0%} of cases got worse, at or over the gate's limit "
                             f"({m.max_loss_share:.0%}): more cases like these would not reach 80% power")  # fmt: skip
            elif r.delta > 0 and not m.helps:
                lines.append(
                    "    no number of cases (up to 4,096) would show a change this small at 80% power"
                )
            if m.crashed:
                lines.append(f"    {m.crashed} crashed runs counted as 0")
            if m.repeated:
                lines.append("    cases run more than once: each case's runs averaged")
        if len(self.metrics) > 1:
            lines.append("")
            lines.append(f"  {len(self.metrics)} metrics checked: at {pct}% confidence each, expect about one "
                         f"in {round(1 / (1 - self.confidence))} unchanged metrics to look like a change "
                         "(pick one with --metric)")  # fmt: skip
        lines += [f"  note: {n}" for n in self.notes]
        lines.append("")
        lines.append(f"Read {len(self.a.runs) + len(self.b.runs)} runs in {self.elapsed:.1f}s; sent nothing, no model calls.")  # fmt: skip
        return "\n".join(lines)

    def to_dict(self) -> dict:
        return {
            "a": {"spec": self.a.spec, "what": self.a.what, "runs": len(self.a.runs)},
            "b": {"spec": self.b.spec, "what": self.b.what, "runs": len(self.b.runs)},
            "paired_by": self.pairing.by,
            "paired_cases": len(self.pairing.shared),
            "confidence": self.confidence,
            "metrics": [m.to_dict() for m in self.metrics],
            "exit_code": self.code,
        }


def verify(
    spec_a: str,
    spec_b: str,
    window: Window,
    metric: str | None = None,
    by: str = "auto",
    confidence: float = 0.95,
    progress: Callable[[str], None] = lambda m: None,
) -> Verification:
    start = time.time()
    progress(f"reading A: {spec_a}")
    a = load_side(spec_a, window)
    progress(f"reading B: {spec_b}")
    b = load_side(spec_b, window)
    for s in (a, b):
        if not s.runs:
            raise VerifyError(f"{s.what}: no runs")
    common = a.metrics() & b.metrics()
    if metric is not None:
        if metric not in common:
            raise VerifyError(f"no metric {metric!r} on both sides; on both: {', '.join(sorted(common)) or 'none'}"
                              f" (A has {', '.join(sorted(a.metrics())) or 'none'}; "
                              f"B has {', '.join(sorted(b.metrics())) or 'none'})")  # fmt: skip
        names = [metric]
    else:
        names = sorted(common)
        if not names:
            raise VerifyError(f"the two sides share no score (A has {', '.join(sorted(a.metrics())) or 'none'}; "
                              f"B has {', '.join(sorted(b.metrics())) or 'none'})")  # fmt: skip
    p = pair(a, b, by)
    verdicts = [v for name in names if (v := judge_metric(p, name, confidence)) is not None]
    if not verdicts:
        raise VerifyError("no paired case has a score on both sides")
    out = Verification(a, b, p, verdicts, confidence)
    out.elapsed = time.time() - start
    return out
