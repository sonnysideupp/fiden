"""Make the judge answerable to people.

An LLM judge is the measuring instrument for everything else proofloop does, so its errors become
the optimizer's errors: an optimizer will happily learn to please a judge rather than users. This
module measures and corrects the judge against human labels:

- `LabelStore` / `proofloop label`: people label judged outputs pass/fail, without seeing the judge's
  verdict (so it cannot anchor them). Outputs are drawn at random by default, which is what the
  statistics below require; targeted labels (e.g. judge disagreements) are kept apart.
- `calibrate`: how far the judge agrees with people: agreement, Cohen's kappa, and false passes and
  false fails separately (they cost different things), each with a confidence interval.
- `ppi_mean` / `ppi_paired`: prediction-powered inference (Angelopoulos et al., 2023). Combines the
  judge's verdicts on every output with human labels on a random sample into an estimate that is
  unbiased for what *people* would say, with a valid interval; the paired form does the same for a
  candidate-vs-baseline difference, so a gain the judge sees but people don't is caught.
- `judge_project`: the judge itself as a proofloop Project (cases = labeled outputs, score = agreement
  with the label), so the optimizer, with its train / validation / test discipline, can pick the
  cheapest judge model and rubric that still agrees with people."""

from __future__ import annotations

import hashlib
import json
import math
import random
import time
from collections.abc import Callable, Iterable
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from proofloop.evals.cases import Case
from proofloop.evals.scoring import Score, as_score
from proofloop.evals.stats import wilson
from proofloop.evals.verdicts import _normalize
from proofloop.optimize.space import SearchSpace
from proofloop.project import Project
from proofloop.tracing.codec import encode
from proofloop.tracing.span import Trace


def output_key(case_id: str, output: Any) -> str:
    body = json.dumps([case_id, _normalize(encode(output))], sort_keys=True, default=str)
    return hashlib.sha256(body.encode()).hexdigest()[:20]


@dataclass
class Label:
    case_id: str
    output: Any
    passed: bool
    by: str = "human"  # who labeled it
    sampled: str = "random"  # random | targeted (only random labels feed the PPI estimates)
    note: str = ""
    at: float = field(default_factory=time.time)

    @property
    def key(self) -> str:
        return output_key(self.case_id, self.output)


class LabelStore:
    """Append-only JSONL of labels; the latest label for an output wins."""

    def __init__(self, path: str | Path):
        self.path = Path(path)

    def add(self, label: Label) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a") as f:
            f.write(json.dumps(asdict(label), default=str) + "\n")

    def load(self) -> dict[str, Label]:
        out: dict[str, Label] = {}
        if self.path.exists():
            for line in self.path.read_text().splitlines():
                if line.strip():
                    lab = Label(**json.loads(line))
                    out[lab.key] = lab
        return out


def sample_for_labeling(
    traces: list[Trace], n: int, seed: int = 0, labeled: Iterable[str] = ()
) -> list[Trace]:
    """A uniform random sample of judged, not-yet-labeled outputs (one per distinct output)."""
    done = set(labeled)
    pool, seen = [], set()
    for t in traces:
        if t.error or t.outcome.get("passed") is None:
            continue
        k = output_key(t.case_id or t.trace_id, t.output)
        if k not in done and k not in seen:
            seen.add(k)
            pool.append(t)
    random.Random(seed).shuffle(pool)
    return pool[:n]


# -- agreement ---------------------------------------------------------------------------------------
@dataclass
class Calibration:
    n: int
    agreement: float
    kappa: float
    false_pass_rate: float  # of outputs people failed, share the judge passed
    false_fail_rate: float  # of outputs people passed, share the judge failed
    agreement_ci: tuple[float, float]
    false_pass_ci: tuple[float, float]
    false_fail_ci: tuple[float, float]

    def render(self) -> str:
        def pct(x, ci):
            return f"{x:.1%} (95% CI {ci[0]:.1%}-{ci[1]:.1%})"

        return (
            f"{self.n} labeled outputs: agreement {pct(self.agreement, self.agreement_ci)}, "
            f"Cohen's kappa {self.kappa:.2f}; false pass {pct(self.false_pass_rate, self.false_pass_ci)}, "
            f"false fail {pct(self.false_fail_rate, self.false_fail_ci)}"
        )


def calibrate(pairs: list[tuple[bool, bool]]) -> Calibration:
    """`pairs` are (judge verdict, human label). Kappa corrects agreement for chance: 0 is no better
    than guessing with the same pass rates, 1 is perfect."""
    n = len(pairs)
    tp = sum(j and h for j, h in pairs)
    tn = sum(not j and not h for j, h in pairs)
    fp = sum(j and not h for j, h in pairs)  # judge passed what people failed
    fn = sum(not j and h for j, h in pairs)
    agree = (tp + tn) / n if n else 0.0
    pj, ph = (tp + fp) / n if n else 0.0, (tp + fn) / n if n else 0.0
    chance = pj * ph + (1 - pj) * (1 - ph)
    kappa = (agree - chance) / (1 - chance) if n and chance < 1 else 0.0
    return Calibration(
        n,
        agree,
        kappa,
        fp / (fp + tn) if fp + tn else 0.0,
        fn / (fn + tp) if fn + tp else 0.0,
        wilson(tp + tn, n),
        wilson(fp, fp + tn),
        wilson(fn, fn + tp),
    )


def judge_vs_labels(traces: list[Trace], labels: dict[str, Label]) -> list[tuple[bool, bool]]:
    pairs = []
    for t in traces:
        lab = labels.get(output_key(t.case_id or t.trace_id, t.output))
        if lab is not None and t.outcome.get("passed") is not None:
            pairs.append((bool(t.outcome["passed"]), lab.passed))
    return pairs


# -- prediction-powered inference ---------------------------------------------------------------------
@dataclass
class Estimate:
    value: float
    ci_low: float
    ci_high: float
    judge_only: float  # what the judge alone would have said
    n_judged: int
    n_labeled: int


def _var(xs: list[float]) -> float:
    if len(xs) < 2:
        return 0.0
    m = sum(xs) / len(xs)
    return sum((x - m) ** 2 for x in xs) / (len(xs) - 1)


def _ppi(judged: list[float], rectifiers: list[float], z: float) -> tuple[float, float, float]:
    """mean(judged) - mean(rectifier), with variance var(judged)/N + var(rectifier)/n."""
    base = sum(judged) / len(judged)
    corr = sum(rectifiers) / len(rectifiers) if rectifiers else 0.0
    half = z * math.sqrt(
        _var(judged) / len(judged) + (_var(rectifiers) / len(rectifiers) if rectifiers else 0.0)
    )
    return base - corr, half, base


def ppi_mean(judged: list[float], labeled: list[tuple[float, float]], z: float = 1.96) -> Estimate:
    """Human pass rate from judge scores on all N outputs plus (judge, human) pairs on a uniform random
    sample of them. Unbiased for the human rate whatever the judge's bias; tighter than labels alone
    when the judge is good."""
    if not judged:
        raise ValueError("no judged outputs")
    value, half, base = _ppi(judged, [j - h for j, h in labeled], z)
    return Estimate(value, value - half, value + half, base, len(judged), len(labeled))


def ppi_paired(
    judged: list[tuple[float, float]], labeled: list[tuple[float, float, float, float]], z: float = 1.96
) -> Estimate:
    """Human-rated difference (candidate - baseline). `judged` holds (baseline, candidate) judge scores
    per case; `labeled` holds (judge baseline, judge candidate, human baseline, human candidate) for a
    uniform random sample of those cases. If the optimizer learned to please the judge, the judge's
    difference is large and this one is not."""
    if not judged:
        raise ValueError("no judged pairs")
    diffs = [c - b for b, c in judged]
    rect = [(jc - jb) - (hc - hb) for jb, jc, hb, hc in labeled]
    value, half, base = _ppi(diffs, rect, z)
    return Estimate(value, value - half, value + half, base, len(judged), len(labeled))


# -- optimizing the judge ------------------------------------------------------------------------------
def judge_project(
    name: str,
    labels: list[tuple[Case, Label]],
    build_judge: Callable[[dict], Callable[[Case, Any], Any]],
    base_config: dict,
    space: SearchSpace,
    **kw,
) -> Project:
    """The judge as an optimizable system: each case is a labeled output, the target returns the
    judge's verdict on it, and the score is agreement with the person's label. Labels of one original
    case share a group, so no case is judged in training and tested on in another split."""
    cases, originals = [], {}
    for case, lab in labels:
        cid = f"label-{lab.key}"
        originals[cid] = (case, lab.output)
        cases.append(
            Case(
                cid,
                {"label_id": cid},
                lab.passed,
                list(case.tags),
                {"group": f"case:{case.group}", "by": lab.by},
            )
        )

    def build(config: dict):
        judge = build_judge(config)

        def verdict(label_id: str) -> bool:
            case, output = originals[label_id]
            return as_score(judge(case, output)).passed

        return verdict

    def agrees(case: Case, verdict: Any, trace=None) -> Score:
        ok = bool(verdict) == bool(case.expected)
        kind = "agrees" if ok else ("false pass" if verdict else "false fail")
        return Score(float(ok), ok, kind)

    kw.setdefault("case_text", None)  # labeled outputs of one case are already grouped
    return Project(name, build, base_config, cases, agrees, space, **kw)


__all__ = [
    "Calibration",
    "Estimate",
    "Label",
    "LabelStore",
    "calibrate",
    "judge_project",
    "judge_vs_labels",
    "output_key",
    "ppi_mean",
    "ppi_paired",
    "sample_for_labeling",
]
