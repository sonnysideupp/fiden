"""Scores. A scorer looks at a case, the target's output and the run's trace and returns a Score
(or a bool / float, which are converted). Prefer checkable scorers (execute the SQL, run the tests)
over LLM judges: judges are noisy on agent runs, and an optimizer will learn to please a noisy judge."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from fiden.evals.cases import Case
from fiden.tracing.span import Trace


@dataclass
class Score:
    value: float  # 0..1
    passed: bool
    detail: str | None = None
    labels: dict = field(default_factory=dict)


Scorer = Callable[[Case, Any, Trace], "Score | bool | float"]


def as_score(raw: Any, threshold: float = 1.0) -> Score:
    if isinstance(raw, Score):
        return raw
    if isinstance(raw, bool):
        return Score(float(raw), raw)
    if isinstance(raw, int | float):
        return Score(float(raw), float(raw) >= threshold)
    raise TypeError(f"scorer returned {type(raw).__name__}; expected Score, bool or float")


def exact_match(case: Case, output: Any, trace: Trace) -> Score:
    ok = output == case.expected
    return Score(float(ok), ok, None if ok else f"expected {case.expected!r}, got {output!r}")


exact_match.scale = (0.0, 1.0)  # type: ignore[attr-defined]

# -- what a scorer declares ------------------------------------------------------------------------
# A scorer may carry two attributes the gate reads (set them with `declare`, or as class attributes):
# - `scale = (lo, hi)`: the lowest and highest score it gives. The gate's power check, its exact early
#   stop and its group-sequential test need the best and worst score a case can get; without a
#   declaration they assume [0, 1] (with a warning), and any score outside the scale is an error, not a
#   guess. A scorer whose scores are 1..5 ratings declares (1, 5).
# - `version`: a string that changes when what it scores changes in a way its source cannot show (a
#   gold file it reads, a judge's model). It is part of the test-set fingerprint.
DEFAULT_SCALE = (0.0, 1.0)


class ScaleError(ValueError):
    """A score outside the scale its scorer declared (or [0, 1], when it declared none)."""


def declare(
    scorer: Scorer | None = None, *, scale: tuple[float, float] | None = None, version: str | None = None
):
    """Set what a scorer declares: `declare(fn, scale=(0, 5), version="2")`, or as a decorator,
    `@declare(scale=(0, 5))`. Returns the scorer."""

    def apply(fn):
        if scale is not None:
            lo, hi = (float(x) for x in scale)
            if not lo < hi:
                raise ValueError(f"a scale is (lowest, highest) with lowest < highest, not {scale!r}")
            fn.scale = (lo, hi)
        if version is not None:
            fn.version = str(version)
        return fn

    return apply if scorer is None else apply(scorer)


def scale_of(scorer: Scorer) -> tuple[tuple[float, float], bool]:
    """(the scorer's (lowest, highest) score, whether it declared it): [0, 1] when it did not."""
    declared = getattr(scorer, "scale", None)
    if declared is None:
        inner = getattr(scorer, "__wrapped__", None) or getattr(scorer, "func", None)  # a wrapper, a partial
        declared = getattr(inner, "scale", None) if inner is not None else None
    if declared is None:
        return DEFAULT_SCALE, False
    lo, hi = (float(x) for x in declared)
    if not lo < hi:
        raise ValueError(
            f"the scorer declares scale {declared!r}: it must be (lowest, highest), lowest < highest"
        )
    return (lo, hi), True


def check_scale(traces: list[Trace], scale: tuple[float, float], what: str) -> None:
    """Raise ScaleError when a scored run's score is outside `scale`."""
    lo, hi = scale
    for t in traces:
        v = t.outcome.get("score")
        if v is None or t.outcome.get("scorer_error") or t.outcome.get("unavailable"):
            continue
        if not lo - 1e-9 <= float(v) <= hi + 1e-9:
            raise ScaleError(
                f"{what}: case {t.case_id} scored {float(v):g}, outside the scorer's scale [{lo:g}, {hi:g}]. "
                "A scorer on another scale declares it: fiden.evals.scoring.declare(scorer, scale=(lo, hi)), "
                "or a `scale = (lo, hi)` attribute"
            )
