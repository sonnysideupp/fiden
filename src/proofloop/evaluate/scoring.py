"""Scores. A scorer looks at a case, the target's output and the run's trace and returns a Score
(or a bool / float, which are converted). Prefer checkable scorers (execute the SQL, run the tests)
over LLM judges: judges are noisy on agent runs, and an optimizer will learn to please a noisy judge."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from proofloop.evaluate.cases import Case
from proofloop.trace.span import Trace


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
