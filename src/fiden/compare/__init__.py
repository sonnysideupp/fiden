"""Baseline vs candidate, case by case, with the gate's statistics beside every number.

`model.build` turns a gate's saved data into a `Comparison` (pure, deterministic); the renderers
show it in the terminal (`text`), as markdown for report.md and the pull-request comment
(`markdown`), and as one self-contained HTML page (`html`)."""

from fiden.compare.model import (
    CLASSES,
    LABELS,
    ONLY,
    SORTS,
    SYMBOLS,
    CaseRow,
    Comparison,
    ModelUse,
    Thresholds,
    build,
    filter_cases,
    from_run,
    load,
    sort_cases,
)

__all__ = [
    "CLASSES",
    "LABELS",
    "ONLY",
    "SORTS",
    "SYMBOLS",
    "CaseRow",
    "Comparison",
    "ModelUse",
    "Thresholds",
    "build",
    "filter_cases",
    "from_run",
    "load",
    "sort_cases",
]
