"""Test cases, deterministic train/held-out splits, and building cases from production traces."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from proofloop.tracing.codec import plain
from proofloop.tracing.span import Trace


@dataclass
class Case:
    id: str
    inputs: dict  # passed to the target as keyword arguments
    expected: Any = None  # whatever the scorer needs (gold answer, gold SQL, rubric)
    tags: list[str] = field(default_factory=list)
    meta: dict = field(default_factory=dict)  # e.g. variant_of, source trace id

    @property
    def group(self) -> str:
        """Variants of one case are statistically one unit, not independent samples."""
        return self.meta.get("variant_of", self.id)

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> Case:
        return cls(d["id"], d["inputs"], d.get("expected"), list(d.get("tags", [])), dict(d.get("meta", {})))


def _bucket(key: str, salt: str) -> float:
    digest = hashlib.sha256(f"{salt}:{key}".encode()).hexdigest()
    return int(digest[:12], 16) / 16**12


def split(cases: list[Case], holdout: float = 0.5, salt: str = "proofloop") -> tuple[list[Case], list[Case]]:
    """Deterministic split by case group: a case lands on the same side every run, and its variants
    always travel with it, so nothing about a held-out case can leak into optimization.

    A case (or any case in its group) may pin its side with meta["split"] = "train" | "heldout": e.g.
    generated cases for training, real production cases as the held-out judge."""
    pinned: dict[str, str] = {}
    for c in cases:
        side = c.meta.get("split")
        if side not in (None, "train", "heldout"):
            raise ValueError(f"{c.id}: split must be 'train' or 'heldout', not {side!r}")
        if side and pinned.setdefault(c.group, side) != side:
            raise ValueError(f"group {c.group} is pinned to both sides")
    train, held = [], []
    for c in cases:
        side = pinned.get(c.group) or ("heldout" if _bucket(c.group, salt) < holdout else "train")
        (held if side == "heldout" else train).append(c)
    return train, held


def save_cases(cases: list[Case], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(c.to_dict(), default=str) + "\n" for c in cases))


def load_cases(path: str | Path) -> list[Case]:
    return [Case.from_dict(json.loads(line)) for line in Path(path).read_text().splitlines() if line.strip()]


def cases_from_traces(traces: list[Trace], only_failed: bool = True) -> list[Case]:
    """Turn production traces into regression cases. Expected values come from the trace outcome
    (a label, a user correction) when there is one; the source trace is kept for replay."""
    out = []
    for t in traces:
        if only_failed and not (t.error or t.passed is False):
            continue
        inputs = plain(t.inputs)
        if not isinstance(inputs, dict):
            inputs = {"input": inputs}
        out.append(
            Case(
                id=t.case_id or f"trace-{t.trace_id}",
                inputs=inputs,
                expected=t.outcome.get("expected"),
                tags=list(t.outcome.get("tags", [])),
                meta={"source_trace": t.trace_id},
            )
        )
    return out
