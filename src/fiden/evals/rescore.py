"""Apply the current scorer to recorded runs, without running the agent again.

After fixing a scorer (a regex that missed a phrasing, a judge rubric), the saved traces still carry
the old verdicts. `rescore` scores each recorded output again, with the trace, as `fiden eval` would
have: crashed runs stay failed, runs that were not run stay unscored, runs whose case is gone are
kept as they were. Each outcome records the scorer version that gave it (`outcome["scorer"]`)."""

from __future__ import annotations

from dataclasses import dataclass, field

from fiden.evals.cases import Case
from fiden.evals.scoring import Scorer, as_score
from fiden.tracing.codec import decode
from fiden.tracing.span import Trace


@dataclass
class Rescored:
    traces: list[Trace]
    changed: list[tuple[Trace, bool | None, bool | None]] = field(
        default_factory=list
    )  # (trace, before, after)
    stale: int = 0  # scores given by another scorer version (or an unknown one); crashes excluded
    skipped: dict[str, int] = field(default_factory=dict)  # reason -> runs left as they were

    def pass_rate(self, before: bool = False) -> float | None:
        changed = {id(t): b for t, b, _ in self.changed}
        vals = [changed.get(id(t), t.passed) if before else t.passed for t in self.traces]
        vals = [v for v in vals if v is not None]
        return sum(map(bool, vals)) / len(vals) if vals else None


def rescore(
    traces: list[Trace],
    cases: list[Case],
    scorer: Scorer,
    retries: int = 1,
    workers: int = 1,
    progress=None,
) -> Rescored:
    """Score every trace again, `workers` at a time (an LLM judge is slow); `progress(done, total)` is
    called after each."""
    from concurrent.futures import ThreadPoolExecutor

    from fiden.evals.runner import scorer_version

    by_id = {c.id: c for c in cases}
    version = scorer_version(scorer)
    out = Rescored(traces)
    results = [None] * len(traces)

    def one(i: int) -> None:
        results[i] = _score_one(traces[i], by_id, scorer, retries)
        if progress:
            progress(sum(r is not None for r in results), len(traces))

    with ThreadPoolExecutor(max(1, workers)) as pool:
        list(pool.map(one, range(len(traces))))
    for t, (reason, score, error) in zip(traces, results, strict=True):
        old = t.outcome or {}
        if old.get("passed") is not None and not t.error and old.get("scorer") != version:
            out.stale += 1
        if reason:
            out.skipped[reason] = out.skipped.get(reason, 0) + 1
            continue
        case = by_id[t.case_id]
        before = t.passed
        if score is None:
            t.outcome = {
                **old,
                "score": None,
                "passed": None,
                "detail": f"unscored: {error}"[:500],
                "scorer_error": True,
            }
        else:
            t.outcome = {k: v for k, v in old.items() if k not in ("labels", "scorer_error")}
            t.outcome.update(
                score=score.value, passed=score.passed, detail=score.detail, expected=case.expected
            )
            if score.labels:
                t.outcome["labels"] = score.labels
        if version:
            t.outcome["scorer"] = version
        if t.passed != before:
            out.changed.append((t, before, t.passed))
    return out


def _score_one(t: Trace, by_id: dict, scorer: Scorer, retries: int):
    """(reason it was left as it was, or None; the score, or None; the scorer's error)."""
    old = t.outcome or {}
    case = by_id.get(t.case_id)
    reason = (
        "no such case" if case is None
        else "not run" if old.get("unavailable")
        else "crashed" if t.error
        else None
    )  # fmt: skip
    if reason:
        return reason, None, None
    error = None
    for _ in range(1 + retries):
        try:
            return None, as_score(scorer(case, decode(t.output), t)), None
        except Exception as exc:  # noqa: BLE001 - recorded as unscored, as fiden eval does
            error = f"{type(exc).__name__}: {exc}"
    return None, None, error
