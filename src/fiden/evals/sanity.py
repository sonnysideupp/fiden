"""Signs that a scorer disagrees with itself.

A Score has a value (what the optimizer and the gate compare) and a pass/fail (what pass rates and
failure types count). When they disagree, a failure the scorer saw is invisible to the search: a
re-offer that adds a problem (passed=False) but leaves the value at 1.0 can never be fixed, since no
candidate can score higher than 1.0 on that case. That is almost always a scorer bug."""

from __future__ import annotations


def scorer_warnings(traces, examples: int = 3) -> list[str]:
    """One line per kind of disagreement found in scored runs."""
    full_fail, zero_pass = [], []
    for t in traces:
        o = t.outcome or {}
        v, passed = o.get("score"), o.get("passed")
        if v is None or passed is None or o.get("unavailable") or o.get("scorer_error") or t.error:
            continue
        if v >= 1.0 and passed is False:
            full_fail.append(t.case_id or t.trace_id)
        elif v <= 0.0 and passed is True:
            zero_pass.append(t.case_id or t.trace_id)
    out = []
    if full_fail:
        ids = ", ".join(sorted(set(full_fail))[:examples])
        out.append(
            f"{len(full_fail)} run(s) scored 1.0 but failed (e.g. {ids}): the optimizer and the gate compare "
            "scores, so these failures are invisible to them. Make the score drop when a case fails"
        )
    if zero_pass:
        ids = ", ".join(sorted(set(zero_pass))[:examples])
        out.append(f"{len(zero_pass)} run(s) passed with a score of 0 (e.g. {ids}): check the scorer")
    return out


def is_binary(traces) -> bool:
    """Every scored run's value is 0 or 1, so a mean score is a pass rate."""
    for t in traces:
        v = (t.outcome or {}).get("score")
        if v is not None and v not in (0, 1, 0.0, 1.0):
            return False
    return True
