"""Which runs may leave the gate's comparison, and what happens to a case when one does.

`fiden.attribution` classifies every run's error for reports (tool, model, harness, infra), reading
exception names and message text. That is a good taxonomy and a bad statistical filter: a candidate
whose new prompt breaks the output format makes the scorer raise, a crash says "429" in its message,
and if those runs were simply left out, the candidate's regressions would vanish from the comparison.
So the gate does not read the taxonomy. It reads this module, whose rules are:

1. Only a *typed* cause may exclude a run, never message text:
   - ``provider``: a model call (an ``llm`` span) raised a provider's own exception type (a rate
     limit, an overload, a 5xx, a connection or auth error: `PROVIDER_TYPES`, matched on the
     exception's class) and the run never got past it; or one of fiden's own models raised
     `fiden.errors.Unavailable` (a usage limit, a provider down; a spent budget is not run at all,
     see below).
   - ``replay_miss``: a recorded call had no recording (`Span.replay == "miss"`, or fiden's own
     `ReplayMiss`).
   - ``scorer_unavailable``: the scorer raised `fiden.errors.ScorerUnavailable`, or a model of
     fiden's own it called was unavailable.
   The cause is decided once, by fiden, when the run is made or scored, and kept in
   ``outcome["excluded"]``. Any other exception, a scorer's included, is a failure of the output:
   the run is scored at the bottom of the scale.
2. Per case and side, a case is excluded when any of its runs is.
   - Excluded on the candidate's side only: the case counts at the bottom of the scale for the
     candidate, a loss against any base score above it (it can never be a win). Leaving it out would
     let a candidate drop exactly the cases it breaks.
   - Excluded on the base's side only, or on both: the case leaves the comparison. What decided it
     is the base's runs, which the candidate does not control.
3. At most `GatePolicy.max_infra_rate` of a suite's cases may be excluded on either side, per suite:
   the test split and each guard suite separately, so a large guard suite cannot dilute the test
   split's rate. Above it there is no verdict.

Runs that were not made at all (a budget that ran out, an evaluation that did not finish) are not
exclusions: they are unscored, and an unscored case leaves the gate without a verdict until a rerun
finishes it."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field

from fiden.tracing.span import Trace

CAUSES = ("provider", "replay_miss", "scorer_unavailable")

# exception class names a model provider raises when the provider, not the request, failed
PROVIDER_TYPES = frozenset(
    {
        "RateLimitError",
        "ModelRateLimitError",
        "ModelQuotaExceededError",
        "RateLimitExceededError",
        "TooManyRequests",
        "ResourceExhausted",
        "OverloadedError",
        "ModelOverloadedError",
        "InternalServerError",
        "ServiceUnavailableError",
        "GatewayTimeoutError",
        "BadGatewayError",
        "ModelServerError",
        "ModelUnavailableError",
        "AuthenticationError",
        "PermissionDeniedError",
        "ModelAuthenticationError",
        "ModelPermissionDeniedError",
        "APIConnectionError",
        "APITimeoutError",
        "ModelConnectionError",
        "ModelTimeoutError",
        "ModelRequestTimeout",
        "IncompleteStreamError",
        "ConnectError",
        "ConnectTimeout",
        "ReadTimeout",
        "WriteTimeout",
        "PoolTimeout",
        "RemoteProtocolError",
        "ProviderError",
    }
)
_FIDEN_TYPES = frozenset({"Unavailable", "ScorerUnavailable"})


def _class_name(error_type: str | None) -> str:
    return (error_type or "").rsplit(".", 1)[-1]


def provider_exception(exc: BaseException) -> bool:
    """An exception of a model provider's own type (by class, anywhere in the chain)."""
    seen = set()
    while exc is not None and id(exc) not in seen:
        if any(k.__name__ in PROVIDER_TYPES for k in type(exc).__mro__):
            return True
        seen.add(id(exc))
        exc = exc.__cause__ or exc.__context__
    return False


def run_cause(t: Trace) -> str | None:
    """The typed cause, from the run's spans, that keeps this run out of the comparison, or None.
    Pure: the spans' structure and exception types decide it, never a message."""
    spans = t.spans
    for i, s in enumerate(spans):
        miss = s.replay == "miss" or _class_name(s.error_type) == "ReplayMiss"
        provider = (
            s.kind == "llm"
            and bool(s.error)
            and (_class_name(s.error_type) in PROVIDER_TYPES or _class_name(s.error_type) in _FIDEN_TYPES)
        )
        if not (miss or provider):
            continue
        # the run got past it when a later call of the same kind and name ended well
        later = any(x.kind == s.kind and x.name == s.name and not x.error and x.replay != "miss"
                    for x in spans[i + 1 :])  # fmt: skip
        if not later:
            return "replay_miss" if miss else "provider"
    return None


def cause(t: Trace) -> str | None:
    """Why this run is out of the comparison (`outcome["excluded"]`, set by fiden when it made or
    scored the run), or None."""
    c = (t.outcome or {}).get("excluded")
    return c if c in CAUSES else None


def has_score(t: Trace) -> bool:
    """The run has a score to count: made, scored, and not excluded."""
    o = t.outcome or {}
    return (o.get("score") is not None and not o.get("unavailable") and not o.get("scorer_error")
            and cause(t) is None)  # fmt: skip


def evidence(t: Trace) -> bool:
    """The run says something about the agent: it was made and not excluded."""
    o = t.outcome or {}
    return not o.get("unavailable") and cause(t) is None


@dataclass(frozen=True)
class Exclusion:
    case_id: str
    side: str  # "base" or "candidate"
    cause: str  # one of CAUSES
    kind: str = ""  # what it was, for reports (`outcome["infra"]`: rate_limit, overloaded, ...)


@dataclass
class Applied:
    """One suite's comparison after the exclusion rules (see the module doc)."""

    base: dict[str, float]  # case -> score, for the cases in the comparison
    candidate: dict[str, float]
    n: int  # cases in the suite
    exclusions: list[Exclusion] = field(default_factory=list)
    dropped: list[str] = field(default_factory=list)  # left out of both sides
    as_losses: list[str] = field(default_factory=list)  # excluded on the candidate's side only
    missing: dict[str, list[str]] = field(default_factory=dict)  # side -> unscored cases (not excluded)

    def rates(self) -> dict[str, tuple[int, Counter]]:
        """side -> (cases excluded on it, their causes)."""
        out: dict[str, tuple[int, Counter]] = {}
        for side in ("base", "candidate"):
            mine = [x for x in self.exclusions if x.side == side]
            if mine:
                out[side] = (len(mine), Counter(x.kind or x.cause for x in mine))
        return out


def _by_case(traces: list[Trace]) -> dict[str, list[Trace]]:
    out: dict[str, list[Trace]] = {}
    for t in traces:
        out.setdefault(t.case_id or "", []).append(t)
    return out


def _side(runs: dict[str, list[Trace]], want: set[str], trials: int | None):
    """(case -> mean score, case -> exclusion cause, unscored cases) of one side on `want`."""
    scores: dict[str, float] = {}
    excluded: dict[str, str] = {}
    unscored: list[str] = []
    for cid in sorted(want):
        rs = runs.get(cid, [])
        why = next((t for t in rs if cause(t) is not None), None)
        if why is not None:
            excluded[cid] = (cause(why), str(why.outcome.get("infra") or cause(why)))
            continue
        ok = [t for t in rs if has_score(t)]
        if not ok or len(ok) < len(rs) or len(ok) < (trials or 1):
            unscored.append(cid)
            continue
        scores[cid] = sum(float(t.outcome["score"]) for t in ok) / len(ok)
    return scores, excluded, unscored


def apply(
    base_traces: list[Trace],
    cand_traces: list[Trace],
    case_ids: list[str],
    *,
    bottom: float = 0.0,
    trials: int | None = None,
    ran: set[str] | None = None,
) -> Applied:
    """The rules of the module doc on one suite: `case_ids` are its cases, `bottom` the lowest score
    on its scale, `trials` the runs each case should have (fewer scored runs: unscored), `ran` the
    cases the candidate was run on (an early stop ran only some; default all)."""
    want = set(case_ids)
    cand_want = want if ran is None else want & ran
    b, b_ex, b_un = _side(_by_case(base_traces), want, trials)
    c, c_ex, c_un = _side(_by_case(cand_traces), cand_want, trials)
    exclusions = [Exclusion(k, "base", *v) for k, v in sorted(b_ex.items())]
    exclusions += [Exclusion(k, "candidate", *v) for k, v in sorted(c_ex.items())]
    dropped = sorted(set(b_ex))
    as_losses = sorted(set(c_ex) - set(b_ex))
    for cid in dropped:
        c.pop(cid, None)
    for cid in as_losses:
        c[cid] = bottom
    c_un = [k for k in c_un if k not in b_ex]  # out of the comparison either way
    missing = {k: v for k, v in (("baseline", b_un), ("candidate", c_un)) if v}
    return Applied(b, c, len(want), exclusions, dropped, as_losses, missing)


def kinds(counts: Counter) -> str:
    return ", ".join(f"{k} {n}" for k, n in counts.most_common())
