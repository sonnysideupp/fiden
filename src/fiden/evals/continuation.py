"""Continuing a gate on added evidence without spending a free look.

A gate that ends INSUFFICIENT_EVIDENCE (the test split could not have accepted anything) or
INCONCLUSIVE (no verdict) can be continued: new test groups are added (`fiden tests generate
--to-power`, a new test-set version) and the same candidate is judged again on everything so far
(`fiden gate --continue DIR`). Simply re-running the fixed gate on the bigger set is not valid: a
candidate judged at several looks, each at alpha, is accepted by chance more often than alpha (the
"naive rerun" row of `scripts/continuation_sim.py`). So every look of one gate is recorded in the
gate ledger, and the looks after the first decide with an e-process that stays valid however many
looks there are and however the decision to add more was made.

The guarantee. The null is the gate's own (the sign test's): among the groups where the two configs
differ, each is a win for the candidate with probability at most 1/2, independently of everything
else that was observed (which groups differ, which went unscored, the base's scores).

- Look 1 is the ordinary gate. It can accept with probability at most `alpha_1`, the exact size of
  what it ran: 0 when it could not accept at all (INSUFFICIENT_EVIDENCE, or nothing ran), the exact
  size of the one-sided sign test at its number of disagreeing groups for the fixed gate
  (`fixed_size`), or the alpha its group-sequential boundaries spent (`--sequential`).
- Every later look computes the mixture e-value `mixture_evalue(wins, losses)` over all the groups
  judged so far (look 1's included). It is the likelihood ratio of "each disagreeing group is a win
  with probability p" against p = 1/2, averaged over p uniform on [1/2, 1]. Under the null it is a
  nonnegative supermartingale in the order groups are observed (each component ratio is, and so is
  their average), starting at 1, so by Ville's inequality the chance that it EVER reaches
  1 / (alpha - alpha_1) is at most alpha - alpha_1, whatever the number of looks, the batch sizes,
  and whether the user chose to continue after seeing the data.
- A look accepts only if the e-value has reached that threshold AND the gate's other checks pass
  (the bootstrap CI's lower bound clears the margin, case regressions, guards, fidelity); the extra
  checks can only remove accepts.
So P(any look accepts | null) <= alpha_1 + (alpha - alpha_1) = alpha.

The e-value depends only on the counts of wins and losses, not on their order, so the looks need no
bookkeeping beyond the counts; 7 wins and no losses reach 20 (alpha = 0.05) where the fixed sign test
needs 5. That is the price of being able to continue as often as needed; `fiden power --plan` sizes
continuations with this rule, not the fixed one.

Stopping without an accept never adds a false accept. A continuation look REJECTS when the loss side
of the same e-process shows the candidate is worse, or for futility: the CI's upper bound is below
the effect the plan was made for (more groups of the same kind would most likely not show it).
Otherwise it stays INSUFFICIENT_EVIDENCE, with the cheapest next step."""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

from fiden.evals.identity import Candidate
from fiden.evals.stats import sign_test_greater


def _log_binom_cdf_half(n: int, k: int) -> float:
    """log P(Binomial(n, 1/2) <= k)."""
    if k < 0:
        return -math.inf
    if k >= n:
        return 0.0
    logs = [_log_comb(n, i) for i in range(k + 1)]
    top = max(logs)
    return top + math.log(sum(math.exp(x - top) for x in logs)) - n * math.log(2)


@lru_cache(maxsize=65536)
def _log_comb(n: int, k: int) -> float:
    return math.lgamma(n + 1) - math.lgamma(k + 1) - math.lgamma(n - k + 1)


@lru_cache(maxsize=65536)
def log_mixture_evalue(wins: int, losses: int) -> float:
    """log of `mixture_evalue`."""
    n = wins + losses
    if n == 0:
        return 0.0
    # 2 * 2^n * Int_{1/2}^{1} p^W (1-p)^L dp = 2^(n+1) B(W+1, L+1) P(Bin(n+1, 1/2) <= W)
    log_beta = math.lgamma(wins + 1) + math.lgamma(losses + 1) - math.lgamma(n + 2)
    return (n + 1) * math.log(2) + log_beta + _log_binom_cdf_half(n + 1, wins)


def mixture_evalue(wins: int, losses: int) -> float:
    """The e-value for "the candidate wins more often than it loses" after `wins` and `losses`
    disagreeing groups (ties carry no evidence): the likelihood ratio against p = 1/2, averaged over
    p uniform on [1/2, 1]. 5 wins and no losses give 10.5, 7 give 31.9; 1 at no evidence."""
    return math.exp(log_mixture_evalue(wins, losses))


def wins_needed(discordant: int, alpha: float) -> int | None:
    """The fewest wins among `discordant` disagreeing groups at which the e-value reaches 1/alpha, or
    None when even all of them do not."""
    if alpha <= 0:
        return None
    target = -math.log(alpha)
    for w in range(discordant + 1):
        if log_mixture_evalue(w, discordant - w) >= target - 1e-12:
            return w
    return None


def fixed_size(discordant: int, alpha: float) -> float:
    """The exact size of the one-sided sign test at level alpha with this many disagreeing groups:
    P(Binomial(n, 1/2) >= c) for the smallest c whose tail is <= alpha (0 when no c is)."""
    for c in range(discordant + 1):
        tail = sign_test_greater(c, discordant - c)
        if tail <= alpha + 1e-12:
            return tail if discordant else 0.0
    return 0.0


def gate_id(generation: str, candidate: Candidate) -> str:
    """One gate, and one alpha budget: a candidate (`fiden.evals.identity.Candidate`: the change from
    the base config and code) on a test-set generation (`EvidenceStore.generation`: a test set and
    what it became as cases were edited or added). Every look at the candidate on that generation,
    a re-gate after an unrelated commit, with more trials, on an edited test set, or a continuation,
    is a look of this gate and spends from its one alpha. A `local:` model counts as the weights it
    serves: a retrained adapter is a new candidate."""
    body = json.dumps([generation, candidate.id])
    return hashlib.sha256(body.encode()).hexdigest()[:16]


@dataclass
class Look:
    """One look of a gate at its test set: what it saw and what it could have spent."""

    at: float
    fingerprint: str  # the test set this look judged
    test_version: str | None  # None: the project's own test split
    groups: int
    wins: int
    losses: int
    # "fixed" (a gate, the first or a re-gate), "e-process" (a continuation), "eval" (the test split
    # shown by `fiden eval`), "carried" (an ACCEPTED verdict carried across a commit that cannot have
    # changed the agent: `fiden.evals.carry`; no runs, no alpha) or "not run"
    rule: str
    alpha_spent: float  # the most this look's accept could have added to the false-accept rate
    verdict: str
    e_value: float | None = None
    threshold: float | None = None
    target_effect: float | None = None  # the effect the next step was planned for (futility)
    evidence: str | None = None  # digest of the runs it saw (`evidence_digest`): one look per distinct set
    ledger_look: int | None = None  # the evidence store's look these runs opened (None: all counted before)
    level: float | None = None  # the alpha this look was decided at (None: recorded before levels were)
    code: str | None = None  # the candidate's code version
    base_code: str | None = None  # the base side's
    runs: list[str] | None = None  # the candidate's runs it saw (trace ids): reading them again is this look
    # what its process read of the project's files while it ran (`fiden.evals.carry.footprint_of`):
    # whether its ACCEPTED verdict can carry to a later commit. None: not watched
    footprint: dict | None = None
    recordings: str | None = None  # the recordings' digest (`fiden.provenance`) its runs replayed
    carried: dict | None = (
        None  # rule "carried": the look whose verdict it carries ({"evidence", "at", "code"})
    )

    def to_dict(self) -> dict:
        return dict(self.__dict__)

    @classmethod
    def from_dict(cls, d: dict) -> Look:
        known = set(cls.__dataclass_fields__)
        return cls(**{k: v for k, v in d.items() if k in known})


@dataclass
class GateLooks:
    """Every look of one gate, oldest first."""

    gate: str
    alpha: float
    looks: list[Look] = field(default_factory=list)

    @property
    def fixed_alpha(self) -> float:
        """What the looks before any continuation (gates, re-gates, evaluations of the test split)
        could have spent: the e-process gets the rest."""
        return sum(x.alpha_spent for x in self.looks if x.rule != "e-process")

    @property
    def spent(self) -> float:
        """Every look's spend, a continuation's reservation included."""
        return sum(x.alpha_spent for x in self.looks)

    @property
    def chain(self) -> float | None:
        """The alpha the continuations reserved when the first of them ran, or None before one has."""
        first = next((x for x in self.looks if x.rule == "e-process"), None)
        return None if first is None else (first.level if first.level is not None else None)

    @property
    def remaining(self) -> float:
        """The alpha left: what a new look may be decided at. Once a continuation has run, its
        e-process holds all of it, and a fresh look (a re-gate) gets nothing."""
        if self.chain is not None:
            return max(0.0, self.alpha - self.spent)
        return max(0.0, self.alpha - self.fixed_alpha)

    @property
    def continuation_alpha(self) -> float:
        """What the e-process of the continuations runs at: the alpha reserved when the first ran, or
        (before one has) what is left."""
        return self.chain if self.chain is not None else max(0.0, self.alpha - self.fixed_alpha)

    @property
    def threshold(self) -> float | None:
        """The e-value a continuation needs to accept: 1 / (alpha - alpha_1); None when nothing is left."""
        a = self.continuation_alpha
        return 1 / a if a > 1e-12 else None

    def seen(self, runs: set[str]) -> Look | None:
        """The earlier look whose runs include all of `runs` (the same evidence read again), if any:
        the one decided at the highest level."""
        if not runs:
            return None
        hits = [x for x in self.looks if x.runs and runs <= set(x.runs) and x.level is not None]
        return max(hits, key=lambda x: x.level) if hits else None

    @property
    def candidate_ran(self) -> bool:
        return any(x.rule != "not run" for x in self.looks)

    def to_dict(self) -> dict:
        return {
            "gate": self.gate,
            "alpha": self.alpha,
            "fixed_alpha": self.fixed_alpha,
            "spent_alpha": self.spent,
            "remaining_alpha": self.remaining,
            "threshold": self.threshold,
            "looks": [
                {k: v for k, v in x.to_dict().items() if k not in ("runs", "footprint")} for x in self.looks
            ],
        }


# -- where looks are kept --------------------------------------------------------------------------
# The seam between the continuation rule and storage: the rule only calls `record_continuation`,
# `gate_looks`, `link_testsets`, `ancestors` and `earlier_gate`. They keep the looks in the work
# dir's evidence store (`fiden.evals.evidence`, the `gate_looks` and `lineage` tables), beside the
# ledger's looks: a gate look names the ledger look its runs opened, and both count one look per
# distinct set of fresh test-split evidence. (`gate_looks.json` of earlier versions is migrated.)


def _store(workdir: str | Path):
    from fiden.evals.evidence import EvidenceStore

    return EvidenceStore(workdir)


def evidence_digest(base_scores: dict[str, float], cand_traces) -> str:
    """What a look saw on the test split: the candidate's runs (case, trace). The same runs read again
    from the cache are the same evidence, not a new look; any fresh run (a new trial, new code, a new
    case) makes a new one. (`base_scores` is kept for callers; the candidate's runs decide.)"""
    runs = sorted((t.case_id or "", t.trace_id) for t in cand_traces)
    return hashlib.sha256(json.dumps(runs).encode()).hexdigest()[:16]


def gate_looks(workdir: str | Path, gate: str, alpha: float = 0.05) -> GateLooks:
    stored, looks = _store(workdir).gate_looks(gate)
    return GateLooks(gate, alpha if stored is None else stored, [Look.from_dict(x) for x in looks])


def record_continuation(
    workdir: str | Path, gate: str, look: Look, alpha: float, ledger_look: int | None = None
) -> GateLooks:
    """Record a look of `gate`. A look is fresh test-split evidence: a look whose evidence digest is
    already recorded for this gate (the same runs, read again) is not counted twice. `ledger_look` is
    the evidence store's look the same runs opened, if they opened one."""
    store = _store(workdir)
    store.record_gate_look(gate, alpha, look.to_dict(), ledger_look)
    return gate_looks(workdir, gate, alpha)


def link_testsets(workdir: str | Path, child: str, parent: str) -> None:
    """Record that test set `child` is `parent` with cases added."""
    store = _store(workdir)
    if store.parents().get(child) != parent:
        store.link_testsets(child, parent)


def ancestors(workdir: str | Path, fingerprint: str) -> list[str]:
    lineage = _store(workdir).parents()
    out, cur = [], fingerprint
    while cur in lineage and lineage[cur] not in out and len(out) < 1000:
        cur = lineage[cur]
        out.append(cur)
    return out


def earlier_gate(workdir: str | Path, fingerprints: list[str], gid: str) -> str | None:
    """`gid` when one of its looks judged one of these test sets (a test set this one grew from), else
    None."""
    _, looks = _store(workdir).gate_looks(gid)
    return gid if any(x.get("fingerprint") in fingerprints for x in looks) else None


@dataclass
class ContinuationDecision:
    """A continuation look's decision on the groups judged so far."""

    decision: str  # "accept", "reject" (worse, or futile), "continue" or "exhausted" (no alpha left)
    reason: str
    wins: int
    losses: int
    e_value: float
    threshold: float | None
    e_loss: float
    futile: bool = False

    def to_dict(self) -> dict:
        return dict(self.__dict__)


def decide(
    wins: int,
    losses: int,
    looks: GateLooks,
    ci: tuple[float, float],
    other_checks_pass: bool,
    min_delta: float,
    target_effect: float | None,
) -> ContinuationDecision:
    """The continuation rule (see the module docstring): accept on the e-process plus the gate's
    other checks, reject when the candidate is shown worse or the target is out of reach, else
    continue. `other_checks_pass` is the gate's CI and regression checks."""
    e = mixture_evalue(wins, losses)
    e_loss = mixture_evalue(losses, wins)
    thr = looks.threshold
    base = dict(wins=wins, losses=losses, e_value=e, threshold=thr, e_loss=e_loss)
    if thr is not None and e >= thr - 1e-9 and other_checks_pass and ci[0] > min_delta:
        return ContinuationDecision(
            "accept",
            f"e-value {e:.1f} >= {thr:.1f} (= 1/{looks.remaining:.3g}, the alpha left after the first look) "
            "over every group judged so far, and the CI clears the margin",
            **base,
        )
    if e_loss >= 1 / looks.alpha:
        return ContinuationDecision(
            "reject",
            f"the candidate is worse: loss-side e-value {e_loss:.1f} >= {1 / looks.alpha:.0f}",
            **base,
        )
    if target_effect is not None and ci[1] < target_effect:
        return ContinuationDecision(
            "reject",
            f"futile: the CI's upper bound {ci[1]:+.3f} is below the {target_effect:+.3f} the evidence was "
            "planned for",
            futile=True,
            **base,
        )
    if thr is None:  # nothing against the candidate: no look of this gate can accept it any more
        return ContinuationDecision(
            "exhausted",
            "no alpha is left: the earlier looks spent all of it, so no later look can accept",
            **base,
        )
    return ContinuationDecision(
        "continue", f"e-value {e:.2f} of the {thr:.1f} needed: not enough evidence yet", **base
    )
