"""The comparison behind every gate report: baseline vs candidate, case by case, with the gate's
statistics kept beside each number.

`build` is a pure function of plain data: a gate's `gate.json` payload (`GateRun.report()`) and,
when there is one, its run record (`gate_run.json`, `fiden.sinks.records.gate_record`), which adds
each run's trials, latency, cost, replay counts and content. The same inputs always give the same
`Comparison`; nothing reads the clock, the disk or a model. `from_run` builds it from a `GateRun` in
memory, `load` from a `fiden gate --out` directory, so `fiden compare DIR` shows exactly what
`fiden gate` showed.

Each case is matched by id across the two sides, its trials collapsed into one row, and classed by
its score first, since the score is what the gate judges:

- Regression: the score dropped (whatever latency and cost did: failing faster is still failing);
- Improvement: the score rose;
- Tradeoff: the same score, at a different latency or cost (either way: the columns show which);
- Tie: no difference past the thresholds (`Thresholds`; latency and cost are noisy, so a small
  relative change does not count);

so "N regressions" counts the cases whose score dropped, and nothing else;

and, before any of those, the cases that cannot be compared honestly: "not run" (the candidate did
not run it, e.g. an early-stopped gate's remaining groups), "unscored" (a side has no score), and
"replay miss" (a replayable call ran live on either side, so the run measured something other than
the recorded case).

Per case there is no interval (two trials are no sample); the intervals are where the gate computed
them: the test score over case groups (bootstrap CI and the exact one-sided sign test), every guard,
every cost metric, and each tag's slice of the test groups."""

from __future__ import annotations

import functools
import json
import math
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from fiden.compare import fmt

CLASSES = ("regression", "tradeoff", "replay_miss", "unscored", "improvement", "tie", "not_run")
LABELS = {
    "regression": "Regression",
    "tradeoff": "Tradeoff",
    "improvement": "Improvement",
    "tie": "Tie",
    "replay_miss": "Replay miss",
    "unscored": "Unscored",
    "not_run": "Not run",
}
# a shape for every class, so no meaning is carried by color alone
SYMBOLS = {
    "regression": "▼",
    "tradeoff": "◆",
    "improvement": "▲",
    "tie": "=",
    "replay_miss": "↯",
    "unscored": "?",
    "not_run": "·",
}
SORTS = ("regressions", "delta", "case")
ONLY = {"regressions": "regression", "improvements": "improvement", "tradeoffs": "tradeoff"}
DIMENSIONS = ("score", "latency", "cost")
COST_UNITS = {"usd": "cost (USD)", "tokens": "tokens", "calls": "model calls"}
EPS = 1e-9  # the gate's own tie tolerance (fiden.evals.stats)


@dataclass(frozen=True)
class Thresholds:
    """How large a per-case latency or cost change must be to count as better or worse. Both are
    relative to the base side's value (latency also needs `latency_abs_s` in absolute terms, so a
    20 ms run getting 5 ms slower is not a regression). Any score difference counts, as in the gate."""

    latency_rel: float = 0.25
    latency_abs_s: float = 0.05
    cost_rel: float = 0.10


@dataclass
class Paired:
    """One paired comparison as the gate computed it (`fiden.evals.stats.PairedResult`)."""

    n: int
    baseline: float
    candidate: float
    delta: float
    ci_low: float
    ci_high: float
    wins: int
    losses: int
    p_value: float = 1.0  # two-sided sign test
    p_better: float = 1.0  # one-sided sign test: the gate's

    @property
    def ties(self) -> int:
        return max(0, self.n - self.wins - self.losses)

    @property
    def excludes_zero(self) -> int:
        """1 when the whole interval is above 0, -1 when below, 0 when it spans 0."""
        return 1 if self.ci_low > 0 else -1 if self.ci_high < 0 else 0

    @classmethod
    def from_dict(cls, d: dict | None) -> Paired | None:
        if not d:
            return None
        return cls(int(d.get("n") or 0), float(d.get("baseline") or 0.0), float(d.get("candidate") or 0.0),
                   float(d.get("delta") or 0.0), float(d.get("ci_low") or 0.0), float(d.get("ci_high") or 0.0),
                   int(d.get("wins") or 0), int(d.get("losses") or 0), float(d.get("p_value", 1.0)),
                   float(d.get("p_better", 1.0)))  # fmt: skip


@dataclass
class Perm:
    """paired-v2's stratified permutation test as the gate decided on it (`fiden.evals.paired.PermTest`):
    the mean group difference, its one-sided (1 - alpha) bounds, and the one-sided p-values that the
    candidate is better (the improvement test) and worse (the harm rule)."""

    n: int
    mean: float
    low: float
    high: float
    p: float
    alpha: float
    p_worse: float | None = None  # None: a gate.json from before 0.2.0 recorded it
    harm_alpha: float | None = None  # the harm rule's level (None: recorded before it had its own, = alpha)

    @classmethod
    def from_design(cls, design: dict | None) -> Perm | None:
        test = ((design or {}).get("statistics") or {}).get("test")
        if not test or (design or {}).get("name") != "paired-v2":
            return None
        pw = test.get("p_worse")
        return cls(int(test.get("groups") or 0), float(test.get("mean") or 0.0), float(test.get("ci_low") or 0.0),
                   float(test.get("ci_high") or 0.0), float(test.get("p", 1.0)), float(test.get("alpha", 0.05)),
                   None if pw is None else float(pw),
                   None if test.get("harm_alpha") is None else float(test["harm_alpha"]))  # fmt: skip

    @property
    def level(self) -> str:
        """ "one-sided 95%": what each bound is."""
        return f"one-sided {1 - self.alpha:.0%}"

    @property
    def shown_p(self) -> float:
        """The p-value of the direction the mean moved: better's at or above 0, worse's below it."""
        return self.p_worse if self.mean < 0 and self.p_worse is not None else self.p

    @property
    def harm_level(self) -> float:
        """The level "shown worse" needs: the gate's harm level, stricter than alpha by default."""
        return self.harm_alpha if self.harm_alpha is not None else self.alpha

    @property
    def shown_alpha(self) -> float:
        """The level `shown_p` is judged at: alpha for better, the harm level for worse."""
        return self.harm_level if self.side == "worse" else self.alpha

    @property
    def side(self) -> str:
        return "worse" if self.mean < 0 and self.p_worse is not None else "better"


@dataclass
class Trial:
    """One run of one case on one side."""

    trial: int
    score: float | None
    passed: bool | None
    unscored: bool
    latency_s: float | None = None
    cost: float | None = None  # in the comparison's cost unit
    tokens: float | None = None
    llm_calls: float | None = None
    usd: float | None = None
    replay_hits: int = 0
    replay_misses: int = 0
    detail: str = ""
    error: str | None = None
    error_class: str | None = None  # fiden.attribution: tool/raised, infra/rate_limit, ...
    trace: str | None = None
    input: str | None = None
    output: str | None = None
    spans: list[dict] = field(default_factory=list)


@dataclass
class Side:
    """One side of one case, its trials collapsed."""

    trials: int = 0
    scored: int = 0
    passed: int = 0
    score: float | None = None  # mean over scored trials (the gate's case score)
    latency_s: float | None = None
    cost: float | None = None
    replay_hits: int = 0
    replay_misses: int = 0
    binary: bool = True  # every scored trial scored 0 or 1 (a pass count says it all)

    @property
    def pass_rate(self) -> float | None:
        return self.passed / self.scored if self.scored else None


@dataclass
class CaseRow:
    case: str
    group: str
    klass: str
    base: Side
    candidate: Side
    ran: bool  # the candidate ran it
    score_delta: float | None = None
    latency_delta: float | None = None
    cost_delta: float | None = None
    dims: dict[str, int | None] = field(default_factory=dict)  # +1 better, -1 worse, 0 same, None unknown
    tags: list[str] = field(default_factory=list)
    input: str | None = None
    expected: str | None = None
    base_trials: list[Trial] = field(default_factory=list)
    candidate_trials: list[Trial] = field(default_factory=list)

    @property
    def label(self) -> str:
        return LABELS[self.klass]

    @property
    def symbol(self) -> str:
        return SYMBOLS[self.klass]

    @property
    def replay_misses(self) -> int:
        return self.base.replay_misses + self.candidate.replay_misses

    @property
    def worse_on(self) -> list[str]:
        return [d for d in DIMENSIONS if self.dims.get(d) == -1]

    @property
    def better_on(self) -> list[str]:
        return [d for d in DIMENSIONS if self.dims.get(d) == 1]


@dataclass
class GroupRow:
    """One case group: the unit the CI resamples and the sign test counts."""

    group: str
    cases: list[str]
    ran: bool
    baseline: float | None
    candidate: float | None
    delta: float | None
    direction: str  # better, worse, tie, not run, unscored


@dataclass
class Slice:
    """The test groups that carry one tag, compared with the gate's own statistics."""

    tag: str
    groups: int
    paired: Paired


@dataclass
class Guard:
    name: str
    paired: Paired | None
    passed: bool | None
    detail: str = ""
    status: str = ""  # "undecided": too few guard groups to rule out harm or show it (`fiden.evals.guards`)

    @property
    def undecided(self) -> bool:
        return self.passed is False and self.status == "undecided"


@dataclass
class CostMetric:
    metric: str  # latency_s, llm_calls, tokens
    label: str
    unit: str  # s, calls, tokens
    paired: Paired


@dataclass
class Coverage:
    """Which test groups the comparison covers. An early-stopped gate ran only some of them: its
    delta, interval and sign test are over those, and the report must say so."""

    total_groups: int
    ran: list[str]
    not_run: list[str]
    stopped: bool = False  # the candidate stopped before its last group
    mode: str | None = None  # exact, sequential, off; None: no early stopping
    decision: str | None = None
    reason: str = ""
    scored_groups: int | None = None  # groups scored on both sides (primary.n)
    started: bool = True  # the candidate ran at all (a gate can stop before it: changed tests, no power)

    @property
    def partial(self) -> bool:
        return self.stopped or (self.scored_groups is not None and self.scored_groups < self.total_groups)

    def sentence(self) -> str:
        """What the delta and interval cover, in one sentence."""
        n, k = self.total_groups, len(self.ran)
        if not self.started:
            return f"the candidate was not run on any of the {n} test groups"
        if self.stopped:
            return (f"Δ, CI and sign test cover only the {k} of {n} test groups the candidate ran; "
                    f"the other {n - k} were not run")  # fmt: skip
        if self.scored_groups is not None and self.scored_groups < n:
            return (f"Δ, CI and sign test cover only the {self.scored_groups} of {n} test groups scored on "
                    "both sides")  # fmt: skip
        return f"all {n} test groups ran on both sides" if n else "no test group ran"

    def why(self) -> str:
        """Why it stopped, and what the verdict then rests on."""
        if not self.stopped:
            return ""
        reason = self.reason or "the verdict was decided"
        if self.mode == "sequential":
            return (f"{reason}; the verdict is the group-sequential test's (false-accept rate at most alpha), "
                    "and had every group run, the fixed gate might have decided differently")  # fmt: skip
        if self.decision == "accept":
            return f"{reason}, so the verdict is the one the full gate would reach"
        return f"{reason}: had every group run, the change could not have been accepted either"


@dataclass
class ModelUse:
    """A local (open, maybe fine-tuned) model the change puts in a config: what it is and was trained
    on, and what serving it cost on each side of the gate that ran it."""

    param: str
    spec: str
    summary: str  # base model, adapter, training job and data manifest, in one line
    usage: dict[str, str] = field(default_factory=dict)  # where it ran ("test", "guard: NAME") -> usage line

    @property
    def detail(self) -> str:
        """The summary without its leading "param = ": for a renderer that shows the param apart."""
        return self.summary.removeprefix(f"{self.param} = ")


# what a verdict says about the change, beside it: worse (or not safe), or can't tell either way
# (ACCEPTED needs no gloss: it says better)
# gate.json's `inconclusive.kind` for evidence that settles nothing: on the test split ("evidence"), or only
# on a guard too small to rule out harm ("guard", `fiden.evals.guards`)
UNDECIDED_KINDS: tuple[str | None, ...] = ("evidence", "guard")

FINDING = {
    "REJECTED": "worse or not safe",
    "INCONCLUSIVE": "can't tell",
    "INSUFFICIENT_EVIDENCE": "can't tell",
}


@dataclass
class Comparison:
    project: str
    verdict: str
    accepted: bool
    summary: str
    confidence: float
    primary: Paired | None
    coverage: Coverage
    cases: list[CaseRow]
    groups: list[GroupRow]
    guards: list[Guard] = field(default_factory=list)
    costs: list[CostMetric] = field(default_factory=list)
    slices: list[Slice] = field(default_factory=list)
    checks: list[dict] = field(default_factory=list)
    why: list[str] = field(default_factory=list)  # why it is not ACCEPTED: failed checks, what stopping meant
    headline: str | None = None  # why nothing (more) ran, when the gate stopped before the candidate
    measure: str = "pass rate"  # or "mean score" (partial credit)
    top: float = 1.0  # the score scale's top: 1 unless the scorer uses a wider one
    cost_unit: str | None = None  # usd, tokens, calls: what the per-case cost column shows
    change: dict = field(default_factory=dict)  # key -> [base value, candidate value]
    diff: dict | None = None  # a code change (fiden.certify)
    component: str | None = None
    fingerprint: str | None = None
    warnings: list[str] = field(default_factory=list)
    timing: list[str] = field(default_factory=list)
    replay: dict[str, dict[str, int]] = field(default_factory=dict)  # side -> hits, misses
    errors: dict[str, dict] = field(default_factory=dict)  # side -> error-class breakdown (fiden.attribution)
    thresholds: Thresholds = field(default_factory=Thresholds)
    has_runs: bool = False  # per-trial data (gate_run.json) was available
    run_id: str | None = None
    models: list[ModelUse] = field(default_factory=list)  # local models in the change (fiden.train)
    design: list[str] = field(default_factory=list)  # what the gate's design planned and found
    design_name: str = "paired-v1"  # the design it was decided by (a record from before 0.2 has none: v1)
    # gate.json's `inconclusive`: why there is no verdict and, for evidence that settles nothing, what
    # the test split could certify and what would settle it (`fiden.evals.gate.undecided_evidence`)
    settle: dict = field(default_factory=dict)
    perm: Perm | None = None  # paired-v2's permutation test: the statistic its verdict was decided on
    harm: list[str] = field(default_factory=list)  # what showed it worse (a REJECTED gate's harm rule)

    @property
    def improved(self) -> bool:
        """The improvement check passed (the design's own test: paired-v2's permutation test, a
        sequential look's decision, paired-v1's CI and sign test)."""
        return any(c.get("name") == "test improvement" and c.get("passed") for c in self.checks)

    @property
    def shown_worse(self) -> bool:
        """The harm rule fired on the test split: the design's improvement test mirrored."""
        return self.verdict == "REJECTED" and any(h.startswith("worse on the test split") for h in self.harm)

    def score_state(self) -> tuple[str, str]:
        """(tone, words) for the test score's card. paired-v2: from the verdict's own rules, the
        improvement test and the harm rule; paired-v1 (as it always was): the sign test at alpha."""
        if self.perm is None:
            p = self.primary
            sig = p is not None and p.p_better <= self.alpha + 1e-12
            return ("good", "✓ significant") if sig else ("muted", "not significant")
        if self.improved:
            return "good", "✓ shown better"
        if self.shown_worse:
            return "bad", "✗ shown worse"
        return "muted", "not shown better or worse"

    def test_name(self) -> str:
        return "permutation test" if self.perm is not None else "sign test"

    def test_stat(self) -> str:
        """ "permutation p=0.0002 (one-sided, better)" under paired-v2, "sign test p=0.0002" under v1."""
        if self.perm is not None:
            return f"permutation {fmt.pvalue(self.perm.shown_p)} (one-sided, {self.perm.side})"
        p = self.primary
        return f"sign test {fmt.pvalue(p.p_better if p is not None else None)}"

    def score_bounds(self, minus: str = "-") -> str:
        """ "[18.2, 44.0] 95% CI", or paired-v2's "[20.1, 42.5] one-sided 95% bounds"."""
        if self.perm is not None:
            return f"{fmt.interval(self.perm.low, self.perm.high, self.top, minus)} {self.perm.level} bounds"
        p = self.primary
        if p is None:
            return ""
        return f"{fmt.interval(p.ci_low, p.ci_high, self.top, minus)} {self.confidence:.0%} CI"

    @property
    def score_direction(self) -> int:
        """1 when the decided interval is above 0, -1 below, 0 across it (the delta's color)."""
        if self.perm is not None:
            return 1 if self.perm.low > 0 else -1 if self.perm.high < 0 else 0
        return self.primary.excludes_zero if self.primary is not None else 0

    @functools.cached_property
    def latency_digits(self) -> int | None:
        """The ms digits the per-case latency column shares (`fmt.seconds_digits`)."""
        return fmt.seconds_digits(*(c.latency_delta for c in self.cases))

    def cost_state(self, m: CostMetric) -> tuple[int, str]:
        """(direction, words) for a latency or cost metric: -1 lower, 1 higher, 0 neither. Its interval
        must exclude 0 AND the change must reach the practical threshold the legend states (latency
        past ±25% of the base's and 50 ms, cost past ±10%): a 0.01 ms change the CI is sure of is not
        a slowdown anyone would notice, so it is not marked worse."""
        p, th = m.paired, self.thresholds
        if p.excludes_zero == 0:
            return 0, "CI includes 0"
        base = abs(p.baseline)
        if m.metric == "latency_s":
            floor = max(th.latency_rel * base, th.latency_abs_s)
            under = f"±{th.latency_rel:.0%} and {fmt.seconds(th.latency_abs_s)}"
        else:
            floor, under = th.cost_rel * base, f"±{th.cost_rel:.0%}"
        if abs(p.delta) < floor:
            return 0, f"under {under}"
        return p.excludes_zero, "▲ lower, CI excludes 0" if p.excludes_zero < 0 else "▼ higher, CI excludes 0"

    @property
    def finding(self) -> str:
        """What the verdict says about the change, in words ("worse or not safe", "can't tell"); "" for
        ACCEPTED, which says it."""
        return FINDING.get(self.verdict, "")

    @property
    def undecided(self) -> bool:
        """INCONCLUSIVE because the evidence settles nothing (not because runs were left unscored)."""
        return self.verdict == "INCONCLUSIVE" and self.settle.get("kind") in UNDECIDED_KINDS

    @property
    def settle_lines(self) -> list[str]:
        """What would settle an undecided gate, one line each (smallest gain, groups needed, next)."""
        return [str(x) for x in self.settle.get("lines") or []] if self.undecided else []

    @property
    def alpha(self) -> float:
        return 1 - self.confidence

    @property
    def counts(self) -> dict[str, int]:
        out = dict.fromkeys(CLASSES, 0)
        for c in self.cases:
            out[c.klass] += 1
        return out

    @property
    def checks_phrase(self) -> str:
        """'all passed', or '1 failed · 1 unverified' (a check that could not be checked)."""
        unverified = sum(c.get("status") == "unverified" for c in self.checks)
        failed = sum(not c.get("passed") for c in self.checks) - unverified
        parts = [f"{failed} failed"] * bool(failed) + [f"{unverified} unverified"] * bool(unverified)
        return " · ".join(parts) or "all passed"

    def counts_phrase(self) -> str:
        """1 regression · 11 tradeoffs · 18 improvements · 10 not run."""
        many = {"regression": "regressions", "tradeoff": "tradeoffs", "improvement": "improvements", "tie": "ties",
                "replay_miss": "replay misses", "unscored": "unscored", "not_run": "not run"}  # fmt: skip
        return " · ".join(
            f"{n} {LABELS[k].lower() if n == 1 else many[k]}" for k, n in self.counts.items() if n
        )

    @property
    def error_rows(self) -> list[tuple[str, int, int, str]]:
        """(class, base runs, candidate runs, kinds) for each error class either side hit."""
        from fiden.attribution import compare_rows

        base, cand = self.errors.get("base"), self.errors.get("candidate")
        return compare_rows(base, cand) if base and cand else []

    @property
    def error_scope(self) -> str:
        """Which runs the error rows count: the runs of the cases both sides ran (gate.json's
        `errors.*.cases`), or every run of each side (older gate.json)."""
        n = (self.errors.get("base") or {}).get("cases")
        return f"in runs per side, on the {n} cases both sides ran" if n is not None else "in runs per side"

    @property
    def error_brief(self) -> str:
        """`tool 3 → 1 · infra 1 → 0`: the tool outages and infra noise, base → candidate."""
        rows = self.error_rows
        parts = [f"{cls} {b} → {c}" for cls, b, c, _ in rows if cls in ("tool", "infra")]
        return " · ".join(parts) or fmt.plural(len(rows), "class", "classes")

    @property
    def has_replay(self) -> bool:
        """Some run had replayable calls: the "ran live" column means something."""
        return any(r["hits"] + r["misses"] for r in self.replay.values())

    @property
    def inconclusive(self) -> bool:
        return self.verdict in ("INCONCLUSIVE", "INSUFFICIENT_EVIDENCE")

    def score_line(self, minus: str = "-") -> str:
        """ "+31.1 pts [18.2, 44.0] 95% CI, sign test p=0.0002 (one-sided), 23 better / 2 worse of 37
        groups": the test change with its interval, never without."""
        p = self.primary
        if p is None or p.n == 0:
            return "no test group was scored on both sides"
        if self.perm is not None:  # paired-v2: the statistic its verdict was decided on
            return (f"{fmt.score_delta(p.delta, self.top, minus)} {self.score_bounds(minus)}, {self.test_stat()}, "
                    f"{p.wins} better / {p.losses} worse of {fmt.plural(p.n, 'group')}")  # fmt: skip
        return (
            f"{fmt.score_delta(p.delta, self.top, minus)} {fmt.interval(p.ci_low, p.ci_high, self.top, minus)} "
            f"{self.confidence:.0%} CI, sign test {fmt.pvalue(p.p_better)} (one-sided), "
            f"{p.wins} better / {p.losses} worse of {fmt.plural(p.n, 'group')}"
        )

    def select(self, sort: str = "regressions", only: str | None = None) -> list[CaseRow]:
        return sort_cases(filter_cases(self.cases, only), sort)

    def to_dict(self) -> dict:
        d = asdict(self)
        d["alpha"] = self.alpha
        d["counts"] = self.counts
        for row, c in zip(d["cases"], self.cases, strict=True):
            row["label"], row["symbol"] = c.label, c.symbol
        return d


# -- sorting and filtering --------------------------------------------------------------------------
def natural(text: str) -> list:
    """c2 before c10."""
    # isdecimal, not isdigit: "²" is a digit int() cannot read ("5²")
    return [int(t) if t.isdecimal() else t.lower() for t in re.split(r"(\d+)", str(text))]


_RANK = {k: i for i, k in enumerate(CLASSES)}


def sort_cases(cases: list[CaseRow], sort: str = "regressions") -> list[CaseRow]:
    """regressions: every case whose score dropped first, worst first; then tradeoffs (same score,
    other latency or cost), the cases that cannot be compared, improvements, ties and not run. delta: the largest score change either way
    first. case: by case id."""
    if sort not in SORTS:
        raise ValueError(f"sort is one of {SORTS}, not {sort!r}")
    if sort == "case":
        return sorted(cases, key=lambda c: natural(c.case))
    if sort == "delta":
        return sorted(
            cases, key=lambda c: (c.score_delta is None, -abs(c.score_delta or 0.0), natural(c.case))
        )
    return sorted(
        cases,
        key=lambda c: (c.dims.get("score") != -1, _RANK[c.klass], c.score_delta if c.score_delta is not None
                       else math.inf, natural(c.case)),
    )  # fmt: skip


def filter_cases(cases: list[CaseRow], only: str | None) -> list[CaseRow]:
    """only: regressions, improvements or tradeoffs (None: every case)."""
    if only is None:
        return list(cases)
    if only not in ONLY:
        raise ValueError(f"only is one of {tuple(ONLY)}, not {only!r}")
    return [c for c in cases if c.klass == ONLY[only]]


# -- building ---------------------------------------------------------------------------------------
def _display(text: Any) -> str | None:
    """A recorded value as readable text: a JSON string literal decoded, objects indented; a value
    cut at the record's length cap kept as it is."""
    if text is None:
        return None
    if not isinstance(text, str):
        return json.dumps(text, indent=2, ensure_ascii=False, default=str, sort_keys=True)
    try:
        value = json.loads(text)
    except (ValueError, TypeError):
        return text
    if value is None:
        return None
    if isinstance(value, str):
        return value
    return json.dumps(value, indent=2, ensure_ascii=False, sort_keys=True)


def _f(v: Any) -> float | None:
    try:
        x = float(v)
    except (TypeError, ValueError):
        return None
    return None if math.isnan(x) else x


def _mean(xs: list[float | None]) -> float | None:
    vals = [x for x in xs if x is not None]
    return sum(vals) / len(vals) if vals else None


def _cost_unit(rows: list[dict]) -> str | None:
    """What the cost column shows: dollars when every run recorded them, else tokens when any run
    recorded usage, else model calls."""
    if not rows:
        return None
    if all(_f(r.get("usd")) is not None for r in rows):
        return "usd"
    if any((_f(r.get("tokens")) or 0) > 0 for r in rows):
        return "tokens"
    if any((_f(r.get("llm_calls")) or 0) > 0 for r in rows):
        return "calls"
    return None


def _trial(r: dict, unit: str | None) -> Trial:
    start, end = _f(r.get("start")), _f(r.get("end"))
    latency = _f(r.get("latency_s"))
    if latency is None and start is not None and end is not None and start > 0 and end >= start:
        latency = end - start
    usd, tokens, calls = _f(r.get("usd")), _f(r.get("tokens")), _f(r.get("llm_calls"))
    cost = {"usd": usd, "tokens": tokens, "calls": calls}.get(unit) if unit else None
    replay = r.get("replay") or {}
    return Trial(
        trial=int(r.get("trial") or 0),
        score=_f(r.get("score")),
        passed=r.get("passed"),
        unscored=bool(r.get("unscored")),
        latency_s=latency,
        cost=cost,
        tokens=tokens,
        llm_calls=calls,
        usd=usd,
        replay_hits=int(replay.get("hits") or 0),
        replay_misses=int(replay.get("misses") or 0),
        detail=str(r.get("detail") or ""),
        error=r.get("error") or None,
        error_class=r.get("error_class") or None,
        trace=r.get("trace"),
        input=_display(r.get("input")),
        output=_display(r.get("output")),
        spans=list(r.get("spans") or []),
    )


def _side(trials: list[Trial], fallback: float | None) -> Side:
    if not trials:
        return Side(score=fallback, binary=fallback in (None, 0.0, 1.0))
    scored = [t for t in trials if not t.unscored]
    scores = [t.score or 0.0 for t in scored]  # as RunResult.scores: a scored run without a score is 0
    return Side(
        trials=len(trials),
        scored=len(scored),
        passed=sum(bool(t.passed) for t in scored),
        score=sum(scores) / len(scores) if scores else None,
        latency_s=_mean([t.latency_s for t in trials]),
        cost=_mean([t.cost for t in trials]),
        replay_hits=sum(t.replay_hits for t in trials),
        replay_misses=sum(t.replay_misses for t in trials),
        binary=all(s in (0.0, 1.0) for s in scores),
    )


def _direction(new: float | None, old: float | None, rel: float, absolute: float = 0.0) -> int | None:
    """Lower is better (latency, cost): +1 when `new` is lower by more than the thresholds."""
    if new is None or old is None:
        return None
    d = new - old
    if abs(d) <= absolute or abs(d) <= rel * abs(old) or abs(d) < EPS:
        return 0
    return 1 if d < 0 else -1


def classify(row: CaseRow, th: Thresholds) -> str:
    if not row.ran:
        return "not_run"
    if row.base.score is None or row.candidate.score is None:
        return "unscored"
    if row.replay_misses:
        return "replay_miss"
    score = row.dims.get("score")
    if score:  # the score decides: a case that failed faster is a regression, not a tradeoff
        return "regression" if score < 0 else "improvement"
    moved = any(v for k, v in row.dims.items() if k != "score" and v is not None)
    return "tradeoff" if moved else "tie"


def build(
    gate: dict,
    record: dict | None = None,
    *,
    project: str | None = None,
    component: str | None = None,
    thresholds: Thresholds | None = None,
    timing_lines: list[str] | None = None,
) -> Comparison:
    """The comparison from a gate's `gate.json` payload and, optionally, its run record. Pure and
    deterministic."""
    from fiden.evals.stats import paired_compare

    th = thresholds or Thresholds()
    record = record or {}
    confidence = float(record.get("confidence") or gate.get("confidence") or 0.95)
    primary = Paired.from_dict(gate.get("primary"))
    runs = record.get("runs") or {}
    rows = {side: list(runs.get(side) or []) for side in ("baseline", "candidate")}
    unit = _cost_unit(rows["baseline"] + rows["candidate"])
    meta_cases = record.get("cases") or {}
    gate_cases = {c["case"]: c for c in gate.get("cases") or [] if c.get("case") is not None}

    by_case: dict[str, dict[str, list[Trial]]] = {}
    tags: dict[str, list[str]] = {}
    for side, side_rows in rows.items():
        for r in side_rows:
            cid = r.get("case")
            if cid is None:
                continue
            by_case.setdefault(str(cid), {}).setdefault(side, []).append(_trial(r, unit))
            tags.setdefault(str(cid), list(r.get("tags") or []))
    ids = sorted(set(meta_cases) | set(gate_cases) | set(by_case), key=natural)

    def group_of(cid: str) -> str:
        return str(
            (meta_cases.get(cid) or {}).get("group") or (gate_cases.get(cid) or {}).get("group") or cid
        )

    # which groups the candidate ran: the early stop's order when it stopped, else every group
    early = gate.get("early_stop") or record.get("early_stop")
    all_groups = sorted({group_of(c) for c in ids}, key=natural)
    stopped = bool(early and early.get("decision"))
    if stopped and early.get("order"):
        ran_groups = list(early["order"][: int(early.get("groups_run") or 0)])
    elif stopped:  # an older gate.json without the order: the groups with a candidate result
        ran_groups = sorted({group_of(c) for c in ids if (gate_cases.get(c) or {}).get("candidate") is not None
                             or by_case.get(c, {}).get("candidate")}, key=natural)  # fmt: skip
    else:
        ran_groups = list(all_groups)
    ran_set = set(ran_groups)
    started = bool(rows["candidate"]) or any(c.get("candidate") is not None for c in gate_cases.values())

    cases: list[CaseRow] = []
    for cid in ids:
        sides = by_case.get(cid, {})
        g = gate_cases.get(cid) or {}
        base = _side(sides.get("baseline", []), _f(g.get("base")))
        cand = _side(sides.get("candidate", []), _f(g.get("candidate")))
        group = group_of(cid)
        ran = bool(sides.get("candidate")) or cand.score is not None
        row = CaseRow(cid, group, "tie", base, cand, ran, tags=sorted(set(tags.get(cid) or
                      (meta_cases.get(cid) or {}).get("tags") or [])))  # fmt: skip
        if base.score is not None and cand.score is not None:
            row.score_delta = cand.score - base.score
        if base.latency_s is not None and cand.latency_s is not None:
            row.latency_delta = cand.latency_s - base.latency_s
        if base.cost is not None and cand.cost is not None:
            row.cost_delta = cand.cost - base.cost
        sd = row.score_delta
        row.dims = {
            "score": None if sd is None else (1 if sd > EPS else -1 if sd < -EPS else 0),
            "latency": _direction(cand.latency_s, base.latency_s, th.latency_rel, th.latency_abs_s),
            "cost": _direction(cand.cost, base.cost, th.cost_rel),
        }
        row.klass = classify(row, th)
        first = (sides.get("baseline") or sides.get("candidate") or [None])[0]
        row.input = first.input if first is not None else None
        expected = (meta_cases.get(cid) or {}).get("expected")
        row.expected = _display(expected)
        row.base_trials = sorted(sides.get("baseline", []), key=lambda t: t.trial)
        row.candidate_trials = sorted(sides.get("candidate", []), key=lambda t: t.trial)
        cases.append(row)

    groups = []
    for gname in all_groups:
        members = [c for c in cases if c.group == gname]
        shared = [c for c in members if c.base.score is not None and c.candidate.score is not None]
        b = _mean([c.base.score for c in shared]) if shared else _mean([c.base.score for c in members])
        k = _mean([c.candidate.score for c in shared]) if shared else None
        delta = k - b if shared and k is not None and b is not None else None
        ran = any(c.ran for c in members)
        direction = ("not run" if not ran else "unscored" if delta is None else
                     "better" if delta > EPS else "worse" if delta < -EPS else "tie")  # fmt: skip
        groups.append(GroupRow(gname, [c.case for c in members], ran, b, k, delta, direction))

    coverage = Coverage(
        total_groups=int((early or {}).get("total_groups") or len(all_groups)),
        ran=sorted(ran_set, key=natural) if started else [],
        not_run=[g for g in all_groups if g not in ran_set or not started],
        stopped=stopped,
        mode=(early or {}).get("mode"),
        decision=(early or {}).get("decision"),
        reason=str((early or {}).get("reason") or ""),
        scored_groups=primary.n if primary is not None else None,
        started=started,
    )

    # slices by tag: each tag's groups, compared with the gate's statistics
    slices = []
    all_tags = sorted({t for c in cases for t in c.tags})
    if len(all_tags) > 1:
        for tag in all_tags:
            members = [c for c in cases if tag in c.tags and c.base.score is not None and c.candidate.score
                       is not None]  # fmt: skip
            if not members:
                continue
            r = paired_compare({c.case: c.base.score for c in members}, {c.case: c.candidate.score for c in members},
                               {c.case: c.group for c in members}, confidence=confidence)  # fmt: skip
            if r.n >= 2:  # a slice of one group is that group, already in the table
                slices.append(Slice(tag, r.n, Paired.from_dict(r.to_dict())))

    checks = [dict(c) for c in gate.get("checks") or record.get("checks") or []]
    by_check = {c.get("name"): c for c in checks}
    guards = []
    for name, d in sorted((gate.get("guards") or {}).items()):
        chk = by_check.get(f"guard: {name}")
        guards.append(Guard(name, Paired.from_dict(d), chk.get("passed") if chk else None,
                            chk.get("detail", "") if chk else "", chk.get("status", "") if chk else ""))  # fmt: skip
    from fiden.evals.costs import LABELS as COST_LABELS

    costs = [
        CostMetric(
            m,
            COST_LABELS.get(m, m),
            {"latency_s": "s", "llm_calls": "calls", "tokens": "tokens"}.get(m, ""),
            Paired.from_dict(d),
        )  # fmt: skip
        for m, d in (gate.get("costs") or {}).items()
        if d
    ]

    why = list(record.get("reasons") or [])
    if not why:
        why = [str(h) for h in gate.get("harm") or []]
        why += [f"{c['name']}: {c.get('detail', '')}" for c in checks if not c.get("passed")]
        if record.get("note"):
            why.append(record["note"])
    if gate.get("verdict") == "REJECTED" and gate.get("harm"):
        # the harm line says what the test split showed; the failed improvement test restates it the other way
        why = [w for w in why if not w.startswith("test improvement:")]
    settle = gate.get("inconclusive") if isinstance(gate.get("inconclusive"), dict) else {}
    shown = set(settle.get("lines") or []) if settle.get("kind") in UNDECIDED_KINDS else set()
    why = [w for w in why if w not in shown]  # what would settle it is shown on its own
    if (
        gate.get("reason")
        and gate.get("verdict") == "INCONCLUSIVE"
        and settle.get("kind") not in UNDECIDED_KINDS  # what would settle it is shown on its own
        # the reason joins the failed no-verdict checks: add it only when none of them is listed already
        and not any(w.split(":")[0] and w.split(":")[0] in gate["reason"] for w in why)
    ):
        why.insert(0, str(gate["reason"]))
    if gate.get("verdict") == "INSUFFICIENT_EVIDENCE" and gate.get("power", {}).get("summary"):
        why.insert(0, str(gate["power"]["summary"]))

    base_values = record.get("base_values") or {}
    change_src = record.get("change") or {}
    change = {k: [base_values.get(k), v] for k, v in sorted(change_src.items())}

    all_scores = [s for c in cases for s in (c.base.score, c.candidate.score) if s is not None]
    top = max([1.0, *all_scores])
    binary = all(c.base.binary and c.candidate.binary for c in cases)  # per trial: a case's mean may be 0.5
    replay = {}
    for side, side_rows in rows.items():
        if side_rows:
            replay[side] = {"hits": sum(int((r.get("replay") or {}).get("hits") or 0) for r in side_rows),
                            "misses": sum(int((r.get("replay") or {}).get("misses") or 0) for r in side_rows)}  # fmt: skip
    if timing_lines is None:
        from fiden.evals.timing import lines

        timing_lines = lines(gate["timing"]) if gate.get("timing") else []
    return Comparison(
        project=str(project or record.get("project") or gate.get("project") or "project"),
        verdict=str(gate.get("verdict") or record.get("verdict") or "REJECTED"),
        accepted=bool(gate.get("accepted")),
        summary=str(gate.get("summary") or record.get("summary") or ""),
        confidence=confidence,
        primary=primary,
        coverage=coverage,
        cases=cases,
        groups=groups,
        guards=guards,
        costs=costs,
        slices=slices,
        checks=checks,
        why=[] if gate.get("verdict") == "ACCEPTED" else why,
        settle=dict(settle),
        headline=record.get("headline"),
        measure="pass rate" if binary else "mean score",
        top=top,
        cost_unit=unit,
        change=change,
        diff=gate.get("diff"),
        component=component,
        fingerprint=record.get("fingerprint") or gate.get("fingerprint"),
        warnings=list(record.get("warnings") or gate.get("warnings") or []),
        timing=list(timing_lines),
        replay=replay,
        errors=dict(gate.get("errors") or {}),
        thresholds=th,
        has_runs=bool(rows["baseline"] or rows["candidate"]),
        run_id=record.get("run_id"),
        models=_models(gate),
        design=_design(gate.get("design") or record.get("design") or {}),
        design_name=design_name(gate.get("design") or record.get("design")),
        perm=Perm.from_design(gate.get("design") or record.get("design")),
        harm=[str(h) for h in gate.get("harm") or []],
    )


def design_name(design: dict | None) -> str:
    from fiden.evals.design import design_name as name

    return name(design)


def _design(design: dict) -> list[str]:
    from fiden.evals.design import design_lines

    return design_lines(design) if design else []


def _models(gate: dict) -> list[ModelUse]:
    """gate.json's "models" (fiden.train.report.models_in) and "local_usage", one row per model."""
    models = gate.get("models") or []
    if not models:
        return []
    from fiden.train.report import describe, usage_line

    usage = gate.get("local_usage") or {}
    return [
        ModelUse(m.get("param", ""), m.get("spec", ""), describe(m),
                 {where: usage_line(m["spec"], per[m["spec"]]) for where, per in usage.items() if m.get("spec") in per})
        for m in models
    ]  # fmt: skip


def from_run(
    run, project: str, *, component: str | None = None, thresholds: Thresholds | None = None
) -> Comparison:
    """From a `fiden.actions.GateRun` in memory: the same data `fiden gate --out` saves."""
    from fiden.sinks.records import gate_record

    record = gate_record(run, project)
    record["warnings"] = list(run.warnings)
    if run.early is not None:
        record["early_stop"] = run.early.to_dict()
    return build(run.report(), record, project=project, component=component, thresholds=thresholds)


def load(path: str | Path, *, thresholds: Thresholds | None = None) -> Comparison:
    """From a `fiden gate --out DIR` directory (gate.json, and gate_run.json when it is there), a
    `fiden optimize --out DIR` directory (run.json: its gate, without per-run data), or one of
    those files."""
    p = Path(path)
    folder = p if p.is_dir() else p.parent
    gate_file, record_file, run_file = folder / "gate.json", folder / "gate_run.json", folder / "run.json"
    record = json.loads(record_file.read_text()) if record_file.is_file() else None
    if gate_file.is_file():
        gate = json.loads(gate_file.read_text())
        project = None
    elif run_file.is_file() and isinstance(json.loads(run_file.read_text()).get("gate"), dict):
        run = json.loads(run_file.read_text())
        gate, project = run["gate"], run.get("project")
        record = record or {"project": project, "change": {k: run["best_config"].get(k) for k in run.get("best_config", {})
                                                           if run["base_config"].get(k) != run["best_config"].get(k)},
                            "base_values": run.get("base_config") or {}}  # fmt: skip
    else:
        raise ValueError(
            f"{path}: no gate.json (fiden gate --out DIR) or run.json with a gate (fiden optimize --out DIR)"
        )
    if record is not None and record.get("fiden_gate_run") not in (None, 1):
        raise ValueError(f"{record_file}: not a fiden gate run record this fiden can read")
    return build(gate, record, project=project, thresholds=thresholds)
