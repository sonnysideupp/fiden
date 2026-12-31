"""The gate's designs. **paired-v2** is the default (since fiden 0.2): every choice it makes is made
before the gate runs, as below. **paired-v1** is the design fiden 0.1 used by default, kept for
reproducing earlier gates (`fiden gate --design paired-v1`, or `[gate] design = "paired-v1"` in
fiden.toml): the project's trials on both arms, the base config's runs from the result cache when
it has them, and the bootstrap CI with the exact sign test on group means (`fiden.evals.gate`),
with early stopping (`fiden.evals.sequential`). Both share the "case regressions" check.

Why paired-v2 is the default: on ~1M simulated gates dealt from four agents' stored runs, it held
its 5% false-accept level (A/A 5.1-5.4% at its 20,000 relabellings) and needed about half the
effect paired-v1 needed for 80% power at the sizes measured (docs/concepts/gate-statistics.md, "How
accurate is the gate").

What paired-v2 changes, in the order the gate does it:

1. **Allocation, from stored runs only** (`allocate`). Before anything runs, each test case is
   classified from the stored, scored runs of the base config on it (`ResultCache.repeats`: any
   command, any code version; never this gate's runs, which do not exist yet) that are not pooled
   (step 2): a run either classifies its case or is compared, never both. An allocation that read
   the base runs it then compares against is biased: a case that happened to pass its three stored
   runs is called steady, gets fewer runs, and keeps those three passes in its base; in
   scripts/gate_v2_sim.py that raised the false-accept rate to 8% at alpha 5%. Its pass rate is an
   empirical-Bayes posterior mean under a beta prior fitted to all the cases (`fiden.evals.plan`). A
   case whose posterior p(1 - p) is below `steady_variance` is *steady* and gets `min_trials` per arm;
   a *mixed* case gets more, in proportion to its standard deviation (Neyman allocation, the most
   variable case `max_trials`), and cases in a must-pass stratum get `max_trials`. A case with no
   stored run gets the project's trials (at least `min_trials`). The plan fits a `budget` of fresh
   runs, both arms: by default what the default design would make (cases x trials x 2). Mixed cases
   are cut back first, largest first, then every other case down to one candidate run. Every case
   gets at least one candidate run. Must-pass cases are never cut: when the budget cannot pay for
   their `max_trials`, the plan exceeds it by what they need and says so ("budget 640, planned 660:
   must-pass cases are never cut"), since a must-pass case cut to one run per arm can never show a
   significant regression. So paired-v2 plans more runs than the default design only for must-pass
   cases, or when the budget is set.
2. **Reuse of stored base runs, with a drift check** (`drift_check`; opt-in, `pool = true`: off by
   default, since 30 sentinels caught a drift of 0.15 only about a quarter of the time and the pooled
   base then made 73 to 80% of A/A gates accept in scripts/gate_v2_sim.py). Stored runs of the base config
   with exactly this gate's run key (config, case, code version, suite, scorer, error rules, fiden)
   are more trials of the same base, whatever trial number they had. Each case that has some still
   gets at least one fresh base run in this gate. Drift (a provider's silent model update, live data
   that moved) is a property of the config's environment, not of one case, so it is checked on a
   sample: `sentinels` cases (30; all of them when fewer have stored runs), drawn at random from the
   seed before anything runs, get one extra fresh base run, their first, the *sentinel*. The
   sentinels are compared with the stored runs (a permutation test within each case: is the
   sentinel's place among its case's runs what exchangeable runs would give?), directionally and as
   an omnibus, at `drift_alpha` in all. No drift: the stored runs are pooled with the fresh ones.
   Drift: only the fresh runs are used, and the gate says so. Either way the sentinels are left out
   of the comparison, which is what keeps the fallback unbiased: the base runs it compares against
   were not used to decide to use them.
3. **Interleaved runs** (`schedule`). The two arms' runs of a case are made next to each other, the
   arm that goes first alternating from case to case, in a random order of groups fixed by `seed`
   (must-pass groups first), so drift during the gate (live data, a provider's model update) reaches
   both arms equally. Runs go to the project's workers; a run that a rate limit or an overload spoiled
   halves the runs in flight and is made again later, and is never scored as a failure
   (`fiden.evals.runtime.EvalRuntime.run_schedule`).
4. **The tests** (`fiden.evals.paired`): a seeded Monte Carlo stratified permutation test of the
   groups' mean differences (each case's runs relabelled between the arms; the sign-flip test when
   each arm has one run, and unlike it exact when the base has more runs than the candidate, as
   pooling gives it), one-sided at the gate's alpha, with confidence bounds from the same test; per-case exact
   permutation tests (Fisher's on pass/fail scores), the "case regressions" check the default design
   shares: over every case, Benjamini-Hochberg at false discovery rate
   `regression_q` flags the cases that got worse, and the candidate is rejected when more than
   `max_regressions` cases (or `max_regression_share` of them) are flagged; and must-pass strata
   (cases with any of `must_pass` tags, e.g. `category:adversarial`), each its own Holm family at the
   gate's alpha, where any significant regression rejects. The default's bootstrap CI is still
   reported.
5. **Group-sequential stopping** (`--sequential`): `looks` planned looks at equal shares of the
   groups, O'Brien-Fleming-type alpha spending and a non-binding futility bound
   (`fiden.evals.paired.PermSequential`). Without `--sequential` every group runs (a fixed design).

Everything above is recorded in gate.json, gate_run.json and the report (`Plan.to_dict`)."""

from __future__ import annotations

import math
import random
from dataclasses import asdict, dataclass, field

from fiden.evals.paired import PermTest

DESIGNS = ("paired-v2", "paired-v1")
DEFAULT_DESIGN = "paired-v2"
# design names fiden no longer takes, and what to say instead: `default` meant paired-v1 until 0.2
RENAMED = {"default": "`default` is no longer a design name: the default design is paired-v2 since fiden 0.2, "
                      "and fiden 0.1's default is paired-v1 (pass that to reproduce an earlier gate)"}  # fmt: skip


def check_design(name: str) -> str:
    """`name` if it is a design, else ValueError saying which one was meant."""
    if name in RENAMED:
        raise ValueError(RENAMED[name])
    if name not in DESIGNS:
        raise ValueError(f"design is one of {', '.join(DESIGNS)}, not {name!r}")
    return name


def design_name(record: dict | None) -> str:
    """The design a gate record (gate.json's `design`) was decided by: a gate written before fiden 0.2
    has no `design` unless it was paired-v2, so none means paired-v1."""
    return (record or {}).get("name") or "paired-v1"


V1_RECORD = {
    "name": "paired-v1",
    "planned": "the project's trials on both arms; the base config's runs from the result cache when it has them",
    "test": "paired bootstrap CI and exact one-sided sign test on group means; case regressions by per-case exact "
    "tests with Benjamini-Hochberg; early stopping on the improvement test only",
}


@dataclass(frozen=True)
class PairedV2:
    """The paired-v2 design's settings (fiden.toml: `[gate]`)."""

    min_trials: int = 2  # per arm, for a steady case
    max_trials: int = 5  # per arm, for the most variable case and every must-pass case
    steady_variance: float = 0.1  # posterior p(1 - p) below which a case is steady
    budget: int | None = (
        None  # fresh runs a gate may plan, both arms (None: the default design's, cases x trials x 2)
    )
    must_pass: tuple[str, ...] = ()  # case tags whose significant regressions reject on their own
    looks: int = 3  # with --sequential: looks at equal shares of the groups
    # z bounds at the interim looks (default: fiden.evals.paired.default_futility)
    futility: tuple[float, ...] | None = None
    drift_alpha: float = 0.05  # the drift check's level (two tests at half of it each)
    sentinels: int = 30  # cases (with stored runs) whose extra fresh base run checks for drift
    regression_q: float = 0.10  # Benjamini-Hochberg false discovery rate over every case
    max_regressions: int = 1  # flagged cases allowed (default: two or more reject)
    max_regression_share: float | None = None  # ... or this share of the cases compared
    pool: bool = False  # reuse stored base runs, behind the drift check (opt-in: see the module doc)
    # the one-sided level at which the permutation test, mirrored, shows a candidate worse (REJECTED);
    # None: half the gate's alpha (0.025 at 0.05). Stricter than acceptance: a false "worse" kills a
    # change that may be fine, and a change shown neither better nor worse already fails a CI gate
    harm_alpha: float | None = None
    draws: int = 20_000  # sign vectors per Monte Carlo test
    seed: int = 0  # the group order, the arm order and every Monte Carlo draw

    def __post_init__(self):
        if not 1 <= self.min_trials <= self.max_trials:
            raise ValueError("[gate] needs 1 <= min_trials <= max_trials")
        if not 0 < self.steady_variance <= 0.25:
            raise ValueError("[gate] steady_variance is in (0, 0.25]")
        if not 0 < self.drift_alpha < 1:
            raise ValueError("[gate] drift_alpha is in (0, 1)")
        if self.looks < 1 or self.draws < 100:
            raise ValueError("[gate] needs looks >= 1 and draws >= 100")
        if self.budget is not None and self.budget < 1:
            raise ValueError("[gate] budget is a number of runs, at least 1")
        if self.sentinels < 1 or self.max_regressions < 0 or not 0 < self.regression_q < 1:
            raise ValueError("[gate] needs sentinels >= 1, max_regressions >= 0 and regression_q in (0, 1)")
        if self.harm_alpha is not None and not 0 < self.harm_alpha < 1:
            raise ValueError("[gate] harm_alpha is in (0, 1)")

    def harm_level(self, alpha: float) -> float:
        """The level of the harm rule (`harm_alpha`): half the gate's `alpha` unless set."""
        return self.harm_alpha if self.harm_alpha is not None else alpha / 2

    KEYS = ("design", "min_trials", "max_trials", "steady_variance", "budget", "must_pass", "looks", "futility",
            "drift_alpha", "sentinels", "regression_q", "max_regressions", "max_regression_share", "pool", "draws",
            "seed", "harm_alpha")  # fmt: skip

    @classmethod
    def from_dict(cls, d: dict) -> PairedV2:
        unknown = set(d) - set(cls.KEYS)
        if unknown:
            raise ValueError(f"unknown [gate] keys {sorted(unknown)}")
        kw = {k: v for k, v in d.items() if k != "design"}
        for k in ("must_pass", "futility"):
            if k in kw and kw[k] is not None:
                if not isinstance(kw[k], (list, tuple)):
                    raise ValueError(f"[gate] {k} is a list")
                kw[k] = tuple(kw[k])
        return cls(**kw)

    def to_dict(self) -> dict:
        out = asdict(self)
        out["must_pass"] = list(self.must_pass)
        if self.futility is not None:
            out["futility"] = list(self.futility)
        return out


def design_args(table: dict | None, name: str | None = None) -> dict:
    """`run_gate`'s (and `Optimizer`'s) design arguments from fiden.toml's `[gate]` table: `name`
    (a --design flag), else the table's `design`, else the default design, paired-v2."""
    table = dict(table or {})
    name = check_design(name or table.get("design") or DEFAULT_DESIGN)
    if name == "paired-v1":
        PairedV2.from_dict(table)  # the keys are checked all the same: a typo is a typo whatever the design
        return {"design": name}
    return {"design": name, "paired": PairedV2.from_dict(table)}


# -- allocation ---------------------------------------------------------------------------------------
@dataclass
class CasePlan:
    case: str
    group: str
    klass: str  # steady, mixed, must-pass, unknown
    rate: float | None  # empirical-Bayes pass rate (None: no stored run)
    history: int  # stored runs of the base config on it that classified it (any code version)
    stored: list[int] = field(default_factory=list)  # trials stored with this gate's run key: pooled
    candidate: int = 1  # candidate trials (0, 1, ...)
    fresh: list[int] = field(default_factory=list)  # base trials made in this gate
    sentinel: int | None = None  # the fresh trial the drift check compares with the stored ones
    sampled: bool = False  # one of the drift check's sampled cases (it then has a sentinel)

    @property
    def runs(self) -> int:
        return self.candidate + len(self.fresh)

    def to_dict(self) -> dict:
        return dict(self.__dict__)


@dataclass
class Allocation:
    cases: dict[str, CasePlan]
    prior_strength: float | None  # the beta prior's strength in runs (None: no stored runs)
    pooled_rate: float | None
    budget: int | None
    notes: list[str] = field(default_factory=list)
    trials: int = 1  # the project's runs per case: what the default budget is made of
    default_budget: bool = True  # the budget is the default (cases x trials x 2), not `[gate] budget`

    @property
    def fresh_runs(self) -> int:
        return sum(c.runs for c in self.cases.values())

    @property
    def candidate_runs(self) -> int:
        return sum(c.candidate for c in self.cases.values())

    @property
    def base_runs(self) -> int:
        return sum(len(c.fresh) for c in self.cases.values())

    def counts(self) -> dict[str, int]:
        out: dict[str, int] = {}
        for c in self.cases.values():
            out[c.klass] = out.get(c.klass, 0) + 1
        return dict(sorted(out.items()))

    def summary(self) -> str:
        if not self.cases:
            return "no test case to plan runs for"
        k = self.counts()
        names = {"steady": "steady", "mixed": "flaky", "must-pass": "must-pass",
                 "unknown": "unclassified (no stored base run to say how flaky)"}  # fmt: skip
        n = len(self.cases)
        if len(k) == 1:
            kind = f"all {names.get(next(iter(k)), next(iter(k)))}"
        else:
            kind = ", ".join(f"{m} {names.get(name, name)}" for name, m in k.items())
        stored = sum(len(c.stored) for c in self.cases.values())
        per = sorted({c.candidate for c in self.cases.values()})
        trials = (
            f"{per[0]} trial{'s' * (per[0] != 1)} each"
            if len(per) == 1
            else f"{per[0]} to {per[-1]} trials each"
        )
        pool = f" (+{stored} stored base runs to pool)" if stored else ""
        return (f"{n} cases, {kind}; {self.fresh_runs} fresh runs planned: {self.candidate_runs} candidate "
                f"({trials}), {self.base_runs} base{pool}")  # fmt: skip

    @property
    def budget_text(self) -> str:
        """ "26 (13 cases x 1 trial x 2 arms)": the budget in effect and where it came from."""
        if self.budget is None:
            return "none"
        if not self.default_budget:
            return f"{self.budget} ([gate] budget)"
        return (f"{self.budget} (the default: {len(self.cases)} cases x {self.trials} "
                f"trial{'s' * (self.trials != 1)} x 2 arms)")  # fmt: skip

    def to_dict(self) -> dict:
        return {"cases": {k: v.to_dict() for k, v in sorted(self.cases.items())}, "classes": self.counts(),
                "prior_strength": self.prior_strength, "pooled_rate": self.pooled_rate, "budget": self.budget,
                "fresh_runs": self.fresh_runs, "candidate_runs": self.candidate_runs, "base_runs": self.base_runs,
                "trials": self.trials, "default_budget": self.default_budget, "budget_text": self.budget_text,
                "sentinel_cases": sorted(k for k, v in self.cases.items() if v.sampled),
                "notes": list(self.notes), "summary": self.summary()}  # fmt: skip


def _must(tags, design: PairedV2) -> bool:
    return bool(design.must_pass) and any(t in design.must_pass for t in tags)


def allocate(
    cases: list,
    history: dict[str, list[float]],
    stored: dict[str, list[int]],
    design: PairedV2,
    trials: int = 1,
    scale: tuple[float, float] = (0.0, 1.0),
) -> Allocation:
    """The trials each case gets, from stored runs only (see the module doc). `cases` are the test
    cases (with .id, .group, .tags); `history` maps a case to the stored scores of the base config on
    it that classify it (any code version, none of them pooled); `stored` to the trial numbers stored
    under this gate's run key (what is pooled, when `design.pool`); `trials` is the project's runs per case, for cases
    with no stored run. Nothing here may read this gate's own runs."""
    from fiden.evals.plan import STEADY_PRIOR, _prior_strength

    lo, hi = scale
    width = (hi - lo) or 1.0
    rates = {c.id: [(float(v) - lo) / width for v in history.get(c.id, [])] for c in cases}
    known = {cid: v for cid, v in rates.items() if v}
    pooled = sum(sum(v) / len(v) for v in known.values()) / len(known) if known else None
    k = None
    if pooled is not None:
        k = _prior_strength([(sum(v), len(v)) for v in known.values()], pooled)
        k = STEADY_PRIOR if k is None else k
    lo_n, hi_n = design.min_trials, design.max_trials
    out: dict[str, CasePlan] = {}
    for c in cases:
        runs = rates[c.id]
        if runs and pooled is not None:
            p = (sum(runs) + k * pooled) / (len(runs) + k)
            var = p * (1 - p)
            klass = "steady" if var < design.steady_variance else "mixed"
            sd = math.sqrt(var)
            n = lo_n if klass == "steady" else max(lo_n, min(hi_n, math.ceil(hi_n * sd / 0.5 - 1e-9)))
        else:
            p, klass, n = None, "unknown", max(lo_n, min(hi_n, trials))
        if _must(c.tags, design):
            klass, n = "must-pass", hi_n
        out[c.id] = CasePlan(c.id, c.group, klass, p, len(runs), stored=sorted(stored.get(c.id, [])) if design.pool
                             else [], candidate=n)  # fmt: skip
    notes: list[str] = []
    with_stored = sorted(cid for cid, cp in out.items() if cp.stored)
    for cid in random.Random(f"{design.seed}:sentinels").sample(
        with_stored, min(design.sentinels, len(with_stored))
    ):
        out[cid].sampled = True
    _fill_base(out)
    budget = design.budget if design.budget is not None else len(cases) * max(1, trials) * 2
    if _total(out) > budget:
        _cut(out, design, budget, notes, default=design.budget is None, trials=max(1, trials))
    return Allocation(out, k, pooled, budget, notes, max(1, trials), design.budget is None)


def _fill_base(plans: dict[str, CasePlan]) -> None:
    """The base's fresh trials: the case's target less its stored runs, at least one, plus a first
    one, the sentinel, on the drift check's sampled cases; new trial numbers above every stored one."""
    for c in plans.values():
        start = max(c.stored) + 1 if c.stored else 0
        want = max(1, c.candidate - len(c.stored)) + c.sampled if c.stored else c.candidate
        c.fresh = list(range(start, start + want))
        c.sentinel = c.fresh[0] if c.stored and c.sampled else None


def _total(plans: dict[str, CasePlan]) -> int:
    return sum(c.runs for c in plans.values())


def _cut(plans: dict[str, CasePlan], design: PairedV2, budget: int, notes: list[str], default: bool = False,
         trials: int = 1) -> None:  # fmt: skip
    """Fit the plan into the budget: mixed (and unknown) cases first, the largest first, down to
    `min_trials`; then every other case down to one candidate trial. Must-pass cases are never cut:
    a budget that cannot pay for them is exceeded by what they need, and a note says so (a safety
    check a budget could switch off silently would be no check)."""
    wanted = _total(plans)
    order = [("mixed", "unknown"), ("steady", "mixed", "unknown")]
    for stage, classes in enumerate(order):
        floor = design.min_trials if stage == 0 else 1
        while _total(plans) > budget:
            pick = [c for c in plans.values() if c.klass in classes and c.candidate > floor]
            if not pick:
                break
            top = max(pick, key=lambda c: (c.candidate, c.case))
            top.candidate -= 1
            _fill_base({top.case: top})
    total = _total(plans)
    must = sum(c.runs for c in plans.values() if c.klass == "must-pass")
    if total <= budget:
        where = (f"the default, {len(plans)} cases x the project's {trials} trial{'s' * (trials != 1)} x 2 arms"
                 if default else "[gate] budget")  # fmt: skip
        notes.append(f"the plan's {wanted} runs cut to the budget of {budget} ({where}); set [gate] budget, or "
                     "the project's trials, to run them all")  # fmt: skip
    elif total - must <= budget:
        notes.append(f"budget {budget}, planned {total}: must-pass cases are never cut ({must} runs)")
    else:
        notes.append(f"budget {budget}, planned {total}: below the floor (one candidate run per case and the base's "
                     f"fresh runs){f', and must-pass cases are never cut ({must} runs)' if must else ''}")  # fmt: skip


# -- the drift check -------------------------------------------------------------------------------------
@dataclass
class Drift:
    tested: bool
    cases: int = 0  # cases with stored runs and a sentinel
    p_directional: float = 1.0  # are the sentinels lower (or higher) than the stored runs overall?
    p_omnibus: float = 1.0  # do they sit unusually far from their cases' runs, either way?
    alpha: float = 0.05
    draws: int = 0
    seed: int = 0
    shift: float = 0.0  # mean of (sentinel - its case's stored mean)

    @property
    def drifted(self) -> bool:
        return self.tested and min(self.p_directional, self.p_omnibus) <= self.alpha / 2 + 1e-12

    def summary(self) -> str:
        if not self.tested:
            return "no stored base runs to pool: the base is compared on the runs this gate scheduled"
        verdict = ("drift: the stored base runs are not pooled; the base is its fresh runs other than the sentinels"
                   if self.drifted else "no drift: the stored base runs are pooled with the fresh ones")  # fmt: skip
        return (f"{verdict} (sentinels vs stored runs on {self.cases} cases: mean shift {self.shift:+.3f}, "
                f"directional p={self.p_directional:.3g}, omnibus p={self.p_omnibus:.3g}; each must be > "
                f"{self.alpha / 2:.3g})")  # fmt: skip

    def to_dict(self) -> dict:
        return {**self.__dict__, "drifted": self.drifted, "summary": self.summary(),
                "test": "within-case permutation of the sentinel among its case's base runs (directional sum "
                "and sum of squared standardized deviations, Bonferroni)"}  # fmt: skip


def drift_check(
    stored: dict[str, list[float]],
    sentinel: dict[str, float],
    alpha: float = 0.05,
    draws: int = 4000,
    seed: int = 0,
) -> Drift:
    """Are the sentinel runs exchangeable with the stored base runs of their cases? Under no drift,
    each sentinel is equally likely to be any one of its case's runs (the stored ones and itself), so
    both statistics are compared with that permutation distribution (`draws` random picks per case
    from `seed`): the sum of (sentinel - case mean), two-sided, and the sum of its squares over the
    case's variance. Drift when either p-value is at most alpha / 2."""
    rows = []
    for cid in sorted(sentinel):
        s = stored.get(cid) or []
        if not s:
            continue
        pool = [float(x) for x in s] + [float(sentinel[cid])]
        mean = sum(pool) / len(pool)
        var = sum((x - mean) ** 2 for x in pool) / len(pool)
        rows.append((pool, mean, var, float(sentinel[cid]), sum(s) / len(s)))
    if not rows:
        return Drift(False, alpha=alpha)

    def stats(picks: list[float]) -> tuple[float, float]:
        d = q = 0.0
        for (_, mean, var, _, _), x in zip(rows, picks, strict=True):
            d += x - mean
            if var > 0:
                q += (x - mean) ** 2 / var
        return d, q

    d_obs, q_obs = stats([r[3] for r in rows])
    rng = random.Random(seed)
    hit_d = hit_q = 0
    for _ in range(draws):
        d, q = stats([r[0][rng.randrange(len(r[0]))] for r in rows])
        hit_d += abs(d) >= abs(d_obs) - 1e-12
        hit_q += q >= q_obs - 1e-12
    shift = sum(r[3] - r[4] for r in rows) / len(rows)
    return Drift(
        True, len(rows), (1 + hit_d) / (1 + draws), (1 + hit_q) / (1 + draws), alpha, draws, seed, shift
    )


# -- the run order ---------------------------------------------------------------------------------------
def group_order(cases: list, design: PairedV2, alloc: Allocation | None = None) -> list[str]:
    """The groups in run order: a random order fixed by the seed, must-pass groups first (so an early
    stop never skips them), then the groups of the drift check's sampled cases (so a sequential gate
    decides on pooling at its first look with most of them). Decided before any run."""
    groups = sorted({c.group for c in cases})
    rng = random.Random(design.seed)
    rng.shuffle(groups)
    must = {c.group for c in cases if _must(c.tags, design)}
    sampled = {cp.group for cp in alloc.cases.values() if cp.sampled} if alloc is not None else set()
    rank = {g: 0 if g in must else 1 if g in sampled else 2 for g in groups}
    return sorted(groups, key=lambda g: rank[g])  # stable: the seeded order within each rank


def blocks(order: list[str], looks: int) -> list[list[str]]:
    """The groups of each look: equal shares of the order, as `PermSequential.planned` counts them."""
    total = len(order)
    cuts = [max(1, round(total * (k + 1) / looks)) for k in range(looks)] if total else []
    out, start = [], 0
    for end in cuts:
        out.append(order[start:end])
        start = end
    return [b for b in out if b] or [list(order)]


def schedule(alloc: Allocation, groups: list[str], cases: list, start: int = 0) -> list[tuple[str, str, int]]:
    """(arm, case id, trial) in run order for these groups: each case's two arms interleaved, run for
    run, the arm that goes first alternating from case to case (`start` counts the cases scheduled
    before, so the alternation carries across blocks)."""
    by_group: dict[str, list[str]] = {}
    for c in cases:
        by_group.setdefault(c.group, []).append(c.id)
    out: list[tuple[str, str, int]] = []
    i = start
    for g in groups:
        for cid in sorted(by_group.get(g, [])):
            plan = alloc.cases[cid]
            arms = [("base", list(plan.fresh)), ("candidate", list(range(plan.candidate)))]
            if i % 2:
                arms.reverse()
            i += 1
            while any(jobs for _, jobs in arms):
                for arm, jobs in arms:
                    if jobs:
                        out.append((arm, cid, jobs.pop(0)))
    return out


# -- the decision ------------------------------------------------------------------------------------------
@dataclass
class Outcome:
    """paired-v2's test checks on one comparison: the stratified permutation test, the per-case regression tests
    (Benjamini-Hochberg over every case), and the must-pass strata (Holm within each)."""

    test: PermTest  # over the groups compared
    diffs: dict[str, float]  # group -> candidate - base (mean over its cases of the trial means)
    pvalues: dict[str, float]  # case -> one-sided p that the candidate is worse on it
    regressions: list[str]  # cases Benjamini-Hochberg flags at regression_q over every case compared
    strata: dict[str, dict]  # must-pass tag -> {"cases": n, "regressions": [...]} (Holm at alpha)
    trials: dict[str, list[int]]  # case -> [base trials, candidate trials] compared
    limit: int = 1  # flagged cases allowed (from max_regressions and max_regression_share)

    @property
    def too_many_regressions(self) -> bool:
        return len(self.regressions) > self.limit

    @property
    def improved(self) -> bool:
        return self.test.rejects

    @property
    def must_pass_failed(self) -> list[str]:
        return sorted({c for s in self.strata.values() for c in s["regressions"]})

    def to_dict(self) -> dict:
        return {"test": self.test.to_dict(), "group_diffs": dict(sorted(self.diffs.items())),
                "case_p": {k: round(v, 6) for k, v in sorted(self.pvalues.items())},
                "regressions": list(self.regressions), "regressions_allowed": self.limit, "must_pass": self.strata,
                "trials": dict(sorted(self.trials.items()))}  # fmt: skip


def group_diffs(
    base: dict[str, list[float]], cand: dict[str, list[float]], groups: dict[str, str]
) -> dict[str, float]:
    """Per group: the mean over its cases (scored on both sides) of candidate mean - base mean."""
    acc: dict[str, list[float]] = {}
    for cid in sorted(set(base) & set(cand)):
        if base[cid] and cand[cid]:
            d = sum(cand[cid]) / len(cand[cid]) - sum(base[cid]) / len(base[cid])
            acc.setdefault(groups.get(cid, cid), []).append(d)
    return {g: sum(v) / len(v) for g, v in acc.items()}


def regression_pvalues(
    base: dict[str, list[float]], cand: dict[str, list[float]], draws: int, seed: int
) -> dict[str, float]:
    """Per case scored on both sides: the exact one-sided p-value that the candidate's trials score
    lower than the base's (`fiden.evals.paired.case_regression_p`; Fisher's on pass/fail). What both
    designs' "case regressions" check flags cases from, with Benjamini-Hochberg over every case. A
    case with one run per arm can never be flagged on its own (its p is at least 1/2): a per-case
    regression needs repeated trials to show."""
    from fiden.evals.paired import case_regression_p

    shared = [c for c in sorted(set(base) & set(cand)) if base[c] and cand[c]]
    return {c: case_regression_p(cand[c], base[c], draws, seed) for c in shared}


def regression_limit(max_regressions: int, max_share: float | None, compared: int) -> int:
    """Flagged cases allowed: `max_regressions`, or fewer when `max_share` of the cases compared is."""
    if max_share is None:
        return max_regressions
    return min(max_regressions, math.floor(max_share * compared))


def compare(
    base: dict[str, list[float]],
    cand: dict[str, list[float]],
    groups: dict[str, str],
    tags: dict[str, list[str]],
    design: PairedV2,
    alpha: float,
    margin: float = 0.0,
    scale: tuple[float, float] = (0.0, 1.0),
) -> Outcome:
    """The test checks on each case's trial scores (base: stored and fresh as the drift check
    decided; candidate: its fresh runs)."""
    from fiden.evals.paired import benjamini_hochberg, group_nulls, holm, relabel_test

    diffs = group_diffs(base, cand, groups)
    nulls = group_nulls(base, cand, groups, design.draws, design.seed)
    test = relabel_test([nulls[g] for g in sorted(nulls)], alpha=alpha, margin=margin, seed=design.seed,
                        scale=scale[1] - scale[0], harm_alpha=design.harm_level(alpha))  # fmt: skip
    shared = [c for c in sorted(set(base) & set(cand)) if base[c] and cand[c]]
    pvalues = regression_pvalues(base, cand, design.draws, design.seed)
    regressions = benjamini_hochberg(pvalues, design.regression_q)
    limit = regression_limit(design.max_regressions, design.max_regression_share, len(pvalues))
    strata = {}
    for tag in design.must_pass:
        mine = {c: p for c, p in pvalues.items() if tag in (tags.get(c) or ())}
        strata[tag] = {"cases": len(mine), "regressions": holm(mine, alpha)}
    trials = {c: [len(base[c]), len(cand[c])] for c in shared}
    return Outcome(test, diffs, pvalues, regressions, strata, trials, limit)


def design_lines(design: dict) -> list[str]:
    """What a gate of this design planned and found, one line each: `fiden gate`'s DESIGN lines and
    report.md's Design section."""
    if not design:
        return []
    out = [f"{design.get('name')}: planned {design.get('planned', '')}"]
    if design.get("test"):
        out.append(f"test: {design['test']}")
    alloc = design.get("allocation") or {}
    if st := design.get("settings"):
        st = dict(st)
        if alloc.get("budget_text"):  # the budget in effect, not the setting's None
            st["budget"] = alloc["budget_text"]
        # `looks` is the --sequential design's stages within this one gate, not the gate's looks at the test set
        out.append("settings: " + ", ".join(f"{k} {v}" + (" (--sequential stages)" if k == "looks" else "")
                                            for k, v in st.items()))  # fmt: skip
    if alloc:
        out.append(alloc.get("summary", ""))
        out += [f"plan: {n}" for n in alloc.get("notes") or []]
    if drift := design.get("drift"):
        out.append(drift.get("summary", ""))
    if base := design.get("base"):
        # `fresh` counts the base runs this gate's schedule asked for; `reused` (when recorded) those of them the
        # result cache answered: read again, not made
        reused = int(base.get("reused") or 0)
        made = (
            f"{base['fresh'] - reused} fresh + {reused} reused from the cache"
            if "reused" in base
            else f"{base['fresh']} fresh"
        )
        out.append(f"base: {base['stored']} stored + {made} runs, {base['compared']} compared "
                   f"({'pooled' if base['pooled'] else 'not pooled'}; {base['sentinels']} sentinels)")  # fmt: skip
    if pool := design.get("pool"):
        out.append(f"interleaved: base and candidate runs of each case side by side, at most {pool.get('peak', 0)} "
                   f"at once; {pool.get('throttled', 0)} runs rate-limited and made again, "
                   f"{pool.get('gave_up', 0)} left unscored")  # fmt: skip
    if seq := design.get("sequential"):
        out.append(f"group-sequential: {seq['looks']} stages at {seq['planned_groups']} groups, {seq['spending']} "
                   f"spending, {seq['futility']} futility at z {seq['futility_z']}; decision: "
                   f"{design.get('decision') or 'none'}")  # fmt: skip
    if stats := design.get("statistics"):
        ft = stats["test"]
        out.append(f"stratified permutation test ({ft['draws']} relabellings, seed {ft['seed']}): mean {ft['mean']:+.3f} "
                   f"over {ft['groups']} groups, p={ft['p']:.3g}, bounds [{ft['ci_low']:+.3f}, {ft['ci_high']:+.3f}]")  # fmt: skip
    return [x for x in out if x]
