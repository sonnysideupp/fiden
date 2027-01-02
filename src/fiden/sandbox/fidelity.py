"""Fidelity: how far the sandbox moves the agent's outcomes from production's, beyond the agent's own
run-to-run variation, measured with an interval.

A sandbox is an instrument, and an instrument is trusted once it is calibrated. The calibration
replays the *unchanged* production version in the sandbox on production's own runs: a sandbox that
moves the outcomes of the version already deployed will move a candidate's too, and a gate that
compares two configs in it is measuring the sandbox.

**Why not agreement.** Counting how often a replay's pass/fail equals production's conflates the
sandbox with the model's sampling. An agent that passes a case with probability p agrees with
*itself* only p² + (1-p)² of the time: at p = 0.7 a perfect sandbox would score 58%, and no floor on
that share can be met by a stochastic agent whatever the sandbox does.

**The definition.** For each case, let p be the distribution of production's outcome (pass/fail, or
the output itself when production did not score the run) and q the sandbox's. The sandbox's error on
the case is the squared distance between them, d = ½ Σ_k (p_k - q_k)² (for pass/fail, (p - q)²), and

    fidelity = 1 - mean over cases of d

which is 1 for a perfect sandbox whatever the agent's sampling, and, for a deterministic agent,
exactly the share of cases whose outcome the sandbox reproduces (the earlier definition). It is
estimated without bias from three agreement rates, because for independent draws
d = (A_pp + A_ss)/2 - A_sp:

- A_sp: a replay agrees with the production run it replays (each replay is paired with its own
  recorded run, whose world it is served);
- A_pp: two production runs of the case agree (production's own test-retest): pairs among the case's
  recorded runs of the release, and `retest` runs of the production config with real tools;
- A_ss: two replays of the same recorded run agree (`repeats` replays per run).

A case production ran only once, and with no retest, has no measured run-to-run variation: it is
*assumed* deterministic (A_pp = 1), which overstates the error of a sampling agent and so can only
lower the score; the report counts such cases and says to measure them (more runs, or `retest`).
Likewise a run replayed once has A_ss = 1. Per-case estimates are averaged, clustered on the case
group (a case's runs are not independent evidence), with a 95% interval from a bootstrap over groups,
widened to at least the Wilson interval on one observation per group (so 12 of 12 is not certainty).

**The gate.** `GatePolicy.min_fidelity` (0.8) is a floor on the interval's lower bound: an
equivalence test that the sandbox adds at most 1 - min_fidelity of squared outcome error on top of
the agent's own variation. The pass-rate shift (the sandbox's mean pass rate minus production's, per
case, with its interval) must also be shown small: its interval within ±`GatePolicy.max_shift`
(0.25; `shift_problem`). A sandbox that breaks cases in one direction moves every comparison made in
it, and can do so with its per-case squared error under the floor (docs/concepts/sandbox.md).

**Input-level checks.** Outcomes can agree by chance; inputs say what the sandbox got wrong. Every
replay is compared step by step with the run it replays, and the first step that differs is named:

- `model input`: a model call's prompt differed: the sandbox does not hold something the agent reads
  (the classic case is today's date);
- `tool result`: a tool call was answered differently (or failed) in the sandbox;
- `model output`: the same prompt was answered differently (sampling, not the sandbox);
- `tool arguments` / `path`: the agent made other calls, after no difference it could see in its
  inputs (an uninstrumented model call, randomness in code);
- `run error`, `output`: the same steps, a different run error or final answer;
- `score`: the same steps and answer, scored differently (a scorer that is not deterministic).

`model input` and `tool result` are the sandbox handing the agent something production did not
(`SANDBOX_KINDS`): the report counts them over all replays, agreeing or not.

`check()` is what the gate shows with every verdict made in a sandbox: the score, when it was measured
and on which release, the share of this gate's tool calls each backend answered. The verdict is
INCONCLUSIVE when the score was never measured, is stale (`fiden.sandbox.sync`), its lower bound is
under `GatePolicy.min_fidelity`, its pass-rate shift is not shown within ±`GatePolicy.max_shift`
(shown larger: the sandbox is biased; undetermined: `groups_to_bound` says how many groups would
decide it), or more than `GatePolicy.max_simulated_rate` of the gate's tool calls
were simulated by a model. A lower bound under the floor whose measured share is above it is too few
groups, not a poor sandbox: the check says so and how many groups would clear the floor
(`groups_to_clear`), as an undecided guard says how many guard cases would decide it
(`fiden.evals.guards`)."""

from __future__ import annotations

import dataclasses
import datetime as dt
import hashlib
import json
import math
from collections import Counter, defaultdict
from collections.abc import Callable, Hashable, Iterable
from dataclasses import dataclass, field
from statistics import NormalDist
from typing import Any

from fiden.evals.cases import Case
from fiden.evals.stats import cluster_mean, wilson
from fiden.sandbox.normalize import digest
from fiden.tracing.codec import OpaqueValue, decode, encode, plain
from fiden.tracing.production import production
from fiden.tracing.span import Span, Trace

DEFAULT_LIMIT = 200
DEFAULT_REPEATS = 2
METHOD = "outcome-distribution"  # 1 - mean squared per-case distance; see the module doc
SANDBOX_KINDS = ("model input", "tool result")  # first divergences the sandbox caused


# -- the estimate -------------------------------------------------------------------------------------
@dataclass
class CaseOutcomes:
    """What the estimate needs about one case: every production outcome (recorded runs and retest
    runs), and for each replayed production run its outcome and its replays' outcomes. Outcomes are
    compared by equality (pass/fail booleans, or output digests)."""

    case: str
    group: str
    production: list[Hashable]
    replays: list[tuple[Hashable, list[Hashable]]]
    pass_fail: bool = False  # outcomes are booleans: a pass-rate shift is defined


def _pairs(xs: Iterable[Hashable]) -> tuple[int, int]:
    """(agreeing pairs, pairs) among these outcomes, each unordered pair of distinct draws once."""
    n = Counter(xs)
    total = sum(n.values())
    return sum(k * (k - 1) for k in n.values()) // 2, total * (total - 1) // 2


@dataclass
class CaseError:
    a_sp: float  # a replay agrees with the production run it replays
    a_pp: float | None  # two production runs agree (None: one run, assumed deterministic)
    a_ss: float | None  # two replays of one run agree (None: one replay each)
    error: float  # (A_pp + A_ss)/2 - A_sp, the unassumed ones taken as 1: an unbiased d where measured
    shift: float | None  # the sandbox's pass rate minus production's (pass/fail cases)


def case_error(c: CaseOutcomes) -> CaseError | None:
    """The case's sandbox error (see the module doc); None when no replay was made."""
    cross = [(y, s) for y, reps in c.replays for s in reps]
    if not cross:
        return None
    a_sp = sum(y == s for y, s in cross) / len(cross)
    agree, pairs = _pairs(c.production)
    a_pp = agree / pairs if pairs else None
    same = [_pairs(reps) for _, reps in c.replays]
    a_ss = sum(a for a, _ in same) / sum(n for _, n in same) if sum(n for _, n in same) else None
    error = ((1.0 if a_pp is None else a_pp) + (1.0 if a_ss is None else a_ss)) / 2 - a_sp
    shift = None
    if c.pass_fail and c.production:
        q = sum(bool(s) for _, s in cross) / len(cross)
        shift = q - sum(bool(y) for y in c.production) / len(c.production)
    return CaseError(a_sp, a_pp, a_ss, error, shift)


@dataclass
class Estimate:
    share: float | None = None  # fidelity: 1 - mean error, clipped to [0, 1]
    low: float | None = None
    high: float | None = None
    cases: int = 0
    groups: int = 0
    agreement: dict[str, float | None] = field(default_factory=dict)  # mean A_sp, A_pp, A_ss over cases
    variation: dict[str, int] = field(default_factory=dict)  # cases whose run-to-run variation was measured
    shift: dict[str, float] | None = None  # the pass-rate shift and its interval
    errors: dict[str, float] = field(default_factory=dict)  # case -> estimated error (for the rows)


def _interval(values: dict[str, list[float]], confidence: float) -> tuple[float, float, float]:
    """(mean, low, high) of per-case values clustered by group: a bootstrap over groups, widened to at
    least the Wilson interval on one observation per group (`fiden.evals.stats.cluster_share`'s rule,
    for values that may stray out of [0, 1] by estimation noise)."""
    mean, lo, hi = cluster_mean(values, confidence=confidence)
    n = len([v for v in values.values() if v])
    m = min(max(mean, 0.0), 1.0)
    z = NormalDist().inv_cdf(1 - (1 - confidence) / 2)
    centre = (m + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(m * (1 - m) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    clip = lambda x: min(max(x, 0.0), 1.0)  # noqa: E731
    return clip(mean), clip(min(lo, centre - half)), clip(max(hi, centre + half))


def estimate(cases: Iterable[CaseOutcomes], confidence: float = 0.95) -> Estimate:
    """Fidelity from per-case outcomes (see the module doc). Pure: `measure` calls it on replays, and
    simulations on made-up outcomes."""
    out = Estimate()
    by_group: dict[str, list[float]] = defaultdict(list)
    shifts: dict[str, list[float]] = defaultdict(list)
    rows: list[CaseError] = []
    for c in cases:
        e = case_error(c)
        if e is None:
            continue
        rows.append(e)
        out.errors[c.case] = e.error
        by_group[c.group].append(1.0 - e.error)
        if e.shift is not None:
            shifts[c.group].append(e.shift)
    out.cases, out.groups = len(rows), len(by_group)
    if not rows:
        return out
    out.share, out.low, out.high = (round(x, 4) for x in _interval(dict(by_group), confidence))

    def mean(xs: list[float | None]) -> float | None:
        ys = [x for x in xs if x is not None]
        return round(sum(ys) / len(ys), 4) if ys else None

    out.agreement = {"sandbox_vs_production": mean([e.a_sp for e in rows]),
                     "production_vs_production": mean([e.a_pp for e in rows]),
                     "sandbox_vs_sandbox": mean([e.a_ss for e in rows])}  # fmt: skip
    out.variation = {"measured": sum(e.a_pp is not None for e in rows),
                     "assumed": sum(e.a_pp is None for e in rows),
                     "replayed_more_than_once": sum(e.a_ss is not None for e in rows)}  # fmt: skip
    if shifts:
        m, lo, hi = cluster_mean(dict(shifts), confidence=confidence)
        out.shift = {"mean": round(m, 4), "low": round(lo, 4), "high": round(hi, 4), "groups": len(shifts)}
    return out


# -- the report ---------------------------------------------------------------------------------------
@dataclass
class FidelityReport:
    runs: int = 0  # replays made
    reproduced: int = 0  # replays whose outcome equals the production run they replay
    share: float | None = None  # fidelity (see the module doc)
    low: float | None = None
    high: float | None = None
    groups: int = 0
    cases: int = 0
    release: str | None = None
    measured_at: str | None = None
    environment: str | None = None
    method: str = METHOD
    repeats: int = DEFAULT_REPEATS
    retest: int = 0  # real-tool runs of the production config per case
    backends: dict[str, int] = field(default_factory=dict)  # tool calls per backend, over the replays
    unmatched: int = 0
    by: dict[str, int] = field(default_factory=dict)  # how outcomes were compared: outcome / output
    agreement: dict[str, float | None] = field(default_factory=dict)
    variation: dict[str, int] = field(default_factory=dict)
    shift: dict[str, float] | None = None
    divergence: dict[str, int] = field(default_factory=dict)  # first diverging step of disagreeing replays
    inputs: dict[str, int] = field(default_factory=dict)  # replays the sandbox fed other inputs, by kind
    rows: list[dict] = field(default_factory=list)  # per replay: recorded, replayed, reproduced, why

    @property
    def simulated_rate(self) -> float:
        n = sum(self.backends.values())
        return self.backends.get("simulated", 0) / n if n else 0.0

    def summary(self) -> str:
        if not self.runs:
            return "no production run to replay: nothing measured"
        calls = sum(self.backends.values())
        parts = ", ".join(f"{v} {k}" for k, v in sorted(self.backends.items(), key=lambda kv: -kv[1]))
        line = (f"fidelity {self.share:.0%} (95% CI {self.low:.0%}-{self.high:.0%}, {self.cases} cases in "
                f"{self.groups} groups): {self.reproduced} of {self.runs} replays reproduced the outcome of the "
                f"production run they replay")  # fmt: skip
        a = self.agreement
        pp = a.get("production_vs_production")
        if pp is not None and pp < 1:
            line += (f"; production agrees with itself in {pp:.0%} of pairs, the sandbox "
                     f"with production in {a.get('sandbox_vs_production') or 0:.0%}")  # fmt: skip
        noisy = a.get("sandbox_vs_sandbox")
        if self.variation.get("assumed") and noisy is not None and noisy < 1:
            line += (f"; WARN the agent samples (its replays of one run disagree in {1 - noisy:.0%} of pairs) but "
                     f"{self.variation['assumed']} cases ran once in production: their run-to-run variation is "
                     "counted as sandbox error (measure it: --retest N, or more production runs per case)")  # fmt: skip
        fed = sum(self.inputs.values())
        line += f"; {fed} of {self.runs} replays read something production did not" + (
            f" ({', '.join(f'{n} {k}' for k, n in self.inputs.items())})" if fed else ""
        )
        if calls:
            line += f"; its {calls} tool calls: {parts}"
        return line

    def to_dict(self, rows: bool = True) -> dict:
        d = dataclasses.asdict(self)
        if not rows:
            d.pop("rows")
        return d


def _group(case: Case | None, t: Trace) -> str:
    return case.group if case is not None else (t.case_id or t.trace_id)


def _sample(runs: list[Trace], limit: int | None) -> list[Trace]:
    """At most `limit` runs, by a hash of the trace id: which runs are measured never depends on them."""
    ordered = sorted(runs, key=lambda t: hashlib.sha256(t.trace_id.encode()).hexdigest())
    return ordered[:limit] if limit else ordered


def latest_release(sandbox: Any) -> str | None:
    rel = sandbox.manifest.get("releases") or {}
    return max(rel, key=lambda r: (rel[r].get("last_seen", 0), r)) if rel else None


def _steps(t: Trace) -> list[Span]:
    return sorted((s for s in t.spans if s.kind in ("llm", "tool", "retriever") and not (s.attrs or {}).get("replayed")),
                  key=lambda s: s.start)  # fmt: skip


def _first_diff(a: Any, b: Any, width: int = 60) -> str:
    x, y = (
        json.dumps(plain(a), default=str, ensure_ascii=False),
        json.dumps(plain(b), default=str, ensure_ascii=False),
    )
    i = next((i for i, (p, q) in enumerate(zip(x, y, strict=False)) if p != q), min(len(x), len(y)))
    lo = max(0, i - 20)
    return f"recorded …{x[lo : i + width]}… vs replayed …{y[lo : i + width]}…"


def divergence(recorded: Trace, replayed: Trace) -> tuple[str, str]:
    """(kind, detail) of the first step where a replay left the recorded run's path (see the module
    doc for the kinds); ("", "") when nothing differs."""
    a, b = _steps(recorded), _steps(replayed)
    for i, (x, y) in enumerate(zip(a, b, strict=False)):
        if x.name != y.name:
            return "path", f"step {i + 1}: {x.name} recorded, {y.name} replayed"
        if digest(plain(x.inputs)) != digest(plain(y.inputs)):
            kind = "model input" if x.kind == "llm" else "tool arguments"
            return kind, f"step {i + 1} ({x.name}): {_first_diff(x.inputs, y.inputs)}"
        if x.kind == "llm" and digest(plain(x.output)) != digest(plain(y.output)):
            return "model output", f"step {i + 1} ({x.name}): the same prompt answered differently"
        if x.kind != "llm" and (x.error or None) != (y.error or None):
            return "tool result", f"step {i + 1} ({x.name}): error {x.error!r} recorded, {y.error!r} replayed"
        if x.kind != "llm" and digest(plain(x.output)) != digest(plain(y.output)):
            return "tool result", f"step {i + 1} ({x.name}): a different result than recorded"
    if len(a) != len(b):
        return "path", f"{len(a)} steps recorded, {len(b)} replayed"
    if (recorded.error or None) != (replayed.error or None):
        return "run error", f"run error {recorded.error!r} recorded, {replayed.error!r} replayed"
    if digest(plain(recorded.output)) != digest(plain(replayed.output)):
        return "output", (f"the same steps, a different final answer ({_first_diff(recorded.output, replayed.output)}): "
                          "sampling the steps do not record (an uninstrumented model call, randomness) or an "
                          "input the sandbox does not hold")  # fmt: skip
    if _passed(recorded) != _passed(replayed):
        return (
            "score",
            "the same steps and the same answer, scored differently (a scorer that is not deterministic?)",
        )
    return "", ""


def _config_of(t: Trace) -> dict | None:
    cfg = (t.meta or {}).get("config")
    if cfg is None:
        return None
    try:
        out = decode(cfg)
    except OpaqueValue:
        return None
    return out if isinstance(out, dict) else None


def measure(
    sandbox: Any,
    build: Callable[[dict], Callable[..., Any]],
    scorer: Any = None,
    *,
    config: dict | None = None,
    cases: Iterable[Case] | None = None,
    release: str | None = None,
    runs: Iterable[str] | None = None,
    limit: int | None = DEFAULT_LIMIT,
    repeats: int = DEFAULT_REPEATS,
    retest: int = 0,
    workers: int = 1,
    output_key: Callable[[Any], Any] | None = None,
    on_trace: Callable[[Trace], None] | None = None,
    save: bool = True,
    confidence: float = 0.95,
) -> FidelityReport:
    """Replay production's own runs with production's config in the sandbox and estimate its
    fidelity (see the module doc). `config`: the production config (default: each run's recorded
    config); `cases`: the project's cases, matched to runs by id, for their expected outcomes (a run
    with no case is compared by output); `release`: which release's runs (default the latest; "all"
    for every run); `runs`: these trace ids instead; `limit`: at most this many runs, chosen by a hash
    of the trace id; `repeats`: replays of each run (2 or more measure the agent's sampling in the
    sandbox); `retest`: runs per case of the production config with real tools (no sandbox), which
    measure production's run-to-run variation where production ran a case only once; `output_key`:
    what of an output must match when production did not score the run. With `save`, the score
    becomes the sandbox's current fidelity and clears its staleness."""
    from fiden.evals.runner import evaluate

    if repeats < 1 or retest < 0:
        raise ValueError("repeats is at least 1 and retest at least 0")
    stored = sandbox.runs()
    if runs is not None:
        chosen = [stored[r] for r in runs if r in stored]
    else:
        release = release or latest_release(sandbox)
        chosen = [t for t in stored.values() if release in (None, "all") or production(t).release == release]
        chosen = _sample([t for t in chosen if t.inputs is not None], limit)
    by_id = {c.id: c for c in (cases or [])}
    report = FidelityReport(release=None if release == "all" else release, repeats=repeats, retest=retest,
                            measured_at=dt.datetime.now(dt.UTC).isoformat(timespec="seconds"),
                            environment=sandbox.digest())  # fmt: skip
    # each case's production runs of the same release: its run-to-run variation, where it ran more than once
    siblings: dict[tuple[str, str | None], list[Trace]] = defaultdict(list)
    for t in stored.values():
        siblings[(_key(t), production(t).release)].append(t)
    jobs: dict[str, list[tuple[Case, Trace, Case | None]]] = defaultdict(list)
    configs: dict[str, dict] = {}
    for t in chosen:
        try:
            inputs = decode(t.inputs)
        except OpaqueValue:
            continue
        if not isinstance(inputs, dict):
            inputs = {"input": inputs}
        base = by_id.get(t.case_id or "")
        case = Case(f"{t.case_id or 'run'}@{t.trace_id}", inputs, base.expected if base else None,
                    list(base.tags) if base else [], {**(base.meta if base else {}), "source_trace": t.trace_id,
                                                      "group": _group(base, t)})  # fmt: skip
        cfg = config if config is not None else (_config_of(t) or {})
        ck = digest(cfg)
        configs[ck] = cfg
        jobs[ck].append((case, t, base))
    replays: dict[str, list[Trace]] = defaultdict(list)  # replayed case id -> its replays
    retests: dict[str, list[Trace]] = defaultdict(list)  # case key -> real-tool runs
    for ck, group in jobs.items():
        result = evaluate(build, configs[ck], [c for c, _, _ in group], scorer, trials=repeats, workers=workers,
                          cassettes=sandbox, name="sandbox:fidelity", on_trace=on_trace)  # fmt: skip
        for rt in result.traces:
            replays[rt.case_id or ""].append(rt)
        if retest:
            firsts: dict[str, Case] = {}
            for case, rec, _ in group:
                firsts.setdefault(_key(rec), Case(f"{_key(rec)}@retest", case.inputs, case.expected, case.tags,
                                                  {k: v for k, v in case.meta.items() if k != "source_trace"}))  # fmt: skip
            live = evaluate(build, configs[ck], list(firsts.values()), scorer, trials=retest, workers=workers,
                            name="sandbox:retest", on_trace=on_trace)  # fmt: skip
            for rt in live.traces:
                retests[(rt.case_id or "").removesuffix("@retest")].append(rt)
    # per case: its production outcomes and, for each replayed run, the replays' outcomes
    per_case: dict[str, list[tuple[Case, Trace, Case | None, list[Trace]]]] = defaultdict(list)
    for group in jobs.values():
        for case, rec, base in group:
            if replays.get(case.id):
                per_case[_key(rec)].append((case, rec, base, replays[case.id]))
    backends: Counter = Counter()
    divergences: Counter = Counter()
    fed: Counter = Counter()
    outcomes: list[CaseOutcomes] = []
    key = output_key or (lambda v: v)
    for ckey, items in per_case.items():
        base = items[0][2]
        prod = _dedupe([t for _, rec, _, _ in items for t in siblings[(ckey, production(rec).release)]]
                       + [rec for _, rec, _, _ in items]) + retests.get(ckey, [])  # fmt: skip
        every = prod + [r for *_, reps in items for r in reps]
        mode = "outcome" if base is not None and all(_passed(t) is not None for t in every) else "output"

        def token(t: Trace, mode: str = mode) -> Hashable:
            return bool(_passed(t)) if mode == "outcome" else _output_token(t, key)

        outcomes.append(CaseOutcomes(ckey, items[0][0].meta["group"], [token(t) for t in prod],
                                     [(token(rec), [token(r) for r in reps]) for _, rec, _, reps in items],
                                     pass_fail=mode == "outcome"))  # fmt: skip
        for _case, rec, _, reps in items:
            for rep in reps:
                fid = (rep.meta or {}).get("fidelity") or {}
                backends.update(fid.get("backends") or {})
                report.unmatched += int(fid.get("n_unmatched") or 0)
                same = token(rec) == token(rep)
                report.by[mode] = report.by.get(mode, 0) + 1
                row = {"case": rec.case_id, "recorded_trace": rec.trace_id, "replayed_trace": rep.trace_id,
                       "trial": (rep.meta or {}).get("trial", 0), "recorded": _passed(rec), "replayed": _passed(rep),
                       "reproduced": same, "by": mode, "backends": fid.get("backends") or {}}  # fmt: skip
                kind, detail = divergence(rec, rep)
                if kind and not same:
                    divergences[kind] += 1
                if kind in SANDBOX_KINDS:
                    fed[kind] += 1
                if kind and (not same or kind in SANDBOX_KINDS):
                    row["divergence"] = {"kind": kind, "detail": detail[:400]}
                if fid.get("unmatched"):
                    row["unmatched"] = fid["unmatched"][:3]
                report.rows.append(row)
    est = estimate(outcomes, confidence)
    for row in report.rows:
        row["case_error"] = round(est.errors.get(_key_of_row(row), 0.0), 4)
    report.runs = len(report.rows)
    report.reproduced = sum(r["reproduced"] for r in report.rows)
    report.share, report.low, report.high = est.share, est.low, est.high
    report.cases, report.groups = est.cases, est.groups
    report.agreement, report.variation, report.shift = est.agreement, est.variation, est.shift
    report.backends = dict(sorted(backends.items()))
    report.divergence = dict(divergences.most_common())
    report.inputs = dict(fed.most_common())
    if save and report.runs:
        sandbox.manifest["fidelity"] = report.to_dict(rows=False)
        sandbox.manifest["stale"] = []
        sandbox.save()
        (sandbox.path / "fidelity.json").write_text(json.dumps(report.to_dict(), indent=2, default=str))
    return report


def _key(t: Trace) -> str:
    """The case a production run is a run of (its own trace id when it names none)."""
    return t.case_id or t.trace_id


def _key_of_row(row: dict) -> str:
    return row["case"] or row["recorded_trace"]


def _dedupe(traces: list[Trace]) -> list[Trace]:
    return list({t.trace_id: t for t in traces}.values())


def _passed(t: Trace) -> bool | None:
    p = t.outcome.get("passed") if t.outcome else None
    return None if p is None else bool(p)


def _output_token(t: Trace, key: Callable[[Any], Any]) -> str:
    try:
        return digest(plain(encode(key(decode(t.output)))))
    except OpaqueValue:
        return digest(plain(t.output))


# -- the gate's view -----------------------------------------------------------------------------------
def sandbox_calls(traces: Iterable[Trace]) -> tuple[Counter, int, int, set[str], list[str]]:
    """(tool calls per backend, runs made in a sandbox, unmatched calls, unknown tools, stale reasons)."""
    by: Counter = Counter()
    runs = unmatched = 0
    unknown: set[str] = set()
    stale: list[str] = []
    for t in traces:
        fid = (t.meta or {}).get("fidelity")
        if not isinstance(fid, dict) or "backends" not in fid:
            continue
        runs += 1
        by.update(fid.get("backends") or {})
        unmatched += int(fid.get("n_unmatched") or 0)
        unknown.update(fid.get("unknown_tools") or [])
        for s in fid.get("stale") or []:
            if s not in stale:
                stale.append(s)
    return by, runs, unmatched, unknown, stale


def check(traces: Iterable[Trace], state: dict | None, min_fidelity: float, max_simulated_rate: float,
          max_shift: float) -> tuple[bool, str, dict] | None:  # fmt: skip
    """The gate's "sandbox fidelity" check over a gate's runs (both sides, guards included): None when
    no run was made in a sandbox, else (passed, detail, the fidelity gate.json keeps). `state` is the
    sandbox's current `fidelity_state()` (None: read what the runs recorded). The fidelity's lower
    bound must reach `min_fidelity` and the pass-rate shift's interval lie within ±`max_shift`
    (`shift_problem`)."""
    traces = list(traces)
    by, runs, unmatched, unknown, stale_seen = sandbox_calls(traces)
    if not runs:
        return None
    if state is None:  # no sandbox object at hand: what the runs were told when they ran
        last = next(((t.meta or {}).get("fidelity") or {} for t in reversed(traces)
                     if ((t.meta or {}).get("fidelity") or {}).get("backends") is not None), {})  # fmt: skip
        state = {"score": last.get("score"), "stale": stale_seen}
    score = state.get("score") or {}
    stale = list(state.get("stale") or [])
    calls = sum(by.values())
    simulated = by.get("simulated", 0) / calls if calls else 0.0
    shares = ", ".join(f"{n} {k}" for k, n in sorted(by.items(), key=lambda kv: -kv[1])) or "none"
    problems: list[str] = []
    if not score or score.get("share") is None:
        head = "fidelity never measured"
        problems.append("the sandbox's fidelity was never measured: run `fiden sandbox fidelity` (it replays the "
                        "production config on production's runs)")  # fmt: skip
    else:
        sh = score.get("shift") or {}
        head = (f"fidelity {score.get('share', 0):.0%} (95% CI {score.get('low', 0):.0%}-{score.get('high', 0):.0%}) "
                f"on {_n(score)}, measured {score.get('measured_at')}"
                + (f" on release {score['release']}" if score.get("release") else "")
                + (f"; pass-rate shift {sh['mean']:+.0%} (95% CI {sh['low']:+.0%} to {sh['high']:+.0%}, limit "
                   f"±{max_shift:.0%})" if sh.get("mean") is not None
                   else "; no pass-rate shift measured ("
                   + ("no case was compared by pass/fail)" if score.get("cases") else "a score saved before fiden "
                      "measured it: run `fiden sandbox fidelity` again)")))  # fmt: skip
        if (score.get("low") or 0.0) < min_fidelity:
            problems.append(under_floor(score, min_fidelity))
        if biased := shift_problem(score, max_shift):
            problems.append(biased)
    if stale:
        problems.append(
            "stale: " + "; ".join(stale[:3]) + " (run `fiden sandbox sync`, then `fiden sandbox fidelity`)"
        )
    if simulated > max_simulated_rate:
        problems.append(f"{simulated:.0%} of this gate's tool calls were simulated by a model (limit "
                        f"{max_simulated_rate:.0%}, GatePolicy.max_simulated_rate)")  # fmt: skip
    detail = f"{head}; this gate's {calls} tool calls in {runs} runs: {shares}"
    if unmatched:
        detail += f" ({unmatched} unmatched: no recording and no real backend answered them)"
    if unknown:
        detail += f"; tools the sandbox never saw in production: {', '.join(sorted(unknown)[:5])}"
    if problems:
        detail += "; no verdict: " + "; ".join(problems)
    summary = {"score": score or None, "stale": stale, "calls": calls, "runs": runs, "backends": dict(by),
               "simulated_rate": round(simulated, 4), "unmatched": unmatched, "unknown_tools": sorted(unknown),
               "min_fidelity": min_fidelity, "max_shift": max_shift, "passed": not problems}  # fmt: skip
    return not problems, detail, summary


def groups_to_clear(share: float, floor: float, confidence: float = 0.95, limit: int = 4096) -> int | None:
    """About how many case groups, reproduced at `share`, put the fidelity interval's lower bound at
    `floor` or above (the Wilson bound on one observation per group, which `estimate` never goes above), or None when `share` itself is not above the floor."""
    if share <= floor:
        return None
    z = NormalDist().inv_cdf(1 - (1 - confidence) / 2)
    return next((g for g in range(1, limit + 1) if wilson(round(share * g), g, z)[0] >= floor), None)


def under_floor(score: dict, floor: float) -> str:
    """Why a fidelity whose lower bound is under the floor leaves no verdict, and what would fix it. When
    the measured share clears the floor, the interval is only too wide: too few groups were measured,
    which says nothing against the sandbox, and more of them decide it."""
    low, share = score.get("low") or 0.0, score.get("share") or 0.0
    groups = score.get("groups") or score.get("runs") or 0
    head = f"its lower bound {low:.0%} is under the {floor:.0%} floor (GatePolicy.min_fidelity)"
    need = groups_to_clear(share, floor)
    if need is None:
        return (f"{head}: the sandbox moves the agent's outcomes away from production's by more than "
                "the agent's own run-to-run variation allows for a verdict; `fiden sandbox fidelity` names where replays "
                "diverge")  # fmt: skip
    return (f"{head} only because {groups} case groups are too few to show it: the measured {share:.0%} clears "
            f"the floor, and about {need} groups reproduced at that rate would; measure it on production runs of "
            "more distinct cases (`fiden sandbox fidelity -n N`, once there is that much traffic)")  # fmt: skip


def groups_to_bound(shift: dict, limit: float, groups: int) -> int | None:
    """About how many case groups, with the shift measured at its mean and its interval narrowing as
    1/√groups, put the whole interval within ±`limit`; None when the mean itself is not inside."""
    mean, low, high = shift["mean"], shift["low"], shift["high"]
    if abs(mean) >= limit or groups < 1:
        return None
    ratio = max((high - mean) / (limit - mean), (mean - low) / (limit + mean), 0.0)
    return max(groups + 1, math.ceil(groups * ratio * ratio - 1e-9))


def shift_problem(score: dict, limit: float) -> str | None:
    """Why the score's pass-rate shift leaves no verdict, or None when its interval lies within
    ±`limit` (`GatePolicy.max_shift`): an equivalence test that the sandbox does not move the
    agent's pass rate, over and above the fidelity floor. A sandbox that breaks cases in one direction
    can keep the per-case squared error under the floor while moving every comparison made in it one
    way. None too when no shift was measured (outcomes compared by output: no pass rate)."""
    shift = score.get("shift")
    if not shift or shift.get("mean") is None:
        return None
    mean, low, high = shift["mean"], shift["low"], shift["high"]
    if -limit <= low and high <= limit:
        return None
    measured = f"the sandbox moves the pass rate by {mean:+.0%} (95% CI {low:+.0%} to {high:+.0%})"
    bound = f"±{limit:.0%} (GatePolicy.max_shift)"
    if low > limit or high < -limit:
        return (f"{measured}, beyond {bound}: it is biased, passing {'more' if mean > 0 else 'fewer'} cases than "
                "production, so a comparison made in it is not one production would make (the candidate is not "
                "at fault); `fiden sandbox fidelity` names where replays diverge")  # fmt: skip
    groups = shift.get("groups") or score.get("groups") or 0
    need = groups_to_bound(shift, limit, groups)
    if need is None:
        return (f"{measured}: the measured shift is beyond {bound}, though {groups} case groups cannot yet show it; "
                "the sandbox is most likely biased, and `fiden sandbox fidelity` names where replays diverge")  # fmt: skip
    return (f"{measured}: within {bound} as measured, but {groups} case groups are too few to show it; about "
            f"{need} groups at this spread would, or fewer with more runs per case (`fiden sandbox fidelity "
            "--retest N --repeats N` measure both sides' sampling)")  # fmt: skip


def _n(score: dict) -> str:
    """What a score was measured on: cases (this definition) or runs (scores saved before it)."""
    if score.get("cases"):
        return f"{score['cases']} cases"
    return f"{score.get('runs')} runs"


def line(summary: dict) -> str:
    """One line for a verdict made in a sandbox: its fidelity and what served the gate's tool calls."""
    score = summary.get("score") or {}
    sh = score.get("shift") or {}
    head = (f"fidelity {score['share']:.0%} (95% CI {score.get('low', 0):.0%}-{score.get('high', 0):.0%}, "
            f"{_n(score)})" + (f", pass-rate shift {sh['mean']:+.0%}" if sh.get("mean") is not None else "")
            if score.get("share") is not None else "fidelity never measured")  # fmt: skip
    by = summary.get("backends") or {}
    calls = summary.get("calls") or 0
    served = (
        ", ".join(f"{k} {v / calls:.0%}" for k, v in sorted(by.items(), key=lambda kv: -kv[1]))
        if calls
        else "none"
    )
    tail = "" if summary.get("passed") else " -- too low, biased or stale for a verdict"
    stale = "; STALE" if summary.get("stale") else ""
    return f"sandbox {head}{stale}; tool calls served: {served}{tail}"


__all__ = ["METHOD", "SANDBOX_KINDS", "CaseError", "CaseOutcomes", "Estimate", "FidelityReport", "case_error", "check",
           "divergence", "estimate", "groups_to_bound", "groups_to_clear", "latest_release", "line", "measure",
           "sandbox_calls", "shift_problem", "under_floor"]  # fmt: skip
