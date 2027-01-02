"""Fidelity: how often the sandbox reproduces what production did, measured, with an interval.

A sandbox is an instrument, and an instrument is trusted once it is calibrated. The check here is the
plainest one: replay the *unchanged* production version in the sandbox on production's own runs and
count how often it reproduces the outcome production recorded. If the production config passed a case
in production, it should pass it in the sandbox; if it failed, it should fail. A sandbox that flips
outcomes for the version that is already deployed will flip them for a candidate too, and a gate that
compares two configs in it is measuring the sandbox.

`measure()` runs it: for each sampled production run (the latest release by default), the recorded
config on the recorded inputs, in that run's own environment, scored by the project's scorer; a run is
*reproduced* when the replay's pass/fail equals production's (or, for a run production did not score,
when the outputs match). The share comes with a 95% interval clustered on the case group
(`fiden.evals.stats.cluster_share`: a case's repeated runs are not independent evidence). For every run
that did not reproduce, the first step that diverged is named (a model call whose prompt differed: an
input the sandbox does not hold, such as the date; the same prompt answered differently: model
nondeterminism; a tool call with other arguments), so a low score says what to record next.

`check()` is what the gate shows with every verdict made in a sandbox: the score, when it was measured
and on which release, the share of this gate's tool calls each backend answered. The verdict is
INCONCLUSIVE when the score was never measured, is stale (`fiden.sandbox.sync`), its lower bound is
under `GatePolicy.min_fidelity`, or more than `GatePolicy.max_simulated_rate` of the gate's tool calls
were simulated by a model. A lower bound under the floor whose measured share is above it is too few
groups, not a poor sandbox: the check says so and how many groups would clear the floor
(`groups_to_clear`), as an undecided guard says how many guard cases would decide it
(`fiden.evals.guards`)."""

from __future__ import annotations

import dataclasses
import datetime as dt
import hashlib
import json
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from statistics import NormalDist
from typing import Any

from fiden.evals.cases import Case
from fiden.evals.stats import cluster_share, wilson
from fiden.sandbox.normalize import digest
from fiden.tracing.codec import OpaqueValue, decode, plain
from fiden.tracing.production import production
from fiden.tracing.span import Span, Trace

DEFAULT_LIMIT = 200


@dataclass
class FidelityReport:
    runs: int = 0
    reproduced: int = 0
    share: float | None = None
    low: float | None = None
    high: float | None = None
    groups: int = 0
    release: str | None = None
    measured_at: str | None = None
    environment: str | None = None
    backends: dict[str, int] = field(default_factory=dict)  # tool calls per backend, over the replays
    unmatched: int = 0
    by: dict[str, int] = field(default_factory=dict)  # how reproduction was decided: outcome / output
    divergence: dict[str, int] = field(default_factory=dict)  # first diverging step, by kind
    rows: list[dict] = field(default_factory=list)  # per run: recorded, replayed, reproduced, why

    @property
    def simulated_rate(self) -> float:
        n = sum(self.backends.values())
        return self.backends.get("simulated", 0) / n if n else 0.0

    def summary(self) -> str:
        if not self.runs:
            return "no production run to replay: nothing measured"
        calls = sum(self.backends.values())
        parts = ", ".join(f"{v} {k}" for k, v in sorted(self.backends.items(), key=lambda kv: -kv[1]))
        line = (f"the unchanged production config reproduces production's outcome in {self.reproduced} of "
                f"{self.runs} runs ({self.share:.0%}, 95% CI {self.low:.0%}-{self.high:.0%}, {self.groups} case "
                f"groups)")  # fmt: skip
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
    """(kind, detail) of the first step where a replay left the recorded run's path."""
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
    return (
        "score",
        "the same steps and the same answer, scored differently (a scorer that is not deterministic?)",
    )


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
    workers: int = 1,
    output_key: Callable[[Any], Any] | None = None,
    on_trace: Callable[[Trace], None] | None = None,
    save: bool = True,
) -> FidelityReport:
    """Replay production's own runs with production's config in the sandbox (see the module doc).
    `config`: the production config (default: each run's recorded config); `cases`: the project's
    cases, matched to runs by id, for their expected outcomes (a run with no case is compared by
    output); `release`: which release's runs (default the latest; "all" for every run); `runs`: these
    trace ids instead; `limit`: at most this many runs, chosen by a hash of the trace id; `output_key`:
    what of an output must match when production did not score the run. With `save`, the score becomes
    the sandbox's current fidelity and clears its staleness."""
    from fiden.evals.runner import evaluate

    stored = sandbox.runs()
    if runs is not None:
        chosen = [stored[r] for r in runs if r in stored]
    else:
        release = release or latest_release(sandbox)
        chosen = [t for t in stored.values() if release in (None, "all") or production(t).release == release]
        chosen = _sample([t for t in chosen if t.inputs is not None], limit)
    by_id = {c.id: c for c in (cases or [])}
    report = FidelityReport(release=None if release == "all" else release,
                            measured_at=dt.datetime.now(dt.UTC).isoformat(timespec="seconds"),
                            environment=sandbox.digest())  # fmt: skip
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
    values: dict[str, list[float]] = defaultdict(list)
    backends: Counter = Counter()
    divergences: Counter = Counter()
    for ck, group in jobs.items():
        result = evaluate(build, configs[ck], [c for c, _, _ in group], scorer if scorer is not None else None,
                          workers=workers, cassettes=sandbox, name="sandbox:fidelity", on_trace=on_trace)  # fmt: skip
        replays = {t.case_id: t for t in result.traces}
        for case, rec, base in group:
            rep = replays.get(case.id)
            if rep is None:
                continue
            fid = (rep.meta or {}).get("fidelity") or {}
            backends.update(fid.get("backends") or {})
            report.unmatched += int(fid.get("n_unmatched") or 0)
            recorded_pass = rec.outcome.get("passed") if rec.outcome else None
            replayed_pass = rep.outcome.get("passed") if rep.outcome else None
            if recorded_pass is not None and replayed_pass is not None and base is not None:
                how, same = "outcome", bool(recorded_pass) == bool(replayed_pass)
            else:
                key = output_key or (lambda v: v)
                try:
                    same = key(decode(rec.output)) == key(decode(rep.output))
                except OpaqueValue:
                    same = digest(plain(rec.output)) == digest(plain(rep.output))
                how = "output"
            report.by[how] = report.by.get(how, 0) + 1
            row = {"case": rec.case_id, "recorded_trace": rec.trace_id, "replayed_trace": rep.trace_id,
                   "recorded": recorded_pass, "replayed": replayed_pass, "reproduced": same, "by": how,
                   "backends": fid.get("backends") or {}}  # fmt: skip
            if not same:
                kind, detail = divergence(rec, rep)
                divergences[kind] += 1
                row["divergence"] = {"kind": kind, "detail": detail[:400]}
            if fid.get("unmatched"):
                row["unmatched"] = fid["unmatched"][:3]
            report.rows.append(row)
            values[case.meta["group"]].append(1.0 if same else 0.0)
    report.runs = len(report.rows)
    report.reproduced = sum(r["reproduced"] for r in report.rows)
    report.groups = len(values)
    report.backends = dict(sorted(backends.items()))
    report.divergence = dict(divergences.most_common())
    if report.runs:
        report.share, report.low, report.high = (round(x, 4) for x in cluster_share(dict(values)))
    if save and report.runs:
        sandbox.manifest["fidelity"] = report.to_dict(rows=False)
        sandbox.manifest["stale"] = []
        sandbox.save()
        (sandbox.path / "fidelity.json").write_text(json.dumps(report.to_dict(), indent=2, default=str))
    return report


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


def check(traces: Iterable[Trace], state: dict | None, min_fidelity: float, max_simulated_rate: float
          ) -> tuple[bool, str, dict] | None:  # fmt: skip
    """The gate's "sandbox fidelity" check over a gate's runs (both sides, guards included): None when
    no run was made in a sandbox, else (passed, detail, the fidelity gate.json keeps). `state` is the
    sandbox's current `fidelity_state()` (None: read what the runs recorded)."""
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
        head = (f"reproduces production in {score.get('share', 0):.0%} of {score.get('runs')} runs "
                f"(95% CI {score.get('low', 0):.0%}-{score.get('high', 0):.0%}), measured {score.get('measured_at')}"
                + (f" on release {score['release']}" if score.get("release") else ""))  # fmt: skip
        if (score.get("low") or 0.0) < min_fidelity:
            problems.append(under_floor(score, min_fidelity))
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
               "min_fidelity": min_fidelity, "passed": not problems}  # fmt: skip
    return not problems, detail, summary


def groups_to_clear(share: float, floor: float, confidence: float = 0.95, limit: int = 4096) -> int | None:
    """About how many case groups, reproduced at `share`, put the fidelity interval's lower bound at
    `floor` or above (the Wilson bound on one observation per group, which `cluster_share` never goes
    above), or None when `share` itself is not above the floor."""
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
        return (f"{head}: the sandbox does not reproduce production reliably enough for a verdict; `fiden sandbox "
                "fidelity` names where replays diverge")  # fmt: skip
    return (f"{head} only because {groups} case groups are too few to show it: the measured {share:.0%} clears "
            f"the floor, and about {need} groups reproduced at that rate would; measure it on production runs of "
            "more distinct cases (`fiden sandbox fidelity -n N`, once there is that much traffic)")  # fmt: skip


def line(summary: dict) -> str:
    """One line for a verdict made in a sandbox: its fidelity and what served the gate's tool calls."""
    score = summary.get("score") or {}
    head = (f"{score['share']:.0%} of production runs reproduced (95% CI {score.get('low', 0):.0%}-"
            f"{score.get('high', 0):.0%}, n={score.get('runs')})" if score.get("share") is not None
            else "never measured")  # fmt: skip
    by = summary.get("backends") or {}
    calls = summary.get("calls") or 0
    served = (
        ", ".join(f"{k} {v / calls:.0%}" for k, v in sorted(by.items(), key=lambda kv: -kv[1]))
        if calls
        else "none"
    )
    tail = "" if summary.get("passed") else " -- too low or stale for a verdict"
    stale = "; STALE" if summary.get("stale") else ""
    return f"sandbox {head}{stale}; tool calls served: {served}{tail}"


__all__ = [
    "FidelityReport",
    "check",
    "divergence",
    "groups_to_clear",
    "latest_release",
    "line",
    "measure",
    "sandbox_calls",
    "under_floor",
]
