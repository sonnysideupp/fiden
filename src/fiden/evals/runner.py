"""Run a target (the agent, or one component of it) over cases, recording a scored trace per run.

A target is any callable taking the case inputs as keyword arguments. Configs are applied by a
`build(config) -> target` factory, so a candidate fix is just a different config dict: the optimizer
never edits source files, cases or scorers."""

from __future__ import annotations

import sys
import threading
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any

from fiden.errors import last_raised_since, unavailable_cause
from fiden.evals.cases import Case
from fiden.evals.scoring import Score, Scorer, as_score
from fiden.limits import UsageWait
from fiden.tracing.codec import encode
from fiden.tracing.recorder import Cassette, new_id, set_output, trace
from fiden.tracing.span import Trace
from fiden.tracing.store import TraceStore


@dataclass
class RunResult:
    config: dict
    traces: list[Trace] = field(default_factory=list)
    # Cases not run because every config so far scored them identically, with that settled score.
    # They count toward `mean` (so means stay comparable) but never toward paired statistics.
    imputed: dict[str, float] = field(default_factory=dict)
    partial: bool = False  # stopped early: not every case was run

    def scores(self) -> dict[str, float]:
        """Mean score per case over scored trials (unscored runs, where the scorer itself failed, are left out)."""
        acc: dict[str, list[float]] = {}
        for t in self.scored:
            acc.setdefault(t.case_id, []).append(float(t.outcome.get("score") or 0.0))
        return {k: sum(v) / len(v) for k, v in acc.items()}

    @property
    def mean(self) -> float:
        s = {**self.imputed, **self.scores()}
        return sum(s.values()) / len(s) if s else 0.0

    @property
    def scored(self) -> list[Trace]:
        return [t for t in self.traces if not (t.outcome.get("scorer_error") or t.outcome.get("unavailable"))]

    @property
    def unavailable(self) -> int:
        """Runs that could not happen (model budget or quota exhausted, provider down)."""
        return sum(bool(t.outcome.get("unavailable")) for t in self.traces)

    @property
    def unscored(self) -> int:
        return len(self.traces) - len(self.scored)

    @property
    def pass_rate(self) -> float:
        scored = self.scored
        return sum(bool(t.passed) for t in scored) / len(scored) if scored else 0.0

    def failures(self) -> list[Trace]:
        return [t for t in self.scored if not t.passed]

    @property
    def replay_misses(self) -> int:
        return sum(t.meta.get("replay", {}).get("misses", 0) for t in self.traces)

    @property
    def cost(self) -> dict:
        lat = [t.duration_s for t in self.traces]
        llm_calls = sum(sum(not s.attrs.get("replayed") for s in t.find(kind="llm")) for t in self.traces)
        return {
            "mean_latency_s": sum(lat) / len(lat) if lat else 0.0,
            "llm_calls_per_run": llm_calls / len(self.traces) if self.traces else 0.0,
        }


class Progress:
    """One line on stderr while a long evaluation runs: `[fiden] train 14/24 runs, 2 failed, ~3 min
    left`. Printed at most every `every` seconds (and when done), so a 40-minute evaluation shows it
    is moving and a quick one stays quiet."""

    def __init__(
        self, label: str, total: int, every: float = 15.0, stream=None, wait: UsageWait | None = None
    ):
        self.label, self.total, self.every = label, total, every
        self.stream = stream if stream is not None else sys.stderr
        self.n = self.failed = self.unscored = 0
        self.started = self._last = time.monotonic()
        self._lock = threading.Lock()
        self._wait = wait  # time spent waiting out a usage limit is left out of the time-left estimate
        self._waited0 = self._waited()

    def _waited(self) -> float:
        return sum(self._wait.waited) if self._wait is not None else 0.0

    def tick(self, t: Trace) -> None:
        with self._lock:
            self.n += 1
            if t.outcome.get("unavailable") or t.outcome.get("scorer_error"):
                self.unscored += 1
            elif t.error or t.passed is False:
                self.failed += 1
            now = time.monotonic()
            if now - self._last >= self.every and self.n < self.total:
                self._last = now
                self._print(now)

    def done(self) -> None:
        with self._lock:
            if time.monotonic() - self.started >= self.every:  # only after an evaluation long enough to show
                self._print(time.monotonic(), final=True)

    def _print(self, now: float, final: bool = False) -> None:
        line = f"[fiden] {self.label} {self.n}/{self.total} runs, {self.failed} failed"
        if self.unscored:
            line += f", {self.unscored} unscored"
        waited = self._waited() - self._waited0
        if not final and self.n:
            left = max(0.0, now - self.started - waited) / self.n * (self.total - self.n)
            line += f", ~{left / 60:.0f} min left" if left >= 90 else f", ~{left:.0f} s left"
        elif final:
            line += f" in {(now - self.started) / 60:.1f} min"
            if waited:
                line += f" ({waited / 60:.0f} min of it waiting for a usage limit)"
        print(line, file=self.stream, flush=True)


def _not_run(case: Case, detail: str, resets_at: float | None = None) -> dict:
    """Could not be run (budget, quota, outage): not the agent's failure. `resets_at`: when the
    limit that stopped it lifts, if known."""
    return {
        "score": None,
        "passed": None,
        "detail": detail[:500],
        "expected": case.expected,
        "unavailable": True,
        **({"resets_at": resets_at} if resets_at is not None else {}),
    }


def run_case(
    target: Callable[..., Any],
    case: Case,
    scorer: Scorer,
    config: dict | None = None,
    trial: int = 0,
    cassette: Cassette | None = None,
    name: str = "run",
    replay: set[str] | None = None,
    scorer_retries: int = 1,
) -> Trace:
    meta = {"config": encode(config or {}), "trial": trial, "case_tags": case.tags}
    output, crashed = None, None
    t0 = time.monotonic()
    with trace(name, case.inputs, case_id=case.id, meta=meta, cassette=cassette, replay_names=replay) as t:
        try:
            output = target(**case.inputs)
            set_output(t, output)
        except Exception as exc:  # a crash is a failed case, not a failed evaluation
            crashed = f"{type(exc).__name__}: {exc}"
            if (cause := unavailable_cause(exc)) is not None:
                t.error = crashed
                t.outcome = _not_run(case, f"not run: {cause}", getattr(cause, "resets_at", None))
                return t
    if (swallowed := last_raised_since(t0)) is not None:
        # a model or budget ran out during the run and the agent carried on without it: whatever it
        # returned says nothing about the agent, so the case is unscored, not failed
        t.error = crashed
        t.outcome = _not_run(case, f"not run: unavailable during the run ({swallowed[0]})", swallowed[1])
        return t
    t.error = crashed
    if crashed:
        score = Score(0.0, False, f"crashed: {crashed}")
    else:
        score, error = None, None
        for _ in range(1 + scorer_retries):  # scorers that call a judge model fail transiently
            try:
                score = as_score(scorer(case, output, t))
                break
            except Exception as exc:
                error = f"{type(exc).__name__}: {exc}"
                if (cause := unavailable_cause(exc)) is not None and cause.resets_at is not None:
                    # the judge hit a usage limit that lifts: rerun it then, like the agent's own
                    t.outcome = _not_run(case, f"not run: the scorer stopped: {cause}", cause.resets_at)
                    return t
        if score is None:
            # The measurement failed, not the target: record it as unscored so it is left out of the
            # statistics instead of being counted as a failure of the system under test.
            t.outcome = {
                "score": None,
                "passed": None,
                "detail": f"unscored: {error}"[:500],
                "expected": case.expected,
                "scorer_error": True,
            }
            return t
    t.outcome = {
        "score": score.value,
        "passed": score.passed,
        "detail": score.detail,
        "expected": case.expected,
        **({"labels": score.labels} if score.labels else {}),
    }
    return t


def scorer_version(scorer: Scorer) -> str | None:
    """A short hash of the scorer's code and data (as the gate's fingerprint reads them), stamped on
    each outcome as `outcome["scorer"]`."""
    from fiden.evals.gate import fingerprint

    try:
        return fingerprint([], scorer)[:12]
    except Exception:  # noqa: BLE001 - a tag, never a reason to fail an evaluation
        return None


def _deferred(case: Case, trial: int, config: dict | None, name: str, reason: tuple[float, str]) -> Trace:
    """A run not started because a usage limit is known to be reached: it would only hit it."""
    now = time.time()
    meta = {"config": encode(config or {}), "trial": trial, "case_tags": case.tags}
    t = Trace(new_id(), name, encode(case.inputs), case_id=case.id, meta=meta, start=now, end=now)
    t.outcome = _not_run(case, reason[1], reason[0])
    return t


def evaluate(
    build: Callable[[dict], Callable[..., Any]],
    config: dict,
    cases: list[Case],
    scorer: Scorer,
    trials: int = 1,
    workers: int = 1,
    cassettes: dict[str, Cassette] | Callable[[Case], Cassette | None] | None = None,
    store: TraceStore | None = None,
    name: str = "run",
    on_trace: Callable[[Trace], None] | None = None,
    replay: set[str] | None = None,
    wait: UsageWait | None = None,
) -> RunResult:
    """`cassettes` maps case id -> recording (or builds one per case) so runs replay recorded tool calls.
    Use `workers` > 1 only if the target is thread-safe.

    With `wait`, a usage limit that says when it resets (within `wait.max_wait`) pauses the
    evaluation: runs not yet started are held back, and after the reset every run the limit left
    unscored is run again, same case and trial, replacing the unscored one. `store` and `on_trace`
    see each run once, in its final form."""
    target = build(config)
    jobs = [(c, k) for c in cases for k in range(trials)]
    version = scorer_version(scorer)
    lock = threading.Lock()
    held: dict[int, Trace] = {}  # job -> unscored by a limit that will be waited out; emitted at the end
    limit: list[tuple[float, str]] = []  # (reset time, detail) of the limit hit in this round, if any
    too_far: dict[int, float] = {}  # job -> a reset too far off to wait for

    def emit(t: Trace) -> None:
        if store is not None:
            store.save(t)
        if on_trace is not None:
            on_trace(t)

    def one(i: int) -> Trace:
        case, k = jobs[i]
        if limit:  # a known usage limit is reached: starting more runs would only hit it
            t = _deferred(case, k, config, name, limit[0])
        else:
            cas = cassettes(case) if callable(cassettes) else (cassettes or {}).get(case.id)
            if isinstance(cas, Cassette):
                cas = cas.copy()  # each run consumes its own recordings
            t = run_case(target, case, scorer, config, k, cas, name, replay)
            if version and t.outcome.get("passed") is not None and not t.error:
                t.outcome["scorer"] = version  # which scorer gave this score: stale scores show
        if wait is not None and t.outcome.get("resets_at") is not None:
            with lock:
                if wait.until(t.outcome) is None:  # resets past max_wait: unscored, as without waiting
                    too_far[i] = float(t.outcome["resets_at"])
                else:
                    held[i] = t
                    if not limit:
                        limit.append((float(t.outcome["resets_at"]), str(t.outcome.get("detail", ""))))
                    return t
        emit(t)
        return t

    def run(indices: list[int]) -> list[Trace]:
        if workers > 1 and len(indices) > 1:
            with ThreadPoolExecutor(workers) as pool:
                return list(pool.map(one, indices))
        return [one(i) for i in indices]

    start = time.time()
    traces = run(list(range(len(jobs))))
    idle = 0
    while held and wait is not None:
        resets = max(float(t.outcome["resets_at"]) for t in held.values())
        until = wait.until({"unavailable": True, "resets_at": resets})
        if until is None:
            too_far.update({i: float(t.outcome["resets_at"]) for i, t in held.items()})
            break
        if idle >= wait.max_idle:
            wait.stuck(idle, len(held))
            break
        redo = sorted(held)
        wait.pause(until, len(redo))
        wait.resumed(len(redo))
        held.clear()
        limit.clear()
        for i, t in zip(redo, run(redo), strict=True):
            traces[i] = t
        idle = idle + 1 if len(held) == len(redo) else 0
    for i in sorted(held):  # not rerun after all: they stay unscored, emitted once
        emit(traces[i])
    if too_far and wait is not None:
        wait.too_far(max(too_far.values()), len(too_far))
    result = RunResult(dict(config), traces)
    for t in traces:
        t.meta.setdefault("eval_started", start)
    return result
