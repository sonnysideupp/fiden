"""Run a target (the agent, or one component of it) over cases, recording a scored trace per run.

A target is any callable taking the case inputs as keyword arguments. Configs are applied by a
`build(config) -> target` factory, so a candidate fix is just a different config dict: the optimizer
never edits source files, cases or scorers."""

from __future__ import annotations

import math
import sys
import threading
import time
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any

from fiden import attribution, concurrency
from fiden.attribution import ErrorRules
from fiden.errors import last_raised_since, unavailable_cause
from fiden.evals import exclusion
from fiden.evals.cases import Case
from fiden.evals.scoring import Score, Scorer, as_score
from fiden.limits import UsageWait
from fiden.text import clip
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
    # how the runs were made (not saved with them): wall and busy seconds, peak runs in flight; see
    # `evaluate`. Empty for runs read from the cache.
    stats: dict = field(default_factory=dict, compare=False, repr=False)

    def scores(self) -> dict[str, float]:
        """Mean score per case over scored trials (runs not made, unscored or excluded are left out:
        `fiden.evals.exclusion`; the gate decides what a case missing them means)."""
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
        """Runs with a score to count: not those that could not run or be scored, nor those a typed
        infra cause spoiled (`fiden.evals.exclusion`: a provider's rate limit, a replay miss)."""
        return [t for t in self.traces if exclusion.has_score(t)]

    @property
    def unavailable(self) -> int:
        """Runs that could not happen (model budget or quota exhausted, provider down)."""
        return sum(bool(t.outcome.get("unavailable")) for t in self.traces)

    @property
    def infra(self) -> int:
        """Runs a typed infra cause excluded (`fiden.evals.exclusion`)."""
        return sum(exclusion.cause(t) is not None for t in self.traces)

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
    is moving and a quick one stays quiet.

    Time left: once `workers` runs (the runs in flight at once) are made, from the pace so far
    (seconds per run made, waits for a usage limit left out). Before that the pace says little (the
    first of `workers` runs started together finishes after one run's time, not after 1/`workers` of
    it), so the estimate is the runs' mean duration times the waves of `workers` runs still to make."""

    def __init__(
        self,
        label: str,
        total: int,
        every: float = 15.0,
        stream=None,
        wait: UsageWait | None = None,
        workers: int = 1,
    ):
        self.label, self.total, self.every = label, total, every
        self.workers = max(1, workers or 1)
        self.stream = stream if stream is not None else sys.stderr
        self.n = self.failed = self.unscored = self.reused = self.finished_runs = 0
        self._run_s = 0.0  # the made runs' durations, summed
        self.why_unscored = ""  # the latest unscored run's reason, so a run of them is not a mystery
        self.started = self._last = time.monotonic()
        self._lock = threading.Lock()
        self._wait = wait  # time spent waiting out a usage limit is left out of the time-left estimate
        self._waited0 = self._waited()

    def _waited(self) -> float:
        return sum(self._wait.waited) if self._wait is not None else 0.0

    def ran(self) -> None:
        """A run finished and is waiting for, or being given, its score."""
        with self._lock:
            self.finished_runs += 1

    def skip(self, n: int) -> None:
        """`n` runs of this evaluation came from the result cache."""
        with self._lock:
            self.n += n
            self.reused += n
            self.finished_runs += n

    def tick(self, t: Trace) -> None:
        with self._lock:
            self.n += 1
            self._run_s += max(0.0, t.duration_s or 0.0)
            if not exclusion.has_score(t):
                self.unscored += 1
                self.why_unscored = unscored_reason(t)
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
            if self.why_unscored:
                line += f" (latest: {self.why_unscored})"
        if self.reused:
            line += f", {self.reused} from the cache"
        scoring = self.finished_runs - self.n
        if scoring > 0 and not final:
            line += f", {scoring} being scored"
        waited = self._waited() - self._waited0
        made = self.n - self.reused
        if not final and made > 0:
            left = self._left(now - self.started - waited, made)
            line += f", ~{left / 60:.0f} min left" if left >= 90 else f", ~{left:.0f} s left"
        elif final:
            line += f" in {(now - self.started) / 60:.1f} min"
            if waited:
                line += f" ({waited / 60:.0f} min of it waiting for a usage limit)"
        print(line, file=self.stream, flush=True)

    def _left(self, busy: float, made: int) -> float:
        """Seconds left to make the rest, from `busy` seconds that made `made` runs (see the class doc)."""
        todo = self.total - self.n
        if made >= self.workers or self._run_s <= 0:
            return max(0.0, busy) / made * todo
        return self._run_s / made * math.ceil(todo / self.workers)


def unscored_reason(t: Trace, width: int = 100) -> str:
    """Why a run has no score, on one short line: its outcome's detail, else its error."""
    o = t.outcome or {}
    why = str(o.get("detail") or t.error or "").strip().splitlines()
    return clip(why[0] if why else "", width)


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


def run_agent(
    target: Callable[..., Any],
    case: Case,
    config: dict | None = None,
    trial: int = 0,
    cassette: Cassette | None = None,
    name: str = "run",
    replay: set[str] | None = None,
) -> tuple[Trace, Any, bool]:
    """Run the target on one case: (the trace, the output, whether it still needs scoring). A run
    that could not happen (a usage limit, a budget) or that a typed infra cause spoiled
    (`fiden.evals.exclusion`) comes back with its outcome already set; so does a crash, scored at
    the bottom of the scale (`outcome["bottom"]`)."""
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
                t.outcome = _unavailable(
                    case, f"not run: {cause}", str(cause), getattr(cause, "resets_at", None)
                )
                return t, None, False
    if (swallowed := last_raised_since(t0)) is not None:
        # a model or budget ran out during the run and the agent carried on without it: whatever it
        # returned says nothing about the agent, so the case is not counted, not failed
        t.error = crashed
        t.outcome = _unavailable(case, f"not run: unavailable during the run ({swallowed[0]})", swallowed[0],
                                 swallowed[1])  # fmt: skip
        return t, None, False
    t.error = crashed
    typed = exclusion.run_cause(t)
    found = attribution.attribute(t)
    if typed is not None:
        # a provider's typed error the run did not get past, or a replay miss: the run measured the
        # infrastructure, not the agent (`fiden.evals.exclusion` says what that does to the case)
        t.outcome = _infra_not_run(case, found, typed)
        return t, None, False
    if found.infra and found.transient:  # looks transient (its message): worth a rerun, never left out
        t.meta["infra_hint"] = found.kind
    if crashed:
        t.outcome = _bottom(case, f"crashed: {crashed}")
        return t, None, False
    return t, output, True


def _unavailable(case: Case, detail: str, message: str, resets_at: float | None) -> dict:
    """Not run because a budget, a quota or a provider was unavailable (`fiden.errors.Unavailable`):
    unscored, never excluded. A gate with an unscored test case is inconclusive whichever side it is
    on, so this cannot help a candidate; rerunning (or waiting for `resets_at`) finishes it."""
    del message
    return _not_run(case, detail, resets_at)


def _infra_not_run(case: Case, found: attribution.Attribution, cause: str) -> dict:
    """A run a typed infra cause spoiled. Transient causes are also marked unavailable, so the result
    cache never keeps them and a later command makes them again; a replay miss is kept (the same
    recording misses again)."""
    detail = found.evidence.line() if found.infra and found.evidence else cause.replace("_", " ")
    out = _not_run(case, f"not run: {detail}")
    out["infra"] = found.kind if found.infra else cause
    out["excluded"] = cause
    if cause == "replay_miss" or not (found.infra and found.transient):
        del out["unavailable"]
    return out


def _bottom(case: Case, detail: str) -> dict:
    """A failed output: scored at the bottom of the scale (0 until the scorer's scale is known)."""
    return {**_outcome(case, Score(0.0, False, detail)), "bottom": True}


def bottom_of(scorer: Scorer | None) -> float:
    """The lowest score on `scorer`'s declared scale (0 without one)."""
    from fiden.evals.scoring import scale_of

    if scorer is None:
        return 0.0
    try:
        return scale_of(scorer)[0][0]
    except (TypeError, ValueError):
        return 0.0


def _floor(t: Trace, lowest: float) -> None:
    """A failed output's score is the scale's bottom."""
    if t.outcome.get("bottom"):
        t.outcome["score"] = lowest


def _outcome(case: Case, score: Score) -> dict:
    return {
        "score": score.value,
        "passed": score.passed,
        "detail": score.detail,
        "expected": case.expected,
        **({"labels": score.labels} if score.labels else {}),
    }


def score_run(t: Trace, case: Case, output: Any, scorer: Scorer, scorer_retries: int = 1) -> Trace:
    """Score a finished run in place (`run_agent` said it needs it). A scorer that raises has failed
    the output, which scores at the bottom of the scale, unless what it raised says the scorer could
    not score at all (`fiden.errors.ScorerUnavailable`, a model of fiden's own unavailable, a
    provider's typed error): then the run is excluded (`fiden.evals.exclusion`)."""
    from fiden.errors import scorer_unavailable

    score, error, unavailable = None, None, None
    for _ in range(1 + scorer_retries):  # scorers that call a judge model fail transiently
        try:
            score = as_score(scorer(case, output, t))
            break
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
            stop = scorer_unavailable(exc)
            if stop is not None and str(stop).startswith("budget:"):
                # the judge's budget ran out: not scored, as a run a budget stopped is not run
                t.outcome = _not_run(case, f"not run: the scorer stopped: {stop}")
                return t
            if (cause := unavailable_cause(exc)) is not None and cause.resets_at is not None:
                # the judge hit a usage limit that lifts: rerun it then, like the agent's own
                t.outcome = _not_run(case, f"not run: the scorer stopped: {cause}", cause.resets_at)
                t.outcome["excluded"] = "scorer_unavailable"
                return t
            unavailable = stop is not None or exclusion.provider_exception(exc)
    if score is None and unavailable:
        # the measurement failed, not the target, and the scorer said so by type: left out
        t.outcome = {"score": None, "passed": None, "detail": f"unscored: the scorer was unavailable: {error}"[:500],
                     "expected": case.expected, "scorer_error": True, "unavailable": True,
                     "excluded": "scorer_unavailable"}  # fmt: skip
        return t
    if score is None:
        # the scorer raised on this output (a SQL or JSON scorer choking on malformed output): the
        # output failed, whichever side gave it
        t.outcome = {
            **_bottom(case, f"the scorer raised on this output: {error}"[:500]),
            "scorer_raised": True,
        }
        return t
    t.outcome = _outcome(case, score)
    return t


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
    """Run the target on one case and score the run."""
    t, output, needs_score = run_agent(target, case, config, trial, cassette, name, replay)
    return score_run(t, case, output, scorer, scorer_retries) if needs_score else t


def score_outputs(
    traces: list[Trace],
    cases: list[Case],
    scorer: Scorer,
    workers: int = 1,
    on_trace: Callable[[Trace], None] | None = None,
    errors: ErrorRules | None = None,
    trust_outcomes: bool = True,
) -> list[Trace]:
    """Score runs made without a scorer (`evaluate(..., scorer=None)`), in place, `workers` at a
    time. Each output is rebuilt from its encoding: one that cannot be (an object with no faithful
    encoding) is unscored, not guessed. `errors` are the scoring side's error rules, applied to each
    scored run as `evaluate` does.

    `trust_outcomes`: the runs come from this side (its own subprocess), so a run that came back with
    its outcome set (a crash, a run not made) keeps it. With False they come from another side, which
    must not decide its own outcomes (`fiden.certify`: the head's code made them): every outcome it
    reported is discarded and each run is judged here from what it shows. An exclusion is derived
    again from its spans (`fiden.evals.exclusion.run_cause`: one the other side made up can only
    count against it), a run with an error is a crash, and any other run is scored from its output,
    whatever it claims. A run the other side reports as not made, with an error to show (a usage limit,
    a server it needs is down), is left unscored and never cached: it can't count for that side (a gate
    with an unscored case has no verdict, and the optimizer stops rather than judge a candidate on part
    of its runs), and scoring it as a crash would grade the infrastructure and keep that grade."""
    from fiden.tracing.codec import OpaqueValue, decode

    by_id = {c.id: c for c in cases}
    version = scorer_version(scorer)
    rules = errors or attribution.DEFAULT
    lowest = bottom_of(scorer)

    def judge(t: Trace, case: Case) -> None:
        try:
            output = decode(t.output)
        except (OpaqueValue, ImportError, AttributeError, TypeError) as exc:
            if not trust_outcomes:  # an output the scoring side can't read counts against its side
                t.outcome = _bottom(case, f"the output could not be passed to the scorer ({exc})"[:500])
                return
            t.outcome = {"score": None, "passed": None, "expected": case.expected, "scorer_error": True,
                         "detail": f"unscored: the output could not be passed to the scorer ({exc})"[:500]}  # fmt: skip
            return
        score_run(t, case, output, scorer)
        t.output = encode(output)  # stored as any run's output is
        if version and t.outcome.get("passed") is not None and not t.error:
            t.outcome["scorer"] = version

    def one(t: Trace) -> Trace:
        needs = t.meta.pop("needs_score", None)
        if not trust_outcomes:
            case = by_id.get(t.case_id or "")
            if case is None:
                raise ValueError(f"a run of case {t.case_id!r}, which is not one of the cases being scored")
            t.meta.pop("infra_hint", None)
            typed = exclusion.run_cause(t)
            if typed is not None:
                t.outcome = _infra_not_run(case, attribution.attribute(t), typed)
            elif t.error and (t.outcome or {}).get("unavailable"):
                detail = str(t.outcome.get("detail") or f"not run: {t.error}")
                t.outcome = _unavailable(case, detail[:500], t.error, None)
            elif t.error:
                t.outcome = _bottom(case, f"crashed: {t.error}"[:500])
            else:
                judge(t, case)
            _floor(t, lowest)
            _attribute(t, rules)
        elif needs:
            judge(t, by_id[t.case_id])
            _floor(t, lowest)
            _attribute(t, rules)
        if on_trace is not None:
            on_trace(t)
        return t

    if max(1, workers) == 1 or len(traces) <= 1:
        return [one(t) for t in traces]
    with ThreadPoolExecutor(max(1, workers), thread_name_prefix="fiden-score") as pool:
        return list(pool.map(one, traces))


def scorer_version(scorer: Scorer) -> str | None:
    """A short hash of the scorer's code and data (as the gate's fingerprint reads them), stamped on
    each outcome as `outcome["scorer"]`."""
    from fiden.evals.gate import fingerprint

    try:
        return fingerprint([], scorer)[:12]
    except Exception:  # noqa: BLE001 - a tag, never a reason to fail an evaluation
        return None


def _attribute(t: Trace, rules: ErrorRules) -> None:
    """Keep the run's error class in its outcome; with `rules.fail_ungrounded`, fail a judged pass
    whose answer reports a tool failure (the judge's own verdict stays in `outcome["judged"]`)."""
    found = attribution.attribute(t, rules)
    if rules.fail_ungrounded and found.cls == "quality" and found.kind == "ungrounded_pass" and t.passed:
        t.outcome["judged"] = {"score": t.outcome.get("score"), "passed": True}
        t.outcome.update(score=0.0, passed=False,
                         detail=f"ungrounded pass: the answer reports a tool failure ({found.evidence.line() if found.evidence else ''})"[:500])  # fmt: skip
    if found.cls is not None or found.findings:
        t.outcome["attribution"] = found.to_dict()


def _deferred(case: Case, trial: int, config: dict | None, name: str, reason: tuple[float, str]) -> Trace:
    """A run not started because a usage limit is known to be reached: it would only hit it."""
    now = time.time()
    meta = {"config": encode(config or {}), "trial": trial, "case_tags": case.tags}
    t = Trace(new_id(), name, encode(case.inputs), case_id=case.id, meta=meta, start=now, end=now)
    t.outcome = _not_run(case, reason[1], reason[0])  # unscored, as the run it stands for (`_unavailable`)
    return t


def evaluate(
    build: Callable[[dict], Callable[..., Any]],
    config: dict,
    cases: list[Case],
    scorer: Scorer | None,
    trials: int = 1,
    workers: int = 1,
    cassettes: dict[str, Cassette] | Callable[[Case], Cassette | None] | None = None,
    store: TraceStore | None = None,
    name: str = "run",
    on_trace: Callable[[Trace], None] | None = None,
    replay: set[str] | None = None,
    wait: UsageWait | None = None,
    jobs: list[tuple[Case, int]] | None = None,
    score_workers: int | None = None,
    on_ran: Callable[[], None] | None = None,
    errors: ErrorRules | None = None,
) -> RunResult:
    """Run `config` on every case `trials` times (or on exactly `jobs`, (case, trial) pairs) and score
    each run. `cassettes` maps case id -> recording (or builds one per case) so runs replay recorded
    tool calls. With `scorer` None the runs are not scored: a run that needs a score comes back with
    its whole output (`encode` with no string cut) and `meta["needs_score"]`, for `score_outputs` to
    score elsewhere (certify scores both sides with the base side's scorer).

    Concurrency: `workers` agent runs at a time (use more than 1 only if the target is thread-safe)
    and `score_workers` scorer calls at a time (default: `workers`). With more than one of either,
    running and scoring overlap as a pipeline: a run that finishes is handed to the scorers and its
    worker starts the next run at once, so a slow judge never holds up the agent runs. With one of
    each, everything runs in the calling thread, as a target that is not thread-safe needs. Model
    calls are further limited per provider (`fiden.llm.provider_limit`). `on_ran` is called as each
    run finishes, before it is scored (progress lines show both).

    With `wait`, a usage limit that says when it resets (within `wait.max_wait`) pauses the
    evaluation: runs not yet started are held back, and after the reset every run the limit left
    unscored is run again, same case and trial, replacing the unscored one. `store` and `on_trace`
    see each run once, in its final form.

    The result's `stats` say how it went: `wall_s`, `agent_s` and `score_s` (seconds spent running and
    scoring, summed over workers: busy / wall is the concurrency achieved), `peak_runs` and
    `peak_scoring` (the most at once), and `runs`.

    `errors` (`fiden.attribution.ErrorRules`): a run an infra error spoiled is left unscored, and
    when the cause is transient (a rate limit, an overload, the network) it is run again, up to
    `errors.retries` times, waiting `errors.backoff` seconds (doubling) first; the reruns are listed
    in the final run's `meta["infra_retries"]`. Each scored run's error class is kept in
    `outcome["attribution"]`, and with `errors.fail_ungrounded` a judged pass that masks a tool error
    is scored as a failure."""
    rules = errors or attribution.DEFAULT
    target = build(config)
    jobs = list(jobs) if jobs is not None else [(c, k) for c in cases for k in range(trials)]
    workers = max(1, workers or 1)
    score_workers = workers if score_workers is None else max(1, score_workers)
    version = scorer_version(scorer) if scorer is not None else None
    lowest = bottom_of(scorer)
    lock = threading.Lock()
    held: dict[int, Trace] = {}  # job -> unscored by a limit that will be waited out; emitted at the end
    limit: list[tuple[float, str]] = []  # (reset time, detail) of the limit hit in this round, if any
    too_far: dict[int, float] = {}  # job -> a reset too far off to wait for
    stats = {"agent_s": 0.0, "score_s": 0.0, "peak_runs": 0, "peak_scoring": 0}
    active = {"runs": 0, "scoring": 0}

    cancelled = threading.Event()  # set on Ctrl-C (or any error): nothing more starts or is stored

    def emit(t: Trace) -> None:
        if cancelled.is_set():  # a run that finished after the interrupt: not stored, not reported
            return
        if store is not None:
            store.save(t)
        if on_trace is not None:
            on_trace(t)

    def busy(kind: str, delta: int, seconds: float = 0.0) -> None:
        with lock:
            active[kind] += delta
            stats[f"peak_{kind}"] = max(stats[f"peak_{kind}"], active[kind])
            stats["agent_s" if kind == "runs" else "score_s"] += seconds

    def run_one(i: int) -> tuple[Trace, Any, bool]:
        case, k = jobs[i]
        if limit:  # a known usage limit is reached: starting more runs would only hit it
            return _deferred(case, k, config, name, limit[0]), None, False
        cas = cassettes(case) if callable(cassettes) else (cassettes or {}).get(case.id)
        retried: list[dict] = []
        while True:
            run_cas = cas.copy() if isinstance(cas, Cassette) else cas  # each run consumes its own recordings
            busy("runs", 1)
            t0 = time.monotonic()
            try:
                out = run_agent(target, case, config, k, run_cas, name, replay)
            finally:
                busy("runs", -1, time.monotonic() - t0)
            t = out[0]
            kind = t.outcome.get("infra") or t.meta.get("infra_hint")
            if (
                kind not in attribution.TRANSIENT
                or t.outcome.get("resets_at") is not None
                or len(retried) >= rules.retries
                or limit
            ):
                break
            retried.append({"kind": kind, "detail": str(t.outcome.get("detail", ""))[:200]})
            concurrency.backoff_sleep(rules.backoff * 2 ** (len(retried) - 1))
        if retried:
            out[0].meta["infra_retries"] = retried
        if on_ran is not None:
            on_ran()
        return out

    def finish(i: int, t: Trace, output: Any, needs_score: bool) -> Trace:
        case, _ = jobs[i]
        if needs_score and scorer is None:  # scored elsewhere: keep the output whole for it
            t.output = encode(output, max_str=None)
            t.meta["needs_score"] = True
        elif needs_score:
            busy("scoring", 1)
            t0 = time.monotonic()
            try:
                score_run(t, case, output, scorer)
            finally:
                busy("scoring", -1, time.monotonic() - t0)
            if version and t.outcome.get("passed") is not None and not t.error:
                t.outcome["scorer"] = version  # which scorer gave this score: stale scores show
        if scorer is not None:
            _floor(t, lowest)
        if not t.meta.get("needs_score"):  # (a run scored elsewhere is attributed once scored)
            _attribute(t, rules)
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
        if (workers == 1 and score_workers == 1) or len(indices) <= 1:
            return [finish(i, *run_one(i)) for i in indices]
        scoring = ThreadPoolExecutor(score_workers, thread_name_prefix="fiden-score")
        running = ThreadPoolExecutor(workers, thread_name_prefix="fiden-run")

        def stage(i: int) -> Trace | Future | None:
            if cancelled.is_set():
                return None
            t, output, needs_score = run_one(i)
            if cancelled.is_set():
                return None
            if needs_score and scorer is not None:  # to the scorers; this worker starts its next run now
                return scoring.submit(finish, i, t, output, True)
            return finish(i, t, output, needs_score)

        try:
            staged = [running.submit(stage, i) for i in indices]
            out = []
            for f in staged:
                r = f.result()
                out.append(r.result() if isinstance(r, Future) else r)
        except BaseException:
            # Ctrl-C, or a run or scorer that raised: queued runs are cancelled, not run; the few in
            # flight finish in the background, and nothing they return is stored (`emit`), so the
            # result cache holds only runs made and scored before the interrupt.
            cancelled.set()
            running.shutdown(wait=False, cancel_futures=True)
            scoring.shutdown(wait=False, cancel_futures=True)
            raise
        running.shutdown()
        scoring.shutdown()
        return out

    start = time.time()
    t_start = time.monotonic()
    waited0 = sum(wait.waited) if wait is not None else 0.0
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
    waited = (sum(wait.waited) - waited0) if wait is not None else 0.0
    result.stats = {**stats, "wall_s": time.monotonic() - t_start, "runs": len(traces), "waited_s": waited}
    for t in traces:
        t.meta.setdefault("eval_started", start)
    return result
