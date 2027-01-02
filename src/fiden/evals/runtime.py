"""Running suites for a project: the result cache, timing, the run budget's accounting, and the record
of every look at the test split.

`EvalRuntime.run_suite` is the one place agent runs are made or read from the cache, so it is where a
look at a test set is recorded (`fiden.evals.evidence`), whichever command made the runs: a gate, an
eval on the test split, an optimizer's gate. A look is a non-base config's runs on the test cases
(or on a guard suite that is itself a test set, `Suite.ledger`) that bring fresh evidence: runs made
now, or runs no earlier look counted. Re-reading runs an earlier look counted is no new look, and
runs that never happened or that an infra error spoiled (`fiden.attribution`) are no evidence at
all. Inside `looking(...)` every run_suite call counts toward one look per test set (a gate's
batches); `continues` extends an earlier look instead.

`scorers` pins what scores the runs: the project whose scorers score them, instead of the runs' own.
Certify (`fiden gate --base/--head`) runs the head's agent and scores its outputs with the base
side's scorer, so a change cannot loosen what judges it. When the project runs elsewhere
(`Project.runner`, a checkout in a subprocess), its runs come back unscored and are scored by the
scoring project's runner, in that project's own checkout, or here when it has none.

Who is a candidate is `fiden.evals.identity.Candidate`: a config other than the base config, or any
code version other than the reference's (`base_code`), so a prompt edited in the source and evaluated
on the test split is a look too.

`fiden.optimize.Optimizer` is an EvalRuntime with a search on top; the gate (`fiden.actions.run_gate`)
takes one."""

from __future__ import annotations

import contextlib
import dataclasses
import sqlite3
import threading
import time
from collections.abc import Callable, Iterator
from concurrent.futures import Future, ThreadPoolExecutor

from fiden import concurrency
from fiden.evals.cases import Case
from fiden.evals.evidence import EvidenceStore
from fiden.evals.identity import Candidate
from fiden.evals.runner import Progress, RunResult, evaluate, score_outputs
from fiden.evals.timing import Timing
from fiden.limits import UsageWait
from fiden.optimize.cache import ResultCache
from fiden.project import Project, Suite
from fiden.tracing.span import Trace


def config_text(config: dict) -> str:
    from fiden.provenance import config_json

    return config_json(config)


@dataclasses.dataclass(frozen=True)
class Arm:
    """One arm of an interleaved schedule (`EvalRuntime.run_schedule`): `config` on `suite`, run in
    `runtime` (default: the runtime making the schedule). An arm with its own runtime runs its
    project there: a code change's head arm runs in the head's checkout (`fiden.certify`), its runs
    cached, scored and recorded as that runtime does (scored by the base side's scorer)."""

    suite: Suite
    config: dict
    runtime: EvalRuntime | None = None


def _job(t: Trace) -> tuple[str, int]:
    return (t.case_id or "", int(t.meta.get("trial", 0) or 0))


def _refuse_placeholders(cases) -> None:
    """A sealed project's test split, outside the sealed gate's process, is placeholders
    (`fiden.sealed.is_stub`): nothing runs on them."""
    if any(c.meta.get("sealed") and not c.inputs for c in cases):
        from fiden.sealed import SealedError

        raise SealedError("fiden: the test split of this project is sealed (fiden seal): its cases are not in "
                          "this process and nothing here can run on them. `fiden gate` judges a candidate on "
                          "them, in the sealed gate's own process")  # fmt: skip


class EvalRuntime:
    def __init__(
        self,
        project: Project,
        *,
        cache: bool = True,
        max_runs: int | None = None,
        progress: bool = False,
        usage_wait: UsageWait | None = None,
        score_workers: int | None = None,
        on_trace: Callable[[Trace], None] | None = None,
        race_chunk: int | None = None,  # case groups per look; default max(4, workers)
        scorers: Project | None = None,  # whose scorers score the runs (default: the project's own)
        # the code version the reference ran on: the base config on it is no candidate, any other config
        # or code version is (fiden.evals.identity). Default: the project's own code (a gate's base side)
        base_code: str | None = None,
    ):
        self.project = project
        # each command takes its own snapshot of the project's code: files edited since the last
        # command (in a long-running process: a notebook, the MCP server) are seen
        project.__dict__.pop("_code_digest", None)
        self.race_chunk = race_chunk or max(4, project.workers)
        self.cache = ResultCache(project.workdir) if cache else None
        self._keying = self.cache or ResultCache(project.workdir)  # run keys, for looks, with no cache
        self.store = EvidenceStore(project.workdir)
        self._save_manifest()
        self._named: dict[tuple[str, str], str] = {}  # (code then, code now) -> the files that moved
        self.on_trace = on_trace
        self.evaluations = 0  # target runs actually executed (cache hits excluded)
        self.reused = 0  # runs read from the result cache: charged to max_runs like fresh ones
        self._charged_keys: set[str] = set()  # cache entries already charged
        self.judged = 0  # scorer calls that ran (cache_verdicts scorers only)
        self.verdict_hits = 0  # verdicts reused from the verdict cache
        self.max_runs = max_runs
        self.progress = progress
        self.usage_wait = usage_wait
        self.score_workers = score_workers
        self.by_proposer: dict[str, dict[str, int]] = {}  # origin -> phase -> agent runs charged
        self.cached_by_proposer: dict[str, int] = {}  # origin -> runs of those reused from the cache
        self._charge: tuple[str, str] = ("base", "base")
        self.timing = Timing()  # wall time, runs made and reused, judge calls, concurrency: per phase
        self.scorers = scorers
        self.base_code = base_code
        self.looks: list[dict] = []  # the looks this runtime's runs counted toward, in order
        self._session: dict[str, int] | None = None  # inside looking(): test set -> its look
        self._extra: list[tuple[str, frozenset[str]]] = []  # inside looking(): its own test sets
        self._source = "eval"
        self._test: tuple[str, frozenset[str]] | None = None
        self._count = threading.Lock()  # run counts, when runs are made from several threads (run_schedule)

    # -- looks ----------------------------------------------------------------------------------
    @contextlib.contextmanager
    def looking(
        self, source: str, continues: dict[str, int] | None = None, tests: dict[str, list[Case]] | None = None
    ) -> Iterator[dict[str, int]]:
        """Every run_suite call inside counts toward one look per test set, recorded as `source`;
        `continues` (test-set fingerprint -> look id) extends earlier looks instead of opening new
        ones. `tests` (fingerprint -> cases) are test sets of their own the runs inside may look at
        (a test-set version, `fiden.evals.testsets`), besides the project's test split. Yields the
        looks (fingerprint -> id) as they are recorded."""
        outer = (self._session, self._source, self._extra)
        self._session, self._source = dict(continues or {}), source
        self._extra = [(fp, frozenset(c.id for c in cs)) for fp, cs in (tests or {}).items()]
        try:
            yield self._session
        finally:
            self._session, self._source, self._extra = outer

    def test_set(self, suite: Suite) -> tuple[str, frozenset[str]] | None:
        """(fingerprint, case ids) of the project's test set `suite`'s runs would look at, or None."""
        if suite.ledger:
            return suite.ledger, frozenset(c.id for c in suite.cases)
        if suite.name != "primary":
            return None
        if self._test is None:
            from fiden.evals.gate import project_fingerprint

            test = self.project.splits().test
            self._test = (project_fingerprint(self.project, test), frozenset(c.id for c in test))
        return self._test

    def test_sets(self, suite: Suite) -> list[tuple[str, frozenset[str]]]:
        """Every test set `suite`'s runs would look at: the project's, and on the primary suite each
        test set the current look session names."""
        own = self.test_set(suite)
        extra = self._extra if suite.name == "primary" and not suite.ledger else []
        out: dict[str, frozenset[str]] = {}
        for t in [own, *extra]:
            if t is not None:
                out.setdefault(t[0], t[1])
        return list(out.items())

    def candidate(self, config: dict) -> Candidate:
        """`config` on this runtime's project as a candidate (`fiden.evals.identity`): against the base
        config on the reference code (`base_code`, default the project's own)."""
        base_code = self.project.code() if self.base_code is None else self.base_code
        base_config = (self.scorers or self.project).base_config
        return Candidate(config, self.project.code(), base_config, base_code)

    def _is_candidate(self, config: dict) -> bool:
        return not self.candidate(config).is_reference

    def _record_look(self, suite: Suite, config: dict, keys: dict, seen: set, fresh: list[Trace]) -> None:
        if not self._is_candidate(config):
            return
        for fp, ids in self.test_sets(suite):
            run_keys = [k for job, k in keys.items() if job[0] in ids and job in seen]
            made = sum(t.case_id in ids for t in fresh)
            if not run_keys and not made:
                continue
            prior = self._session.get(fp) if self._session is not None else None
            look = self.store.record_look(
                fp, self.candidate(config).id, run_keys, fresh=made, source=self._source,
                look=prior, detail={"config": config, "code": self.project.code(), "suite": suite.name,
                                    "made": made, "read": len(run_keys) - made},
            )  # fmt: skip
            if look is None:
                continue
            if self._session is not None:
                self._session[fp] = look
            self.looks.append({"fingerprint": fp, "look": look, "new": prior is None, "made": made,
                               "runs": len(run_keys)})  # fmt: skip

    def count_fresh(self, suite: Suite, config: dict, traces: list[Trace]) -> None:
        """Runs made outside run_suite (re-runs of failures, never cached) are fresh evidence too."""
        self._record_look(suite, config, {}, set(), [t for t in traces if _evidence(t)])

    # -- evaluation -------------------------------------------------------------------------------
    def scoring_suite(self, suite: Suite) -> Suite:
        """`suite` with the scorer that scores its runs here: the pinned one, when `scorers` is set."""
        if self.scorers is None or self.scorers is self.project:
            return suite
        if suite.name == "primary":
            return dataclasses.replace(suite, scorer=self.scorers.scorer)
        for g in self.scorers.guards:
            if g.name == suite.name:
                return dataclasses.replace(suite, scorer=g.scorer)
        raise ValueError(f"the scoring side has no guard suite {suite.name!r}")

    def run_suite(
        self,
        suite: Suite,
        config: dict,
        cases: list[Case] | None = None,
        name: str | None = None,
        progress: Progress | None = None,
    ) -> RunResult:
        """`config` on `cases` (default: the suite's), every trial: runs the result cache has are reused
        (and charged to `max_runs` once), the rest are made and cached as each finishes. Runs that
        never happened (budget, outage) or were never scored are made again. A candidate's runs on
        test cases are recorded as a look (see the module doc)."""
        cases = suite.cases if cases is None else cases
        _refuse_placeholders(cases)
        trials = suite.trials or self.project.trials
        jobs = [(c, k) for c in cases for k in range(trials)]
        scoring = self.scoring_suite(suite)
        hits, keys = {}, {}
        store = self.cache is not None and self.cache.cacheable(config)  # unseen weights: never cached
        if store and jobs:
            hits, keys = self.cache.lookup(self.project, scoring, config, cases, trials)
        elif jobs and any(c.id in ids for _, ids in self.test_sets(suite) for c in cases):
            keys = self._keying.keys(self.project, scoring, config, cases, trials)
        todo = [(c, k) for c, k in jobs if (c.id, k) not in hits]
        if store and todo:  # made before with another scorer only: score the stored output again
            hits.update(self._rescore(scoring, keys, todo))
            todo = [(c, k) for c, k in jobs if (c.id, k) not in hits]
        self._reuse([keys[j] for j in hits])
        if store and todo:  # runs made before, but with something else: say what moved
            self._stale([keys[(c.id, k)] for c, k in todo])
        made = RunResult(config)
        if todo:
            self.project.keep_splits()  # the cases runs are made on keep their split, --no-cache or not
            made = self._evaluate(suite, config, cases, name or suite.name, jobs=todo, keys=keys,
                                  progress=progress, store=store)  # fmt: skip
        if progress is not None and hits:
            progress.skip(len(hits))
        by_job = dict(hits)
        by_job.update({_job(t): t for t in made.traces})
        result = RunResult(config, [by_job[(c.id, k)] for c, k in jobs if (c.id, k) in by_job])
        result.stats = made.stats
        self.timing.add(made.traces, len(hits), made.stats)
        fresh = [t for t in made.traces if _evidence(t)]
        seen = {j for j, t in hits.items() if _evidence(t)} | {_job(t) for t in fresh}
        self._record_look(suite, config, keys, seen, fresh)
        self._observe(result)
        return result

    def run_schedule(
        self,
        arms: dict[str, Arm],
        jobs: list[tuple[str, Case, int]],
        *,
        name: str = "gate",
        progress: Progress | None = None,
        retries: int = 4,
        backoff: float = 2.0,
    ) -> tuple[dict[str, RunResult], dict]:
        """Make `jobs`, (arm, case, trial) triples, in exactly this order through one pool of this
        project's workers, whichever arm (name -> `Arm`) each belongs to: the interleaved schedule of
        `fiden.evals.design`. Each arm's runs are made, cached, charged, timed and recorded in its own
        runtime (`Arm.runtime`, default this one), so a code change's two sides keep one schedule run
        for run; a runner that can stay up (`fiden.certify.WorktreeRunner.serving`) stays up for it.
        Runs the result cache has are reused, as in `run_suite`, and each run is cached as it
        finishes; each arm's runs on test cases are recorded as its look.

        Rate limits: a run that a rate limit or an overload left unscored halves the runs in flight
        (`fiden.concurrency.AdaptiveLimit`: it grows back by one after as many successes as the
        limit) and is made again after `backoff` seconds (doubling), up to `retries` times; a run
        still spoiled after that stays unscored, never a failure. (Each run also gets the error rules'
        own in-place retries first.) Returns (arm -> its runs in job order, what the pool did)."""
        _refuse_placeholders([c for _, c, _ in jobs])
        from fiden.concurrency import AdaptiveLimit

        workers = max(1, self.project.workers or 1)
        limit = AdaptiveLimit("runs", workers)
        side: dict[str, dict] = {}
        for arm, spec in arms.items():
            rt, suite, config = spec.runtime or self, spec.suite, spec.config
            mine = [(c, k) for a, c, k in jobs if a == arm]
            scoring = rt.scoring_suite(suite)
            store = rt.cache is not None and rt.cache.cacheable(config)
            keying = rt.cache if store else rt._keying
            keys = keying.job_keys(rt.project, scoring, config, mine) if mine else {}
            hits: dict = {}
            if store and keys:
                found = rt.cache.get_many(list(keys.values()))
                hits = {j: found[k] for j, k in keys.items() if k in found}
            todo = [(c, k) for c, k in mine if (c.id, k) not in hits]
            if store and todo:  # made before with another scorer only: score the stored output again
                hits.update(rt._rescore(scoring, keys, todo))
                todo = [(c, k) for c, k in mine if (c.id, k) not in hits]
            rt._reuse([keys[j] for j in hits])
            if store and todo:
                rt._stale([keys[(c.id, k)] for c, k in todo])
            side[arm] = {"rt": rt, "suite": suite, "config": config, "keys": keys, "hits": hits, "store": store,
                         "made": {}, "stats": [], "build": _once(suite.build or rt.project.build)}  # fmt: skip
        todo = [(a, c, k) for a, c, k in jobs if (c.id, k) not in side[a]["hits"]]
        if progress is not None:
            progress.skip(len(jobs) - len(todo))
        counts = {"throttled": 0, "gave_up": 0}
        lock = threading.Lock()

        def one(arm: str, case: Case, k: int) -> None:
            st = side[arm]
            key = {(case.id, k): st["keys"][(case.id, k)]} if st["keys"] else {}
            t = None
            for attempt in range(retries + 1):
                with limit:
                    part = st["rt"]._evaluate(st["suite"], st["config"], [case], f"{name}:{arm}", jobs=[(case, k)],
                                              keys=key, progress=_QUIET, store=st["store"], build=st["build"])  # fmt: skip
                t = part.traces[0] if part.traces else None
                if t is None or not _throttled(t):
                    limit.succeeded()
                    break
                limit.throttled()
                with lock:
                    counts["throttled"] += 1
                    if attempt == retries:
                        counts["gave_up"] += 1
                if attempt == retries:
                    break
                concurrency.backoff_sleep(backoff * 2**attempt)
            with lock:
                st["stats"].append(part.stats or {})
                if t is not None:
                    st["made"][(case.id, k)] = t
            if t is not None and progress is not None:
                progress.tick(t)

        started = time.monotonic()
        busy = {a for a, _, _ in todo}
        with contextlib.ExitStack() as up:
            for rt in {id(st["rt"]): st["rt"] for a, st in side.items() if a in busy}.values():
                rt.project.keep_splits()
                # a runner in a checkout (and the scoring side's) stays up for the schedule's runs
                for runner in {
                    id(r): r for r in (rt.project.runner, (rt.scorers or rt.project).runner)
                }.values():
                    if callable(getattr(runner, "serving", None)):
                        up.enter_context(runner.serving())
            if workers == 1 or len(todo) <= 1:
                for job in todo:
                    one(*job)
            else:
                pool = ThreadPoolExecutor(workers, thread_name_prefix="fiden-schedule")
                try:
                    futures = [pool.submit(one, *job) for job in todo]
                    for f in futures:
                        f.result()
                except BaseException:
                    pool.shutdown(wait=False, cancel_futures=True)
                    raise
                pool.shutdown()
        wall = time.monotonic() - started
        out: dict[str, RunResult] = {}
        # the arms share one pool: its wall time goes to each timing once, not once per arm (two arms
        # in runtimes that share one Timing, a gate's base and head, charge it once between them)
        charged: set[int] = set()
        for arm, st in side.items():
            rt, suite, config = st["rt"], st["suite"], st["config"]
            by_job = {**st["hits"], **st["made"]}
            mine = [(c, k) for a, c, k in jobs if a == arm]
            result = RunResult(config, [by_job[(c.id, k)] for c, k in mine if (c.id, k) in by_job])
            made = list(st["made"].values())
            stats = {"wall_s": wall if made and id(rt.timing) not in charged else 0.0, "peak_runs": limit.peak,
                     **{f: sum(x.get(f, 0.0) for x in st["stats"]) for f in ("agent_s", "score_s", "waited_s")}}  # fmt: skip
            result.stats = stats
            rt.timing.add(made, len(st["hits"]), stats)
            if made:
                charged.add(id(rt.timing))
            fresh = [t for t in made if _evidence(t)]
            seen = {j for j, t in st["hits"].items() if _evidence(t)} | {_job(t) for t in fresh}
            rt._record_look(suite, config, st["keys"], seen, fresh)
            rt._observe(result)
            out[arm] = result
        made_n = sum(len(st["made"]) for st in side.values())
        return out, {"jobs": len(jobs), "made": made_n, "reused": len(jobs) - len(todo), "workers": workers,
                     "reused_by_arm": {arm: len(st["hits"]) for arm, st in side.items()},
                     "peak": limit.peak, "limit_at_end": limit.limit, **counts}  # fmt: skip

    def _stale(self, keys: list[str]) -> None:
        """Count the runs about to be made again by why their cached runs were not reused. A runtime on
        a code change (`base_code` is another code version) does not count the reference's own runs
        of the same cases: those are the other side of the comparison, not stale runs of this one."""
        reasons = self.cache.superseded(keys)
        if self.base_code is not None and self.base_code != self.project.code():
            reasons.pop(f"code version {self.base_code}, now {self.project.code()}", None)
        self.timing.stale({self._name_files(why): n for why, n in reasons.items()})

    def _save_manifest(self) -> None:
        """Keep this code version's files, so a later command can say which of them moved."""
        if self.project.code_version is not None:
            return
        from fiden.provenance import code_manifest

        try:
            manifest = code_manifest(self.project)
            if manifest is not None:
                self.store.save_manifest(self.project.code(), manifest)
        except (sqlite3.Error, OSError):  # a read-only work dir: the runs say what moved, not which files
            pass

    def _name_files(self, why: str) -> str:
        """`code version a, now b` with the files that moved between them (`README.md changed`): when a
        stray file or a commit drops the cache, say which (`fiden.evals.timing` prints it once)."""
        import re

        m = re.match(r"code version (\S+), now (\S+?)(;|$)", why)
        if m is None:
            return why
        pair = (m.group(1), m.group(2))
        if pair not in self._named:
            self._named[pair] = ""
            try:
                old, new = self.store.manifest(pair[0]), self.store.manifest(pair[1])
            except (sqlite3.Error, OSError):
                old = new = None
            if old is not None and new is not None:
                from fiden.provenance import manifest_changes

                moved = manifest_changes(old, new)
                self._named[pair] = moved.line() if moved.paths or moved.roots_moved else ""
        files = self._named[pair]
        return f"{why[: m.end(2)]} ({files}){why[m.end(2) :]}" if files else why

    def _observe(self, result: RunResult) -> None:
        """Called with every suite result (the optimizer learns which cases are settled)."""

    def all_cached(self, suite: Suite, config: dict, cases: list[Case]) -> bool:
        if self.cache is None or not cases or not self.cache.cacheable(config):
            return False
        trials = suite.trials or self.project.trials
        return self.cache.missing(self.project, self.scoring_suite(suite), config, cases, trials) == 0

    def cached(self, suite: Suite, config: dict, cases: list[Case]) -> RunResult | None:
        """The cached result of `config` on `cases`, if every run in it was made and scored; never
        runs anything and charges nothing."""
        if self.cache is None or not cases or not self.cache.cacheable(config):
            return None
        return self.cache.cached_result(self.project, self.scoring_suite(suite), config, cases)

    @property
    def charged(self) -> int:
        """Runs counted against `max_runs`: made now, or reused from the cache."""
        return self.evaluations + self.reused

    def _affordable(self, runs: int, reserve: int) -> bool:
        return self.max_runs is None or self.charged + runs + reserve <= self.max_runs

    def _rescore(self, scoring: Suite, keys: dict, todo: list[tuple[Case, int]]) -> dict:
        """The runs among `todo` the cache holds under another scorer only, scored again with this one and
        stored under their own keys: {job: run}. No agent run is made. A run the scorer could not score
        (a usage limit, an outage) is left out, and made as any missing run is."""
        from concurrent.futures import ThreadPoolExecutor

        from fiden.evals.runner import score_run, scorer_version
        from fiden.tracing.codec import OpaqueValue, decode, encode
        from fiden.tracing.span import Trace

        want = {keys[(c.id, k)]: (c, k) for c, k in todo if (c.id, k) in keys}
        old = self.cache.rescorable(list(want))
        if not old:
            return {}
        version = scorer_version(scoring.scorer)

        def one(key: str) -> tuple[str, Trace | None]:
            case = want[key][0]
            t = Trace.from_dict(old[key].to_dict())
            try:
                output = decode(t.output)
            except (OpaqueValue, ImportError, AttributeError, TypeError):
                return key, None
            score_run(t, case, output, scoring.scorer)
            t.output = encode(output)
            if t.outcome.get("passed") is None or t.outcome.get("unavailable"):
                return key, None
            if version:
                t.outcome["scorer"] = version
            t.meta = {**t.meta, "rescored": True}
            return key, t

        with ThreadPoolExecutor(max(1, self.project.workers or 1)) as pool:
            done = [(k, t) for k, t in pool.map(one, list(old)) if t is not None]
        self.cache.put_many(done)
        self.timing.rescored(len(done))
        return {(want[k][0].id, want[k][1]): t for k, t in done}

    def _reuse(self, keys: list[str]) -> None:
        """Charge runs read from the cache, once per run."""
        new = [k for k in keys if k not in self._charged_keys]
        if not new:
            return
        self._charged_keys.update(new)
        n = len(new)
        self.reused += n
        who, phase = self._charge
        spent = self.by_proposer.setdefault(who, {})
        spent[phase] = spent.get(phase, 0) + n
        self.cached_by_proposer[who] = self.cached_by_proposer.get(who, 0) + n

    def _evaluate(
        self,
        suite: Suite,
        config: dict,
        cases: list[Case],
        name: str,
        jobs: list[tuple[Case, int]] | None = None,
        keys: dict | None = None,
        progress: Progress | None = None,
        store: bool = True,
        build: Callable | None = None,
    ) -> RunResult:
        """Make these runs (all of `cases`' trials, or `jobs`), never from the cache; with `keys` (and
        `store`), each run is stored in the result cache as it finishes. `build` replaces the suite's
        (or project's) build: `run_schedule` builds each arm's agent once for all its runs."""
        trials = suite.trials or self.project.trials
        total = len(jobs) if jobs is not None else len(cases) * trials
        own = progress is None and self.progress and total
        if own:
            progress = Progress(name, total, wait=self.usage_wait, workers=self.project.workers)
        on_trace = self._on_trace(progress)
        if keys and store and self.cache is not None:
            cache, inner = self.cache, on_trace

            def on_trace(t: Trace, inner=inner) -> None:
                cache.store(keys, [t])
                if inner is not None:
                    inner(t)

        scoring = self.scoring_suite(suite)
        label = f"{self.project.name}:{name}"
        # the error rules are part of the test set (the fingerprint): the scoring side's, as its scorer
        runner = self.project.runner
        if runner is not None and callable(getattr(runner, "score", None)):
            # elsewhere (fiden.certify): the runs come back unscored, and the scoring side scores them
            part = self._made_elsewhere(
                suite, scoring, config, cases, trials, label, jobs, progress, on_trace
            )
        elif runner is not None:  # a runner of the project's own, scoring its own runs
            part = runner(suite, config, cases, trials=trials, name=label, on_trace=on_trace, wait=self.usage_wait,
                          jobs=jobs, score_workers=self.score_workers)  # fmt: skip
        else:
            part = evaluate(
                build or suite.build or self.project.build,
                config,
                cases,
                scoring.scorer,
                trials=trials,
                workers=self.project.workers,
                cassettes=suite.cassettes,
                name=label,
                on_trace=on_trace,
                replay=suite.replay,
                wait=self.usage_wait,
                jobs=jobs,
                score_workers=self.score_workers,
                on_ran=progress.ran if progress is not None else None,
                errors=self._rules,
            )
        if own:
            progress.done()
        with self._count:
            if keys:  # made now: charged as they were made, never again as a reuse
                self._charged_keys.update(keys.values())
            self.evaluations += len(part.traces)
            who, phase = self._charge
            spent = self.by_proposer.setdefault(who, {})
            spent[phase] = spent.get(phase, 0) + len(part.traces)
            self.judged += sum(t.meta.get("verdict") == "judged" for t in part.traces)
            self.verdict_hits += sum(t.meta.get("verdict") == "cached" for t in part.traces)
        return part

    def _made_elsewhere(self, suite: Suite, scoring: Suite, config: dict, cases: list[Case], trials: int,
                        label: str, jobs, progress: Progress | None, on_trace) -> RunResult:  # fmt: skip
        """Runs made by the project's runner (a checkout in a subprocess, `fiden.certify`), each scored by
        the scoring side as soon as it comes back: progress moves and the result cache keeps every run
        as it finishes, so an interrupted evaluation loses only the runs still in flight. Runs another
        side made (a code change's head) have no say in their outcomes: the scoring side discards
        whatever they report and scores each from its output (`score_outputs(trust_outcomes=False)`)."""
        by_id = {c.id: c for c in cases}
        judge = (self.scorers or self.project).runner
        trust = self.scorers is None or self.scorers is self.project
        remote = judge is not None and callable(getattr(judge, "score", None))

        def score(t: Trace) -> Trace:
            # (a run of a case not in this request is scored against them all, which refuses it)
            case_list = [by_id[t.case_id]] if t.case_id in by_id else cases
            if remote:
                part = judge.score(scoring, RunResult(config, [t]), case_list, name=label, on_trace=on_trace,
                                   score_workers=1, trust_outcomes=trust)  # fmt: skip
                return part.traces[0]
            return score_outputs([t], case_list, scoring.scorer, 1, on_trace, errors=self._rules,
                                 trust_outcomes=trust)[0]  # fmt: skip

        pool = ThreadPoolExecutor(max(1, self.score_workers or self.project.workers or 1),
                                  thread_name_prefix="fiden-score")  # fmt: skip
        scored: dict[str, Future] = {}  # trace id -> the future scoring it
        lock = threading.Lock()

        def came_back(t: Trace) -> None:
            if progress is not None:
                progress.ran()
            with lock:
                scored[t.trace_id] = pool.submit(score, t)

        with contextlib.ExitStack() as up:
            if remote and callable(getattr(judge, "scoring", None)):
                up.enter_context(judge.scoring())  # one scoring process for every run, not one per run
            try:
                made = self.project.runner(suite, config, cases, trials=trials, name=label, on_trace=came_back,
                                           wait=self.usage_wait, jobs=jobs, score_workers=self.score_workers,
                                           score=False)  # fmt: skip
                out = []
                for t in made.traces:
                    with lock:
                        f = scored.pop(t.trace_id, None)
                    # a run the runner did not stream (it should have): scored now, as the others were
                    done = f.result() if f is not None else score(t)
                    if "eval_started" in t.meta:
                        done.meta.setdefault("eval_started", t.meta["eval_started"])
                    out.append(done)
            except BaseException:
                # Ctrl-C, or a side that failed: runs not yet scored are dropped (the few being scored
                # finish, and are cached: each is a whole, scored run); every run scored so far is cached
                pool.shutdown(wait=False, cancel_futures=True)
                raise
            pool.shutdown()
        return RunResult(config, out)

    @property
    def _rules(self):
        return getattr(self.scorers or self.project, "errors", None)

    def _on_trace(self, progress: Progress | None):
        if progress is None:
            return self.on_trace

        def both(t: Trace) -> None:
            progress.tick(t)
            if self.on_trace is not None:
                self.on_trace(t)

        return both


def _evidence(t: Trace) -> bool:
    """Whether a run is evidence about the agent: not a run that never happened (a usage limit, a
    provider down) nor one a typed infra cause excluded (`fiden.evals.exclusion`), which measured the
    infrastructure. (A run the scorer raised on still showed its output: it counts.)"""
    from fiden.evals import exclusion

    return exclusion.evidence(t)


_RATE = frozenset({"rate_limit", "overloaded"})


def _throttled(t: Trace) -> bool:
    """A run a rate limit or an overload left unscored: the provider asked for fewer calls."""
    from fiden.attribution import rerun_worthy

    kind = (t.outcome or {}).get("infra") or t.meta.get("infra_hint")
    return kind in _RATE and rerun_worthy(t)


class _Quiet:
    """A progress line that prints nothing: `run_schedule` counts its runs on its own line."""

    def ran(self) -> None: ...
    def skip(self, n: int) -> None: ...
    def tick(self, t: Trace) -> None: ...
    def done(self) -> None: ...


_QUIET = _Quiet()


def _once(build: Callable) -> Callable:
    """`build`, called once per config: every run of an arm uses one agent, as `evaluate` does."""
    made: dict[str, object] = {}
    lock = threading.Lock()

    def get(config: dict):
        key = config_text(config)
        with lock:
            if key not in made:
                made[key] = build(config)
            return made[key]

    return get
