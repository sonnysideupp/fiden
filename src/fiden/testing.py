"""fiden in a test suite: `assert_gate`, the held-out gate as an assertion, and per-case checks.

    def test_the_prompt_fix_is_proven():
        fd.assert_gate("fiden_project.py:project", "candidates/prompt_fix.json")

`assert_gate` runs the held-out gate (`fiden.actions.run_gate`, as `fiden gate` does: the base config and the candidate on
the test split and every guard suite, the paired confidence interval, the sign test, the tamper and
replay checks) and fails with the report's reasons unless the verdict is ACCEPTED. INCONCLUSIVE and
INSUFFICIENT_EVIDENCE fail too, unless `allow_inconclusive=` / `allow_insufficient=` say otherwise.
This is the assertion that means something statistically.

`check_case` / `assert_case` run one case and check its score, as DeepEval's `assert_test` does. A
case passing says that one output passed one scorer, nothing more: no interval, no comparison with
the base config, no held-out split. Use them to see failures while working, never as a merge gate.

The pytest plugin (`fiden.pytest_plugin`, loaded automatically) adds fixtures, marks and the
`--fiden-max-runs` and `--fiden-no-wait` options, and prints each gate's verdict at the end of the run."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from fiden.actions import GateRun, fingerprint_beside, run_gate
from fiden.evals.cases import Case
from fiden.evals.gate import GatePolicy
from fiden.evals.scoring import Scorer
from fiden.project import Project, Suite, load_project
from fiden.tracing.codec import plain
from fiden.tracing.span import Trace


class GateFailed(AssertionError):
    """The candidate was not accepted by the held-out gate."""

    def __init__(self, message: str, report: GateRun | None):
        super().__init__(message)
        self.report = report


class CaseFailed(AssertionError):
    """One case failed its scorer (or could not be scored)."""


# -- session settings: what the pytest plugin's options set ---------------------------------------------
@dataclass
class Session:
    max_runs: int | None = None  # --fiden-max-runs: agent runs one gate may make
    wait: bool = True  # wait out usage limits that say when they reset (--fiden-no-wait: don't)
    max_wait: str = "6h"
    gates: list[tuple[str | None, GateRun]] = field(default_factory=list)  # (test id, report)
    cases: list[tuple[str | None, bool]] = field(default_factory=list)  # (test id, passed)
    current: str | None = None  # the test that is running
    _projects: dict[str, Project] = field(default_factory=dict)
    _optimizers: dict[tuple[int, int], Any] = field(default_factory=dict)


_sessions: list[Session] = [Session()]  # the innermost is active; pytest pushes one per run


def session() -> Session:
    return _sessions[-1]


def _usage_wait(s: Session):
    if not s.wait:
        return None
    from fiden.limits import UsageWait, parse_duration

    return UsageWait(max_wait=parse_duration(s.max_wait))


# -- projects ---------------------------------------------------------------------------------------------
def load(spec: str | Project | None = None) -> Project:
    """A project: given, loaded from `module:attr` or `path/file.py:attr`, or (with no spec) the
    `project` in fiden.toml, whose work dir it then uses, as the CLI does. Loaded once per session."""
    if isinstance(spec, Project):
        return spec
    s = session()
    key = spec or ""
    if key in s._projects:
        return s._projects[key]
    from fiden import settings as settings_mod

    settings = None
    if spec is None:
        settings = settings_mod.load()
        if not settings.project:
            raise ValueError(
                "no fiden project: pass one (module:attr or file.py:attr), use --fiden-project, set "
                "fiden_project in the pytest ini, or set `project` in fiden.toml"
            )
        spec = str(settings.project)
    project = load_project(spec)
    if settings is not None and settings.path is not None:
        project.workdir = str(settings.workdir)  # the project file says where the work dir is
        for scorer in [project.scorer, *(g.scorer for g in project.guards)]:
            bind = getattr(scorer, "bind_workdir", None)
            if bind is not None:
                bind(project.workdir)
    s._projects[key] = project
    return project


def _candidate(config: dict | str | Path) -> tuple[dict, str | None]:
    """A candidate's changes and, for a file from `fiden optimize --out`, the fingerprint beside it."""
    if isinstance(config, dict):
        return dict(config), None
    import json

    return json.loads(Path(config).read_text()), fingerprint_beside(config)


def _tighter(*caps: int | None) -> int | None:
    given = [c for c in caps if c is not None]
    return min(given) if given else None


# -- the gate ---------------------------------------------------------------------------------------------
def assert_gate(
    project: Project | str | None,
    config: dict | str | Path,
    *,
    allow_inconclusive: bool = False,
    allow_insufficient: bool = False,
    expected_fingerprint: str | None = None,
    policy: GatePolicy | None = None,
    trials: int | None = None,
    max_runs: int | None = None,
    wait: bool | None = None,
    run_anyway: bool = False,
    early_stop: str = "exact",
    design: str | None = None,
) -> GateRun:
    """Run the held-out gate on `config` (a dict of changes or a full config, or a config.json path,
    e.g. from `fiden optimize --out`) and fail unless the candidate is ACCEPTED.

    `allow_inconclusive`: no verdict either way (unscored test cases, replays that ran live, a run budget
    too small to run the gate) passes instead of failing; a change shown neither better nor worse
    (INCONCLUSIVE on the evidence) always fails. `allow_insufficient`: a test split on which no
    candidate could be accepted passes instead of failing. `expected_fingerprint`: `fiden fingerprint`
    on the base branch, so a change that also edits the tests or the scorer fails (a config.json from
    `fiden optimize --out` brings its own). `max_runs` caps the agent runs the gate may make (results
    already cached are free; the tighter of this and --fiden-max-runs applies). `wait=False` leaves
    runs a usage limit stopped unscored instead of waiting for the limit to reset. `early_stop`:
    "exact" (default; stop once the verdict is certain), "sequential" or "off" (see `fiden.actions.run_gate`).
    `design`: the gate design, "paired-v2" (default) or "paired-v1" (`fiden.evals.design`). Returns the
    report."""
    __tracebackhide__ = True
    s = session()
    project = load(project)
    changes, recorded = _candidate(config)
    report = run_gate(
        project,
        changes,
        expected_fingerprint=expected_fingerprint if expected_fingerprint is not None else recorded,
        policy=policy,
        trials=trials,
        max_runs=_tighter(max_runs, s.max_runs),
        usage_wait=_usage_wait(s) if wait is None or wait else None,
        run_anyway=run_anyway,
        progress=True,
        early_stop=early_stop,
        **({"design": design} if design is not None else {}),
    )
    s.gates.append((s.current, report))
    # a change shown neither better nor worse is unproven, never "no verdict": allow_inconclusive is for
    # runs that could not be made or scored, not for evidence too weak to show anything
    undecided = report.result is not None and report.result.undecided is not None
    allowed = (report.verdict == "INCONCLUSIVE" and allow_inconclusive and not undecided) or (
        report.verdict == "INSUFFICIENT_EVIDENCE" and allow_insufficient
    )
    if not (report.accepted or allowed):
        raise GateFailed(gate_message(project, report), report)
    return report


def gate_message(project: Project, report: GateRun) -> str:
    lines = [f"fiden gate on {project.name}: {report.line}"]
    if report.change:
        lines.append(f"  change: {', '.join(sorted(report.change))}")
    for reason in report.reasons:
        lines.append(f"  - {reason}")
    if report.result is not None and report.result.undecided is not None:
        lines.append("  (not shown better or worse: what would settle it is above)")
    elif report.verdict == "INCONCLUSIVE":
        lines.append("  (no verdict either way; allow_inconclusive=True lets it pass)")
    elif report.verdict == "INSUFFICIENT_EVIDENCE":
        lines.append("  (this test split cannot accept any change; allow_insufficient=True lets it pass)")
    return "\n".join(lines)


# -- one case ---------------------------------------------------------------------------------------------
@dataclass
class CaseRun:
    """One case run with a config and scored: every trial's trace, and whether all of them passed."""

    case: Case
    traces: list[Trace]
    scorer_name: str = ""

    @property
    def trace(self) -> Trace:
        return self.traces[0]

    @property
    def output(self) -> Any:
        return plain(self.trace.output)

    @property
    def scored(self) -> list[Trace]:
        return [t for t in self.traces if t.outcome.get("passed") is not None]

    @property
    def passed(self) -> bool:
        """Scored on every trial, and passed on every trial."""
        return (
            bool(self.traces) and len(self.scored) == len(self.traces) and all(t.passed for t in self.traces)
        )

    @property
    def score(self) -> float | None:
        values = [float(t.outcome.get("score") or 0.0) for t in self.scored]
        return sum(values) / len(values) if values else None

    def __repr__(self) -> str:  # shown in a failing test's traceback: the verdict, not every span
        verdict = "passed" if self.passed else "failed"
        score = f", score {self.score:.2f}" if self.score is not None else ""
        return f"CaseRun({self.case.id}: {verdict} {self.scorer_name}{score}, {len(self.traces)} trial(s))"

    @property
    def reason(self) -> str:
        """Why it did not pass: the first failed or unscored trial's detail."""
        for t in self.traces:
            if t.outcome.get("passed") is None:
                return f"not scored: {t.outcome.get('detail') or 'no outcome'}"
            if not t.passed:
                return str(t.outcome.get("detail") or t.error or "failed")
        return ""


def _optimizer(project: Project, scorer: Scorer):
    from fiden.optimize.engine import Optimizer

    s = session()
    key = (id(project), id(scorer))
    if key not in s._optimizers:
        bind = getattr(scorer, "bind_workdir", None)  # a scorer of the test's own caches with the project's
        if scorer is not project.scorer and bind is not None:
            bind(project.workdir)
        s._optimizers[key] = Optimizer(project, [], verbose=False, progress=True, usage_wait=_usage_wait(s))
    return s._optimizers[key]


def check_case(
    project: Project | str | None,
    case: Case | str,
    *,
    scorer: Scorer | None = None,
    config: dict | None = None,
) -> CaseRun:
    """Run one case (a Case, or a case id of the project) with the base config, or with `config`'s
    changes, and score it with the project's scorer, or `scorer`, for the project's trials. Runs go
    through the project's result cache, so an unchanged agent is not run again."""
    project = load(project)
    if isinstance(case, str):
        found = [c for c in project.cases if c.id == case]
        if not found:
            raise KeyError(f"{project.name} has no case {case!r}")
        case = found[0]
    scorer = scorer if scorer is not None else project.scorer
    suite = Suite("case", [case], scorer, None, project.cassettes, project.trials, project.replay)
    run = _optimizer(project, scorer).run_suite(suite, {**project.base_config, **(config or {})}, [case])
    name = getattr(scorer, "name", None) or getattr(scorer, "__name__", None) or type(scorer).__name__
    result = CaseRun(case, list(run.traces), str(name))
    session().cases.append((session().current, result.passed))
    return result


def assert_case(run: CaseRun) -> None:
    """Fail unless the case passed (every trial scored and passed), with the scorer's reason. One
    case, one scorer: not a statistical claim about the agent (see `assert_gate`)."""
    __tracebackhide__ = True
    if not run.passed:
        score = f" (score {run.score:.2f})" if run.score is not None else ""
        raise CaseFailed(f"case {run.case.id} failed {run.scorer_name}{score}: {run.reason}")


SPLITS = ("train", "val", "test", "all")


def cases_of(project: Project, split: str = "train") -> list[Case]:
    """The project's cases in one split ("train", "val", "test") or all of them ("all")."""
    if split not in SPLITS:
        raise ValueError(f"split must be one of {', '.join(SPLITS)}, not {split!r}")
    return list(project.cases) if split == "all" else list(project.splits()[split])


__all__ = [
    "CaseFailed",
    "CaseRun",
    "GateFailed",
    "Session",
    "assert_case",
    "assert_gate",
    "cases_of",
    "check_case",
    "load",
]
