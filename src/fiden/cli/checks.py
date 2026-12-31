"""`fiden checks synth` and `fiden checks ci`."""

from __future__ import annotations

from fiden import history
from fiden.cli._common import (
    _held_out,
    _path,
    _private,
    _project,
    _settings,
    existing_file,
    make_llm,
    read_json,
)
from fiden.tracing.store import TraceStore


def _cases(project, which: str):
    if which == "all":
        return project.cases
    return project.splits()[which]


def cmd_checks_synth(a) -> int:
    from fiden.checks import CheckSet
    from fiden.checks.synth import examples_from_traces, synthesize_checks

    project = _project(a)
    st = _settings(a)
    a.checks = str(_path(a.checks, st.checks, "checks file"))
    existing = CheckSet.load(a.checks)
    examples = examples_from_traces(
        TraceStore(_path(a.traces, st.traces, "traces file")).load(), project.cases
    )
    brief = a.brief or f"The agent '{project.name}'."
    llm = _private(make_llm(a.llm), a)
    if llm is None:
        raise SystemExit("checks synth needs --llm")
    out = synthesize_checks(llm, examples, brief, existing, n=a.n)
    print(f"{len(examples)} judged runs ({sum(not e.passed for e in examples)} failures)")
    print(out.summary())
    if out.accepted and not a.dry_run:
        for c in out.accepted:
            existing.add(c)
        existing.save(a.checks)
        print(f"wrote {a.checks}: review it like any test change")
    return 0


def cmd_checks_ci(a) -> int:
    from fiden.checks import CheckSet
    from fiden.checks.ci import accept_failures, run_ci, update_baseline

    _held_out(a, "checks ci")
    project = _project(a)
    a.checks = str(_path(a.checks, _settings(a).checks, "checks file"))
    checks = CheckSet.load(a.checks)
    if not len(checks):
        raise SystemExit(f"no checks in {a.checks}")
    cases = _cases(project, a.split)
    if a.limit:
        import hashlib  # a fixed pseudo-random subset, not the alphabetically first groups

        cases = sorted(cases, key=lambda c: hashlib.sha256(c.group.encode()).hexdigest())[: a.limit]
    config = read_json(a.config, "--config") if a.config else None
    result = run_ci(project, checks, cases, config, reruns=a.reruns)
    print(result.render())
    history.record(
        project.workdir, "checks_ci", project=project.name, passed=result.passed, cases=result.cases,
        new=len(result.new), flaky=len(result.flaky), known=len(result.known), fixed=len(result.fixed),
    )  # fmt: skip
    if a.update or a.accept:
        update_baseline(checks, result)
        if a.accept:
            accept_failures(checks, result)
        checks.save(a.checks)
        print(f"baseline updated in {a.checks}")
        return 0
    return 0 if result.passed else 1


def register(sub) -> None:
    checks = sub.add_parser("checks", help="deterministic checks: synthesize from judged traces, gate in CI")
    csub = checks.add_subparsers(dest="checks_cmd", required=True)
    p = csub.add_parser("synth", help="propose checks from judged traces and keep those that validate")
    p.add_argument(
        "project",
        nargs="?",
        help="the project, as file.py:attr or module:attr (default: project in fiden.toml)",
    )
    p.add_argument("--traces", help="judged traces file (default: traces in fiden.toml)")
    p.add_argument(
        "--llm", required=True, help="the model that proposes checks, e.g. anthropic:claude-sonnet-5-5"
    )
    p.add_argument(
        "--checks", help="a checks file (default: checks in fiden.toml): accepted checks are added to it"
    )
    p.add_argument("--brief", help="one paragraph on what the agent does and what a good output is")
    p.add_argument("-n", type=int, default=8, help="checks to propose")
    p.add_argument("--dry-run", action="store_true", help="show the checks that validate, write nothing")
    p.set_defaults(fn=cmd_checks_synth)
    p = csub.add_parser("ci", help="run the agent with checks only; exit 1 on new failures")
    p.add_argument(
        "project",
        nargs="?",
        help="the project, as file.py:attr or module:attr (default: project in fiden.toml)",
    )
    p.add_argument("--checks", help="a checks file (default: checks in fiden.toml)")
    p.add_argument("--config", type=existing_file, help="a config.json to run instead of the base config")
    p.add_argument("--split", choices=["val", "train", "test", "all"], default="val",
                   help="the cases to run (default val; test and all need --allow-test)")  # fmt: skip
    p.add_argument("--allow-test", action="store_true",
                   help="allow --split test or all: shows the test split without recording a look")  # fmt: skip
    p.add_argument("--limit", type=int, help="run at most this many cases (a fixed, deterministic subset)")
    p.add_argument("--reruns", type=int, default=2, help="re-runs a new failure must reproduce in")
    p.add_argument("--update", action="store_true", help="drop known failures that now pass")
    p.add_argument("--accept", action="store_true", help="also record current failures as known")
    p.set_defaults(fn=cmd_checks_ci)
