"""`fiden eval`."""

from __future__ import annotations

import contextlib
import sys

from fiden.cli._common import (
    _cached_on_interrupt,
    _project,
    _sanity,
    _speed_flags,
    _usage_wait,
    _wait_flags,
    existing_file,
    read_json,
)
from fiden.evals.stats import wilson
from fiden.tracing.store import TraceStore


def cmd_eval(a) -> int:
    from fiden.actions import run_eval

    project = _project(a)
    if a.trials:
        project.trials = a.trials
    config = read_json(a.config, "--config") if a.config else project.base_config
    store = TraceStore(a.traces) if a.traces else None
    saved: set[str] = set()

    def keep(t) -> None:  # each trace as it finishes: a crash an hour in keeps what ran
        if store is not None:
            store.save(t)
            saved.add(t.trace_id)

    from fiden.actions import HeldOutSplitError

    wait = _usage_wait(a)  # (a bad --max-wait is reported first)
    if not project.cases:
        raise SystemExit(f"fiden eval: {project.name} has no cases yet: write some in the project file, or let "
                         "fiden write them: `fiden tests generate -n N` (from the architecture) or `fiden tests "
                         "draft --traces T` (from production traces)")  # fmt: skip
    if a.split in ("val", "train") and not project.splits()[a.split]:
        sizes = ", ".join(f"{k} {len(project.splits()[k])}" for k in ("train", "val", "test"))
        other = "train" if a.split == "val" and project.splits().train else None
        test = bool(project.splits().test)
        if not (other or test):  # cases, but none on any split eval may use
            raise SystemExit(f"fiden eval: the {a.split} split has no cases ({sizes}): add cases")
        raise SystemExit(f"fiden eval: the {a.split} split has no cases ({sizes}): "
                         + (f"pass --split {other}" if other else "")
                         + (" or " if other and test else "")
                         + ("--split test --spend-test-look (a candidate's test runs spend a look)" if test else ""))  # fmt: skip
    if a.split in ("test", "all") and a.spend_test_look:
        print(f"NOTE  --split {a.split} looks at the test split: a candidate config's runs on it spend one of "
              "the test set's looks, as a gate does (the base config's do not)", file=sys.stderr)  # fmt: skip
    try:
        with contextlib.nullcontext() if a.no_cache else _cached_on_interrupt(project.workdir):
            run = run_eval(project, config, a.split, repeat_failures=a.repeat_failures or 0, cache=not a.no_cache,
                           on_trace=keep, usage_wait=wait, progress=not a.quiet,
                           allow_test=a.spend_test_look)  # fmt: skip
    except HeldOutSplitError as exc:
        raise SystemExit(f"fiden eval: {exc}: pass --spend-test-look") from None
    except ValueError as exc:  # the config changes something the search space doesn't declare
        raise SystemExit(f"fiden: {a.config or 'base config'}: {exc}") from None
    if run.looks:
        from fiden.evals.gate import GatePolicy

        limit = GatePolicy().max_test_uses
        print(f"NOTE  this evaluation spent a look at the test set: it has had {run.test_uses} "
              f"(the gate's limit is {limit})", file=sys.stderr)  # fmt: skip
    result, rates, clusters = run.result, run.rates, run.clusters
    if store is not None:
        store.save_all(t for t in run.traces if t.trace_id not in saved)  # cached runs
    passed, n = run.passed, run.n
    lo, hi = wilson(passed, n)
    print(
        f"{project.name} [{a.split}]: {passed}/{n} passed = {passed / max(n, 1):.1%} (95% CI {lo:.1%}–{hi:.1%})"
        + (
            f"; {scorer_errors} unscored (scorer error)"
            if (scorer_errors := result.unscored - result.unavailable)
            else ""
        )
        + (f"; {result.unavailable} not run" if result.unavailable else "")
        + (f"; {infra} infra" if (infra := result.infra - result.unavailable) > 0 else "")
    )
    from fiden.evals.sanity import is_binary

    if n and not is_binary(result.scored):
        print(f"  mean score {sum(result.scores().values()) / max(len(result.scores()), 1):.1%} "
              "(scores are partial credit: the optimizer compares this, not the pass rate)")  # fmt: skip
    print("  " + _cost_line(result.traces))
    from fiden.attribution import lines as error_lines

    for line in error_lines(run.errors):
        print(f"  errors  {line}")
    from fiden.toolcall import protocol_report

    for line in protocol_report(result.traces):
        print(f"  {line} (harness trouble, not the agent's)")
    for w in _sanity(result.traces):
        print(f"  WARNING: {w}")
    if rates:
        repeat, flaky = run.repeating, run.flaky
        print(f"  re-ran {len(rates)} failing cases {a.repeat_failures}x more: {len(repeat)} fail again "
              f"(at least half their runs), {len(flaky)} look like chance")  # fmt: skip
        for k in flaky[:10]:
            print(f"    chance: {k} failed {rates[k][0]} of {rates[k][1]} runs")
        print("  failure types that repeat:" if clusters else "  no failure repeats")
    for c in clusters[:10]:
        print(
            f"  {c.size:4d}  [{c.error_class}] {c.label}"
            + (f"  (fails {c.fail_rate:.0%} of runs)" if c.fail_rate is not None else "")
        )
    if a.split == "val":
        _val_check(a, project, config, wait)
    return 0


def _val_check(a, project, config: dict, wait) -> None:
    """A candidate on validation: the base config's result beside it (scored now when none is
    recorded), and whether the gate's val check passes (`fiden.evals.valcheck`)."""
    from fiden.actions import full_config, val_check_base
    from fiden.evals import valcheck

    config = full_config(project, config)  # as run_eval recorded it
    if valcheck.config_id(config) == valcheck.config_id(project.base_config):
        return
    if valcheck.latest(project, dict(project.base_config)) is None and not a.quiet:
        print("NOTE  scoring the base config on val too, for the gate's val check (cached runs are free)",
              file=sys.stderr)  # fmt: skip
    with contextlib.nullcontext() if a.no_cache else _cached_on_interrupt(project.workdir):
        val_check_base(project, config, cache=not a.no_cache, usage_wait=wait, progress=not a.quiet)
    vc = valcheck.check(project, config)
    print(f"  {vc.line()}")
    if vc.status == "passed":
        print(f"  the gate may judge it now: fiden gate --candidate {a.config}")
    elif vc.status == "worse":
        print(
            f"  a gate would most likely reject it: improve it on validation first ({valcheck.FLAG} gates it anyway)"
        )


def _cost_line(traces) -> str:
    """Latency percentiles, model calls and tokens per run, from the traces' spans."""
    from fiden.evals.costs import run_metrics

    runs = [run_metrics(t) for t in traces if not t.outcome.get("unavailable")]
    if not runs:
        return "cost: no runs"
    lat = sorted(r["latency_s"] for r in runs)

    def q(p: float) -> float:
        return lat[min(len(lat) - 1, int(p * len(lat)))]

    calls = sum(r["llm_calls"] for r in runs) / len(runs)
    tokens = sum(r["tokens"] for r in runs) / len(runs)
    line = f"per run: latency p50 {q(0.5):.1f}s, p90 {q(0.9):.1f}s; {calls:.1f} model calls"
    return line + (f", {tokens:,.0f} tokens" if tokens else "")


def register(sub) -> None:
    p = sub.add_parser("eval", help="score a config and summarize its failures")
    p.add_argument(
        "project",
        nargs="?",
        help="the project, as file.py:attr or module:attr (default: project in fiden.toml)",
    )
    p.add_argument(
        "--config",
        type=existing_file,
        help="a config.json to score instead of the base config (only the changed keys, or all)",
    )
    p.add_argument("--split", choices=["val", "train", "test", "all"], default="val",
                   help="the cases to run (default val; test and all include the gate's test split)")  # fmt: skip
    p.add_argument("--spend-test-look", action="store_true",
                   help="allow --split test or all: a candidate config's test runs spend one of the test set's "
                        "looks, as a gate does")  # fmt: skip
    p.add_argument("--traces", help="also write the runs as traces to this file")
    p.add_argument("--no-cache", action="store_true", help="re-run every case instead of reusing cached runs")
    p.add_argument("--repeat-failures", type=int, metavar="K", help="re-run each failing case K more times")
    p.add_argument("--trials", type=int, help="runs per case (default: the project's trials)")
    p.add_argument("--quiet", action="store_true", help="no progress lines")
    _wait_flags(p)
    _speed_flags(p)
    p.set_defaults(fn=cmd_eval)
