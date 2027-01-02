"""Helpers the command groups share: settings and project loading, models (privacy filter and
budget), the flags several commands take, and the checks before a run."""

from __future__ import annotations

import argparse
import contextlib
import sys
from collections.abc import Iterator
from pathlib import Path

from fiden import settings as settings_mod
from fiden.llm import ChatModel
from fiden.llm import make_llm as _make_llm
from fiden.tracing.store import TraceStore


def make_llm(spec: str | None) -> ChatModel | None:
    try:
        return _make_llm(spec)
    except (ValueError, TypeError, ImportError, AttributeError) as exc:
        raise SystemExit(str(exc)) from exc


def _budget(a):
    """One budget per command, shared by every model it uses: [budget] in fiden.toml, flags win."""
    if getattr(a, "_budget", None) is None:
        from fiden.budget import Budget

        st = _settings(a)
        a._budget = Budget(
            llm_calls=getattr(a, "max_llm_calls", None) or st.budget_llm_calls,
            llm_usd=getattr(a, "max_llm_usd", None) or st.budget_llm_usd,
            price_input=st.budget_price.get("input"),
            price_output=st.budget_price.get("output"),
            agent_runs=getattr(a, "max_runs", None) or st.budget_agent_runs,
        )
    return a._budget


def _private(llm: ChatModel | None, a) -> ChatModel | None:
    """Every model fiden talks to goes through the privacy filter ([privacy] in fiden.toml) and the
    command's budget ([budget])."""
    if llm is None:
        return None
    from fiden.budget import BudgetChat

    st = _settings(a)
    if st.pii or st.pii_patterns:
        from fiden.redact import RedactingChat

        llm = RedactingChat(llm, st.pii, st.pii_patterns)
    return BudgetChat(llm, _budget(a))


def _settings(a) -> settings_mod.Settings:
    try:
        return settings_mod.load(path=getattr(a, "settings", None))
    except ValueError as exc:  # a mistake in fiden.toml: say which, without a traceback
        raise SystemExit(f"fiden: {exc}") from None


def _project(a):
    from fiden.actions import configured_project
    from fiden.project import NotLoadable

    st = _settings(a)
    spec = getattr(a, "project", None)
    try:
        project = configured_project(st, spec)
    except ValueError as exc:  # no project named anywhere, or two work dirs (fiden.actions.WorkdirConflict)
        raise SystemExit(str(exc) if str(exc).startswith("fiden:") else f"fiden: {exc}") from None
    except NotLoadable as exc:  # the name is wrong, not the project's code: say where it was named
        where = "" if spec or st.path is None else f" (`project` in {st.path})"
        raise SystemExit(f"{exc}{where}") from None
    if getattr(a, "concurrency", None):
        if a.concurrency < 1:
            raise SystemExit("fiden: --concurrency must be at least 1")
        project.workers = a.concurrency
    from fiden.train import local

    local.set_root(Path(project.workdir) / "models")  # local:NAME models are the project's
    return project


def existing_file(value: str) -> str:
    """argparse type for an input file: one that is not there is a usage error (exit 64) naming it,
    before anything runs, not a crash halfway through."""
    path = Path(value)
    if not path.is_file():
        raise argparse.ArgumentTypeError(
            f"not a file: {value}" if path.exists() else f"no such file: {value}"
        )
    return value


def existing_dir(value: str) -> str:
    """argparse type for an input directory (see existing_file)."""
    path = Path(value)
    if not path.is_dir():
        raise argparse.ArgumentTypeError(
            f"not a directory: {value}" if path.exists() else f"no such directory: {value}"
        )
    return value


def read_json(path: str | Path, flag: str):
    """A JSON file the user named with `flag`: one that does not parse is a usage error (exit 64)
    saying where, not a crash."""
    import json

    try:
        return json.loads(Path(path).read_text())
    except json.JSONDecodeError as exc:
        raise SystemExit(f"fiden: {flag} {path}: not valid JSON: {exc}") from None


def _path(value, default, what: str) -> Path:
    path = value or default
    if path is None:
        raise SystemExit(f"no {what}: pass it, or set it in fiden.toml")
    return Path(path)


def _usage_wait(a):
    """Wait out a usage limit that says when it resets (--no-wait: leave its runs unscored)."""
    from fiden.limits import UsageWait, parse_duration

    if getattr(a, "no_wait", False):
        return None
    try:
        return UsageWait(max_wait=parse_duration(a.max_wait))
    except ValueError as exc:
        raise SystemExit(f"fiden: --max-wait: {exc}") from None


def _wait_flags(p) -> None:
    p.add_argument("--no-wait", action="store_true",
                   help="when a usage limit is reached, leave the rest unscored instead of waiting for its reset")  # fmt: skip
    p.add_argument("--max-wait", default="6h", metavar="DURATION",
                   help="longest wait for a usage limit to reset (default 6h; e.g. 90m, 1h30m)")  # fmt: skip


def _speed_flags(p, gate: bool = False) -> None:
    p.add_argument("--concurrency", type=int, metavar="N",
                   help="agent runs (and scorer calls) at once; the agent must be thread-safe above 1 "
                        "(default: [concurrency] runs in fiden.toml, else the project's workers). Model calls "
                        "are also limited per provider: [concurrency] in fiden.toml, $FIDEN_CLAUDE_CODE_WORKERS")  # fmt: skip
    if gate:
        stop = p.add_mutually_exclusive_group()
        stop.add_argument("--sequential", action="store_true",
                          help="stop the gate as soon as the evidence is clear either way (group-sequential "
                               "sign test at the same alpha; see docs/guides/fast-gates.md). Default: stop only when the "
                               "fixed gate's verdict is already certain")  # fmt: skip
        stop.add_argument("--no-early-stop", action="store_true",
                          help="run the candidate on every test group, even once the verdict is certain")  # fmt: skip


def _design_flag(p) -> None:
    # not argparse choices: `--design default` (fiden 0.1's name) gets a message saying what it became
    p.add_argument("--design", metavar="{paired-v2,paired-v1}",
                   help="the gate's design (default: [gate] design in fiden.toml, else paired-v2). paired-v2 plans "
                        "each case's trials from stored runs, pools stored base runs behind a drift check (opt-in, [gate] pool = true), "
                        "interleaves the two arms and decides with a stratified permutation test; paired-v1, "
                        "fiden 0.1's default, decides with the bootstrap CI and sign test and stops early; see "
                        "docs/guides/fast-gates.md")  # fmt: skip


def _design(a) -> dict:
    """run_gate's design arguments: --design, else [gate] design in fiden.toml, else the default."""
    from fiden.evals.design import design_args

    flag = getattr(a, "design", None)
    try:
        return design_args(getattr(_settings(a), "gate", None), flag)
    except (TypeError, ValueError) as exc:
        raise SystemExit(f"fiden: {'--design' if flag else '[gate]'}: {exc}") from None


def _early_stop(a) -> str:
    return (
        "sequential"
        if getattr(a, "sequential", False)
        else "off"
        if getattr(a, "no_early_stop", False)
        else "exact"
    )


def _timing_lines(timing: dict) -> list[str]:
    from fiden.evals.timing import lines

    return lines(timing) if timing else []


def _held_out(a, command: str) -> None:
    """Refuse the test split (`--split test` or `all`) unless `--allow-test` says so. These commands
    record no look: what they show of the test split is seen for free, and a change made from it is
    then gated on cases it was fitted to."""
    if a.split in ("test", "all") and not a.allow_test:
        raise SystemExit(f"fiden {command}: --split {a.split} shows the gate's test split, and {command} records "
                         "no look at it (a change fitted to what it shows would be gated on the same cases). "
                         "Use --split val (or train), or pass --allow-test if you mean to")  # fmt: skip


def _component_project(a, project):
    """With --component NAME: the project narrowed to that component (`fiden.components`), from the
    base config's recorded runs in --component-traces, graded by a component judge. Returns
    (project, the recorded runs), or (project, None) without --component."""
    name = getattr(a, "component", None)
    if not name:
        return project, None
    from fiden.components import base_runs, component_judge, component_project, load_rubric, rubric_file

    if not a.component_traces:
        raise SystemExit("fiden: --component needs --component-traces: recorded runs of the base config "
                         "on every split (e.g. from fiden eval --traces)")  # fmt: skip
    traces, other = base_runs(project, TraceStore(a.component_traces).load())
    if other:
        print(f"[fiden] {other} runs in {a.component_traces} used another config than the base: left out")
    judge = _private(make_llm(a.judge or a.llm), a)
    path = Path(a.rubric) if a.rubric else rubric_file(project, name)
    try:
        criteria, drafted = load_rubric(path, judge, project, name)
        scorer = component_judge(judge, name, criteria, policy=project.behavior)
        narrowed = component_project(project, name, traces, scorer, calls=a.calls)
    except ValueError as exc:
        raise SystemExit(f"fiden: {exc}") from None
    if drafted:
        print(f"[fiden] drafted the {name} judge's rubric in {path}; review it (it is fixed from now on):")
        for line in criteria:
            print(f"[fiden]   - {line}")
    n = {s: len(narrowed.splits()[s]) for s in ("train", "val", "test")}
    print(f"[fiden] component {name}: {n['train']} train / {n['val']} val / {n['test']} test calls from "
          f"{len(traces)} recorded runs; only {', '.join(narrowed.space.names)} may change; "
          f"guard: the {len(narrowed.guards[0].cases)} end-to-end test cases")  # fmt: skip
    return narrowed, traces


def _component_flags(p, optimize: bool = True) -> None:
    p.add_argument("--component", metavar="NAME",
                   help="optimize/gate one component: its own calls, upstream replayed, end-to-end test set as a guard")  # fmt: skip
    p.add_argument("--component-traces", metavar="FILE", type=existing_file,
                   help="recorded runs of the base config on every split: the component's cases come from them")  # fmt: skip
    p.add_argument("--judge", metavar="SPEC", help="the component judge's model (default: --llm)")
    p.add_argument("--rubric", metavar="FILE",
                   help="the component judge's criteria, one per '- ' line (default: drafted into "
                        ".fiden/components/NAME/rubric.md)")  # fmt: skip
    p.add_argument("--calls", choices=["each", "first"], default="each",
                   help="a case per call to the component, or per run's first call")  # fmt: skip
    if optimize:
        p.add_argument("--rerun-base", action="store_true",
                       help="run the base config on the component's cases instead of reusing the recorded runs")  # fmt: skip


def _sanity(traces) -> list[str]:
    from fiden.evals.sanity import scorer_warnings

    return scorer_warnings(traces)


def _when(text: str, now: float) -> float:
    """`7d`, `36h` (that long ago) or an ISO date/time, as a Unix time."""
    from fiden.limits import parse_duration
    from fiden.tracing.sources._common import parse_time

    try:
        return now - parse_duration(text)
    except ValueError:
        t = parse_time(text)
        if not t:
            raise SystemExit(
                f"not a time: {text!r} (e.g. 7d, 36h, 2026-12-01 or 2026-12-01T09:00:00Z)"
            ) from None
        return t


@contextlib.contextmanager
def _cached_on_interrupt(workdir: str | Path) -> Iterator[None]:
    """On Ctrl-C, say what the interrupted command kept: the agent runs it finished are in the run
    cache, and the same command run again reuses them instead of running them again."""
    from fiden.optimize.cache import ResultCache

    cache = ResultCache(workdir)
    before = cache.count()
    try:
        yield
    except KeyboardInterrupt:
        made = cache.count() - before
        if made > 0:
            print(f"fiden: {made} agent run{'s' if made != 1 else ''} finished before the interrupt are cached "
                  f"in {cache.root}: run the same command again and they are reused, not run again",
                  file=sys.stderr)  # fmt: skip
        else:
            print("fiden: no agent run had finished, so none is cached", file=sys.stderr)
        raise
