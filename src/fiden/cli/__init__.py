"""The `fiden` command line: `run` (the console script) and `main`.

The parser is built in `fiden.cli._parser` from one module per command group, each with a
`register(sub)`; the helpers they share live in `fiden.cli._common`. The usage overview is
`fiden --help` (the docstring of `fiden.cli._parser`)."""

from __future__ import annotations

import sys

from fiden.cli._common import _private, _settings, _when, make_llm
from fiden.cli._parser import build
from fiden.cli.judge import cmd_judge_label, cmd_judge_queue
from fiden.cli.loop import _loop
from fiden.cli.monitor import _improve_cases, _monitor_policy
from fiden.cli.optimize import make_proposers

# what other modules (fiden.onboard.cli) and tests use from `fiden.cli`; a test that patches one
# patches the module that looks it up (`fiden.cli.tests.make_llm`, say), not this re-export
__all__ = [
    "_improve_cases",
    "_loop",
    "_monitor_policy",
    "_private",
    "_settings",
    "_when",
    "cmd_judge_label",
    "cmd_judge_queue",
    "main",
    "make_llm",
    "make_proposers",
    "run",
]


def main(argv: list[str] | None = None) -> int:
    from fiden import footprint

    footprint.start()  # before the project loads: what its runs read, for carrying a verdict (fiden.evals.carry)
    a = build().parse_args(argv)
    try:
        return a.fn(a)
    finally:
        b = getattr(a, "_budget", None)
        if b is not None and b.calls:
            print(b.summary(), file=sys.stderr)


def _stop_sides_on_signals() -> None:
    """Ctrl-C and SIGTERM first stop the code-change sides' subprocesses (`fiden.certify.stop_children`),
    then interrupt: the runs are made in worker threads, which wait for their subprocess, so an interrupt
    alone would wait for every run in flight, and SIGTERM alone would leave them running."""
    import signal
    import threading

    if threading.current_thread() is not threading.main_thread():
        return

    def stop(signum, _frame):
        from fiden.certify import stop_children

        stop_children()
        raise KeyboardInterrupt

    signal.signal(signal.SIGINT, stop)
    signal.signal(signal.SIGTERM, stop)


def _named_missing(exc: BaseException, argv: list[str]) -> str | None:
    """The path, if `exc` says a file is missing and that file is one the user named in `argv` (as
    an argument, or a `--flag=value`). Commands check their input files up front; this catches any
    they read later."""
    if not isinstance(exc, FileNotFoundError) or not exc.filename:
        return None
    from pathlib import Path

    missing = Path(str(exc.filename))
    for token in argv:
        for value in (token, token.partition("=")[2]):
            if value and (Path(value) == missing or Path(value).resolve() == missing.resolve()):
                return value
    return None


def run(argv: list[str] | None = None) -> int:
    """The `fiden` command: `main`, with every way out mapped to an exit code that cannot be read as
    a verdict (`fiden.exit_codes`): a usage or configuration error is 64, a crash 70 (with its
    traceback), Ctrl-C 130. Only a finished verdict exits 0 to 3."""
    from fiden import exit_codes
    from fiden.errors import Refused, is_network
    from fiden.project import ImportFailed

    _stop_sides_on_signals()
    try:
        return main(argv)
    except SystemExit as exc:
        if exc.code is None or isinstance(exc.code, int):
            return exc.code or 0
        print(exc.code, file=sys.stderr)  # a message: fiden refused to run or to finish
        # ... because of something to correct (64), or because a service could not be reached (70)
        return exit_codes.INTERNAL if is_network(exc) else exit_codes.USAGE
    except Refused as exc:  # fiden refused to run (a damaged store, splits not recorded): not a crash
        print(exc, file=sys.stderr)
        return exit_codes.USAGE
    except ImportFailed as exc:  # the user's module raised on import: their error, with its traceback
        import traceback

        cause = exc.__cause__ or exc
        traceback.print_exception(type(cause), cause, cause.__traceback__)
        print(f"fiden: {exc}", file=sys.stderr)
        return exit_codes.INTERNAL
    except KeyboardInterrupt:
        print("fiden: interrupted", file=sys.stderr)
        return exit_codes.INTERRUPTED
    except Exception as exc:  # noqa: BLE001 - any crash: never 1 (REJECTED) or 2 (INCONCLUSIVE)
        import traceback

        missing = _named_missing(exc, sys.argv[1:] if argv is None else argv)
        if missing:  # a file the user named on the command line is not there: their mistake, not a crash
            print(f"fiden: no such file: {missing}", file=sys.stderr)
            return exit_codes.USAGE

        traceback.print_exc()
        print(f"fiden: internal error (exit {exit_codes.INTERNAL}); the traceback is above", file=sys.stderr)
        return exit_codes.INTERNAL
