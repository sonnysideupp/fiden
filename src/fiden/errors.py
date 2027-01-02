"""Errors that mean "this could not be measured", as opposed to "the agent got it wrong"."""

from __future__ import annotations

import threading
import time

_lock = threading.Lock()
# (monotonic time, message, reset time or None) of every Unavailable raised in this process
_events: list[tuple[float, str, float | None]] = []


class Unavailable(RuntimeError):
    """The system under test could not be run: a model budget or usage quota ran out, or a provider
    is down. Raise it (or let it propagate) from inside an agent and fiden leaves the case
    unscored instead of counting a failure, and a gate with unscored test cases is inconclusive.

    Agent frameworks often catch a model's errors and carry on (a step error, a retry, a final answer
    of "I could not do this"), so the error may never reach fiden. Each Unavailable is therefore also
    recorded when it is raised, and a case during which one was raised is left unscored even if the
    agent swallowed it (`raised_since`).

    `resets_at` is when the limit lifts (a Unix time), if known: given, or read from the message
    ("... resets 8:50am (America/New_York)", see `fiden.limits.reset_time`). Long evaluations can
    then wait for it and rerun what it left unscored. fiden's own budgets (messages starting
    "budget:") never carry one: they don't come back by waiting."""

    def __init__(self, *args: object, resets_at: float | None = None):
        super().__init__(*args)
        if str(self).startswith("budget:"):
            resets_at = None
        elif resets_at is None:
            from fiden.limits import reset_time

            resets_at = reset_time(str(self))
        self.resets_at = resets_at
        with _lock:
            _events.append((time.monotonic(), str(self)[:300], resets_at))
            del _events[:-1000]


class Refused(RuntimeError):
    """fiden refused to run, for a reason the message states with what to do about it: not a crash of
    fiden or of the project's code. The command line prints the message and exits 64
    (`fiden.exit_codes.USAGE`), never a verdict's code."""


class StoreCorrupt(Refused):
    """A SQLite file in the work dir (`verdicts.sqlite`, `cache/runs.sqlite`) is not SQLite or is
    damaged. The message names it and how to recover; fiden never moves or rewrites it on its own
    (see `fiden.dbfile`)."""

    def __init__(self, message: str, path=None):
        super().__init__(message)
        self.path = path


class SplitsNotRecorded(Refused):
    """A run would be made on cases whose split assignment fiden cannot record in the work dir's
    evidence store (read-only, or not a usable SQLite file). The record is what keeps a case on its
    split as cases are added (`fiden.project.Project.keep_splits`), so fiden refuses to run rather
    than use an assignment it may not be able to reproduce."""


class TracesUnreadable(Refused, ValueError):
    """A file read as traces is not JSON Lines of traces (not text, a line that is not JSON, or a
    record that is not a trace). The message names the file and the line, and quotes none of it: the
    file may be one that was named by mistake, such as a `.env`."""


class ProviderError(RuntimeError):
    """A model provider failed the request for a reason that is the provider's, not the request's: a
    5xx or an overload that retries did not get past. fiden's own model clients raise it, so a gate
    can tell the provider's outage (left out, `fiden.evals.exclusion`) from the agent's failure."""


class ModelTimeoutError(ProviderError):
    """A model call that stalled (no output for longer than its inactivity limit) or ran past its time
    limit, and was stopped. A provider's failure, and a transient one: the run it was part of is left
    out and run again (`fiden.attribution`: network), never scored as the agent's failure."""


class ScorerUnavailable(RuntimeError):
    """The scorer could not score this output, for a reason that is not the output: a judge model's
    provider is down, a database the scorer checks against is unreachable. Raise it from a scorer
    and the run is left out of the comparison (on that side; see `fiden.evals.exclusion`), instead of
    scoring the output at the bottom of the scale.

    Any other exception a scorer raises is a failure of the output it was given: a SQL or JSON
    scorer that chokes on malformed output is scoring that output, and the gate counts it."""


def scorer_unavailable(exc: BaseException) -> BaseException | None:
    """The ScorerUnavailable, or the fiden `Unavailable` or `ProviderError` (a model of fiden's own that
    a judge called ran out or is down), behind `exc`, if any."""
    seen = set()
    while exc is not None and id(exc) not in seen:
        if isinstance(exc, (ScorerUnavailable, Unavailable, ProviderError)):
            return exc
        seen.add(id(exc))
        exc = exc.__cause__ or exc.__context__
    return None


def raised_since(t0: float) -> str | None:
    """The latest Unavailable raised in this process at or after monotonic time `t0`, if any. With
    concurrent cases this can't tell which case hit it, so every case running then is left unscored:
    an unscored case costs a rerun, a wrongly failed one corrupts the comparison."""
    last = last_raised_since(t0)
    return last[0] if last else None


def last_raised_since(t0: float) -> tuple[str, float | None] | None:
    """(message, reset time or None) of the latest Unavailable raised at or after `t0`, if any."""
    with _lock:
        if _events and _events[-1][0] >= t0:
            return _events[-1][1], _events[-1][2]
    return None


def unavailable_cause(exc: BaseException) -> Unavailable | None:
    """The Unavailable behind `exc`, if any: agents often wrap the errors of what they call."""
    seen = set()
    while exc is not None and id(exc) not in seen:
        if isinstance(exc, Unavailable):
            return exc
        seen.add(id(exc))
        exc = exc.__cause__ or exc.__context__
    return None


def is_network(exc: BaseException | None) -> bool:
    """Whether `exc`, or an exception it was raised from or while handling (its `__cause__` or
    `__context__`, even under `raise ... from None`), is a network failure: a request that got no
    usable response (`fiden.tracing.http_api.APIError.network`). The command line exits 70 for one
    (`fiden.exit_codes.INTERNAL`), never 64: there is nothing in the command to correct."""
    seen: set[int] = set()
    while exc is not None and id(exc) not in seen:
        seen.add(id(exc))
        if getattr(exc, "network", False) is True:
            return True
        exc = exc.__cause__ or exc.__context__
    return False
