"""Errors that mean "this could not be measured", as opposed to "the agent got it wrong"."""

from __future__ import annotations

import threading
import time

_lock = threading.Lock()
_events: list[tuple[float, str]] = []  # (monotonic time, message) of every Unavailable raised in this process


class Unavailable(RuntimeError):
    """The system under test could not be run: a model budget or usage quota ran out, or a provider
    is down. Raise it (or let it propagate) from inside an agent and fiden leaves the case
    unscored instead of counting a failure, and a gate with unscored test cases is inconclusive.

    Agent frameworks often catch a model's errors and carry on (a step error, a retry, a final answer
    of "I could not do this"), so the error may never reach fiden. Each Unavailable is therefore also
    recorded when it is raised, and a case during which one was raised is left unscored even if the
    agent swallowed it (`raised_since`)."""

    def __init__(self, *args: object):
        super().__init__(*args)
        with _lock:
            _events.append((time.monotonic(), str(self)[:300]))
            del _events[:-1000]


def raised_since(t0: float) -> str | None:
    """The latest Unavailable raised in this process at or after monotonic time `t0`, if any. With
    concurrent cases this can't tell which case hit it, so every case running then is left unscored:
    an unscored case costs a rerun, a wrongly failed one corrupts the comparison."""
    with _lock:
        for at, msg in reversed(_events):
            if at >= t0:
                return msg
            break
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
