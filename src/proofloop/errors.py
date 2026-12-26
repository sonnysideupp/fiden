"""Errors that mean "this could not be measured", as opposed to "the agent got it wrong"."""


class Unavailable(RuntimeError):
    """The system under test could not be run: a model budget or usage quota ran out, or a provider
    is down. Raise it (or let it propagate) from inside an agent and proofloop leaves the case
    unscored instead of counting a failure, and a gate with unscored test cases is inconclusive."""


def unavailable_cause(exc: BaseException) -> Unavailable | None:
    """The Unavailable behind `exc`, if any: agents often wrap the errors of what they call."""
    seen = set()
    while exc is not None and id(exc) not in seen:
        if isinstance(exc, Unavailable):
            return exc
        seen.add(id(exc))
        exc = exc.__cause__ or exc.__context__
    return None
