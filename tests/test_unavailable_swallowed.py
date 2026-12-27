import fiden as fd
from fiden.errors import Unavailable
from fiden.evals.runner import run_case
from fiden.optimize.engine import gate_line


def test_a_quota_error_the_agent_swallows_leaves_the_case_unscored_not_failed():
    def agent(q):
        try:
            raise Unavailable("Claude plan usage limit reached: resets 8:50am")
        except Unavailable:
            return "unknown"  # what agent frameworks do: catch the step error and answer anyway

    t = run_case(agent, fd.Case("c", {"q": "x"}), lambda c, o, t: fd.Score(0.0, False, "wrong"))
    assert t.outcome["passed"] is None and t.outcome["unavailable"]
    assert "usage limit" in t.outcome["detail"]


def test_a_case_with_no_unavailable_is_scored_as_usual():
    t = run_case(lambda q: "ok", fd.Case("c", {"q": "x"}), lambda c, o, t: fd.Score(1.0, True, ""))
    assert t.outcome["passed"] is True


def test_the_gate_line_says_why_nothing_was_compared():
    class PR:
        n, baseline, candidate = 0, 0.0, 0.0

    class Run:
        def __init__(self, traces):
            self.traces = traces

    t = run_case(
        lambda q: (_ for _ in ()).throw(Unavailable("quota")), fd.Case("c", {"q": "x"}), lambda *a: None
    )
    line = gate_line(PR(), Run([t]), Run([t]))
    assert line.startswith("nothing to compare: 2 of 2 test runs could not be run") and "0.0%" not in line
