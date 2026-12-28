"""Re-running failures: which repeat and which were chance."""

from fiden import cli
from fiden.cluster import cluster_failures, failure_rates
from fiden.tracing.span import Trace
from fiden.tracing.store import TraceStore

PROJECT_PY = """
import fiden as fd

SEEN = {}

def build(cfg):
    def run(q):
        SEEN[q] = SEEN.get(q, 0) + 1
        if q == "always":
            return {"answer": "wrong"}
        if q == "once" and SEEN[q] == 1:  # fails on its first run only
            return {"answer": "wrong"}
        return {"answer": q}
    return run

def exact(case, out, trace):
    return fd.Score(1.0 if out["answer"] == case.expected else 0.0, out["answer"] == case.expected,
                    "" if out["answer"] == case.expected else "said wrong")

def project():
    cases = [fd.Case(q, {"q": q}, q) for q in ["always", "once", "fine1", "fine2"]]
    return fd.Project("flaky", build, {}, cases, exact, fd.SearchSpace([]), fractions=(1.0, 0.0, 0.0))
"""


def _t(tid, case, passed):
    return Trace(tid, "run", {}, {}, case_id=case, outcome={"passed": passed, "detail": "said wrong"})


def test_failure_rates_and_clustering_only_repeating_failures():
    traces = [
        _t("1", "a", False),
        _t("2", "a", False),
        _t("3", "a", True),
        _t("4", "b", False),
        _t("5", "b", True),
        _t("6", "b", True),
        _t("7", "c", False),
    ]
    assert failure_rates(traces) == {"a": (2, 3), "b": (1, 3)}  # c ran once: no evidence
    (c,) = cluster_failures(traces, min_fail_rate=0.5)
    assert c.case_ids == ["a", "c"] and c.size == 2  # once per case; the chance failure (b) is out
    assert c.rates == {"a": (2, 3)} and abs(c.fail_rate - 2 / 3) < 1e-9
    assert c.to_dict()["fail_rates"] == {"a": [2, 3]}
    assert cluster_failures(traces)[0].size == 4  # without a floor: every failed run, as before


def test_eval_repeat_failures_separates_repeating_failures_from_chance(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "proj.py").write_text(PROJECT_PY)
    code = cli.main(
        [
            "eval",
            "proj.py:project",
            "--split",
            "all",
            "--spend-test-look",
            "--repeat-failures",
            "2",
            "--traces",
            "t.jsonl",
            "--no-cache",
        ]
    )
    out = capsys.readouterr().out
    assert code == 0 and "2/4 passed" in out
    assert "re-ran 2 failing cases 2x more: 1 fail again" in out and "1 look like chance" in out
    assert "chance: once failed 1 of 3 runs" in out
    assert "(fails 100% of runs)" in out
    traces = TraceStore(tmp_path / "t.jsonl").load()
    assert failure_rates(traces) == {"always": (3, 3), "once": (1, 3)}
    assert cli.main(["clusters", "t.jsonl", "--min-fail-rate", "0.5"]) == 0
    assert "1 cases failing at least 50% of their runs" in capsys.readouterr().out


def test_dashboard_shows_which_failures_repeat(tmp_path, monkeypatch, capsys):
    from fiden import settings
    from fiden.review import App

    monkeypatch.chdir(tmp_path)
    (tmp_path / "proj_dash.py").write_text(PROJECT_PY)  # its own module: SEEN starts empty
    (tmp_path / "fiden.toml").write_text('project = "proj_dash.py:project"\ntraces = "t.jsonl"\n')
    assert (
        cli.main(["eval", "--split", "all", "--spend-test-look", "--repeat-failures", "2", "--no-cache"]) == 0
    )
    d = App(settings.load(tmp_path)).dashboard()
    assert d["repeated"] and d["flaky"] == ["once"]
    (ft,) = d["failure_types"]
    assert ft["cases"] == ["always"] and ft["fail_rate"] == 1.0
