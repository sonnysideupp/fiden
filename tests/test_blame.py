"""Blame by counterfactual swap: which component caused each failure."""

import json

import component_support as cs
import pytest

import fiden as fd
from fiden.blame import Blame, answers, blame, components_of
from fiden.cluster import cluster_failures
from fiden.tracing.recorder import component_spans

STRONGER = {"drafter": {"drafter_model": "strong"}, "reviewer": {"reviewer_model": "strong"}}


@pytest.fixture(autouse=True)
def _reset():
    cs.LIVE.update(drafter=0, reviewer=0)


def _runs(tmp_path, n=10):
    """Base runs of the first n tickets, plus a passing run of each with both agents strong."""
    p = cs.project(tmp_path)
    which = p.cases[:n]
    strong = {**p.base_config, "drafter_model": "strong", "reviewer_model": "strong"}
    return p, cs.record(p, which=which) + cs.record(p, strong, which=which)


def test_blame_finds_the_component_each_failure_comes_from(tmp_path):
    p, traces = _runs(tmp_path)
    cs.LIVE.update(drafter=0, reviewer=0)
    result = blame(p, traces, stronger=STRONGER)
    assert result.components == ["drafter", "reviewer"]
    # 10 tickets: 2 hard (drafter), 4 picky (reviewer), 2 hard picky (both), 2 plain (pass)
    assert len(result.failing) == 8 and len(result.runs) == 16
    rates = result.rates()
    assert (rates["drafter"].fixed, rates["drafter"].tried) == (2, 8)
    assert (rates["reviewer"].fixed, rates["reviewer"].tried) == (4, 8)
    assert rates["reviewer"].ci_low < 0.5 < rates["reviewer"].ci_high
    a = result.attribution()
    assert a["only"] == {"drafter": 2, "reviewer": 4} and a["several"] == 0
    assert a["shared"] == 2  # hard picky: no single swap fixes it
    assert sorted(t.case_id for t in traces if t.trace_id in a["shared_runs"]) == ["t4", "t9"]
    # the drafter's swap used the passing run's draft; the reviewer answers, so it ran stronger instead
    assert rates["drafter"].sources == {"passing": 8} and rates["reviewer"].sources == {"stronger": 8}
    # swapping the drafter never ran it; the reviewer's swap replayed the drafter
    assert cs.LIVE["drafter"] == 0 and cs.LIVE["reviewer"] == 8 + 8
    assert result.cost == {"planned": 16, "made": 16, "cached": 0, "over_budget": 0, "max_runs": None}
    text = result.render()
    assert "shared blame): 2" in text and "reviewer" in text


def test_blame_reuses_the_result_cache_and_caps_runs_made(tmp_path):
    p, traces = _runs(tmp_path)
    small = blame(p, traces, stronger=STRONGER, max_runs=5)
    assert len(small.failing) == 2 and small.cost["made"] == 4 and small.skipped["over --max-runs"] == 12
    # the runs are spread over case groups: two different tickets
    assert len({r.case for r in small.runs}) == 2
    cs.LIVE.update(drafter=0, reviewer=0)
    full = blame(p, traces, stronger=STRONGER)
    assert full.cost["made"] == 12 and full.cost["cached"] == 4
    again = blame(p, traces, stronger=STRONGER, max_runs=0)  # everything is cached: nothing to make
    assert again.cost["made"] == 0 and again.cost["cached"] == 16 and again.rates() == full.rates()
    plan = blame(p, traces, stronger=STRONGER, dry_run=True)
    assert plan.runs == [] and plan.cost["to_make"] == 0 and plan.cost["cached"] == 16


def test_known_good_sources_in_order_and_fixtures(tmp_path):
    p = cs.project(tmp_path)
    base = cs.record(p, which=p.cases[:5])
    # no passing run and no stronger config: nothing to swap in
    none = blame(p, base, dry_run=True)
    assert none.cost["planned"] == 0
    assert any("its output is the answer" in r for r in none.skipped)
    # a person's fixture for t2 (picky): the reviewer's reply
    fixtures = {("t2", "reviewer"): ["answer: w2"], ("t1", "drafter"): ["answer: w1"]}
    result = blame(p, base, sources=("fixture",), fixtures=fixtures)
    by = {(r.case, r.component): r for r in result.runs}
    assert by[("t2", "reviewer")].fixed == 1.0 and by[("t2", "reviewer")].source == "fixture"
    assert by[("t1", "drafter")].fixed == 1.0 and by[("t1", "drafter")].swapped == 1
    with pytest.raises(ValueError, match="unknown"):
        blame(p, base, sources=("oracle",))
    with pytest.raises(ValueError, match="not in the base config"):
        blame(p, base, stronger={"reviewer": {"reviewer_size": "xl"}})


def test_control_reruns_measure_chance(tmp_path):
    p, traces = _runs(tmp_path)
    result = blame(p, traces, stronger=STRONGER, control=True)
    chance = result.rates("rerun")
    assert chance["reviewer"].rate == 0 and chance["drafter"].rate == 0  # deterministic agents
    assert len(result.runs) == 32 and "re-run as is" in result.render()
    assert result.rates()["reviewer"].tried == 8  # controls are not blame


def test_answers_and_components_of():
    class Crew(cs.Crew):
        @fd.agent(name="crew")
        def run(self, question):
            return super().run(question)

    with fd.trace() as t:
        fd.tracing.set_output(t, Crew(cs.BASE).run("picky ticket about w"))
    assert components_of([t]) == ["drafter", "reviewer"]  # not the entry point
    assert answers(t, "reviewer") and answers(t, "crew") and not answers(t, "drafter")


def test_manager_and_repeated_calls(tmp_path):
    """A manager asks a researcher twice; the second answer is the bad one. A passing run's answers
    are swapped in by order of the calls from the manager."""

    class Team:
        def __init__(self, cfg):
            self.cfg = cfg

        @fd.agent(name="researcher")
        def research(self, q):
            bad = "again" in q and self.cfg["mode"] == "lazy"
            return "dunno" if bad else f"fact:{q.split()[0]}"

        @fd.agent(name="manager")
        def run(self, question):
            a = self.research(question)
            b = self.research(question + " again")
            return f"{a}+{b}"

    p = fd.Project("team", lambda cfg: Team(cfg).run, {"mode": "lazy"},
                   [fd.Case("c", {"question": "x"}, "fact:x+fact:x")], lambda c, o, t: o == c.expected,
                   fd.SearchSpace([fd.Param("mode", ["lazy", "keen"], component="researcher")]),
                   code_version="t", workdir=str(tmp_path))  # fmt: skip
    from fiden.evals.runner import evaluate

    traces = evaluate(p.build, p.base_config, p.cases, p.scorer).traces
    traces += evaluate(p.build, {"mode": "keen"}, p.cases, p.scorer).traces
    assert [t.passed for t in traces] == [False, True]
    result = blame(p, traces)
    assert result.components == ["researcher"]
    (run,) = result.runs
    assert run.fixed == 1.0 and run.swapped == 2 and run.live == 0
    assert len(component_spans(traces[0], "researcher")) == 2


def test_blame_saves_and_annotates_clusters(tmp_path):
    p, traces = _runs(tmp_path)
    result = blame(p, traces, stronger=STRONGER)
    path = tmp_path / "blame.json"
    result.save(path)
    back = Blame.load(path)
    assert back.attribution() == result.attribution()
    data = json.loads(path.read_text())
    assert data["rates"]["reviewer"]["tried"] == 8 and data["attribution"]["shared"] == 2
    clusters = {c.label: c for c in cluster_failures(traces, blame=back)}
    assert clusters["labelled: notes leaked"].cause == "caused by reviewer (67%, 4 of 6)"
    assert clusters["labelled: wrong answer"].cause == "caused by drafter (100%, 2 of 2)"
    assert clusters["labelled: notes leaked"].to_dict()["blame"] == {
        "drafter": [0.0, 6],
        "reviewer": [4.0, 6],
    }
