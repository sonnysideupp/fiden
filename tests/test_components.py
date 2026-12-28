"""Testing one component alone: holding the upstream fixed, swapping a component's outputs, cases
from one component's calls, a component judge, and optimizing one component with the end-to-end
test set as a guard."""

import json

import component_support as cs
import pytest

import fiden as fd
from fiden.components import (
    component_judge,
    component_project,
    component_suite,
    component_view,
    draft_rubric,
    load_rubric,
    seed_base,
)
from fiden.evals import cases_from_spans
from fiden.evals.costs import run_metrics
from fiden.evals.gate import project_fingerprint
from fiden.llm import ScriptedChat
from fiden.optimize import Optimizer, SweepProposer
from fiden.tracing.recorder import Cassette, Swap, upstream_names


@pytest.fixture(autouse=True)
def _reset():
    cs.LIVE.update(drafter=0, reviewer=0)


# -- holding the upstream fixed -------------------------------------------------------------------
class Manager:
    """A manager that asks a researcher twice, and a writer that delegates a question back to it."""

    @fd.agent(name="researcher")
    def research(self, q: str) -> str:
        cs.LIVE["drafter"] += 1
        return f"facts about {q}"

    @fd.llm(name="decide")
    def decide(self, notes: str) -> str:
        return "enough" if notes.count("facts") >= 2 else "more"

    @fd.agent(name="writer")
    def write(self, notes: str) -> str:
        cs.LIVE["reviewer"] += 1
        return f"report({notes}|{self.research('a detail')})"

    @fd.agent(name="manager")
    def run(self, topic: str) -> str:
        notes = self.research(topic)
        if self.decide(notes) == "more":
            notes += " " + self.research(topic + " again")
        return self.write(notes)


def _recorded(topic="cats"):
    with fd.trace(inputs={"topic": topic}) as t:
        fd.tracing.set_output(t, Manager().run(topic))
    return t


def test_upstream_names_hold_what_ran_before_and_never_the_callers():
    t = _recorded()
    assert upstream_names(t, "writer") == {"researcher", "decide"}  # not "manager": writer runs inside it
    assert upstream_names(t, "researcher", call=1) == {"researcher", "decide"}  # its own first call
    assert upstream_names(t, "researcher") == set()
    with pytest.raises(ValueError, match="3 call"):
        upstream_names(t, "researcher", call=5)


def test_upstream_cassette_replays_before_the_component_and_runs_it_and_what_follows_live():
    t = _recorded()
    cs.LIVE.update(drafter=0, reviewer=0)
    with fd.trace(inputs={"topic": "cats"}, cassette=Cassette.upstream(t, "writer")) as again:
        out = Manager().run("cats")
    assert out == fd.tracing.plain(t.output)
    by = [(s.name, s.replay) for s in again.spans]
    assert by[:3] == [("manager", None), ("researcher", "hit"), ("decide", "hit")]
    assert ("writer", None) in by
    # the writer's question back to the researcher is downstream of the writer: live, and no replay miss
    assert by[-1] == ("researcher", None)
    assert again.meta["replay"] == {"hits": 3, "misses": 0}  # researcher twice and decide, upstream
    assert cs.LIVE == {"drafter": 1, "reviewer": 1}


def test_holding_a_later_call_replays_the_earlier_ones():
    t = _recorded()
    with fd.trace(inputs={"topic": "cats"}, cassette=Cassette.upstream(t, "researcher", call=1)) as again:
        Manager().run("cats")
    first, second = [s for s in again.spans if s.name == "researcher"][:2]
    assert first.replay == "hit" and second.replay is None


def test_a_replayed_component_brings_its_recorded_steps_with_it():
    class Agent:
        @fd.tool(name="search")
        def search(self, q):
            return f"doc for {q}"

        @fd.llm(name="model")
        def think(self, q):
            return q.upper()

        @fd.agent(name="drafter")
        def draft(self, q):
            return self.think(self.search(q))

        @fd.agent(name="reviewer")
        def review(self, d):
            return d + "!"

        def run(self, q):
            return self.review(self.draft(q))

    with fd.trace() as t:
        Agent().run("x")
    with fd.trace(cassette=Cassette.upstream(t, "reviewer")) as again:
        Agent().run("x")
    copied = [s for s in again.spans if s.attrs.get("replayed")]
    assert [(s.kind, s.name) for s in copied] == [("tool", "search"), ("llm", "model")]
    drafter = again.find(name="drafter")[0]
    assert all(s.parent_id == drafter.span_id for s in copied)  # same tree, under the replayed call
    # a judge reading tool results still sees the upstream's; cost counts only what ran
    assert fd.tracing.plain(copied[0].output) == "doc for x"
    assert run_metrics(again)["llm_calls"] == 0 and again.meta["replay"]["hits"] == 1
    # a swapped-in call from another run brings that run's steps, under the swapped call
    with fd.trace() as other:
        Agent().run("y")
    swap = Swap.from_trace(other, "drafter")
    with fd.trace(cassette=Cassette.upstream(t, "drafter").with_swap("drafter", swap)) as swapped:
        assert Agent().run("x") == "DOC FOR Y!"
    steps = [fd.tracing.plain(s.output) for s in swapped.spans if s.attrs.get("replayed")]
    assert steps == ["doc for y", "DOC FOR Y"]


# -- swaps ----------------------------------------------------------------------------------------
def test_swap_matches_calls_by_order_per_caller():
    passing, failing = _recorded("dogs"), _recorded("cats")
    cs.LIVE.update(drafter=0, reviewer=0)
    swap = Swap.from_trace(passing, "researcher")
    assert [o[0] for o in swap.outputs] == ["manager", "manager", "writer"]
    with fd.trace(cassette=Cassette.upstream(failing, "researcher").with_swap("researcher", swap)) as t:
        out = Manager().run("cats")
    assert out == "report(facts about dogs facts about dogs again|facts about a detail)"
    assert [s.replay for s in t.find(name="researcher")] == ["swap"] * 3
    assert cs.LIVE["drafter"] == 0  # every researcher call was swapped


def test_swap_runs_a_call_with_no_counterpart_live_and_marks_it():
    swap = Swap.of(["only one"])
    with fd.trace(cassette=Cassette().with_swap("researcher", swap)) as t:
        Manager().run("cats")
    calls = t.find(name="researcher")
    assert calls[0].replay == "swap" and calls[1].replay is None
    assert "ran live" in calls[1].attrs["swap"]
    assert t.meta["replay"]["swaps"] == 1


def test_swap_by_key_needs_the_same_inputs():
    rec = _recorded("cats")
    swap = Swap.from_trace(rec, "researcher", match="key")
    with fd.trace(cassette=Cassette().with_swap("researcher", swap)) as t:
        Manager().run("dogs")
    assert [s.replay for s in t.find(name="researcher")] == [None, None, "swap"]  # only 'a detail' matched
    with pytest.raises(ValueError, match="match"):
        Swap([], match="nearest")


# -- cases from one component's calls -------------------------------------------------------------
def test_cases_from_spans_keep_groups_and_pin_splits(tmp_path):
    p = cs.project(tmp_path)
    traces = cs.record(p, trials=2)
    splits = p.splits()
    all_ = cases_from_spans(traces, "reviewer", cases=splits)
    assert len(all_) == len(traces)  # one call each
    by_source = {t.trace_id: t for t in traces}
    for c in all_:
        src = by_source[c.meta["source_trace"]]
        assert c.inputs == {"question": cs.ticket(int(src.case_id[1:]))}
        assert c.meta["group"] == src.case_id and c.meta["split"] == next(
            n for n in ("train", "val", "test") if src.case_id in {x.id for x in splits[n]}
        )
        assert fd.tracing.plain(c.meta["component"]["inputs"])["draft"].startswith("answer:")
        assert c.expected == f"answer: w{src.case_id[1:]}"
    failed = cases_from_spans(traces, "reviewer", which="failed", cases=splits)
    passed = cases_from_spans(traces, "reviewer", which="passed", cases=splits)
    assert len(failed) + len(passed) == len(all_) and passed and failed
    assert all(c.meta["source_passed"] is False for c in failed)
    # the same split for every call of a case: nothing from a test case is trained on
    comp = fd.evals.split(all_, text=None)
    assert {c.meta["source_case"] for c in comp.train} == {c.id for c in splits.train}
    with pytest.raises(ValueError):
        cases_from_spans(traces, "reviewer", which="some")


def test_cases_from_spans_each_call_or_the_first():
    traces = [_recorded("cats"), _recorded("dogs")]
    each = cases_from_spans(traces, "researcher")
    first = cases_from_spans(traces, "researcher", calls="first")
    assert len(each) == 6 and len(first) == 2
    assert [c.meta["component"]["call"] for c in each[:3]] == [0, 1, 2]
    assert each[1].id.endswith("#1") and len({c.meta["group"] for c in each[:3]}) == 1


def test_component_suite_runs_with_the_upstream_replayed(tmp_path):
    p = cs.project(tmp_path)
    traces = cs.record(p)
    cs.LIVE.update(drafter=0, reviewer=0)
    suite = component_suite(p, "reviewer", traces, cs.reviewer_score)
    res = fd.evaluate(p.build, p.base_config, suite.cases, suite.scorer, cassettes=suite.cassettes)
    assert {"drafter": 0, "reviewer": len(suite.cases)} == cs.LIVE
    assert all(t.find(name="drafter")[0].replay == "hit" for t in res.traces)
    assert res.mean == pytest.approx(0.4)  # 3 of every 5 tickets are picky


# -- the component judge ----------------------------------------------------------------------------
def test_draft_rubric_reads_the_component_prompt_and_behavior(tmp_path):
    space = fd.SearchSpace([fd.Param("qa_task", text=True, component="qa", describe="the QA task")])
    p = fd.Project("x", cs.build, {"qa_task": "Send only the final reply."}, cs.cases(5), cs.score, space,
                   code_version="t", workdir=str(tmp_path), behavior="Never send notes.")  # fmt: skip
    seen = []
    chat = ScriptedChat(lambda prompt: seen.append(prompt) or "Here:\n- Only the reply\n- No notes\nthanks")
    assert draft_rubric(chat, p, "qa") == ["Only the reply", "No notes"]
    assert "Send only the final reply." in seen[0] and "Never send notes." in seen[0] and '"qa"' in seen[0]
    path = tmp_path / "rubric.md"
    assert load_rubric(path, chat, p, "qa") == (["Only the reply", "No notes"], True)
    path.write_text(path.read_text() + "- Cites a page\n")  # a person edits it: that is the rubric now
    assert load_rubric(path, None, p, "qa") == (["Only the reply", "No notes", "Cites a page"], False)
    with pytest.raises(ValueError, match="no text parameter"):
        draft_rubric(chat, p, "drafter")


def test_component_judge_grades_the_component_call_not_the_run(tmp_path):
    p = cs.project(tmp_path)
    traces = cs.record(p, which=p.cases[:3])  # plain, hard, picky
    seen = []

    def reply(prompt):
        seen.append(prompt)
        ok = "NOTES" not in prompt.split("<reply>")[1]
        return json.dumps({"reasoning": "r", "verdict": "pass" if ok else "fail", "problem": "" if ok else
                           "leaks notes", "confidence": 0.9})  # fmt: skip

    judge = component_judge(ScriptedChat(reply), "reviewer", ["Sends the reply, never notes"])
    cases = cases_from_spans(traces, "reviewer", cases=p.cases)
    verdicts = [judge(c, fd.tracing.plain(t.output), t) for c, t in zip(cases, traces, strict=True)]
    assert [v.passed for v in verdicts] == [True, True, False]
    assert verdicts[2].labels["failure"] == "Leaks notes"
    prompt = seen[2]
    assert "Sends the reply, never notes" in prompt and "'reviewer'" in prompt
    assert "Its input:" in prompt and "answer: w2" in prompt.split("<run>")[1]  # the draft it was given
    assert "<reference>" not in prompt  # graded against its role, not the end-to-end answer key
    # not called: a fail, with no model call
    empty = fd.tracing.span.Trace("x", "run")
    assert judge(cases[0], "", empty).passed is False and len(seen) == 3
    assert judge.scorer_version != component_judge(ScriptedChat(reply), "reviewer", ["other"]).scorer_version


def test_component_view_shows_the_call_for_labeling():
    t = _recorded()
    view = component_view(t, "researcher", call=1)
    assert fd.tracing.plain(view.output) == "facts about cats again" and view.trace_id == t.trace_id
    assert fd.tracing.plain(t.output).startswith("report(")  # the original is untouched
    assert component_view(t, "nobody") is None


# -- optimizing one component ------------------------------------------------------------------------
def test_optimizing_one_component_with_the_end_to_end_guard(tmp_path):
    p = cs.project(tmp_path, trials=1)
    recorded = cs.record(p)
    e2e_fp = project_fingerprint(p)
    comp = component_project(p, "reviewer", recorded, cs.reviewer_score)
    assert comp.space.names == ["reviewer_model", "reviewer_prompt"]  # only the reviewer may change
    assert [g.name for g in comp.guards] == ["end-to-end"] and comp.guards[0].ledger == e2e_fp
    assert [len(x) for x in comp.splits()] == [30, 10, 20] and len(comp.guards[0].cases) == 20

    opt = Optimizer(comp, [SweepProposer()], rounds=2, verbose=False, preflight="off")
    # the end-to-end base runs on test exist already (fiden eval --split test): the guard reuses them
    opt.run_suite(p.primary, p.base_config, p.splits().test)
    assert seed_base(opt, comp, recorded) == 60
    cs.LIVE.update(drafter=0, reviewer=0)
    report = opt.run()

    assert report.gate.accepted, report.gate.checks
    assert (
        report.best_config["reviewer_prompt"] == "final only"
        or report.best_config["reviewer_model"] == "strong"
    )
    assert report.best_config["drafter_model"] == "small"
    guard = report.gate.guards["end-to-end"]
    assert guard.delta > 0 and guard.n == 20
    # the drafter ran live only in the end-to-end guard's candidate runs; the base side was reused
    assert cs.LIVE["drafter"] == 20
    assert report.baseline_test.traces[0].meta["seeded_from"]
    from fiden.evals.gate import GateLedger

    ledger = GateLedger(tmp_path)  # one look at the component's test set, and one at the end-to-end one
    assert ledger.uses(e2e_fp) == 1 and ledger.uses(report.fingerprint) == 1


def test_component_project_needs_the_component_params(tmp_path):
    p = cs.project(tmp_path)
    space = fd.SearchSpace([fd.Param("drafter_model", ["small", "strong"], component="drafter")])
    import dataclasses

    with pytest.raises(ValueError, match="no parameter"):
        component_project(dataclasses.replace(p, space=space), "reviewer", cs.record(p), cs.reviewer_score)


def test_rescoring_runs_in_parallel_and_reports_progress(tmp_path):
    from fiden.evals.rescore import rescore

    p = cs.project(tmp_path)
    traces = cs.record(p, which=p.cases[:12])
    before = [t.passed for t in traces]
    seen = []
    out = rescore(traces, p.cases, cs.score, workers=4, progress=lambda d, n: seen.append((d, n)))
    assert sorted(seen)[-1] == (12, 12) and len(seen) == 12
    assert [t.passed for t in out.traces] == before and not out.changed
