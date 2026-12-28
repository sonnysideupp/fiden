"""fiden monitor (fiden.online): sampling, the daily budget, dedupe, the store, component and session judges,
drift alarms, failure types the test set misses, the annotation queue and labels coming back. Judges are
plain functions or scripted models: no provider is called."""

import json
import random
from pathlib import Path
from types import SimpleNamespace

import pytest

from fiden import cli, settings
from fiden.drift import DriftPolicy
from fiden.evals.cases import Case
from fiden.evals.scoring import Score
from fiden.judge import Label, LabelStore
from fiden.judge.scorer import LLMJudge
from fiden.judge.triage import Plan
from fiden.llm import ScriptedChat
from fiden.online import Monitor, MonitorPolicy, MonitorState, apply_labels, item_view, sampled
from fiden.tracing.span import Span, Trace
from fiden.tracing.store import TraceStore

T0 = 1_798_000_000.0
DAY = 86400.0


def make_settings(tmp_path, **kw):
    return settings.Settings(root=tmp_path, traces=tmp_path / "traces.jsonl", labels=tmp_path / "labels.jsonl",
                             tests=tmp_path / "tests.jsonl", workdir=tmp_path / ".fiden", **kw)  # fmt: skip


def add(st, n, start, ok, prefix, step=600.0, session=None, question=None, spans=None):
    out = []
    for i in range(n):
        t0 = start + i * step
        good = ok(i)
        meta = {"session": session(i)} if session else {}
        q = question(i) if question else f"how many {prefix} widgets are on order {i}?"
        out.append(Trace(f"{prefix}{i}", "agent", {"question": q}, "fine answer" if good else
                         ("wrong total" if i % 2 else "refused politely"), start=t0, end=t0 + 3, meta=meta,
                         spans=spans(i) if spans else []))  # fmt: skip
    TraceStore(st.traces).save_all(out)
    return out


def judge(case, output, trace):
    ok = output == "fine answer"
    return Score(float(ok), ok, None if ok else "a problem", {} if ok else {"failure": output})


class Counting:
    def __init__(self, fn=judge):
        self.fn, self.calls = fn, 0

    def __call__(self, case, output, trace=None):
        self.calls += 1
        return self.fn(case, output, trace)


def monitor(st, now, judge_fn=judge, project=None, **policy):
    drift = DriftPolicy(**{k: policy.pop(k) for k in list(policy) if k in DriftPolicy().__dict__})
    return Monitor(st, project, None, MonitorPolicy(**{"sample_rate": 1.0, **policy}, drift=drift),
                   judge=judge_fn, clock=lambda: now[0])  # fmt: skip


# -- sampling, budget, dedupe, store -----------------------------------------------------------------
def test_samples_by_a_hash_of_the_trace_id_and_never_scores_a_trace_twice(tmp_path):
    st = make_settings(tmp_path)
    now = [T0]
    j = Counting()
    add(st, 400, T0, lambda i: True, "a")
    r = monitor(st, now, j, sample_rate=0.25).run()
    want = sum(sampled(f"a{i}", 0.25) for i in range(400))
    assert r["scoring"]["scored"] == want == j.calls and 70 < want < 130
    stored = TraceStore(tmp_path / ".fiden" / "monitor" / "scored.jsonl").load()
    assert len(stored) == want and all(t.meta["sample_reason"] == "random" for t in stored)
    assert stored[0].meta["monitor"]["rate"] == 0.25 and stored[0].outcome["passed"] is True
    # a second run reads nothing new; the same traces imported again are recognized
    assert monitor(st, now, j, sample_rate=0.25).run()["scoring"]["scored"] == 0
    TraceStore(st.traces).save_all(stored[:5])
    r = monitor(st, now, j, sample_rate=0.25).run()
    assert r["scoring"]["duplicates"] == 5 and r["scoring"]["scored"] == 0 and j.calls == want


def test_an_identical_run_reuses_the_verdict_without_a_judge_call(tmp_path):
    st = make_settings(tmp_path)
    now = [T0]
    j = Counting()
    add(st, 10, T0, lambda i: True, "a", question=lambda i: "the same question")
    r = monitor(st, now, j).run()
    assert r["scoring"]["scored"] == 10 and r["scoring"]["reused"] == 9 and j.calls == 1


def test_the_daily_budget_caps_judge_calls_and_lowers_tomorrows_rate(tmp_path):
    st = make_settings(tmp_path)
    now = [T0]
    j = Counting()
    add(st, 100, T0, lambda i: True, "a")
    r = monitor(st, now, j, daily_budget=20).run()
    assert j.calls == 20 and r["scoring"]["budget"]["skipped_today"] == 80
    assert r["scoring"]["budget"]["exhausted_at"] is not None
    events = [
        json.loads(x) for x in (tmp_path / ".fiden" / "monitor" / "events.jsonl").read_text().splitlines()
    ]
    assert [e["kind"] for e in events].count("budget_exhausted") == 1
    # the next day: 100 traces yesterday at 1 call each, so the rate is set for 20 calls a day
    now[0] += DAY
    add(st, 100, T0 + DAY, lambda i: True, "b")
    r = monitor(st, now, j, daily_budget=20).run()
    assert r["scoring"]["rate"] == pytest.approx(0.2) and "lowered" in r["scoring"]["rate_note"]
    assert r["scoring"]["budget"]["used_today"] <= 20


def test_crashes_count_as_failures_without_a_call_and_cancelled_runs_are_left_out(tmp_path):
    st = make_settings(tmp_path)
    now = [T0]
    j = Counting()
    ts = [Trace("c1", "agent", {"q": "x"}, None, error="KeyError: total", start=T0, end=T0 + 1),
          Trace("c2", "agent", {"q": "y"}, None, start=T0, end=T0 + 1, meta={"cancelled": True})]  # fmt: skip
    TraceStore(st.traces).save_all(ts)
    r = monitor(st, now, j).run()
    assert j.calls == 0 and r["scoring"]["cancelled"] == 1 and r["scoring"]["scored"] == 1
    (t,) = Monitor(st).stored()
    assert t.outcome["passed"] is False and t.outcome["detail"].startswith("crashed")


# -- drift -----------------------------------------------------------------------------------------
def test_a_drop_in_pass_rate_alarms_once_with_an_interval_that_holds_the_change(tmp_path):
    st = make_settings(tmp_path)
    now = [T0]
    add(st, 400, T0, lambda i: i % 10 != 0, "a")  # 90%
    r = monitor(st, now).run()
    assert r["epoch"]["number"] == 1 and r["epoch"]["reference"]["runs"] == 400 and not r["alarms"]
    add(st, 300, T0 + 400 * 600, lambda i: i % 10 < 6, "b")  # 60%
    r = monitor(st, now).run()
    pr = next(c for c in r["drift"] if c["key"] == "pass_rate")
    assert pr["status"] == "alarm" and pr["delta"] == pytest.approx(-0.3)
    lo, hi = pr["delta_ci"]
    assert lo < -0.3 < hi < 0
    assert "pass_rate" in [a["key"] for a in r["alarms"]]
    # a failure type absent from the reference alarms too, and is flagged as new in production
    new = next(c for c in r["clusters"] if c["key"].endswith("wrong total"))
    assert "new in production" in new["flags"] and "drifting" in new["flags"]
    # looking again raises nothing new
    r = monitor(st, now).run()
    assert r["alarms"] == [] and "pass_rate" in [a["key"] for a in r["open_alarms"]]


def test_no_alarm_under_the_minimum_sample_however_large_the_drop(tmp_path):
    st = make_settings(tmp_path)
    now = [T0]
    add(st, 400, T0, lambda i: True, "a")
    monitor(st, now, min_samples=50).run()
    add(st, 40, T0 + 400 * 600, lambda i: False, "b")
    r = monitor(st, now, min_samples=50).run()
    pr = next(c for c in r["drift"] if c["key"] == "pass_rate")
    assert pr["status"] == "insufficient" and not r["alarms"]


def test_same_traffic_raises_no_alarm_at_any_look(tmp_path):
    st = make_settings(tmp_path)
    now = [T0]
    rng = random.Random(3)
    p = [rng.random() < 0.85 for _ in range(1200)]
    add(st, 300, T0, lambda i: p[i], "a")
    monitor(st, now).run()
    for k in range(9):  # nine looks at growing recent traffic from the same process
        add(st, 100, T0 + (300 + 100 * k) * 600, lambda i, k=k: p[300 + 100 * k + i], f"b{k}-")
        r = monitor(st, now).run()
        assert not r["alarms"], r["alarms"]


def test_the_reference_waits_for_enough_traffic_and_epochs_roll(tmp_path):
    st = make_settings(tmp_path)
    now = [T0]
    add(st, 30, T0, lambda i: True, "a")
    r = monitor(st, now, min_samples=50).run()
    assert r["epoch"] is None and "30 of 50" in r["drift_note"]
    add(st, 30, T0 + 30 * 600, lambda i: True, "b")
    r = monitor(st, now, min_samples=50).run()
    assert r["epoch"]["number"] == 1 and r["epoch"]["reference"]["runs"] == 60
    add(st, 60, T0 + 8 * DAY, lambda i: True, "c", step=60)
    r = monitor(st, now, min_samples=50).run()
    assert r["epoch"]["number"] == 2 and r["epoch"]["reason"] == "rolled"
    r = monitor(st, now, min_samples=50).run(rebaseline=True)
    assert r["epoch"]["number"] == 3 and r["epoch"]["reason"] == "rebaseline"


def test_an_open_alarm_keeps_the_reference_when_the_epoch_rolls(tmp_path):
    st = make_settings(tmp_path)
    now = [T0]
    add(st, 300, T0, lambda i: True, "a", step=60)
    monitor(st, now).run()
    add(st, 200, T0 + 300 * 60, lambda i: i % 2 == 0, "b", step=60)
    assert monitor(st, now).run()["alarms"]
    add(st, 50, T0 + 8 * DAY, lambda i: i % 2 == 0, "c", step=60)
    r = monitor(st, now).run()
    assert r["epoch"]["number"] == 2 and "reference kept" in r["epoch"]["reason"]
    assert r["epoch"]["reference"]["runs"] == 300 and r["epoch"]["carried_alarms"]


# -- component and session judges ------------------------------------------------------------------
def _planner_spans(i):
    return [
        Span(
            "s1", None, "planner", "agent", {"q": i}, "plan ok" if i % 3 else "bad plan", start=T0, end=T0 + 1
        )
    ]


def test_component_judges_grade_each_call_and_get_their_own_drift_metric(tmp_path):
    st = make_settings(tmp_path)
    now = [T0]
    calls = []

    def planner_judge(case, output, trace):
        calls.append(case.meta["component"])
        span = next(s for s in trace.spans if s.name == "planner")
        ok = span.output == "plan ok"
        return Score(float(ok), ok, None if ok else "the plan is wrong")

    add(st, 120, T0, lambda i: True, "a", spans=_planner_spans)
    m = monitor(st, now)
    m.component_judges = {"planner": planner_judge}
    r = m.run()
    assert len(calls) == 120 and calls[0] == {"name": "planner", "call": 0}
    t = Monitor(st).stored()[0]
    assert t.outcome["components"]["planner"]["passed"] is False  # call 0: "bad plan"
    comp = next(c for c in r["drift"] if c["key"] == "component:planner") if r["drift"] else None
    assert r["epoch"]["reference"]["runs"] == 120 and comp is not None


def test_sessions_are_judged_as_a_unit_once_they_go_quiet(tmp_path):
    from fiden.judge.session import session_judge

    st = make_settings(tmp_path)
    now = [T0]
    seen = []

    def reply(prompt):
        seen.append(prompt)
        ok = "Turn 3" in prompt and "refused" not in prompt
        return json.dumps({"reasoning": "r", "verdict": "pass" if ok else "fail", "problem": "" if ok else "gave up",
                           "confidence": 0.9})  # fmt: skip

    sj = session_judge(ScriptedChat(reply), policy="")
    # 4 sessions of 3 turns, 10 minutes apart; the last one is still going
    add(st, 12, T0, lambda i: i < 9, "s", step=60, session=lambda i: f"conv{i // 3}")
    m = monitor(st, now, session_idle_minutes=30)
    m.session_judge = sj
    r = m.run()
    assert r["sessions"] == {"judged": 0, "pending": 4, "waiting_for_budget": 0}  # all still within 30 min
    add(st, 1, T0 + 3 * 3600, lambda i: True, "later")  # traffic moves on: those sessions are idle now
    m = monitor(st, now, session_idle_minutes=30)
    m.session_judge = sj
    r = m.run()
    assert r["sessions"]["judged"] == 4 and len(seen) == 4
    assert "### Turn 1" in seen[0] and "### Turn 3" in seen[0]
    units = [t for t in Monitor(st).stored() if t.meta.get("unit") == "session"]
    assert len(units) == 4 and units[0].meta["turns"] == ["s0", "s1", "s2"]
    assert len(units[0].output) == 3 and units[0].output[0]["user"].startswith("how many")
    assert sum(u.outcome["passed"] for u in units) == 3
    # judged once: more runs change nothing
    m = monitor(st, now, session_idle_minutes=30)
    m.session_judge = sj
    assert m.run()["sessions"]["judged"] == 0 and len(seen) == 4


# -- failure types the test set misses ------------------------------------------------------------
class FakeProject:
    name = "shop"

    def __init__(self, test, other=()):
        self._test, self._other = test, list(other)
        self.scorer = judge

    def splits(self):
        return SimpleNamespace(test=self._test, train=self._other, val=[])


def test_a_failure_type_with_no_similar_test_case_is_flagged_with_its_runs_ready_to_draft(tmp_path):
    st = make_settings(tmp_path)
    now = [T0]
    add(st, 200, T0, lambda i: True, "a")
    proj = FakeProject([Case("t1", {"question": "how many a widgets are on order 7?"})])
    monitor(st, now, project=proj).run()
    q = lambda i: f"please refund my cancelled subscription number {i} today"  # noqa: E731
    add(st, 120, T0 + 200 * 600, lambda i: i % 4, "r", question=q)
    r = monitor(st, now, project=proj).run()
    flagged = [c for c in r["clusters"] if "not in the test set" in c["flags"]]
    assert flagged and all(c["covered"]["test"] is False for c in flagged)
    path = Path(flagged[0]["suggested_file"])
    assert path.exists() and "fiden tests draft --traces" in flagged[0]["suggestion"]
    assert TraceStore(path).load()[0].trace_id.startswith("r")
    kinds = [
        json.loads(x)["kind"]
        for x in (tmp_path / ".fiden" / "monitor" / "events.jsonl").read_text().splitlines()
    ]
    assert "new_failure_cluster" in kinds
    # once the test set has a case like them, they are covered
    proj2 = FakeProject([Case("t2", {"question": "please refund my cancelled subscription number 4 today"})])
    r = monitor(st, now, project=proj2).run(rebaseline=False)
    assert all(c["covered"]["test"] for c in r["clusters"] if c["key"] in {f["key"] for f in flagged})


# -- the annotation queue and labels ---------------------------------------------------------------
def _queued(tmp_path):
    st = make_settings(tmp_path)
    now = [T0]
    add(st, 300, T0, lambda i: i % 5 != 0, "a")
    r = monitor(st, now, queue_size=20, random_share=0.25).run()
    return st, r


def test_the_queue_has_a_random_slice_and_never_shows_the_judges_verdict(tmp_path):
    st, r = _queued(tmp_path)
    plan = Plan.load(tmp_path / ".fiden" / "label_plan.json")
    assert plan.kind == "queue" and len(plan.items) == 20 and sum(i.random for i in plan.items) == 5
    assert sum(plan.strata.values()) == 300  # every candidate output is in one stratum
    t = next(t for t in Monitor(st).stored() if t.trace_id == plan.items[0].trace_id)
    view = item_view(t)
    assert "passed" not in json.dumps(view) and "detail" not in view and view["input"]
    assert r["queue"]["queue"] == 20 and r["queue"]["random_waiting"] == 5


def test_labels_from_elsewhere_land_in_the_label_store_and_feed_calibration(tmp_path):
    from fiden import monitor as mon

    st, r = _queued(tmp_path)
    plan = Plan.load(tmp_path / ".fiden" / "label_plan.json")
    items = [{"id": f"l{k}", "key": i.key, "passed": True, "by": "ana@example.com", "at": T0}
             for k, i in enumerate(plan.items)]  # fmt: skip
    items.append({"id": "gone", "key": "not-queued", "passed": False})
    done = apply_labels(st, items)
    assert done == [f"l{k}" for k in range(20)]
    labels = LabelStore(st.labels).load()
    assert len(labels) == 20 and sum(lab.sampled == "random" for lab in labels.values()) == 5
    assert {lab.sampled for lab in labels.values()} >= {"random"}
    st.traces = tmp_path / ".fiden" / "monitor" / "scored.jsonl"  # calibrate against the scored copies
    cal = mon.calibration(st.labels, st.traces)
    assert cal["labels"] == 5  # only the random slice feeds the unbiased estimates


def test_judge_label_queue_labels_in_queue_order_blind(tmp_path, monkeypatch, capsys):
    st, _ = _queued(tmp_path)
    monkeypatch.setattr(cli, "_settings", lambda a: st)
    answers = iter(["p", "f", "q"])
    a = SimpleNamespace(labels=None, traces=None, queue=True, n=0, seed=0, by="me", component=None, call=0)
    assert cli.cmd_judge_label(a, ask=lambda _: next(answers)) == 0
    out = capsys.readouterr().out
    assert "annotation queue" in out and "verdict" not in out.split("q = quit", 1)[1]
    labels = list(LabelStore(st.labels).load().values())
    plan = Plan.load(tmp_path / ".fiden" / "label_plan.json")
    assert [lab.passed for lab in labels] == [True, False]
    assert labels[0].sampled == plan.items[0].sampled()


def test_judge_queue_builds_from_the_monitor_store_and_respects_a_triage_plan(tmp_path, monkeypatch, capsys):
    from fiden.judge.triage import PlanItem

    st, _ = _queued(tmp_path)
    monkeypatch.setattr(cli, "_settings", lambda a: st)
    path = tmp_path / ".fiden" / "label_plan.json"
    Plan([PlanItem("a1", "k", "disputed", 1.0)], {"disputed": 1}).save(path)
    a = SimpleNamespace(labels=None, traces=None, n=10, seed=0, random_share=0.2, show=False, force=False)
    assert cli.cmd_judge_queue(a) == 1 and "fiden judge plan" in capsys.readouterr().out
    a.force = True
    assert cli.cmd_judge_queue(a) == 0
    assert Plan.load(path).kind == "queue" and len(Plan.load(path).items) == 10


def test_review_labels_on_the_random_slice_are_random_sample_labels(tmp_path):
    from fiden.review import App

    st, _ = _queued(tmp_path)
    app = App(st)
    q = app.label_queue()
    assert len(q) == 20 and all("passed" not in json.dumps(x) for x in q)
    plan = Plan.load(tmp_path / ".fiden" / "label_plan.json")
    rnd = next(i for i in plan.items if i.random)
    other = next(i for i in plan.items if not i.random)
    app.add_label({"trace_id": rnd.trace_id, "passed": True})
    app.add_label({"trace_id": other.trace_id, "passed": False})
    by = {lab.key: lab.sampled for lab in LabelStore(st.labels).load().values()}
    assert by[rnd.key] == "random" and by[other.key] == f"triage:{other.stratum}"


def test_people_disagreeing_with_the_judge_puts_outputs_like_those_first(tmp_path):
    from fiden.judge.queue import QueuePolicy, build_queue

    traces = []
    for i in range(200):
        ok = i % 4 != 0
        t = Trace(
            f"t{i}",
            "a",
            {"q": i},
            f"out {i}",
            outcome={"passed": ok, "labels": {} if ok else {"failure_type": "x"}},
        )
        traces.append(t)
    from fiden.judge.triage import key_of

    # people overturned the judge's fails 4 times out of 5
    labels = {}
    for t in [t for t in traces if not t.outcome["passed"]][:5]:
        labels[key_of(t)] = Label(t.case_id or t.trace_id, t.output, True, sampled="random")
    plan = build_queue(traces, labels, {}, QueuePolicy(n=20, random_share=0.0))
    assert plan.strata["disagreement"] == 50
    assert sum(i.stratum == "disagreement" for i in plan.items) >= 4
    assert all("people disagreed" in i.reasons[0] for i in plan.items if i.stratum == "disagreement")


def test_judge_uncertainty_and_component_disagreement_are_uncertain(tmp_path):
    from fiden.judge.queue import QueuePolicy, uncertain_reasons

    pol = QueuePolicy()
    t = Trace("t", "a", {}, "o", outcome={"passed": True, "labels": {"judge_confidence": 0.55},
                                          "components": {"planner": {"passed": False}}})  # fmt: skip
    why = uncertain_reasons(t, pol)
    assert any("unsure" in w for w in why) and any("planner judge says fail" in w for w in why)
    assert (
        uncertain_reasons(
            Trace("u", "a", {}, "o", outcome={"passed": True, "labels": {"judge_confidence": 0.95}}), pol
        )
        == []
    )


# -- the LLM judge, scripted ------------------------------------------------------------------------
def test_the_projects_llm_judge_scores_online(tmp_path):
    st = make_settings(tmp_path)
    now = [T0]
    chat = ScriptedChat(lambda p: json.dumps({"reasoning": "ok", "verdict": "pass" if "fine" in p else "fail",
                                               "problem": "" if "fine" in p else "wrong total", "confidence": 0.8}))  # fmt: skip
    j = LLMJudge(chat, "Answer correctly.")
    add(st, 20, T0, lambda i: i % 2 == 0, "a")
    r = monitor(st, now, j).run()
    assert r["scoring"]["scored"] == 20 and len(chat.calls) == 20
    stored = Monitor(st).stored()
    assert sum(t.outcome["passed"] for t in stored) == 10
    assert stored[1].outcome["labels"]["judge_confidence"] == 0.8


def test_state_survives_between_runs(tmp_path):
    st = make_settings(tmp_path)
    now = [T0]
    add(st, 5, T0, lambda i: True, "a")
    monitor(st, now).run()
    state = MonitorState.load(tmp_path / ".fiden" / "monitor" / "state.json")
    assert state.runs == 1 and state.offset > 0 and state.day["scored"] == 5


def test_fiden_monitor_from_the_command_line_with_a_monitoring_only_judge(tmp_path, monkeypatch, capsys):
    """fiden.toml with [monitor] judge and rubric (no project): `fiden monitor`, `--status`, `judge queue --show`."""
    monkeypatch.chdir(tmp_path)
    (tmp_path / "fiden.toml").write_text('traces = "traces.jsonl"\n\n[monitor]\nsample_rate = 1.0\n'
                                         'judge = "scripted"\nrubric = "Answer the question."\nmin_samples = 20\n')  # fmt: skip
    chat = ScriptedChat(lambda p: json.dumps({"reasoning": "r", "verdict": "pass" if "fine" in p else "fail",
                                              "problem": "" if "fine" in p else "wrong", "confidence": 0.9}))  # fmt: skip
    monkeypatch.setattr(cli, "make_llm", lambda spec: chat if spec == "scripted" else None)
    st = settings.load(tmp_path)
    add(st, 40, 1_700_000_000.0, lambda i: i % 4 != 0, "a")
    assert cli.main(["monitor", "--once"]) == 0
    out = capsys.readouterr().out
    assert "40 new traces; 40 scored (sampling 100.0%)" in out and "drift epoch 1" in out
    assert "annotation queue:" in out
    assert cli.main(["monitor", "--status"]) == 0
    assert "1 runs" in capsys.readouterr().out
    assert cli.main(["judge", "queue", "--show"]) == 0
    assert "waiting" in capsys.readouterr().out
    assert cli.main(["monitor", "--once", "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["kind"] == "monitor"


def test_fiden_monitor_without_a_judge_says_what_to_set(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "fiden.toml").write_text('traces = "traces.jsonl"\n')
    with pytest.raises(SystemExit, match=r"\[monitor\] judge"):
        cli.main(["monitor", "--once"])


def test_unknown_monitor_settings_are_refused(tmp_path):
    (tmp_path / "fiden.toml").write_text("[monitor]\nsample_rte = 0.1\n")
    with pytest.raises(ValueError, match="sample_rte"):
        settings.load(tmp_path)


def test_confidence_levels_are_written_with_the_digits_that_matter():
    from fiden.online import _level

    assert [_level(x) for x in (0.9625, 0.981, 0.99875, 0.5)] == ["96.2%", "98.1%", "99.88%", "50%"]


# -- fiden worker: the lease ---------------------------------------------------------------------------
def test_a_worker_run_counts_its_traffic_as_read_only_once_committed_and_a_lost_lease_keeps_what_was_paid(
    tmp_path,
):
    from fiden.loop import LeaseLost

    st = make_settings(tmp_path)
    now = [T0]
    j = Counting()
    add(st, 40, T0, lambda i: True, "a")
    m = monitor(st, now, j)
    r = m.run(commit=False)
    assert r["scoring"]["scored"] == 40
    held = MonitorState.load(m.state_path)
    assert held.offset == 0 and held.day["seen"] == 0 and held.day["calls"] == 40  # spend is kept at once
    again = monitor(st, now, j).run(commit=False)  # the report never arrived: made again, nothing rejudged
    assert again["traces_new"] == 40 and again["scoring"]["duplicates"] == 40 and j.calls == 40
    m2 = monitor(st, now, j)
    m2.run(commit=False)
    m2.commit()
    done = MonitorState.load(m2.state_path)
    assert done.offset > 0 and done.day["seen"] == 40  # counted once
    # the lease goes mid-scoring: what was judged is stored and its spend counted, the traffic read again
    add(st, 20, T0 + DAY / 2, lambda i: True, "b")

    def stop():
        return j.calls - 40 >= 5

    lost = Monitor(st, None, None, MonitorPolicy(sample_rate=1.0), judge=j, clock=lambda: now[0],
                   should_stop=stop)  # fmt: skip
    with pytest.raises(LeaseLost):
        lost.run(commit=False)
    after = MonitorState.load(lost.state_path)
    assert after.offset == done.offset and after.day["calls"] == 45 and after.day["seen"] == 40
    r = monitor(st, now, j).run()
    assert r["scoring"]["scored"] == 15 and r["scoring"]["duplicates"] == 5 and j.calls == 60
