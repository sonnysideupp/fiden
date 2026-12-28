"""The suggested improvement for a confirmed drift (fiden.improve), end to end on the example SQL agent with
a scripted model: no alarm, drafts waiting for review, then a gated search that ships a branch, never a merge."""

import json
import time

from loop_support import loop_for, model, production

from fiden.drift import DriftPolicy
from fiden.evals.scoring import as_score
from fiden.groundtruth import ExpectationStore
from fiden.improve import improve
from fiden.llm import ScriptedChat
from fiden.online import Monitor, MonitorPolicy
from fiden.project import load_project
from fiden.ship.shippers import BranchShipper
from fiden.tracing.span import Trace
from fiden.tracing.store import TraceStore


def _monitor(st):
    project = load_project(st.project, fresh=True)

    cases = {c.id: c for c in project.cases}

    def judge(case, output, trace):  # the example's scorer needs its gold answers; the old traffic passed
        if trace.trace_id.startswith("old"):
            return as_score(True)
        return project.scorer(cases[trace.case_id], output, trace)

    pol = MonitorPolicy(sample_rate=1.0, drift=DriftPolicy(min_samples=20, reference_days=30))
    return Monitor(st, lambda: load_project(st.project, fresh=True), ScriptedChat(model), pol, judge=judge)


def test_a_confirmed_drift_drafts_tests_then_searches_once_they_are_confirmed(app):
    root, st = app
    old = time.time() - 3 * 86400
    TraceStore(st.traces).save_all([Trace(f"old{i}", "agent", {"question": f"q{i}"}, "ok", start=old + i, end=old + i + 1)
                                    for i in range(200)])  # fmt: skip
    loop = loop_for(st, ScriptedChat(model), shipper=BranchShipper(root, "agent_config.json"))
    assert _monitor(st).run()["epoch"]["reference"]["runs"] == 200
    assert improve(_monitor(st), loop)["status"] == "no_alarm"

    production(st)
    r = _monitor(st).run()
    assert "pass_rate" in [a["key"] for a in r["alarms"]], (json.dumps(r["drift"][0]), r["scoring"])

    rep = improve(_monitor(st), loop, "pass_rate")
    assert rep["status"] == "needs_review" and rep["clusters"] and rep["tests"]["drafted"] > 0
    assert rep["tests"]["confirmed"] == 0
    store = ExpectationStore(st.tests)
    for e in store.with_status("draft"):
        store.review(e.id, "confirm", by="ana")
    rep = improve(_monitor(st), loop, "pass_rate")
    assert rep["status"] == "accepted" and rep["ledger"]["uses"] == 0 and rep["tests"]["confirmed"] >= 3
    assert rep["change"]["kind"] == "branch" and rep["change"]["state"] == "open"  # for a person to merge
    assert improve(_monitor(st), loop, "pass_rate")["status"] == "change_open"  # one suggestion at a time


def test_an_unknown_metric_is_not_improved(app):
    root, st = app
    loop = loop_for(st, ScriptedChat(model))
    rep = improve(_monitor(st), loop, "failure:nope")
    assert rep["status"] == "no_alarm"
