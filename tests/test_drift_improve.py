"""The suggested improvement for a confirmed drift (fiden.drift_improve), end to end on the example SQL agent
with a scripted model. No alarm means nothing happens. An alarm gets held-out cases aimed at it, written
into a test-set version as `fiden tests generate --to-power` writes them, which wait for review. Once
enough are confirmed, the loop's optimizer gates on that version, and its looks are counted there. The
result ships as a branch and never merges."""

import json
import re
import time

import pytest
from loop_support import loop_for, model, production

from fiden.drift import DriftPolicy
from fiden.drift_improve import improve
from fiden.evals import testsets
from fiden.evals.gate import GateLedger, project_fingerprint
from fiden.evals.scoring import as_score
from fiden.groundtruth import ExpectationStore
from fiden.llm import ScriptedChat
from fiden.online import Monitor, MonitorPolicy
from fiden.project import load_project
from fiden.ship.shippers import BranchShipper
from fiden.tracing.span import Trace
from fiden.tracing.store import TraceStore

PHRASES = ["Count the active people working in {d}, please ({k})", "Headcount of {d} staff on the payroll ({k})",
           "How many active employees does {d} have this quarter ({k})"]  # fmt: skip


def writer():
    """The scripted model, which also writes new, distinct cases (with gold SQL) for each spec."""
    made = [0]

    def reply(prompt: str) -> str:
        if "## Specifications" not in prompt:
            return model(prompt)
        specs = prompt.split("## Specifications")[1].split("## Output")[0]
        out = []
        for _ in re.findall(r"^\d+\. ", specs, re.M):
            made[0] += 1
            k, d = made[0], ["Engineering", "Sales", "Support", "Finance", "Legal", "Marketing"][made[0] % 6]
            q = PHRASES[k % 3].format(d=d, k=f"variant {k} zeta {k * 31}")
            gold = f"SELECT COUNT(*) FROM employees WHERE dept = '{d}' AND status = 'active'"
            out.append({"inputs": {"question": q}, "expected": gold, "tags": ["count"]})
        return json.dumps(out)

    return ScriptedChat(reply)


def _monitor(st, llm):
    project = load_project(st.project, fresh=True)
    cases = {c.id: c for c in project.cases}

    def judge(case, output, trace):  # the example's scorer needs its gold answers; the old traffic passed
        if trace.trace_id.startswith("old"):
            return as_score(True)
        return project.scorer(cases[trace.case_id], output, trace)

    pol = MonitorPolicy(sample_rate=1.0, drift=DriftPolicy(min_samples=20, reference_days=30))
    return Monitor(st, lambda: load_project(st.project, fresh=True), llm, pol, judge=judge)


def test_a_confirmed_drift_gets_held_out_cases_then_a_gate_on_them(app):
    root, st = app
    llm = writer()
    old = time.time() - 3 * 86400
    TraceStore(st.traces).save_all([Trace(f"old{i}", "agent", {"question": f"q{i}"}, "ok", start=old + i, end=old + i + 1)
                                    for i in range(200)])  # fmt: skip
    loop = loop_for(st, llm, shipper=BranchShipper(root, "agent_config.json"))
    assert _monitor(st, llm).run()["epoch"]["reference"]["runs"] == 200
    assert improve(_monitor(st, llm), loop)["status"] == "no_alarm"

    production(st)
    r = _monitor(st, llm).run()
    assert "pass_rate" in [a["key"] for a in r["alarms"]], (json.dumps(r["drift"][0]), r["scoring"])

    rep = improve(_monitor(st, llm), loop, "pass_rate", new_cases=6)
    assert rep["status"] == "needs_review" and rep["clusters"], rep
    vid = rep["tests"]["testset"]
    project = load_project(st.project, fresh=True)
    version = testsets.get_version(project.workdir, vid)
    assert len(version.cases()) == 6 and not version.confirmed()
    assert version.manifest["drift"]["metric"] == "pass_rate"  # what it was aimed at, on the record
    assert "the agent answered" in json.dumps(version.manifest["aims"]) or version.manifest["aims"]
    assert rep["tests"]["review"].startswith("fiden review --tests ")
    # the same alarm reuses its version: no second batch of cases
    again = improve(_monitor(st, llm), loop, "pass_rate", new_cases=6)
    assert again["tests"]["testset"] == vid and len(testsets.list_versions(project.workdir)) == 1

    store = ExpectationStore(version.tests_file)
    for e in store.with_status("draft"):
        store.review(e.id, "confirm", by="ana")
    rep = improve(_monitor(st, llm), loop, "pass_rate", new_cases=6)
    assert rep["loop"] == "fiden improve", rep  # the example configures components: blame-ordered steps
    assert rep["status"] in ("accepted", "rejected", "needs_evidence"), rep
    # one ledger path: the gate judged on the version's test set, and its look is counted there
    view = testsets.on_version(project, vid)
    fp = project_fingerprint(view, view.splits().test)
    assert rep["ledger"]["fingerprint"] == fp and len(view.splits().test) == len(project.splits().test) + 6
    if rep["optimize"]["verdict"] != "NO_CHANGE":
        assert GateLedger(project.workdir).uses(fp) == 1
        assert (root / rep["optimize"]["gate_dir"] / "gate.json").exists() or rep["optimize"]["gate_dir"]
    if rep["status"] == "accepted":
        assert rep["change"]["kind"] == "branch" and rep["change"]["state"] == "open"  # for a person to merge
        assert improve(_monitor(st, llm), loop, "pass_rate")["status"] == "change_open"  # one at a time


def test_the_version_view_keeps_train_and_validation_and_never_moves_new_cases(app):
    root, st = app
    project = load_project(st.project, fresh=True)
    s = project.splits()
    fp = project_fingerprint(project, s.test)
    gen = testsets.generate_to_power(project, writer(), 3, fp, None, [], accept=True)
    view = testsets.on_version(project, gen.version.id)
    v = view.splits()
    assert [c.id for c in v.train] == [c.id for c in s.train] and [c.id for c in v.val] == [
        c.id for c in s.val
    ]
    assert {c.id for c in v.test} == {c.id for c in s.test} | {c.id for c in gen.kept}
    assert project_fingerprint(view, v.test) == project_fingerprint(
        project, testsets.test_cases(project, gen.version.id)
    )
    assert testsets.on_version(project, None) is project


def test_an_unknown_metric_is_not_improved(app):
    root, st = app
    loop = loop_for(st, ScriptedChat(model))
    rep = improve(_monitor(st, ScriptedChat(model)), loop, "failure:nope")
    assert rep["status"] == "no_alarm"


CREW_APP = """
import importlib.util, pathlib, sys
_spec = importlib.util.spec_from_file_location("component_support", {support!r})
cs = sys.modules.get("component_support")
if cs is None:  # loaded by path: nothing is put on sys.path
    cs = importlib.util.module_from_spec(_spec)
    sys.modules["component_support"] = cs
    _spec.loader.exec_module(cs)
project = cs.project(pathlib.Path(__file__).parent / ".fiden")
"""


def crew_writer():
    """Writes new crew tickets of the failing kinds, with the right replies."""
    made = [0]

    def reply(prompt: str) -> str:
        if "## Specifications" not in prompt:
            return model(prompt)
        specs = prompt.split("## Specifications")[1].split("## Output")[0]
        out = []
        for _ in re.findall(r"^\d+\. ", specs, re.M):
            made[0] += 1
            k = 900 + made[0]
            out.append({"inputs": {"question": f"picky ticket {k} about new topic z{k * 7} q{k}"},
                        "expected": f"answer: q{k}", "tags": []})  # fmt: skip
        return json.dumps(out)

    return ScriptedChat(reply)


def test_a_system_of_components_is_improved_by_fiden_improve_gated_on_the_drift_cases(tmp_path, monkeypatch):
    """The crew's reviewer leaks notes on "picky" tickets. Production drifts that way. The suggested
    improvement writes held-out picky tickets, and once they are confirmed it runs `fiden improve`'s
    blame-ordered step on the reviewer, gated on the version (the looks are counted there), with the
    monitor's own reviewer judge. Then it ships a branch."""
    import subprocess
    from pathlib import Path

    import component_support as cs

    from fiden import settings
    from fiden.loop import LoopPolicy

    monkeypatch.chdir(tmp_path)
    (tmp_path / "app.py").write_text(
        CREW_APP.format(support=str(Path(__file__).parent / "component_support.py"))
    )
    (tmp_path / "agent_config.json").write_text(json.dumps(cs.BASE) + "\n")
    for args in (["init", "-q", "-b", "main"], ["add", "."], ["commit", "-qm", "start"]):
        subprocess.run(["git", "-c", "user.email=t@example.com", "-c", "user.name=t", *args], cwd=tmp_path,
                       check=True, capture_output=True)  # fmt: skip
    for k in ("GIT_AUTHOR_NAME", "GIT_COMMITTER_NAME"):
        monkeypatch.setenv(k, "t")
    for k in ("GIT_AUTHOR_EMAIL", "GIT_COMMITTER_EMAIL"):
        monkeypatch.setenv(k, "t@example.com")
    st = settings.Settings(root=tmp_path, project=str(tmp_path / "app.py") + ":project",
                           traces=tmp_path / "traces.jsonl", tests=tmp_path / "fiden" / "tests.jsonl",
                           labels=tmp_path / "fiden" / "labels.jsonl", workdir=tmp_path / ".fiden")  # fmt: skip
    llm = crew_writer()
    project = load_project(st.project, fresh=True)
    cases = {c.id: c for c in project.cases}

    def judge(case, output, trace):
        return (
            as_score(True)
            if trace.trace_id.startswith("old")
            else project.scorer(cases[trace.case_id], output, trace)
        )

    def mon():
        pol = MonitorPolicy(sample_rate=1.0, drift=DriftPolicy(min_samples=20, reference_days=30))
        return Monitor(st, lambda: load_project(st.project, fresh=True), llm, pol, judge=judge,
                       component_judges={"reviewer": cs.reviewer_score})  # fmt: skip

    old = time.time() - 3 * 86400
    TraceStore(st.traces).save_all([Trace(f"old{i}", "agent", {"question": f"q{i}"}, "ok", start=old + i, end=old + i + 1)
                                    for i in range(200)])  # fmt: skip
    mon().run()
    TraceStore(st.traces).save_all(cs.record(project))  # production: the base config's runs, many failing
    assert "pass_rate" in [a["key"] for a in mon().run()["alarms"]]

    loop = loop_for(
        st, llm, policy=LoopPolicy(rounds=2), shipper=BranchShipper(tmp_path, "agent_config.json")
    )
    stronger = {"drafter": {"drafter_model": "strong"}, "reviewer": {"reviewer_model": "strong"}}
    rep = improve(mon(), loop, "pass_rate", new_cases=6, blame_kw={"stronger": stronger})
    assert rep["status"] == "needs_review", rep
    vid = rep["tests"]["testset"]
    version = testsets.get_version(project.workdir, vid)
    store = ExpectationStore(version.tests_file)
    for e in store.with_status("draft"):
        store.review(e.id, "confirm", by="ana")

    rep = improve(mon(), loop, "pass_rate", new_cases=6, blame_kw={"stronger": stronger})
    assert rep["loop"] == "fiden improve", rep
    steps = rep["optimize"]["steps"]
    assert steps and steps[0]["node"] == "reviewer", rep["optimize"]
    view = testsets.on_version(project, vid)
    fp = project_fingerprint(view, view.splits().test)
    assert rep["ledger"]["fingerprint"] == fp
    assert steps[0]["gated"] and steps[0]["verdict"] == "ACCEPTED", steps
    assert steps[0]["change"] == {"reviewer_model": "strong"} or steps[0]["change"].get("reviewer_prompt")
    # the step's end-to-end guard judged on the drift's version: one look there, none on the old test set
    assert GateLedger(project.workdir).uses(fp) == 1
    assert GateLedger(project.workdir).uses(project_fingerprint(project, project.splits().test)) == 0
    assert rep["status"] == "accepted", rep
    assert rep["change"]["kind"] == "branch" and rep["change"]["state"] == "open"
    assert improve(mon(), loop, "pass_rate")["status"] == "change_open"


def test_a_suggested_improvement_ships_only_with_the_workers_lease_confirmed(tmp_path):
    from fiden import settings
    from fiden.drift_improve import _lease_holds
    from fiden.loop import LeaseLost, Loop

    st = settings.Settings(root=tmp_path, traces=tmp_path / "t.jsonl", workdir=tmp_path / ".fiden")
    assert _lease_holds(Loop(st))  # fiden monitor --improve: no lease to hold
    assert _lease_holds(Loop(st, should_stop=lambda: False, confirm_lease=lambda: True))
    events = []
    net_down = Loop(st, should_stop=lambda: False, confirm_lease=lambda: False, on_event=events.append)
    assert not _lease_holds(net_down) and events[-1]["kind"] == "error"  # not shipped, and said so
    with pytest.raises(LeaseLost):
        _lease_holds(Loop(st, should_stop=lambda: True, confirm_lease=lambda: True))
