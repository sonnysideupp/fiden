"""The Issues inbox: identity, severity, confidence from labels, caused-by deploy, blame, statuses and
transitions, through the monitor as production traffic arrives (fiden.issues)."""

from __future__ import annotations

import json
import random

import pytest
from test_online import DAY, T0

from fiden.evals.scoring import Score
from fiden.issues import IssueStore, IssueStoreError, caused
from fiden.issues.analysis import IssuesPolicy
from fiden.online import Monitor, MonitorPolicy
from fiden.tracing.span import Span, Trace
from fiden.tracing.store import TraceStore

REFUND = "Refund issued without approval"
WINDOW = "Misquotes the refund window"


def judge(case, output, trace):
    """The planted outcome: an output "BAD:<type>" fails with that failure type."""
    ok = not str(output).startswith("BAD")
    return Score(float(ok), ok, None if ok else output, {} if ok else {"failure": output.split(":", 1)[1]})


class Traffic:
    """A day at a time of production traffic through the monitor, with its clock at the traffic."""

    def __init__(self, tmp_path, toml: str = "", per_day: int = 100, users: int = 150, seed: int = 1):
        (tmp_path / "fiden.toml").write_text('traces = "traces.jsonl"\nlabels = "labels.jsonl"\n' + toml)
        from fiden import settings

        self.st = settings.load(tmp_path / "fiden.toml")
        self.rng, self.per_day, self.users = random.Random(seed), per_day, users
        self.day, self.i, self.reports = 0, 0, []

    def now(self) -> float:
        return T0 + self.day * DAY

    def run_day(
        self, release: str = "dpl_a", rates: dict[str, float] | None = None, commit: str | None = None
    ):
        rates = {WINDOW: 0.03} if rates is None else rates
        batch = []
        for k in range(self.per_day):
            t0 = self.now() + k * (DAY / self.per_day)
            out = f"fine {self.i}"
            for name, p in rates.items():
                if self.rng.random() < p:
                    out = f"BAD:{name}"
                    break
            tool = "issue_refund" if REFUND in out else "search_docs"
            prod = {"user": f"u_{self.rng.randrange(self.users):04d}", "deploy": release}
            if commit:
                prod["commit"] = commit
            batch.append(Trace(f"t{self.i}", "agent", {"question": f"q {self.i}"}, out, start=t0, end=t0 + 2,
                               meta={"production": prod}, spans=[Span(f"s{self.i}", None, tool, "tool")]))  # fmt: skip
            self.i += 1
        TraceStore(self.st.traces).save_all(batch)
        self.day += 1
        clock = self.now()
        r = Monitor(
            self.st, None, None, MonitorPolicy(sample_rate=1.0), judge=judge, clock=lambda: clock
        ).run()
        self.reports.append(r)
        return r

    def events(self) -> list[dict]:
        return [e for r in self.reports for e in (r.get("issues") or {}).get("events") or []]

    def issues(self):
        return IssueStore(self.st.workdir).load()

    def by_title(self, title: str):
        return next(i for i in self.issues().issues.values() if i.title == title)


@pytest.fixture(scope="module")
def deploy(tmp_path_factory):
    """Six days on dpl_a, then dpl_b plants a refund failure in 15% of runs."""
    tr = Traffic(tmp_path_factory.mktemp("deploy"), '[issues]\ntags = { "issue_refund" = "money" }\n'
                                                    "importance = { money = 1 }\n")  # fmt: skip
    for _ in range(6):
        tr.run_day("dpl_a")
    for _ in range(6):
        tr.run_day("dpl_b", {REFUND: 0.15, WINDOW: 0.03}, commit="0123456789abcdef")
    return tr


# -- through the monitor ------------------------------------------------------------------------------
def test_a_deploy_that_plants_a_failure_is_named_with_both_builds_rates(deploy):
    iss = deploy.by_title(REFUND)
    cb = iss.caused_by
    assert cb["state"] == "named" and cb["release"] == "dpl_b" and cb["previous"] == "dpl_a"
    assert cb["commit"] == "0123456789abcdef" and cb["p_adjusted"] <= 0.05
    assert cb["before"]["x"] == 0 and cb["after"]["rate"] > 0.08 and cb["after"]["ci_level"] == 0.95
    assert "at most 5% chance" in cb["statement"]
    # the steady issue rose at no deploy: nothing is named for it
    assert deploy.by_title(WINDOW).caused_by["state"] == "none"


def test_its_severity_counts_rate_users_trend_and_the_importance_of_its_tags(deploy):
    iss = deploy.by_title(REFUND)
    assert iss.severity == "critical" and "money" in iss.all_tags
    assert any("importance" in r or "money" in r for r in iss.severity_reasons), iss.severity_reasons
    st = iss.stats
    assert st["users"] >= 30 and st["rate_ci"][0] < st["rate"] < st["rate_ci"][1]
    assert sum(d["events"] for d in st["series"]) >= st["events"] and st["trend"] in ("new", "rising")
    assert deploy.by_title(WINDOW).severity in ("low", "medium")


def test_the_drift_alarm_raises_one_event_and_states_its_false_alarm_rate(deploy):
    iss = deploy.by_title(REFUND)
    det = iss.detection
    assert det["alarm"] and det["kind"] in ("new", "spike") and 0 < det["alpha"] <= 0.05  # its share of alpha
    assert "at most 5% chance of any false alarm" in det["false_alarms"]
    mine = [e for e in deploy.events() if e["issue"] == iss.id and e["kind"] in ("new", "spike")]
    assert len(mine) == 1  # every later run sees the same alarm: no second event


def test_no_judge_labels_means_uncalibrated_never_a_made_up_percentage(deploy):
    c = deploy.by_title(REFUND).confidence
    assert c["state"] == "uncalibrated" and "precision" not in c


def test_the_blame_command_is_offered_with_the_issues_runs_written_out(deploy):
    iss = deploy.by_title(REFUND)
    assert iss.blame["state"] == "missing" and iss.blame["command"].startswith("fiden blame --traces ")
    path = deploy.st.workdir / "issues" / "runs" / f"{iss.id}.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    assert any(str(r["output"]).startswith("BAD:" + REFUND) for r in rows)


def test_examples_are_the_issues_own_runs_by_trace_id(deploy):
    iss = deploy.by_title(REFUND)
    assert 1 <= len(iss.examples) <= 5
    assert all(e["release"] == "dpl_b" and REFUND in e["detail"] for e in iss.examples)


def test_a_metric_alarm_is_an_issue_too(deploy):
    titles = {i.title for i in deploy.issues().issues.values()}
    assert "Pass rate fell" in titles


# -- statuses -----------------------------------------------------------------------------------------
def test_people_ack_resolve_ignore_and_reopen_with_history(tmp_path, deploy):
    import shutil

    shutil.copytree(deploy.st.workdir, tmp_path / "w")
    store = IssueStore(tmp_path / "w")
    iss = store.act("ISS-1", "ack", "ana", "looking")
    assert iss.status == "acknowledged" and iss.history[-1] | {"at": 0} == {
        "at": 0, "status": "acknowledged", "from": "open", "by": "ana", "note": "looking"}  # fmt: skip
    iss = store.act("1", "resolve", "ana", "fixed in #12", tags=["Money Path"])
    assert iss.status == "resolved" and not iss.verified and "money-path" in iss.tags
    with pytest.raises(ValueError, match="does not apply"):
        store.act("1", "ack", "ana")
    assert store.act("1", "reopen", "ana").status == "open"
    assert store.act("1", "ignore", "ana").status == "ignored"
    with pytest.raises(KeyError):
        store.act("ISS-99", "ack")
    assert [h["status"] for h in store.load().find("1").history][-4:] == ["acknowledged", "resolved", "open",
                                                                          "ignored"]  # fmt: skip


def test_a_fix_is_resolved_by_the_monitor_and_a_return_is_regressed(tmp_path):
    tr = Traffic(tmp_path, per_day=120)
    for _ in range(5):
        tr.run_day("dpl_a", {WINDOW: 0.02})
    for _ in range(4):
        tr.run_day("dpl_b", {REFUND: 0.2, WINDOW: 0.02})
    iss = tr.by_title(REFUND)
    assert iss.detection["alarm"]
    for _ in range(12):  # dpl_c fixes it: the recent window comes back to the reference
        tr.run_day("dpl_c", {WINDOW: 0.02})
        if tr.by_title(REFUND).status == "resolved":
            break
    iss = tr.by_title(REFUND)
    assert iss.status == "resolved" and iss.verified and iss.history[-1]["by"] == "monitor"
    assert any(e["kind"] == "resolved" and e["issue"] == iss.id for e in tr.events())
    for _ in range(6):
        tr.run_day("dpl_d", {REFUND: 0.25, WINDOW: 0.02})
        if tr.by_title(REFUND).status == "regressed":
            break
    assert tr.by_title(REFUND).status == "regressed"
    assert any(e["kind"] == "regressed" for e in tr.events())


def test_an_ignored_issue_raises_no_events(tmp_path):
    tr = Traffic(tmp_path)
    for _ in range(4):
        tr.run_day("dpl_a", {WINDOW: 0.05})
    iss = tr.by_title(WINDOW)
    IssueStore(tr.st.workdir).act(iss.id, "ignore", "ana")
    before = len(tr.events())
    for _ in range(4):
        tr.run_day("dpl_b", {WINDOW: 0.3})
    assert [e for e in tr.events()[before:] if e["issue"] == iss.id] == []
    assert tr.by_title(WINDOW).status == "ignored"


# -- identity -----------------------------------------------------------------------------------------
def test_a_reworded_failure_type_keeps_its_issue(tmp_path):
    tr = Traffic(tmp_path)
    for _ in range(3):
        tr.run_day("dpl_a", {"Misquotes the refund window policy": 0.06})
    first = {i.id for i in tr.issues().issues.values() if i.kind == "failure_type"}
    for _ in range(3):
        tr.run_day("dpl_a", {"Misquotes the refund-window policy": 0.06})
    s = tr.issues()
    ft = [i for i in s.issues.values() if i.kind == "failure_type"]
    assert {i.id for i in ft} == first and len(ft) == 1 and len(ft[0].keys) == 2


# -- confidence from labels ---------------------------------------------------------------------------
def test_confidence_is_the_judges_precision_on_random_labels_with_an_interval(tmp_path):
    from fiden.judge import Label, LabelStore

    tr = Traffic(tmp_path)
    for _ in range(3):
        tr.run_day("dpl_a", {WINDOW: 0.08})
    stored = TraceStore(tr.st.workdir / "monitor" / "scored.jsonl").load()
    failed = [t for t in stored if t.outcome.get("passed") is False][:12]
    labels = LabelStore(tr.st.labels)
    for k, t in enumerate(failed):  # people agree with the judge on 9 of the 12
        labels.add(Label(t.trace_id, t.output, passed=k >= 9, by="ana", sampled="random"))
    tr.run_day("dpl_a", {WINDOW: 0.08})
    c = tr.by_title(WINDOW).confidence
    assert c["state"] == "measured" and c["scope"] == "issue" and c["labels"] == 12 and c["agreeing"] == 9
    assert c["precision"] == pytest.approx(0.75) and c["ci"][0] < 0.75 < c["ci"][1] and c["ci_level"] == 0.95


def test_crashes_are_exact_not_judged():
    from fiden.issues.analysis import LabelIndex, confidence

    assert confidence(["a"], LabelIndex({}), crash=True)["state"] == "exact"


# -- blame --------------------------------------------------------------------------------------------
def test_a_blame_result_over_its_runs_names_the_component_against_the_chance_floor():
    from types import SimpleNamespace as NS

    from fiden.issues.analysis import blame_for

    runs = [NS(trace=f"t{i}", group=f"g{i}", component="writer", source="swap", fixed=1.0) for i in range(12)]
    runs += [NS(trace=f"t{i}", group=f"g{i}", component="plan", source="swap", fixed=float(i % 4 == 0))
             for i in range(12)]  # fmt: skip
    runs += [
        NS(trace=f"t{i}", group=f"g{i}", component="writer", source="rerun", fixed=0.0) for i in range(12)
    ]
    b = blame_for([f"t{i}" for i in range(12)], NS(runs=runs, failing=list(range(12))), "fiden blame ...")
    assert b["state"] == "found" and b["component"] == "writer" and b["ci"][0] > b["chance"]["ci"][1]
    none = blame_for(["zzz"], NS(runs=runs, failing=list(range(12))), "fiden blame ...")
    assert none["state"] == "missing" and none["command"]


# -- the store ----------------------------------------------------------------------------------------
def test_the_store_refuses_a_newer_format_and_keeps_unknown_fields_out(tmp_path):
    store = IssueStore(tmp_path)
    store.path.parent.mkdir(parents=True)
    store.path.write_text(json.dumps({"format": "fiden.issues", "version": 99, "issues": {}}))
    with pytest.raises(IssueStoreError, match="newer fiden"):
        store.load()
    store.path.write_text(json.dumps({"format": "fiden.issues", "version": 1, "next": 2, "issues": [
        {"id": "ISS-1", "kind": "metric", "keys": ["pass_rate"], "title": "t", "from_the_future": 1}]}))  # fmt: skip
    iss = store.load().find("ISS-1")
    assert iss.title == "t" and not hasattr(iss, "from_the_future")


def test_the_policy_table_is_checked():
    with pytest.raises(ValueError, match=r"\[issues\]"):
        IssuesPolicy.from_table({"caused_by_alpha": 2})
    with pytest.raises(ValueError, match=r"\[issues\]"):
        IssuesPolicy.from_table({"no_such_key": 1})
    assert IssuesPolicy.from_table({"importance": {"money": 2}}).importance == {"money": 2}


# -- caused by deploy: error rates by simulation ------------------------------------------------------
def _fortnight(rng: random.Random, before: float, after: float, per_day: int = 200) -> list[caused.Run]:
    runs, release = [], "a"
    for k in range(14 * per_day):
        at = T0 + k * DAY / per_day
        if k == 7 * per_day:
            release = "b"
        runs.append(caused.Run(at, release, rng.random() < (after if release == "b" else before)))
    return runs


def _named(runs: list[caused.Run], looks: int = 40) -> bool:
    """Look `looks` times as the traffic arrives, as the monitor would; True if any look names `b`."""
    known: dict = {}
    frozen: dict = {}
    for j in range(1, looks + 1):
        upto = runs[: len(runs) * j // looks]
        bounds = caused.boundaries(upto, 48, known)
        tested = caused.test(upto, bounds, 48, 0.05, 20, now=upto[-1].at, frozen=frozen, p_values=False)
        if any(t.named for t in tested):
            return True
    return False


def test_with_no_change_at_the_deploy_it_names_it_at_most_alpha_of_the_time_however_often_it_looks():
    rng = random.Random(7)
    sims = 300
    false = sum(_named(_fortnight(rng, 0.05, 0.05)) for _ in range(sims))
    # at most 5% by design (measured 1-4% by scripts/issues_sim.py); 30 of 300 would be 10%
    assert false / sims <= 0.08, false


def test_a_tripled_rate_at_the_deploy_is_named_most_of_the_time():
    rng = random.Random(8)
    sims = 60
    named = sum(_named(_fortnight(rng, 0.04, 0.12)) for _ in range(sims))
    assert named / sims >= 0.75, named


def test_the_final_test_is_frozen_once_the_window_has_closed():
    rng = random.Random(3)
    runs = _fortnight(rng, 0.02, 0.2)
    frozen: dict = {}
    bounds = caused.boundaries(runs, 48, {})
    [t] = caused.test(runs, bounds, 48, 0.05, 20, frozen=frozen)
    assert t.stage == "final" and t.named and frozen["b"]["named"]
    more = [*runs, *(caused.Run(runs[-1].at + i, "b", False) for i in range(1, 500))]
    [again] = caused.test(more, caused.boundaries(more, 48, {}), 48, 0.05, 20, frozen=frozen)
    assert (again.x_new, again.n_new, again.p) == (t.x_new, t.n_new, t.p)  # never tested again


def test_fishers_exact_test_matches_a_known_value():
    # 24 of 200 against 8 of 200, one-sided: 0.0025 (scipy.stats.fisher_exact, alternative="greater")
    assert caused.fisher_greater(24, 200, 8, 200) == pytest.approx(0.0025, abs=0.0003)
    assert caused.fisher_greater(0, 50, 5, 50) == 1.0
    assert caused.fisher_greater(0, 10, 0, 10) == 1.0


def test_slots_share_alpha_within_a_week():
    import math

    assert sum(caused.slot_share(j) for j in range(1, 10_000)) == pytest.approx(1.0, abs=1e-3)
    assert caused.slot_share(1) == pytest.approx(6 / math.pi**2)


# -- fiden ui --demo's inbox --------------------------------------------------------------------------
def test_the_demo_inbox_is_what_the_monitor_computes_from_its_planted_traffic(tmp_path):
    from fiden.onboard.start import DEMO
    from fiden.ui import demo_issues as demo

    shown, workdir = demo.build(tmp_path / "demo", DEMO, now=T0 + 30 * DAY)
    s = IssueStore(workdir).load()
    by = {i.title: i for i in s.issues.values()}
    refund = by[demo.REFUND]
    assert refund.severity == "critical" and refund.caused_by["state"] == "named"
    assert refund.caused_by["release"] == "v44" and "money" in refund.all_tags
    seats = by[demo.SEATS]
    assert seats.status == "resolved" and seats.verified and seats.caused_by["release"] == "v42"
    crash = next(i for i in s.issues.values() if i.keys[0].startswith("crash:"))
    assert crash.caused_by["state"] != "named" and crash.confidence["state"] == "exact"
    assert by[demo.PLAN].status == "acknowledged" and by[demo.LANGUAGE].status == "ignored"
    assert by[demo.WINDOW].caused_by["state"] == "none"
    assert (
        refund.confidence["state"] == "measured"
        and refund.confidence["ci"][0] < refund.confidence["precision"]
    )
    ids = {json.loads(line)["trace_id"] for line in shown.read_text().splitlines()}
    assert {e["trace_id"] for e in refund.examples} <= ids  # every example opens in the runs view
