"""A suggested improvement for a confirmed drift: cluster its failures, draft tests from them, and once
people have confirmed enough of those tests, search for a fix and gate it on cases that include them.

`fiden monitor --improve [METRIC]` runs it locally; fiden cloud queues it as a job of kind `improve` when
a drift alarm is confirmed and the project allows it. Nothing merges on its own:

1. the drift must be a confirmed alarm of the current epoch (`fiden.drift`), not a hunch;
2. the alarm's recent failures are clustered (`fiden.cluster.cluster_failures`), so the report says what
   broke;
3. expected outcomes are drafted for them (`fiden.groundtruth`); they wait for a person in `fiden review`
   like every drafted test. Until `min_new_cases` of the alarm's runs have confirmed tests, the job stops
   there: a gate that never saw the new failures could not show they are fixed;
4. the test-set ledger is checked first: a test set (by fingerprint) that has already judged
   `max_test_uses` candidates is not used again (new confirmed cases change the fingerprint, which is how
   it is refreshed);
5. the optimizer searches on train and validation, and the gate decides on the test split, which holds
   the new cases that hash into it (`fiden loop`'s search: `Loop._optimize`);
6. an accepted change is shipped the way `fiden loop` ships one: a pull request or a local branch, for a
   person to merge. The improvement is only ever a suggestion."""

from __future__ import annotations

import time
from typing import Any

from fiden.online import Monitor, MonitorState, _when, observation
from fiden.tracing.span import Trace


def _matches(t: Trace, metric: str) -> bool:
    if t.outcome.get("passed") is not False and not metric.startswith("component:"):
        return False
    if metric.startswith("failure:"):
        return (t.outcome.get("labels") or {}).get("failure_type") == metric.removeprefix("failure:")
    if metric.startswith("component:"):
        c = (t.outcome.get("components") or {}).get(metric.removeprefix("component:")) or {}
        return c.get("passed") is False
    if metric == "session_pass_rate":
        return (t.meta or {}).get("unit") == "session"
    return (t.meta or {}).get("unit") != "session"


def improve(
    monitor: Monitor,
    loop,
    metric: str | None = None,
    min_new_cases: int = 3,
) -> dict[str, Any]:
    """Run the suggested improvement for `metric` (a drift metric key such as "pass_rate" or
    "failure:type:wrong-filter"; default: the open alarm with the largest change). `loop` is the project's
    `fiden.loop.Loop` (its drafter, optimizer and shipper)."""
    from fiden.cluster import cluster_failures
    from fiden.evals.gate import GateLedger, GatePolicy, project_fingerprint
    from fiden.groundtruth import ExpectationStore
    from fiden.loop import LoopState

    started = time.time()
    emit = loop.emit
    state = MonitorState.load(monitor.state_path)
    ep = state.epoch or {}
    alarms = ep.get("alarms") or {}
    report: dict[str, Any] = {"kind": "improve", "metric": metric, "status": None, "alarm": None, "clusters": [],
                              "tests": None, "optimize": None, "change": None}  # fmt: skip
    if not alarms:
        report["status"] = "no_alarm"
        report["message"] = "no confirmed drift in the current epoch: nothing to improve"
        return report
    if metric is None:
        metric = max(alarms, key=lambda k: abs(alarms[k].get("delta") or 0))
    if metric not in alarms:
        report["status"] = "no_alarm"
        report["message"] = (
            f"{metric} is not a confirmed drift of the current epoch (open: {', '.join(sorted(alarms))})"
        )
        return report
    report["metric"], report["alarm"] = metric, alarms[metric]
    start = float(ep["start"])
    stored = monitor.stored()
    recent = [t for t in stored if _when(t) > start and observation(t) is not None]
    failures = [t for t in recent if _matches(t, metric)]
    passes = [t for t in recent if t.outcome.get("passed") is True][:500]
    report["failures"] = len(failures)
    if not failures:
        report["status"] = "no_failures"
        report["message"] = "the alarm's runs are no longer in the monitor's store"
        return report

    clusters = cluster_failures(failures + passes, loop.llm)
    report["clusters"] = [
        {"label": c.label, "description": c.description, "size": c.size} for c in clusters[:8]
    ]
    emit("improvement_started", f"Suggested improvement for {alarms[metric].get('label') or metric}: "
         f"{len(failures)} failing runs in {len(clusters)} failure types", metric=metric)  # fmt: skip

    project = loop.project()
    lstate = LoopState.load(loop.state_path)
    if loop.s.tests is not None:
        loop._draft(failures[:40], project, report, lstate)
        store = ExpectationStore(loop.s.tests)
        ids = {t.trace_id for t in failures}
        mine = [e for e in store.load().values() if e.source_trace in ids]
        confirmed = [e for e in mine if e.status == "confirmed"]
        report["tests"] = {"drafted": sum(e.status == "draft" for e in mine), "confirmed": len(confirmed),
                           "needed": min_new_cases}  # fmt: skip
    else:
        confirmed = []
        report["tests"] = {"drafted": 0, "confirmed": 0, "needed": min_new_cases}
    if project is None:
        report["status"] = "no_project"
        report["message"] = "no project to optimize: the tests are drafted; a person can take it from there"
        lstate.save(loop.state_path)
        return report
    if len(confirmed) < min_new_cases:
        report["status"] = "needs_review"
        report["message"] = (f"{len(confirmed)} of the {min_new_cases} confirmed tests from these failures the gate "
                             "needs: confirm the drafts in fiden review, then run this again")  # fmt: skip
        emit("needs_review", report["message"], metric=metric, **report["tests"])
        lstate.save(loop.state_path)
        return report
    if lstate.change and lstate.change.get("state") == "open":
        report["status"] = "change_open"
        report["message"] = (
            f"a shipped change is waiting for review ({lstate.change.get('url') or lstate.change.get('branch')})"
        )
        lstate.save(loop.state_path)
        return report

    splits = project.splits()
    test = splits.test
    in_test = sum(1 for c in test if (c.meta or {}).get("expectation") in {e.id for e in confirmed})
    report["tests"]["in_test_split"] = in_test
    policy = GatePolicy()  # what the loop's optimizer gates with
    uses = len(GateLedger(project.workdir)._load().get(project_fingerprint(project, test), []))
    report["ledger"] = {"uses": uses, "limit": policy.max_test_uses}
    if policy.max_test_uses is not None and uses >= policy.max_test_uses:
        report["status"] = "test_set_spent"
        report["message"] = (f"this test set has judged {uses} candidates (limit {policy.max_test_uses}): confirm "
                             "more tests to refresh it before another gate")  # fmt: skip
        emit("needs_review", report["message"], metric=metric)
        lstate.save(loop.state_path)
        return report
    if not in_test:
        emit("note", "None of the new tests hash into the test split: the gate decides on the existing test set, "
             "with the new failures in training and validation", metric=metric)  # fmt: skip
    report["optimize"] = loop._optimize(project, lstate)
    report["change"] = lstate.change
    lstate.save(loop.state_path)
    verdict = (report["optimize"] or {}).get("verdict")
    report["status"] = "accepted" if verdict == "ACCEPTED" else "rejected"
    report["duration_s"] = round(time.time() - started, 2)
    return report
