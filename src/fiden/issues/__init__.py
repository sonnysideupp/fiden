"""The Issues inbox: failure types and drift alarms followed over time, ordered by what to fix first, each
with a measured error rate and the evidence for its cause.

An **issue** is a failure type from the monitor's catalog (`fiden monitor`, `fiden.loop.FailureTypes`)
or a drift alarm on a metric (the pass rate, a component's pass rate, the session pass rate). Each one
carries (`fiden.issues.analysis`):

- its **share of runs** in the recent window, with an exact 95% interval, and **users affected**
  (hashed ids, a lower bound, since the monitor scores a sample);
- a **severity** from those, its trend and the importance of its tags, with the reasons;
- **detection**: whether the monitor's drift test alarmed on it (`fiden.drift`: anytime-valid, at most
  alpha = 0.05 chance of any false alarm per epoch over every metric and every look), which is what
  `new` and `spike` alerts fire on;
- **confidence**: how often its runs are real failures to people, measured on random-sample labels,
  with an interval; "uncalibrated" without labels;
- **caused by**: the deploy or commit its rate rose at, from a before/after comparison by the build that
  served each run (`fiden.issues.caused`: anytime-valid, at most 0.05 chance per issue and week of naming
  a deploy it did not rise at), and `fiden blame`'s component when a blame result covers its runs;
- a **status** (open, acknowledged, resolved, regressed, ignored) with its history. People ack, resolve,
  ignore and reopen (`fiden issues`, MCP's `update_issue`, `fiden ui`); the monitor resolves an issue
  when it sees the rate back at the reference and marks a resolved one regressed when it comes back.

Every monitor run refreshes the inbox (`refresh`) and sends the alerts it owes (`fiden.issues.alerts`).
The store is `<workdir>/issues/issues.json` (`fiden.issues.store`)."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

from fiden.issues.alerts import Alerts, Destination, destinations
from fiden.issues.analysis import IssuesPolicy
from fiden.issues.store import ACTIONS, SEVERITIES, STATUSES, Issue, IssueSet, IssueStore, IssueStoreError

__all__ = ["ACTIONS", "SEVERITIES", "STATUSES", "Alerts", "Destination", "Issue", "IssueSet", "IssueStore",
           "IssueStoreError", "IssuesPolicy", "destinations", "policy_of", "refresh", "refresh_from_monitor"]  # fmt: skip


def policy_of(settings) -> IssuesPolicy:
    return IssuesPolicy.from_table(getattr(settings, "issues", None) or {})


def _blame(workdir: Path):
    path = Path(workdir) / "blame.json"
    if not path.is_file():
        return None
    from fiden.blame import Blame

    try:
        return Blame.load(path)
    except (OSError, ValueError, KeyError, TypeError):
        return None


def _scrub(settings):
    from fiden.redact import Redactor

    pii, patterns = getattr(settings, "pii", ()), getattr(settings, "pii_patterns", {})
    if not (pii or patterns):
        return lambda x: x
    r = Redactor(pii, patterns)
    return lambda x: r.redact(x) if isinstance(x, str) else x


def refresh(settings, stored, epoch: dict | None, types: dict, drift, *, clock=time.time, alerts: bool = True,
            post=None, environ=None) -> dict:  # fmt: skip
    """Refresh the inbox from the monitor's store (`stored`, its scored traces), its drift epoch and its
    failure-type catalog; send the alerts the refresh owes. Returns a summary for the monitor's report."""
    from fiden.issues.engine import Refresh

    policy = policy_of(settings)
    workdir = Path(settings.workdir)
    store = IssueStore(workdir)
    with store.locked():
        s = store.load()
        events = Refresh(s, stored, epoch, drift, types, policy, labels_path=getattr(settings, "labels", None),
                         blame=_blame(workdir), workdir=workdir, root=getattr(settings, "root", None),
                         clock=clock).run()  # fmt: skip
        store.save(s)
    report: dict[str, Any] = {"path": str(store.path), "issues": len(s.issues),
                              "active": sum(i.active for i in s.issues.values()),
                              "by_severity": {lvl: sum(1 for i in s.issues.values() if i.active and i.severity == lvl)
                                              for lvl in SEVERITIES},
                              "events": events, "alerts": None}  # fmt: skip
    dests = destinations(getattr(settings, "alerts", None) or {})
    if alerts and dests:
        report["alerts"] = Alerts(workdir, dests, link=policy.ui_url, scrub=_scrub(settings), clock=clock,
                                  environ=environ, post=post).deliver(events, s)  # fmt: skip
    return report


def refresh_from_monitor(settings, drift=None, **kw) -> dict:
    """`refresh` from what the monitor saved: its store, state (epoch, catalog) and policy."""
    from fiden.drift import DriftPolicy
    from fiden.online import MonitorState, store_path
    from fiden.tracing.store import TraceStore

    state = MonitorState.load(Path(settings.workdir) / "monitor" / "state.json")
    path = store_path(settings)
    if not path.exists():
        raise ValueError(
            "nothing scored yet: fiden monitor scores production traffic, and each run updates the inbox"
        )
    stored = TraceStore(path).load()
    if drift is None:
        cfg = dict(getattr(settings, "monitor", None) or {})
        drift = DriftPolicy().updated({k: v for k, v in cfg.items() if k in DriftPolicy().__dict__})
    return refresh(settings, stored, state.epoch, state.types, drift, **kw)
