"""`fiden issues`: the Issues inbox from the command line."""

from __future__ import annotations

import json
import math
import time

from fiden.cli._common import _settings

ACTION_VERBS = {"ack": "acknowledged", "resolve": "resolved", "ignore": "ignored", "reopen": "reopened"}


def _pct(v, digits: int = 1) -> str:
    return "n/a" if v is None else f"{100 * v:.{digits}f}%"


def _ci(ci) -> str:
    if not ci or ci[0] is None:
        return ""
    return f" [{100 * ci[0]:.1f}, {100 * ci[1]:.1f}]"


def level(v) -> str:
    """A confidence level as a percentage with the digits it needs (98.5%, 99.998%), never "100%"."""
    if v is None:
        return "n/a"
    miss = 1 - float(v)
    if miss < 1e-6:
        return ">99.9999%"
    digits = max(0, min(6, math.ceil(-math.log10(miss)) - 1))
    return f"{100 * (1 - miss):.{digits}f}%"


def _when(ts) -> str:
    return time.strftime("%Y-%m-%d %H:%M", time.localtime(ts)) if ts else "never"


def _store(a):
    from fiden.issues import IssueStore

    return IssueStore(_settings(a).workdir)


def _load(a):
    from fiden.issues import IssueStoreError

    try:
        return _store(a).load()
    except IssueStoreError as exc:
        raise SystemExit(f"fiden issues: {exc}") from None


def confidence_text(c: dict) -> str:
    if not c:
        return "n/a"
    if c.get("state") == "measured":
        scope = "this issue's" if c.get("scope") == "issue" else "judge-wide:"
        return f"{_pct(c.get('precision'), 0)}{_ci(c.get('ci'))} of its failures real ({scope} {c.get('labels')} labels)"
    if c.get("state") == "exact":
        return "exact (crashes are recorded)"
    return "uncalibrated"


def caused_text(cb: dict) -> str:
    st = cb.get("state")
    if st == "named":
        what = cb["release"] + (f" (commit {str(cb['commit'])[:12]}{', dirty' if cb.get('dirty') else ''})"
                                if cb.get("commit") and cb.get("commit") != cb["release"] else "")  # fmt: skip
        return f"deploy {what}, p = {cb.get('p_adjusted'):.2g} (adjusted)"
    if st == "none":
        return "no deploy boundary associated"
    if st == "unknown":
        return "unknown (no release on the runs)"
    return "not tested"


def _row(i) -> str:
    st = i.stats or {}
    users = "?" if st.get("users") is None else str(st["users"])
    rate = _pct(st.get("rate")) if st.get("runs") else "n/a"
    return (f"{i.id:<8} {i.severity:<9} {i.status:<13} {rate:>6} {users:>6}  {(st.get('trend') or ''):<8} "
            f"{i.title[:70]}")  # fmt: skip


def cmd_issues(a) -> int:
    cmd = getattr(a, "issues_cmd", None) or "list"
    if cmd == "refresh":
        from fiden.issues import IssueStoreError, refresh_from_monitor

        try:
            r = refresh_from_monitor(_settings(a), alerts=not a.no_alerts)
        except (IssueStoreError, ValueError) as exc:
            raise SystemExit(f"fiden issues: {exc}") from None
        if a.json:
            print(json.dumps(r, indent=1, default=str))
            return 0
        print(f"{r['active']} active of {r['issues']} issues ({r['path']})")
        for ev in r["events"]:
            print(f"  {ev['kind']:<10} {ev['issue']} ({ev['severity']})")
        al = r.get("alerts") or {}
        if al.get("destinations"):
            print(
                f"alerts: {al['sent']} sent, {al['held']} waiting"
                + "".join(f"; not delivered: {f}" for f in al["failed"])
            )
        return 0
    if cmd == "alerts":
        return _alerts(a)
    if cmd in ACTION_VERBS or cmd == "tag":
        st = _settings(a)
        from fiden.issues import IssueStore, IssueStoreError

        try:
            if cmd == "tag":
                iss = IssueStore(st.workdir).act(a.id, None, a.by or st.review_by, tags=[] if a.remove else a.tags,
                                                 untag=a.tags if a.remove else [])  # fmt: skip
            else:
                iss = IssueStore(st.workdir).act(a.id, cmd, a.by or st.review_by, a.note or "")
        except (KeyError, ValueError, IssueStoreError) as exc:
            raise SystemExit(f"fiden issues: {exc.args[0] if exc.args else exc}") from None
        if a.json:
            print(json.dumps(iss.to_dict(), indent=1, default=str))
        elif cmd == "tag":
            print(f"{iss.id} tags: {', '.join(iss.all_tags) or 'none'}")
        else:
            print(f"{iss.id} {ACTION_VERBS[cmd]}: {iss.title}" + (" (the monitor confirms a resolve once it sees the "
                  "rate back at the reference)" if cmd == "resolve" and not iss.verified else ""))  # fmt: skip
        return 0
    s = _load(a)
    if cmd == "show":
        try:
            iss = s.find(a.id)
        except KeyError as exc:
            raise SystemExit(f"fiden issues: {exc.args[0]}") from None
        if a.json:
            print(json.dumps(iss.to_dict(), indent=1, default=str))
            return 0
        _show(iss)
        return 0
    rows = s.ordered()
    if a.status != "all":
        want = {"active": ("open", "acknowledged", "regressed")}.get(a.status, (a.status,))
        rows = [i for i in rows if i.status in want]
    if a.severity:
        from fiden.issues import SEVERITIES

        rows = [i for i in rows if SEVERITIES.index(i.severity) >= SEVERITIES.index(a.severity)]
    if a.tag:
        rows = [i for i in rows if a.tag in i.all_tags]
    rows = rows[: a.limit]
    if a.json:
        print(json.dumps({"issues": [i.to_dict() for i in rows], "updated_at": s.updated_at, "source": s.source},
                         indent=1, default=str))  # fmt: skip
        return 0
    if not s.issues:
        print("no issues yet: fiden monitor finds them in production traffic (each run updates the inbox)")
        return 0
    print(f"{'id':<8} {'severity':<9} {'status':<13} {'runs':>6} {'users':>6}  {'trend':<8} title")
    for i in rows:
        print(_row(i))
    if not rows:
        print(f"(no {a.status} issue" + (f" at {a.severity} or above" if a.severity else "") + ")")
    src = s.source or {}
    print(
        f"\nupdated {_when(s.updated_at)} from {src.get('runs', 0)} scored runs; `fiden issues show ID` for one"
    )
    return 0


def _show(iss) -> None:
    st, det, cb, bl = iss.stats or {}, iss.detection or {}, iss.caused_by or {}, iss.blame or {}
    print(f"{iss.id}  {iss.title}")
    print(f"  {iss.severity} · {iss.status}" + (" (confirmed by the monitor)" if iss.status == "resolved" and iss.verified
                                                  else "") + f" · tags: {', '.join(iss.all_tags) or 'none'}")  # fmt: skip
    if iss.description:
        print(f"  {iss.description}")
    if st.get("runs"):
        print(f"  {st['events']} of {st['runs']} scored runs in the last {st['window_days']:g} days: "
              f"{_pct(st['rate'])}{_ci(st.get('rate_ci'))} (95% exact interval)")  # fmt: skip
    if st.get("users") is not None:
        share = (
            f", {_pct(st.get('user_share'))}{_ci(st.get('user_share_ci'))} of users seen"
            if st.get("users_seen")
            else ""
        )
        print(f"  {st['users']} users affected (at least: the monitor scores a sample){share}")
    print(f"  first seen {_when(iss.first_seen)}, last seen {_when(iss.last_seen)}; trend {st.get('trend')}")
    if det.get("alarm"):
        print(f"  detection: the drift test alarmed {_when(det.get('raised_at'))} ({det.get('kind')}): "
              f"{_pct((det.get('reference') or {}).get('rate'))} -> {_pct((det.get('recent') or {}).get('rate'))}, "
              f"change {_ci(det.get('delta_ci')).strip()} pts at {level(det.get('ci_level'))}")  # fmt: skip
    else:
        print(f"  detection: {det.get('status', 'untested')} (no alarm)")
    if det.get("false_alarms"):
        print(f"    {det['false_alarms']}")
    print(f"  confidence: {confidence_text(iss.confidence)}")
    if (iss.confidence or {}).get("note"):
        print(f"    {iss.confidence['note']}")
    print(f"  caused by: {caused_text(cb)}")
    if cb.get("state") == "named":
        b, a_ = cb.get("before") or {}, cb.get("after") or {}
        print(f"    {b.get('x')}/{b.get('n')} runs on {cb.get('previous')} ({_pct(b.get('rate'))}{_ci(b.get('ci'))}) -> "
              f"{a_.get('x')}/{a_.get('n')} on {cb.get('release')} ({_pct(a_.get('rate'))}{_ci(a_.get('ci'))}); {cb.get('test')}")  # fmt: skip
        if cb.get("link"):
            print(f"    {cb['link']}")
    elif cb.get("note"):
        print(f"    {cb['note']}")
    if cb.get("statement"):
        print(f"    {cb['statement']}")
    if bl.get("state") == "found":
        print(f"  blame: {bl.get('note')}")
    else:
        print(
            f"  blame: {bl.get('note', 'not computed')}"
            + (f"\n    {bl['command']}" if bl.get("command") else "")
        )
    print(f"  severity: {'; '.join(iss.severity_reasons)}")
    if iss.examples:
        print("  example runs (fiden ui: #/runs/<id>):")
        for e in iss.examples:
            print(
                f"    {e['trace_id']}  {_when(e.get('at'))}  {e.get('release') or ''}  {e.get('detail') or ''}"[
                    :160
                ]
            )
    print("  history:")
    for h in iss.history[-8:]:
        print(
            f"    {_when(h.get('at'))}  {h.get('status'):<13} by {h.get('by')}"
            + (f": {h['note']}" if h.get("note") else "")
        )


def _alerts(a) -> int:
    from fiden.issues import destinations

    st = _settings(a)
    dests = destinations(st.alerts)
    if not dests:
        print("no alert destinations: add [[alerts.destinations]] to fiden.toml (docs/guides/issues.md)")
        return 0
    path = st.workdir / "issues" / "alerts.json"
    try:
        d = json.loads(path.read_text()) if path.exists() else {}
    except ValueError:
        d = {}
    for dest in dests:
        url = "set" if dest.resolve_url() else f"NOT SET ({dest.url_env or 'url'})"
        pending = len((d.get("pending") or {}).get(dest.name) or [])
        sent = len((d.get("sent") or {}).get(dest.name) or {})
        print(f"{dest.name}: {dest.kind}, URL {url}; severity {dest.min_severity} and up"
              + (f", tags {', '.join(dest.tags)}" if dest.tags else "") + f"; events {', '.join(dest.events)}"
              + ("; digest" if dest.digest else "") + f"; at most {dest.max_per_hour}/hour; {sent} sent, {pending} waiting")  # fmt: skip
    return 0


def register(sub) -> None:
    p = sub.add_parser(
        "issues", help="the Issues inbox: failure types and drift alarms, by what to fix first"
    )
    p.add_argument("--json", action="store_true", help="print JSON")
    p.add_argument("--status", default="active", choices=["active", "all", "open", "acknowledged", "resolved",
                                                          "regressed", "ignored"],
                   help="which issues to list (default active: open, acknowledged or regressed)")  # fmt: skip
    p.add_argument(
        "--severity", choices=["low", "medium", "high", "critical"], help="only this severity and above"
    )
    p.add_argument("--tag", help="only issues with this tag")
    p.add_argument("--limit", type=int, default=50, help="issues to list at most (default 50)")
    p.set_defaults(fn=cmd_issues, issues_cmd=None)
    isub = p.add_subparsers(dest="issues_cmd")
    q = isub.add_parser("list", help="the inbox (the default)")
    q.add_argument("--json", action="store_true", help="print JSON")
    q.add_argument("--status", default="active", choices=["active", "all", "open", "acknowledged", "resolved",
                                                          "regressed", "ignored"], help="which issues to list")  # fmt: skip
    q.add_argument(
        "--severity", choices=["low", "medium", "high", "critical"], help="only this severity and above"
    )
    q.add_argument("--tag", help="only issues with this tag")
    q.add_argument("--limit", type=int, default=50, help="issues to list at most (default 50)")
    q.set_defaults(fn=cmd_issues)
    q = isub.add_parser("show", help="one issue: its numbers, detection, confidence, caused-by, blame, runs")
    q.add_argument("id", help="an issue id (ISS-3, or 3)")
    q.add_argument("--json", action="store_true", help="print JSON")
    q.set_defaults(fn=cmd_issues)
    for name, help_ in (("ack", "acknowledge: someone is on it (alerts only if it gets worse)"),
                        ("resolve", "mark it fixed (the monitor confirms, or marks it regressed)"),
                        ("ignore", "stop alerting on it"), ("reopen", "open it again")):  # fmt: skip
        q = isub.add_parser(name, help=help_)
        q.add_argument("id", help="an issue id (ISS-3, or 3)")
        q.add_argument("--note", help="why, kept in its history")
        q.add_argument("--by", help="who (default: [review] by in fiden.toml)")
        q.add_argument("--json", action="store_true", help="print the issue as JSON")
        q.set_defaults(fn=cmd_issues)
    q = isub.add_parser("tag", help="add tags to an issue (or --remove them)")
    q.add_argument("id", help="an issue id")
    q.add_argument("tags", nargs="+", help="tags, e.g. money safety")
    q.add_argument("--remove", action="store_true", help="remove these tags")
    q.add_argument("--by", help="who (default: [review] by in fiden.toml)")
    q.add_argument("--json", action="store_true", help="print the issue as JSON")
    q.set_defaults(fn=cmd_issues)
    q = isub.add_parser("refresh", help="recompute the inbox from what fiden monitor scored (no judge calls)")
    q.add_argument("--no-alerts", action="store_true", help="update the inbox without sending alerts")
    q.add_argument("--json", action="store_true", help="print JSON")
    q.set_defaults(fn=cmd_issues)
    q = isub.add_parser(
        "alerts", help="the alert destinations and what each has sent or holds (never the URL)"
    )
    q.set_defaults(fn=cmd_issues)
