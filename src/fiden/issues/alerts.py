"""Alerts for issues: a generic JSON webhook and Slack incoming webhooks, with routing, dedupe, rate limits
and a digest mode.

```toml
[[alerts.destinations]]
name = "oncall"
kind = "slack"                       # slack (an incoming webhook) or webhook (generic JSON)
url_env = "FIDEN_SLACK_WEBHOOK"      # the URL from this environment variable (or url = "https://...")
min_severity = "high"                # low, medium (the default), high, critical
tags = ["money", "safety"]           # only issues with one of these tags (default: every issue)
events = ["new", "spike", "regressed", "escalated"]   # the default; "resolved" too if you want it
digest = false                       # true: one message per monitor run with everything for it
max_per_hour = 10                    # more than this waits, and goes out as one digest when there is room
mention = "<!subteam^S0123|oncall>"  # Slack only: put in front of the message
```

**What fires.** Only events the statistics stand behind: `new` (a failure type the monitor's drift test
shows above its reference, which had none of it), `spike` (a known one shown above its reference),
`regressed` (a resolved issue whose alarm is raised again, or stays raised while its failures
continue), `escalated` (an active issue reaching high or critical), `resolved` (the monitor saw its
rate back at the reference). The drift test keeps the chance of any false alarm at most alpha (0.05)
per epoch over every metric and every look, so that is the false-alarm rate of `new` and `spike`
alerts too. Ignored issues never alert.

**Dedupe.** Each event is sent to a destination at most once: its key (issue, kind and the alarm or
resolution it is about) is kept in `<workdir>/issues/alerts.json`. An event that could not be delivered
is retried on the next run, up to five times.

**What leaves the machine.** Issue ids, titles (failure-type names, through the `[privacy]` filter),
severities, counts, rates with their intervals, the deploy and its p-value, the confidence figure, and a
link to `fiden ui`. Never a run's input, output or the judge's reasons. The URL is read from the
configuration or the environment when a message is sent and is never printed, logged or stored;
delivery errors name the destination, not the URL. Only https URLs are used (plain http only to this
machine, for testing)."""

from __future__ import annotations

import contextlib
import ipaddress
import json
import os
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from fiden import jsonl
from fiden.issues.analysis import LEVELS
from fiden.issues.store import Issue, IssueSet

KINDS = ("slack", "webhook")
EVENTS = ("new", "spike", "regressed", "escalated", "resolved")
DEFAULT_EVENTS = ("new", "spike", "regressed", "escalated")
MAX_ATTEMPTS = 5
KEEP_SENT = 5000
TITLES = {"new": "New issue", "spike": "Spike", "regressed": "Regressed", "escalated": "Escalated",
          "resolved": "Resolved"}  # fmt: skip


@dataclass
class Destination:
    name: str
    kind: str = "webhook"
    url: str | None = None
    url_env: str | None = None
    min_severity: str = "medium"
    tags: list[str] = field(default_factory=list)
    events: list[str] = field(default_factory=lambda: list(DEFAULT_EVENTS))
    digest: bool = False
    max_per_hour: int = 10
    mention: str = ""

    KEYS = (
        "name",
        "kind",
        "url",
        "url_env",
        "min_severity",
        "tags",
        "events",
        "digest",
        "max_per_hour",
        "mention",
    )

    def __repr__(self) -> str:  # never the URL
        return f"Destination(name={self.name!r}, kind={self.kind!r})"

    def resolve_url(self, environ=None) -> str | None:
        env = os.environ if environ is None else environ
        url = self.url or (env.get(self.url_env) if self.url_env else None)
        return url.strip() if isinstance(url, str) and url.strip() else None

    def wants(self, iss: Issue, kind: str) -> bool:
        if kind not in self.events or iss.status == "ignored":
            return False
        if LEVELS.index(iss.severity) < LEVELS.index(self.min_severity) and kind != "resolved":
            return False
        return not self.tags or bool(set(self.tags) & set(iss.all_tags))


def destinations(table: dict | None) -> list[Destination]:
    """`[alerts]` from fiden.toml: its `destinations`, each checked (a mistake names the destination)."""
    t = dict(table or {})
    bad = set(t) - {"destinations"}
    if bad:
        raise ValueError(f"[alerts]: unknown keys {sorted(bad)} (destinations go in [[alerts.destinations]])")
    out = []
    names = set()
    for i, d in enumerate(t.get("destinations") or []):
        where = f"[[alerts.destinations]] #{i + 1}"
        if not isinstance(d, dict):
            raise ValueError(f"{where} is a table")
        unknown = set(d) - set(Destination.KEYS)
        if unknown:
            raise ValueError(f"{where}: unknown keys {sorted(unknown)}")
        dest = Destination(**{"name": f"destination-{i + 1}", **d})
        where = f"[[alerts.destinations]] {dest.name!r}"
        if dest.name in names:
            raise ValueError(f"{where}: two destinations with this name")
        names.add(dest.name)
        if dest.kind not in KINDS:
            raise ValueError(f"{where}: kind is one of {', '.join(KINDS)}")
        if bool(dest.url) == bool(dest.url_env):
            raise ValueError(
                f"{where}: give url or url_env (the environment variable that holds it), one of them"
            )
        if dest.url:
            check_url(dest.url, where)
        if dest.min_severity not in LEVELS:
            raise ValueError(f"{where}: min_severity is one of {', '.join(LEVELS)}")
        if not isinstance(dest.events, list) or set(dest.events) - set(EVENTS):
            raise ValueError(f"{where}: events are some of {', '.join(EVENTS)}")
        if not isinstance(dest.tags, list) or not all(isinstance(x, str) for x in dest.tags):
            raise ValueError(f"{where}: tags is a list of tags")
        if (
            isinstance(dest.max_per_hour, bool)
            or not isinstance(dest.max_per_hour, int)
            or dest.max_per_hour < 1
        ):
            raise ValueError(f"{where}: max_per_hour is a whole number of at least 1")
        if not isinstance(dest.digest, bool):
            raise ValueError(f"{where}: digest is true or false")
        out.append(dest)
    return out


def check_url(url: str, where: str = "alert destination") -> None:
    """https, or http to this machine only (a local test server). The message never says the URL."""
    u = urlparse(url)
    if u.scheme == "https" and u.hostname:
        return
    if u.scheme == "http" and u.hostname:
        host = u.hostname
        try:
            if host == "localhost" or ipaddress.ip_address(host).is_loopback:
                return
        except ValueError:
            pass
    raise ValueError(f"{where}: the URL must be https (plain http only to this machine)")


# -- messages -----------------------------------------------------------------------------------------
def _pct(v: float | None, digits: int = 1) -> str:
    return "n/a" if v is None else f"{100 * v:.{digits}f}%"


def _ci(ci: list | None) -> str:
    if not ci or ci[0] is None or ci[1] is None:
        return ""
    return f" [{100 * ci[0]:.1f}, {100 * ci[1]:.1f}]"


def summary(iss: Issue, scrub) -> dict:
    """What an alert says about an issue: ids, numbers and fiden's own words only."""
    st, conf, cb = iss.stats or {}, iss.confidence or {}, iss.caused_by or {}
    out: dict[str, Any] = {
        "id": iss.id, "title": scrub(iss.title), "severity": iss.severity, "status": iss.status,
        "tags": iss.all_tags, "trend": st.get("trend"), "events": st.get("events"), "runs": st.get("runs"),
        "rate": st.get("rate"), "rate_ci": st.get("rate_ci"), "users": st.get("users"),
        "window_days": st.get("window_days"), "first_seen": iss.first_seen, "last_seen": iss.last_seen,
        "confidence": {k: conf.get(k) for k in ("state", "scope", "precision", "ci", "labels") if k in conf},
        "detection": {k: (iss.detection or {}).get(k) for k in ("alarm", "kind", "raised_at", "delta", "delta_ci",
                                                                "ci_level", "false_alarms") if k in (iss.detection or {})},
    }  # fmt: skip
    if cb.get("state") == "named":
        out["caused_by"] = {k: cb.get(k) for k in ("release", "deploy", "commit", "branch", "dirty", "previous",
                                                   "p", "p_adjusted", "alpha", "before", "after", "link") if k in cb}  # fmt: skip
    if (iss.blame or {}).get("state") == "found":
        b = iss.blame
        best = (b.get("components") or [{}])[0]
        out["blame"] = {"component": b.get("component"), "fixed": best.get("fixed"), "tried": best.get("tried"),
                        "ci": best.get("ci")}  # fmt: skip
    return out


def _slack_escape(text: Any) -> str:
    return str(text).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def _lines(s: dict) -> list[str]:
    st = []
    rate = (
        f"{_pct(s.get('rate'))}{_ci(s.get('rate_ci'))} of runs" if s.get("runs") else "no runs in the window"
    )
    st.append(rate)
    if s.get("users") is not None:
        st.append(f"{s['users']} user{'s' if s['users'] != 1 else ''} affected")
    if s.get("trend"):
        st.append(str(s["trend"]))
    out = [" · ".join(st)]
    c = s.get("caused_by")
    if c:
        what = f"deploy {c['release']}" + (
            f" (commit {str(c['commit'])[:12]})"
            if c.get("commit") and c.get("commit") != c["release"]
            else ""
        )
        out.append(f"Caused by {what}: {_pct((c.get('before') or {}).get('rate'))} -> {_pct((c.get('after') or {}).get('rate'))}, "
                   f"anytime-valid p = {c.get('p_adjusted'):.2g} (adjusted)")  # fmt: skip
    b = s.get("blame")
    if b and b.get("component"):
        out.append(
            f"In component {b['component']}: its swap fixed {b.get('fixed'):g} of {b.get('tried')} failing runs"
        )
    conf = s.get("confidence") or {}
    if conf.get("state") == "measured":
        out.append(f"Confidence {_pct(conf.get('precision'), 0)}{_ci(conf.get('ci'))} of its failures are real "
                   f"({conf.get('labels')} human labels)")  # fmt: skip
    elif conf.get("state") == "uncalibrated":
        out.append("Confidence: uncalibrated (no human labels yet)")
    return out


def slack_message(items: list[tuple[str, dict]], dest: Destination, link: str, digest: bool) -> dict:
    """A Slack incoming-webhook body: a text fallback and blocks (mrkdwn, escaped)."""
    blocks: list[dict] = []
    head = f"fiden: {len(items)} issue update{'s' if len(items) != 1 else ''}" if digest else None
    if head:
        blocks.append({"type": "header", "text": {"type": "plain_text", "text": head}})
    fallback = []
    for kind, s in items[:20]:
        url = f"{link.rstrip('/')}/#/issues/{s['id']}"
        title = f"*[{s['severity'].upper()}] {TITLES.get(kind, kind)}: <{url}|{_slack_escape(s['id'])}>* {_slack_escape(s['title'])}"
        body = "\n".join(_slack_escape(x) for x in _lines(s))
        blocks.append({"type": "section", "text": {"type": "mrkdwn", "text": f"{title}\n{body}"}})
        fallback.append(f"[{s['severity']}] {TITLES.get(kind, kind)} {s['id']}: {s['title']}")
    if len(items) > 20:
        blocks.append(
            {
                "type": "context",
                "elements": [{"type": "mrkdwn", "text": f"and {len(items) - 20} more in fiden ui"}],
            }
        )
    det = next(
        (
            s.get("detection", {}).get("false_alarms")
            for _, s in items
            if s.get("detection", {}).get("false_alarms")
        ),
        None,
    )
    if det:
        blocks.append(
            {"type": "context", "elements": [{"type": "mrkdwn", "text": _slack_escape(f"Detection: {det}.")}]}
        )
    text = (dest.mention + " " if dest.mention else "") + "; ".join(fallback)
    if dest.mention:
        blocks.insert(0, {"type": "section", "text": {"type": "mrkdwn", "text": dest.mention}})
    return {"text": text[:3000], "blocks": blocks[:50]}


def webhook_message(items: list[tuple[str, dict]], link: str, digest: bool) -> dict:
    return {"source": "fiden", "schema": "fiden.issues.alert/1", "digest": digest, "sent_at": round(time.time(), 3),
            "events": [{"event": kind, "issue": s, "url": f"{link.rstrip('/')}/#/issues/{s['id']}"} for kind, s in items]}  # fmt: skip


# -- delivery -----------------------------------------------------------------------------------------
class Alerts:
    """Routes a refresh's events to the destinations, once each, within their rate limits."""

    def __init__(self, workdir: str | Path, dests: list[Destination], *, link: str = "http://127.0.0.1:4318",
                 scrub=None, clock=time.time, environ=None, post=None):  # fmt: skip
        self.path = Path(workdir) / "issues" / "alerts.json"
        self.dests, self.link, self.clock = dests, link, clock
        self.scrub = scrub or (lambda x: x)
        self.environ = environ
        self._post = post or _post

    def _load(self) -> dict:
        try:
            d = json.loads(self.path.read_text())
            return d if isinstance(d, dict) else {}
        except (OSError, ValueError):
            return {}

    def _save(self, d: dict) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(d, indent=1))
        tmp.replace(self.path)

    def deliver(self, events: list[dict], issues: IssueSet) -> dict:
        """Queue each event for the destinations that want it, then send what the limits allow. Returns
        {"sent": n messages, "events": n events sent, "held": n waiting, "dropped": n given up on after
        MAX_ATTEMPTS tries, "failed": [destination: reason]}."""
        report: dict[str, Any] = {
            "sent": 0,
            "events": 0,
            "held": 0,
            "dropped": 0,
            "failed": [],
            "destinations": len(self.dests),
        }
        if not self.dests:
            return report
        with jsonl.locked(self.path.with_suffix(".lock")):
            d = self._load()
            sent: dict = d.setdefault("sent", {})
            pending: dict = d.setdefault("pending", {})
            times: dict = d.setdefault("times", {})
            dropped: dict = d.setdefault("dropped", {})
            now = self.clock()
            for dest in self.dests:
                done = sent.setdefault(dest.name, {})
                gave_up = dropped.setdefault(dest.name, {})
                queue = pending.setdefault(dest.name, [])
                queued = {q["key"] for q in queue}
                for ev in events:
                    iss = issues.issues.get(ev["issue"])
                    key = f"{ev['issue']}:{ev['kind']}:{ev.get('marker')}"
                    if (
                        iss is None
                        or key in done
                        or key in gave_up
                        or key in queued
                        or not dest.wants(iss, ev["kind"])
                    ):
                        continue
                    queue.append({"key": key, "kind": ev["kind"], "issue": ev["issue"], "attempts": 0})
                    queued.add(key)
                if not queue:
                    continue
                recent = [t for t in times.get(dest.name, []) if now - t < 3600]
                room = dest.max_per_hour - len(recent)
                if room <= 0:
                    report["held"] += len(queue)
                    times[dest.name] = recent
                    continue
                url = dest.resolve_url(self.environ)
                if url is None:
                    report["failed"].append(f"{dest.name}: no URL ({dest.url_env or 'url'} is not set)")
                    report["held"] += len(queue)
                    continue
                try:
                    check_url(url, f"destination {dest.name!r}")
                except ValueError as exc:
                    report["failed"].append(str(exc))
                    report["held"] += len(queue)
                    continue
                # one message each while there is room; the rest (or everything, in digest mode) as one digest
                batches: list[list[dict]] = []
                if dest.digest:
                    batches = [queue[:]]
                else:
                    single = queue[: max(0, room - 1)] if len(queue) > room else queue[:]
                    batches = [[q] for q in single]
                    rest = queue[len(single) :]
                    if rest:
                        batches.append(rest)
                keep: list[dict] = []
                for batch in batches:
                    items = [(q["kind"], summary(issues.issues[q["issue"]], self.scrub)) for q in batch
                             if q["issue"] in issues.issues]  # fmt: skip
                    if not items:
                        continue
                    digest = dest.digest or len(items) > 1
                    body = (slack_message(items, dest, self.link, digest) if dest.kind == "slack"
                            else webhook_message(items, self.link, digest))  # fmt: skip
                    ok, why = self._post(url, body)
                    recent.append(now)
                    if ok:
                        for q in batch:
                            done[q["key"]] = round(now, 3)
                        report["sent"] += 1
                        report["events"] += len(batch)
                    else:
                        report["failed"].append(f"{dest.name}: {why}")
                        for q in batch:
                            q["attempts"] = int(q.get("attempts", 0)) + 1
                            if q["attempts"] < MAX_ATTEMPTS:
                                keep.append(q)
                            else:  # given up on: never queued again
                                gave_up[q["key"]] = round(now, 3)
                                report["dropped"] += 1
                pending[dest.name] = keep
                report["held"] += len(keep)
                times[dest.name] = recent[-max(dest.max_per_hour, 1) * 2 :]
                for book, kept in ((sent, done), (dropped, gave_up)):
                    if len(kept) > KEEP_SENT:
                        book[dest.name] = dict(sorted(kept.items(), key=lambda kv: kv[1])[-KEEP_SENT:])
            self._save(d)
        return report


def _post(url: str, body: dict) -> tuple[bool, str]:
    """POST JSON; (delivered, why not). The reason never holds the URL."""
    from fiden.tracing.http_api import safe_urlopen

    req = urllib.request.Request(url, json.dumps(body).encode(), {"Content-Type": "application/json",  # noqa: S310 - check_url: https, or http to loopback
                                                                  "User-Agent": "fiden-alerts"})  # fmt: skip
    try:
        with safe_urlopen(req, timeout=10, follow_redirects=False) as r:
            status = getattr(r, "status", 200)
            return (200 <= status < 300), f"HTTP {status}"
    except urllib.error.HTTPError as exc:
        with contextlib.suppress(Exception):
            exc.close()
        return False, f"HTTP {exc.code}"
    except Exception as exc:  # noqa: BLE001 - any failure to deliver waits for the next run
        return False, type(exc).__name__
