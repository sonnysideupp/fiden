"""Issue alerts against a local fake server: routing by severity and tag, dedupe, rate limits, digests,
retries, Slack's format, and the URL never in what fiden prints or stores (fiden.issues.alerts)."""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from fiden.issues import Alerts, Issue, IssueSet, destinations
from fiden.issues.alerts import check_url, slack_message, summary


class Fake:
    """A webhook receiver on 127.0.0.1 that records each body; `fail` makes it answer 500."""

    def __init__(self):
        self.bodies: list[dict] = []
        self.paths: list[str] = []
        self.fail = False
        fake = self

        class H(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def do_POST(self):  # noqa: N802
                n = int(self.headers.get("Content-Length") or 0)
                fake.paths.append(self.path)
                fake.bodies.append(json.loads(self.rfile.read(n)))
                self.send_response(500 if fake.fail else 200)
                self.send_header("Content-Length", "0")
                self.end_headers()

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), H)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        # a URL shaped like a real one, with a secret-looking path, built here (never a literal)
        self.secret = "/services/" + "/".join(["T" + "0" * 8, "B" + "1" * 8, "x" * 24])
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}{self.secret}"

    def close(self):
        self.server.shutdown()
        self.server.server_close()


@pytest.fixture
def fake():
    f = Fake()
    yield f
    f.close()


def issue(n: int, severity="high", tags=(), status="open") -> Issue:
    return Issue(id=f"ISS-{n}", kind="failure_type", keys=[f"labelled: thing {n}"], title=f"Thing {n} <b>&",
                 status=status, severity=severity, tags=list(tags),
                 stats={"rate": 0.12, "rate_ci": [0.1, 0.15], "runs": 700, "events": 84, "users": 61,
                        "window_days": 7, "trend": "rising"},
                 detection={"alarm": True, "kind": "new", "false_alarms": "at most 5% chance of any false alarm"},
                 caused_by={"state": "named", "release": "dpl_b", "previous": "dpl_a", "p_adjusted": 1e-6,
                            "before": {"rate": 0.0}, "after": {"rate": 0.17}},
                 examples=[{"trace_id": "t1", "detail": "the customer's card 4111 1111 1111 1111"}])  # fmt: skip


def the_set(*issues: Issue) -> IssueSet:
    return IssueSet({i.id: i for i in issues}, len(issues) + 1, None, {}, {})


def ev(n: int, kind="new", marker=1.0) -> dict:
    return {"kind": kind, "issue": f"ISS-{n}", "at": 0, "marker": marker, "severity": "high"}


class Clock:
    def __init__(self, t=1_800_000_000.0):
        self.t = t

    def __call__(self):
        return self.t


def alerts(tmp_path, table, clock=None, environ=None):
    return Alerts(tmp_path, destinations(table), link="http://127.0.0.1:4318", clock=clock or Clock(),
                  environ=environ or {})  # fmt: skip


def test_a_webhook_gets_one_json_body_per_event_and_never_the_same_one_twice(tmp_path, fake):
    a = alerts(tmp_path, {"destinations": [{"name": "hook", "url": fake.url}]})
    s = the_set(issue(1))
    r = a.deliver([ev(1)], s)
    assert r["sent"] == 1 and r["failed"] == [] and fake.paths == [fake.secret]
    [body] = fake.bodies
    assert body["schema"] == "fiden.issues.alert/1" and body["events"][0]["event"] == "new"
    got = body["events"][0]["issue"]
    assert got["id"] == "ISS-1" and got["rate_ci"] == [0.1, 0.15] and got["caused_by"]["release"] == "dpl_b"
    assert body["events"][0]["url"] == "http://127.0.0.1:4318/#/issues/ISS-1"
    assert "4111" not in json.dumps(body)  # examples (trace text) never leave
    assert a.deliver([ev(1)], s)["sent"] == 0 and len(fake.bodies) == 1  # deduped
    assert fake.secret not in (tmp_path / "issues" / "alerts.json").read_text()


def test_routing_by_severity_tag_and_event(tmp_path, fake):
    table = {"destinations": [
        {"name": "money", "url": fake.url, "tags": ["money"], "min_severity": "low"},
        {"name": "pager", "url": fake.url, "min_severity": "critical"},
        {"name": "fixed", "url": fake.url, "events": ["resolved"]},
    ]}  # fmt: skip
    s = the_set(issue(1, "medium", ["money"]), issue(2, "high"), issue(3, "critical"), issue(4, "critical",
                                                                                         status="ignored"))  # fmt: skip
    a = alerts(tmp_path, table)
    a.deliver([ev(1), ev(2), ev(3), ev(4), ev(2, "resolved", 2.0)], s)
    sent = sorted((b["events"][0]["issue"]["id"], b["events"][0]["event"]) for b in fake.bodies)
    assert sent == [("ISS-1", "new"), ("ISS-2", "resolved"), ("ISS-3", "new")]


def test_over_the_hourly_limit_the_rest_goes_as_one_digest_then_waits(tmp_path, fake):
    clock = Clock()
    a = alerts(tmp_path, {"destinations": [{"name": "hook", "url": fake.url, "max_per_hour": 3}]}, clock)
    s = the_set(*(issue(n) for n in range(1, 8)))
    r = a.deliver([ev(n) for n in range(1, 8)], s)
    assert r["sent"] == 3 and r["events"] == 7 and r["held"] == 0
    assert [len(b["events"]) for b in fake.bodies] == [1, 1, 5] and fake.bodies[-1]["digest"] is True
    s.issues["ISS-8"] = issue(8)
    r = a.deliver([ev(8)], s)  # the hour is used up: it waits
    assert r["sent"] == 0 and r["held"] == 1 and len(fake.bodies) == 3
    clock.t += 3601
    r = a.deliver([], s)
    assert r["sent"] == 1 and fake.bodies[-1]["events"][0]["issue"]["id"] == "ISS-8"


def test_digest_mode_sends_one_message_a_run(tmp_path, fake):
    a = alerts(tmp_path, {"destinations": [{"name": "daily", "url": fake.url, "digest": True}]})
    s = the_set(*(issue(n) for n in range(1, 4)))
    assert a.deliver([ev(n) for n in range(1, 4)], s)["sent"] == 1
    assert len(fake.bodies) == 1 and len(fake.bodies[0]["events"]) == 3


def test_a_failed_send_is_retried_then_dropped_and_the_reason_never_holds_the_url(tmp_path, fake, capsys):
    fake.fail = True
    a = alerts(tmp_path, {"destinations": [{"name": "hook", "url": fake.url}]})
    s = the_set(issue(1))
    r = a.deliver([ev(1)], s)
    assert r["sent"] == 0 and r["held"] == 1 and r["failed"] == ["hook: HTTP 500"]
    for _ in range(3):
        a.deliver([], s)
    fake.fail = False
    assert a.deliver([], s)["sent"] == 1  # the fifth try
    fake.fail = True
    s.issues["ISS-2"] = issue(2)
    drops = 0
    for _ in range(6):
        r = a.deliver([ev(2)], s)
        drops += r["dropped"]
    assert drops == 1
    assert r["held"] == 0 and r["dropped"] == 0  # five tries, then given up on, and never queued again
    everything = json.dumps(r) + capsys.readouterr().out + (tmp_path / "issues" / "alerts.json").read_text()
    assert fake.secret not in everything and str(fake.server.server_address[1]) not in everything


def test_the_url_can_come_from_the_environment_and_a_missing_one_is_said_by_name(tmp_path, fake):
    table = {"destinations": [{"name": "hook", "url_env": "FIDEN_TEST_HOOK"}]}
    s = the_set(issue(1))
    r = alerts(tmp_path, table, environ={}).deliver([ev(1)], s)
    assert r["failed"] == ["hook: no URL (FIDEN_TEST_HOOK is not set)"] and r["held"] == 1
    r = alerts(tmp_path, table, environ={"FIDEN_TEST_HOOK": fake.url}).deliver([], s)
    assert r["sent"] == 1


def test_slack_messages_are_escaped_blocks_with_a_fallback_text(tmp_path, fake):
    a = alerts(tmp_path, {"destinations": [{"name": "slack", "kind": "slack", "url": fake.url,
                                            "mention": "<!here>"}]})  # fmt: skip
    a.deliver([ev(1)], the_set(issue(1)))
    [body] = fake.bodies
    assert body["text"].startswith("<!here> [high] New issue ISS-1")
    section = body["blocks"][1]["text"]
    assert (
        section["type"] == "mrkdwn" and "&lt;b&gt;&amp;" in section["text"] and "<b>" not in section["text"]
    )
    assert "<http://127.0.0.1:4318/#/issues/ISS-1|ISS-1>" in section["text"]
    assert "[10.0, 15.0]" in section["text"] and "dpl_b" in section["text"]
    digest = slack_message([("new", summary(issue(n), str)) for n in range(1, 30)],
                           destinations({"destinations": [{"name": "s", "kind": "slack", "url": fake.url}]})[0],
                           "http://x", True)  # fmt: skip
    assert digest["blocks"][0]["type"] == "header" and len(digest["blocks"]) <= 50


@pytest.mark.parametrize(
    ("dest", "message"),
    [
        ({"name": "a"}, "give url or url_env"),
        ({"name": "a", "url": "http://hooks.example.com/x"}, "must be https"),
        ({"name": "a", "url_env": "X", "kind": "email"}, "kind is one of"),
        ({"name": "a", "url_env": "X", "min_severity": "urgent"}, "min_severity"),
        ({"name": "a", "url_env": "X", "events": ["deploy"]}, "events are some of"),
        ({"name": "a", "url_env": "X", "max_per_hour": 0}, "max_per_hour"),
        ({"name": "a", "url_env": "X", "secret": 1}, "unknown keys"),
    ],
)
def test_destinations_are_checked_and_the_error_never_says_the_url(dest, message):
    with pytest.raises(ValueError, match=message) as exc:
        destinations({"destinations": [dest]})
    assert "example.com" not in str(exc.value)


def test_a_destination_never_shows_its_url():
    url = "https://hooks." + "example.com/" + "s" * 20
    [d] = destinations({"destinations": [{"name": "a", "url": url}]})
    assert url not in repr(d) and url not in str(d)
    check_url("http://localhost:9/x")
    with pytest.raises(ValueError):
        check_url("http://10.0.0.1/x")


def test_fiden_monitor_alerts_a_new_issue_once_through_the_configured_webhook(tmp_path, fake, monkeypatch):
    from test_issues import REFUND, WINDOW, Traffic

    monkeypatch.setenv("FIDEN_TEST_ISSUES_HOOK", fake.url)
    tr = Traffic(tmp_path, '[[alerts.destinations]]\nname = "hook"\nurl_env = "FIDEN_TEST_ISSUES_HOOK"\n'
                           'min_severity = "high"\n')  # fmt: skip
    for _ in range(5):
        tr.run_day("dpl_a")
    for _ in range(4):
        tr.run_day("dpl_b", {REFUND: 0.15, WINDOW: 0.03})
    got = [(e["event"], e["issue"]["title"]) for b in fake.bodies for e in b["events"]]
    assert got.count(("new", REFUND)) + got.count(("spike", REFUND)) == 1, got
    assert all(title != WINDOW for _, title in got)  # medium: below this destination's severity
    report = tr.reports[-1]
    assert report["issues"]["alerts"]["failed"] == [] and fake.secret not in json.dumps(tr.reports)
