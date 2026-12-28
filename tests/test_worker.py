"""fiden worker against a fake control plane that speaks docs/worker-protocol.md: hello, claim,
heartbeat, events, finish; only summaries leave (redacted); lost leases and revoked tokens."""

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest
from loop_support import loop_for, model, production

from fiden.groundtruth import ExpectationStore
from fiden.llm import ScriptedChat
from fiden.redact import Redactor
from fiden.ship.shippers import BranchShipper
from fiden.worker import Client, ServerError, Worker, summary

TOKEN = "fdw_test"


class FakeCloud:
    def __init__(self):
        self.jobs, self.calls, self.events, self.finished = [], [], [], {}
        self.lease_lost = False
        self.labels, self.acked, self.no_labels = [], [], True
        cloud = self

        class H(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def _send(self, status, body=None):
                data = b"" if body is None else json.dumps(body).encode()
                self.send_response(status)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def do_POST(self):  # noqa: N802
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])) or b"{}")
                cloud.calls.append((self.path, body))
                if self.headers.get("Authorization") != f"Bearer {TOKEN}":
                    return self._send(401, {"error": "unknown token"})
                if self.path == "/api/v1/worker/hello":
                    return self._send(200, {"worker_id": "wkr_1", "poll_s": 1})
                if self.path == "/api/v1/worker/labels":
                    if cloud.no_labels:
                        return self._send(404, {"error": "no such endpoint"})
                    if "ack" in body:
                        cloud.acked.append(body)
                        cloud.labels = [
                            x for x in cloud.labels if x["id"] not in body["ack"] + body["dropped"]
                        ]
                        return self._send(200, {"ok": True})
                    return self._send(200, {"labels": cloud.labels})
                if self.path == "/api/v1/worker/jobs/claim":
                    return self._send(200, {"job": cloud.jobs.pop(0)}) if cloud.jobs else self._send(204)
                jid = self.path.split("/")[5]
                if self.path.endswith("/heartbeat"):
                    return (
                        self._send(409, {"error": "lease gone"})
                        if cloud.lease_lost
                        else self._send(200, {"lease_s": 600})
                    )
                if self.path.endswith("/events"):
                    cloud.events += body["events"]
                    return self._send(200, {"ok": True})
                if self.path.endswith("/finish"):
                    cloud.finished[jid] = body
                    return self._send(200, {"ok": True})
                return self._send(404, {"error": "no"})

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), H)
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()


@pytest.fixture
def cloud():
    c = FakeCloud()
    yield c
    c.server.shutdown()


def worker_for(cloud, st, root, token=TOKEN, **kw):
    redact = Redactor(["email"]).redact
    make = lambda project, params, on_event: loop_for(  # noqa: E731
        st, ScriptedChat(model), shipper=BranchShipper(root, "agent_config.json"), on_event=on_event
    )
    return Worker(Client(cloud.url, token), "w1", {"tiny-sql": st.project}, make, redact=redact,
                  log=lambda m: None, **kw)  # fmt: skip


def test_a_job_runs_the_loop_and_only_a_redacted_summary_leaves(app, cloud):
    root, st = app
    production(st)
    cloud.jobs.append({"id": "job_1", "kind": "tick", "project": "tiny-sql", "params": {}, "lease_s": 600})
    w = worker_for(cloud, st, root, heartbeat_s=0.05)
    w.hello()
    assert w.worker_id == "wkr_1" and cloud.calls[0][1]["projects"] == [
        {"name": "tiny-sql", "spec": st.project}
    ]
    assert w.run_job(w.claim())
    done = cloud.finished["job_1"]
    assert done["ok"] and done["report"]["traces_new"] == 48
    assert {t["label"] for t in done["report"]["types"]} >= {"Wrong filter", "Misspelled column"}
    assert "examples" not in json.dumps(done)  # trace summaries never leave
    kinds = [e["kind"] for e in cloud.events]
    assert "new_failure_type" in kinds and "drafted_tests" in kinds
    assert w.claim() is None  # 204: nothing waiting


def test_an_optimize_job_searches_now_and_reports_the_change(app, cloud):
    root, st = app
    production(st)
    w = worker_for(cloud, st, root)
    w.hello()
    cloud.jobs.append({"id": "job_1", "kind": "tick", "project": "tiny-sql", "params": {}, "lease_s": 600})
    w.run_job(w.claim())
    store = ExpectationStore(st.tests)
    for e in store.with_status("draft")[:2]:  # below min_confirmed: only an explicit optimize searches
        store.review(e.id, "confirm", by="ana")
    cloud.jobs.append(
        {"id": "job_2", "kind": "optimize", "project": "tiny-sql", "params": {}, "lease_s": 600}
    )
    w.run_job(w.claim())
    rep = cloud.finished["job_2"]["report"]
    assert rep["optimize"]["verdict"] == "ACCEPTED" and "report" not in rep["optimize"]
    assert rep["change"]["kind"] == "branch" and set(rep["change"]) == {
        "kind",
        "url",
        "branch",
        "number",
        "state",
    }


def test_a_lost_lease_means_the_result_is_not_sent(app, cloud):
    root, st = app
    production(st)
    cloud.lease_lost = True
    cloud.jobs.append({"id": "job_1", "kind": "tick", "project": "tiny-sql", "params": {}, "lease_s": 600})
    w = worker_for(cloud, st, root, heartbeat_s=0.01)
    w.hello()

    slow = w.make_loop

    def make(project, params, on_event):
        lp = slow(project, params, on_event)
        tick = lp.tick
        lp.tick = lambda **kw: (__import__("time").sleep(0.2), tick(**kw))[1]
        return lp

    w.make_loop = make
    assert w.run_job(w.claim()) is False and "job_1" not in cloud.finished


def test_the_worker_confirms_a_claim_before_running_it_and_skips_one_it_lost(app, cloud):
    root, st = app
    w = worker_for(cloud, st, root, heartbeat_s=3600)
    w.hello()
    cloud.jobs.append({"id": "job_1", "kind": "tick", "project": "nope", "params": {}, "lease_s": 600})
    w.run_job(w.claim())
    paths = [c[0] for c in cloud.calls]
    assert paths.index("/api/v1/worker/jobs/job_1/heartbeat") < paths.index(
        "/api/v1/worker/jobs/job_1/finish"
    )
    cloud.lease_lost = True  # the claim's reply came too late: the job went back
    cloud.jobs.append({"id": "job_2", "kind": "tick", "project": "tiny-sql", "params": {}, "lease_s": 600})
    assert w.run_job(w.claim()) is False and "job_2" not in cloud.finished


def test_an_unknown_project_fails_the_job_and_a_revoked_token_stops_the_worker(app, cloud):
    root, st = app
    w = worker_for(cloud, st, root)
    w.hello()
    cloud.jobs.append({"id": "job_9", "kind": "tick", "project": "other", "params": {}, "lease_s": 600})
    w.run_job(w.claim())
    assert (
        cloud.finished["job_9"]["ok"] is False and "does not run project" in cloud.finished["job_9"]["error"]
    )
    with pytest.raises(SystemExit, match="refused this worker's token"):
        worker_for(cloud, st, root, token="fdw_revoked").run_forever()
    with pytest.raises(ServerError):
        Client(cloud.url, "fdw_revoked").call("/api/v1/worker/hello")


def test_summary_scrubs_text_and_drops_local_details():
    rep = {"types": [{"key": "k", "label": "refund to ana@acme.com failed", "count": 2, "rate": 0.1,
                      "status": "new", "examples": ["secret trace"]}],
           "optimize": {"verdict": "ACCEPTED", "report": "/home/me/.fiden/report.md", "change": {"p": "x" * 900}},
           "change": {"kind": "branch", "branch": "fiden/1", "state": "open", "config": {"p": "y"}}}  # fmt: skip
    out = summary(rep, Redactor(["email"]).redact)
    assert "ana@acme.com" not in json.dumps(out) and "examples" not in out["types"][0]
    assert "report" not in out["optimize"] and len(out["optimize"]["change"]["p"]) <= 501
    assert "config" not in out["change"]


def test_a_jobs_limits_only_tighten_the_workers_own(tmp_path, monkeypatch):
    from fiden import cli

    (tmp_path / "fiden.toml").write_text("[budget]\nllm_calls = 10\nagent_runs = 40\n")
    monkeypatch.chdir(tmp_path)
    got = {}
    monkeypatch.setattr(cli, "cmd_worker", lambda a: got.setdefault("a", a) and 0)
    cli.main(["worker", "--server", "http://127.0.0.1:1"])
    a = got["a"]
    lp = cli._loop(a, {"max_llm_calls": 3, "max_runs": 100, "min_cases": 2})
    assert a._budget.llm_calls == 3 and lp.policy.max_runs == 40 and lp.policy.min_cases == 2
    cli._loop(a, {"max_llm_calls": 50, "max_llm_usd": 1.5})
    assert a._budget.llm_calls == 10 and a._budget.llm_usd == 1.5


def test_a_monitor_job_runs_its_runner_and_queue_outputs_leave_only_when_opted_in(app, cloud):
    root, st = app
    report = {"kind": "monitor", "traces_new": 3, "types": [],
              "clusters": [{"key": "k", "label": "L", "suggested_file": "/home/me/x.jsonl"}],
              "queue": {"queue": 1, "items": [{"key": "abc", "trace_id": "secret-trace", "stratum": "uncertain",
                                               "random": False, "reasons": ["mail ana@example.com"], "unit": "trace",
                                               "view": {"input": "from ana@example.com"}}]}}  # fmt: skip
    got = []
    runners = {
        "monitor": lambda project, params, on_event: (got.append(params), json.loads(json.dumps(report)))[1]
    }
    for annotation, job in ((False, "job_1"), (True, "job_2")):
        cloud.jobs.append({"id": job, "kind": "monitor", "project": "tiny-sql", "params": {"sample_rate": 0.5},
                           "lease_s": 600})  # fmt: skip
        w = worker_for(cloud, st, root, runners=runners, annotation=annotation)
        w.hello()
        assert cloud.calls[-1][1]["kinds"] == ["tick", "optimize", "monitor"]
        assert w.run_job(w.claim())
    assert got == [{"sample_rate": 0.5}] * 2
    off, on = cloud.finished["job_1"]["report"], cloud.finished["job_2"]["report"]
    text = json.dumps(off)
    assert "secret-trace" not in text and "/home/me" not in text and "ana@example.com" not in text
    assert off["queue"]["items"][0]["key"] == "abc" and "view" not in off["queue"]["items"][0]
    assert on["queue"]["items"][0]["view"]["input"] != "from ana@example.com"  # redacted
    assert "from" in on["queue"]["items"][0]["view"]["input"]


def test_a_worker_refuses_a_kind_it_does_not_run(app, cloud):
    root, st = app
    cloud.jobs.append({"id": "job_1", "kind": "improve", "project": "tiny-sql", "params": {}, "lease_s": 600})
    w = worker_for(cloud, st, root)
    w.hello()
    w.run_job(w.claim())
    assert cloud.finished["job_1"]["ok"] is False and "improve" in cloud.finished["job_1"]["error"]


def test_labels_from_the_cloud_are_stored_and_acknowledged_and_an_old_server_is_left_alone(app, cloud):
    root, st = app
    stored = []

    def on_labels(project, labels):
        stored.extend(labels)
        return [x["id"] for x in labels if x["key"] != "gone"]

    w = worker_for(cloud, st, root, on_labels=on_labels)
    w.hello()
    assert w.sync_labels("tiny-sql") == 0 and w.labels_supported is False  # 404: an older control plane
    cloud.no_labels = False
    cloud.labels = [{"id": "l1", "key": "abc", "passed": True}, {"id": "l2", "key": "gone", "passed": False}]
    w = worker_for(cloud, st, root, on_labels=on_labels)
    w.hello()
    assert w.sync_labels("tiny-sql") == 1
    assert cloud.acked[-1]["ack"] == ["l1"] and cloud.acked[-1]["dropped"] == ["l2"] and cloud.labels == []
