"""fiden worker against a fake control plane that speaks docs/worker-protocol.md: hello, claim,
heartbeat, events, finish; only summaries leave (redacted); lost leases and revoked tokens."""

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace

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
        self.fail_finish = 0  # answer this many finishes with 503 first
        self.lose_after_heartbeats = None  # 409 from the n-th heartbeat on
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
                    beats = sum(p.endswith("/heartbeat") for p, _ in cloud.calls)
                    if cloud.lose_after_heartbeats is not None and beats >= cloud.lose_after_heartbeats:
                        cloud.lease_lost = True
                    return (
                        self._send(409, {"error": "lease gone"})
                        if cloud.lease_lost
                        else self._send(200, {"lease_s": 600})
                    )
                if self.path.endswith("/events"):
                    cloud.events += body["events"]
                    return self._send(200, {"ok": True})
                if self.path.endswith("/finish"):
                    if cloud.lease_lost:
                        return self._send(409, {"error": "lease gone"})
                    if cloud.fail_finish:
                        cloud.fail_finish -= 1
                        return self._send(503, {"error": "database restarting"})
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
    make = lambda project, params, on_event, **lease: loop_for(  # noqa: E731
        st, ScriptedChat(model), shipper=BranchShipper(root, "agent_config.json"), on_event=on_event, **lease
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

    def make(project, params, on_event, **lease):
        lp = slow(project, params, on_event, **lease)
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

    (tmp_path / "fiden.toml").write_text("[budget]\nllm_calls = 10\nagent_runs = 40\n"
                                         "[loop]\nrounds = 2\nmin_confirmed = 8\n")  # fmt: skip
    monkeypatch.chdir(tmp_path)
    got = {}
    monkeypatch.setattr(cli.worker, "cmd_worker", lambda a: got.setdefault("a", a) and 0)
    cli.main(["worker", "--server", "http://127.0.0.1:1"])
    a = got["a"]
    lp = cli._loop(a, {"max_llm_calls": 3, "max_runs": 100, "min_cases": 2})
    assert a._budget.llm_calls == 3 and lp.policy.max_runs == 40
    assert lp.policy.min_cases == 5  # a lower bar than this machine's is not taken
    cli._loop(a, {"max_llm_calls": 50, "max_llm_usd": 1.5})
    assert a._budget.llm_calls == 10 and a._budget.llm_usd == 1.5

    # every setting, each way: more work is refused, less is taken
    loose = {"rounds": 50, "judge_sample": 1.0, "draft_per_tick": 500, "window": 10**6, "min_cases": 0,
             "growth": 1.0, "min_confirmed": 0}  # fmt: skip
    p = cli._loop(a, loose).policy
    assert (p.rounds, p.judge_sample, p.draft_per_tick, p.window) == (2, 0.2, 20, 500)
    assert (p.min_cases, p.growth, p.min_confirmed) == (5, 1.5, 8)
    strict = {"rounds": 1, "judge_sample": 0.05, "draft_per_tick": 3, "window": 100, "min_cases": 9,
              "growth": 3.0, "min_confirmed": 20}  # fmt: skip
    p = cli._loop(a, strict).policy
    assert (p.rounds, p.judge_sample, p.draft_per_tick, p.window) == (1, 0.05, 3, 100)
    assert (p.min_cases, p.growth, p.min_confirmed) == (9, 3.0, 20)
    for bad in ({"rounds": -1}, {"max_llm_usd": float("inf")}, {"window": "all"}, {"rounds": True},
                {"temperature": 2}):  # fmt: skip
        with pytest.raises(ValueError):
            cli._loop(a, bad)
    # a cap of 0 or null asks for nothing: this machine's cap holds (0 never means "no limit")
    for zero in (0, 0.0, None, 0.4):
        lp = cli._loop(a, {"max_runs": zero, "window": zero, "max_llm_calls": zero, "rounds": zero})
        assert lp.policy.max_runs == 40 and lp.policy.window == 500 and lp.policy.rounds == 2
        assert a._budget.llm_calls == 10
    p = cli._monitor_policy(cli._settings(a).monitor, {"alpha": 0, "sample_rate": 0, "daily_budget": 0})
    assert p.drift.alpha == 0.05 and p.sample_rate == 0.1 and p.daily_budget is None
    assert cli._improve_cases(0, 0) == (3, 12)


def test_a_monitor_job_runs_its_runner_and_queue_outputs_leave_only_when_opted_in(app, cloud):
    root, st = app
    report = {"kind": "monitor", "traces_new": 3, "types": [],
              "clusters": [{"key": "k", "label": "L", "suggested_file": "/home/me/x.jsonl"}],
              "queue": {"queue": 1, "items": [{"key": "abc", "trace_id": "secret-trace", "stratum": "uncertain",
                                               "random": False, "reasons": ["mail ana@example.com"], "unit": "trace",
                                               "view": {"input": "from ana@example.com"}}]}}  # fmt: skip
    got, commits = [], []

    def monitor(project, params, on_event, should_stop, confirm_lease):
        got.append(params)
        return SimpleNamespace(run=lambda commit: json.loads(json.dumps(report)) if commit is False else None,
                               commit=lambda: commits.append(project))  # fmt: skip

    runners = {"monitor": monitor}
    for annotation, job in ((False, "job_1"), (True, "job_2")):
        cloud.jobs.append({"id": job, "kind": "monitor", "project": "tiny-sql", "params": {"sample_rate": 0.5},
                           "lease_s": 600})  # fmt: skip
        w = worker_for(cloud, st, root, runners=runners, annotation=annotation)
        w.hello()
        assert cloud.calls[-1][1]["kinds"] == ["tick", "optimize", "monitor"]
        assert w.run_job(w.claim())
    assert got == [{"sample_rate": 0.5}] * 2 and commits == ["tiny-sql"] * 2  # read once the server has it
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
        return {"stored": [x["id"] for x in labels if x["key"] == "abc" and x.get("passed") is not None],
                "dropped": [x["id"] for x in labels if x.get("passed") is None]}  # fmt: skip

    w = worker_for(cloud, st, root, on_labels=on_labels)
    w.hello()
    assert w.sync_labels("tiny-sql") == 0 and w.labels_supported is False  # 404: an older control plane
    cloud.no_labels = False
    cloud.labels = [{"id": "l1", "key": "abc", "passed": True}, {"id": "l2", "key": "unknown", "passed": False},
                    {"id": "l3", "key": "abc"}]  # fmt: skip
    w = worker_for(cloud, st, root, on_labels=on_labels)
    w.hello()
    assert w.sync_labels("tiny-sql") == 1
    # stored: acknowledged; never storable (no verdict): dropped; matched nothing here: not acknowledged,
    # so the server sends it again (the output may be in a later queue, or the queue was rebuilt)
    assert cloud.acked[-1]["ack"] == ["l1"] and cloud.acked[-1]["dropped"] == ["l3"]
    assert [x["id"] for x in cloud.labels] == ["l2"]


def test_a_worker_without_a_local_budget_refuses_to_start(tmp_path, monkeypatch):
    from fiden import cli

    (tmp_path / "fiden.toml").write_text('name = "monitor-only"\n')
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("FIDEN_WORKER_TOKEN", "fdw_x")
    with pytest.raises(SystemExit, match="needs a local budget"):
        cli.main(["worker", "--server", "http://127.0.0.1:1", "--once"])


# -- the lease, end to end ------------------------------------------------------------------------
def _optimize_job(cloud, w, st):
    """A tick that drafts tests, then confirmed tests and an optimize job that will ship a branch."""
    cloud.jobs.append({"id": "job_1", "kind": "tick", "project": "tiny-sql", "params": {}, "lease_s": 600})
    w.run_job(w.claim())
    store = ExpectationStore(st.tests)
    for e in store.with_status("draft"):
        store.review(e.id, "confirm", by="ana")
    cloud.jobs.append(
        {"id": "job_2", "kind": "optimize", "project": "tiny-sql", "params": {}, "lease_s": 600}
    )


def _branches(root):
    import subprocess

    out = subprocess.run(["git", "branch", "--list", "fiden/*"], cwd=root, capture_output=True, text=True)
    return out.stdout.split()


def test_a_lease_lost_before_shipping_ships_nothing(app, cloud):
    root, st = app
    production(st)
    w = worker_for(cloud, st, root, heartbeat_s=3600)  # only the claim's and the pre-ship heartbeats
    w.hello()
    _optimize_job(cloud, w, st)
    before = sum(p.endswith("/heartbeat") for p, _ in cloud.calls)
    cloud.lose_after_heartbeats = before + 2  # the claim's heartbeat passes; the one before shipping is 409
    assert w.run_job(w.claim()) is False
    assert "job_2" not in cloud.finished and _branches(root) == []
    local = [json.loads(x)["kind"] for x in (st.workdir / "loop" / "events.jsonl").read_text().splitlines()]
    assert local[-1] == "change_accepted"  # the gate accepted it; then the lease check said no
    assert "change_shipped" not in [e["kind"] for e in cloud.events] + local
    from fiden.loop import LoopState

    assert LoopState.load(st.workdir / "loop" / "state.json").change is None


def test_the_lease_is_checked_right_before_shipping(app, cloud):
    root, st = app
    production(st)
    w = worker_for(cloud, st, root, heartbeat_s=3600)
    w.hello()
    _optimize_job(cloud, w, st)
    n = len(cloud.calls)
    assert w.run_job(w.claim())
    paths = [p for p, _ in cloud.calls[n:]]
    assert paths.count("/api/v1/worker/jobs/job_2/heartbeat") == 2  # the claim's, and the one before shipping
    assert cloud.finished["job_2"]["report"]["change"]["kind"] == "branch" and len(_branches(root)) == 1


def test_a_lease_lost_mid_tick_stops_it_and_counts_nothing_as_read(app, cloud):
    from fiden.loop import LoopState

    root, st = app
    production(st)
    w = worker_for(cloud, st, root, heartbeat_s=3600)
    w.hello()
    real = w.make_loop

    def make(project, params, on_event, should_stop, confirm_lease):
        return real(project, params, on_event, should_stop=lambda: True, confirm_lease=confirm_lease)

    w.make_loop = make
    cloud.jobs.append({"id": "job_1", "kind": "tick", "project": "tiny-sql", "params": {}, "lease_s": 600})
    assert w.run_job(w.claim()) is False and "job_1" not in cloud.finished
    assert not any(p.endswith("/finish") for p, _ in cloud.calls)
    assert LoopState.load(st.workdir / "loop" / "state.json").offset == 0


def test_a_finish_that_fails_is_sent_again_and_only_then_the_traces_count_as_read(app, cloud, monkeypatch):
    from fiden.loop import LoopState

    root, st = app
    production(st)
    cloud.fail_finish = 2
    w = worker_for(cloud, st, root, heartbeat_s=0.05)
    monkeypatch.setattr("fiden.worker.FINISH_BACKOFF_MAX", 0.05)
    w.hello()
    state_path = st.workdir / "loop" / "state.json"
    seen = []
    real = w._finish

    def finish(*args):
        seen.append(LoopState.load(state_path).offset if state_path.exists() else 0)
        return real(*args)

    w._finish = finish
    cloud.jobs.append({"id": "job_1", "kind": "tick", "project": "tiny-sql", "params": {}, "lease_s": 600})
    assert w.run_job(w.claim())
    finishes = [b for p, b in cloud.calls if p.endswith("/finish")]
    assert len(finishes) == 3 and finishes[0] == finishes[1] == finishes[2]  # the same body each time
    assert seen == [0]  # while the finish was being sent, nothing counted as read yet
    assert LoopState.load(state_path).offset > 0  # accepted: now it does


def test_a_finish_answered_409_is_not_sent_again_and_the_traffic_is_read_again(app, cloud):
    from fiden.loop import LoopState

    root, st = app
    production(st)
    w = worker_for(cloud, st, root, heartbeat_s=3600)
    w.hello()

    real = w.make_loop

    def make(project, params, on_event, **lease):
        lp = real(project, params, on_event, **lease)
        tick = lp.tick

        def lose(**kw):
            out = tick(**kw)
            cloud.lease_lost = True  # the job went back to the queue while it ran
            return out

        lp.tick = lose
        return lp

    w.make_loop = make
    cloud.jobs.append({"id": "job_1", "kind": "tick", "project": "tiny-sql", "params": {}, "lease_s": 600})
    assert w.run_job(w.claim()) is False
    assert sum(p.endswith("/finish") for p, _ in cloud.calls) == 1
    assert LoopState.load(st.workdir / "loop" / "state.json").offset == 0


def test_summary_sends_only_the_protocols_fields_and_redacts_the_agents_model():
    rep = {"traces_new": 3, "drafted_now": 2, "secret_debug": {"prompt": "ana@acme.com"},
           "judge": {"model": "judge-model", "agent_model": "ft:ana@acme.com", "extra": "x", "audit": None},
           "optimize": {"verdict": "ACCEPTED", "report": "/home/me/r.md", "config": {"k": 1}}}  # fmt: skip
    out = summary(rep, Redactor(["email"]).redact)
    assert set(out) <= set(__import__("fiden.worker", fromlist=["x"]).REPORT_FIELDS)
    assert "secret_debug" not in out and "drafted_now" not in out
    assert out["judge"]["model"] == "judge-model" and "ana@acme.com" not in out["judge"]["agent_model"]
    assert "extra" not in out["judge"] and set(out["optimize"]) == {"verdict"}


def test_monitor_and_improve_reports_send_only_the_protocols_fields():
    from fiden.worker import summary

    cmp_ = {"key": "pass_rate", "kind": "pass_rate", "label": "Pass rate", "status": "alarm", "delta": -0.1,
            "reference": {"x": 9, "n": 10, "rate": 0.9, "ci": [0.6, 1.0], "traces": ["t1"]}}  # fmt: skip
    mon = {"kind": "monitor", "traces_new": 3, "secret": "x", "drift": [cmp_], "open_alarms": [cmp_ | {"raised_at": 1.0}],
           "scoring": {"scored": 2, "budget": {"daily": 5, "keys": "k"}, "trace_ids": ["t1"]},
           "clusters": [{"key": "k", "label": "L", "suggested_file": "/home/me/x.jsonl",
                         "covered": {"test": False, "nearest_case": "case-7", "similarity": 0.2}}],
           "queue": {"queue": 1, "path": "/home/me/plan.json", "items": [{"key": "a", "trace_id": "t1"}]}}  # fmt: skip
    out = summary(mon, lambda s: s)
    text = json.dumps(out)
    assert "secret" not in out and "/home/me" not in text and "t1" not in text and "case-7" not in text
    assert out["drift"][0]["reference"] == {"x": 9, "n": 10, "rate": 0.9, "ci": [0.6, 1.0]}
    assert out["open_alarms"][0]["raised_at"] == 1.0 and out["scoring"]["budget"] == {"daily": 5}
    assert out["queue"]["items"] == [
        {"key": "a", "stratum": None, "random": None, "unit": None, "reasons": []}
    ]
    imp = {"kind": "improve", "status": "accepted", "local": "/home/me", "ledger": {"used": 1, "path": "/home/me"},
           "optimize": {"verdict": "ACCEPTED", "report": "r.md", "config": {"p": 1}, "gate_dir": "g",
                        "steps": [{"n": 1, "node": "qa", "verdict": "ACCEPTED", "report": "/home/me/s.md"}]},
           "change": {"kind": "branch", "branch": "fiden/1", "config": {"p": 1}}}  # fmt: skip
    out = summary(imp, lambda s: s)
    assert "/home/me" not in json.dumps(out) and "local" not in out and out["ledger"] == {"used": 1}
    assert set(out["optimize"]) == {"verdict", "steps"} and out["change"] == {
        "kind": "branch",
        "branch": "fiden/1",
    }


def test_a_monitor_or_improve_jobs_settings_only_tighten_the_workers_own(tmp_path, monkeypatch):
    from fiden import cli

    (tmp_path / "fiden.toml").write_text("name = \"m\"\n[budget]\nllm_calls = 10\n"
                                         "[monitor]\nsample_rate = 0.2\nmin_samples = 80\n")  # fmt: skip
    monkeypatch.chdir(tmp_path)
    got = {}
    monkeypatch.setattr(cli.worker, "cmd_worker", lambda a: got.setdefault("a", a) and 0)
    cli.main(["worker", "--server", "http://127.0.0.1:1"])
    st = cli._settings(got["a"])
    p = cli._monitor_policy(st.monitor, {"sample_rate": 0.9, "min_samples": 10, "daily_budget": 50,
                                         "alpha": 0.5, "random_share": 0.5})  # fmt: skip
    assert p.sample_rate == 0.2 and p.drift.min_samples == 80 and p.daily_budget == 50
    assert p.drift.alpha == 0.05 and p.random_share == 0.5
    p = cli._monitor_policy(st.monitor, {"sample_rate": 0.05, "min_samples": 200, "alpha": 0.01})
    assert p.sample_rate == 0.05 and p.drift.min_samples == 200 and p.drift.alpha == 0.01
    for bad in ({"components": ["qa"]}, {"sessions": True}, {"sample_rate": -1}, {"alpha": float("nan")}):
        with pytest.raises(ValueError):
            cli._monitor_policy(st.monitor, bad)
    assert cli._improve_cases(1, 500) == (3, 12) and cli._improve_cases(5, 6) == (5, 6)
    with pytest.raises(ValueError):
        cli._improve_cases(10, 6)


# -- the real command: every job kind through `fiden worker`, as a user runs it --------------------
def _worker_toml(root, extra=""):
    (root / "fiden.toml").write_text(
        'project = "app.py:project"\ntraces = "traces.jsonl"\ntests = "fiden/tests.jsonl"\n'
        'labels = "fiden/labels.jsonl"\nworkdir = ".fiden"\n'
        "[budget]\nllm_calls = 50\nagent_runs = 400\n[loop]\nmin_confirmed = 6\n" + extra
    )


@pytest.mark.parametrize("kind", ["tick", "optimize", "monitor", "improve"])
def test_every_job_kind_runs_through_the_fiden_command(app, cloud, monkeypatch, kind):
    """`fiden worker --once` (`fiden.cli:run`, the console entry point) with the factories `cmd_worker`
    builds: each kind gets the job's lease and reports ok. (A factory that did not take the lease made
    every tick and optimize job fail with a TypeError.)"""
    from fiden import cli

    root, st = app
    production(st)
    _worker_toml(root)
    monkeypatch.setenv("FIDEN_WORKER_TOKEN", TOKEN)
    cloud.jobs.append({"id": "job_1", "kind": kind, "project": "tiny-sql", "params": {}, "lease_s": 600})
    assert cli.run(["worker", "--server", cloud.url, "--once", "--name", "w1"]) == 0
    done = cloud.finished["job_1"]
    assert done["ok"] is True and done["error"] is None, done
    report = done["report"]
    if kind in ("tick", "optimize"):
        assert report["traces_new"] == 48 and report["window"]["total"] == 48
    else:
        assert report["kind"] == kind
    if kind == "improve":
        assert report["status"] == "no_alarm"  # nothing drifted: nothing to improve, and it says so
    beats = [p for p, _ in cloud.calls if p.endswith("/heartbeat")]
    assert beats, "the job was confirmed with a heartbeat"


def test_the_fiden_command_stops_claiming_at_the_daily_job_cap(app, cloud, monkeypatch, capsys):
    from fiden import cli

    root, st = app
    _worker_toml(root, "[worker]\njobs_per_day = 2\n")
    monkeypatch.setenv("FIDEN_WORKER_TOKEN", TOKEN)
    for n in range(3):
        cloud.jobs.append({"id": f"job_{n}", "kind": "monitor", "project": "tiny-sql", "params": {},
                           "lease_s": 600})  # fmt: skip
    for _ in range(3):
        assert cli.run(["worker", "--server", cloud.url, "--once"]) == 0
    assert sorted(cloud.finished) == ["job_0", "job_1"] and len(cloud.jobs) == 1  # the third is not claimed
    assert "jobs_per_day" in capsys.readouterr().out
    claims = [p for p, _ in cloud.calls if p.endswith("/claim")]
    assert len(claims) == 2


# -- replies the protocol does not allow, and what an error may say ---------------------------------
class Odd(FakeCloud):
    """A control plane (or a proxy in front of it) whose 200 replies to some calls are not JSON."""

    def __init__(self, bad):
        super().__init__()
        self.bad = bad  # path suffix -> raw reply ("truncated": a Content-Length longer than the body)
        cloud, handler = self, self.server.RequestHandlerClass
        do_post = handler.do_POST

        def odd_post(h):  # noqa: N802
            for suffix, raw in cloud.bad.items():
                if h.path.endswith(suffix):
                    h.rfile.read(int(h.headers["Content-Length"]))
                    cloud.calls.append((h.path, None))
                    body = b'{"ok"' if raw == "truncated" else raw
                    h.send_response(200)
                    h.send_header("Content-Length", str(len(body) + (50 if raw == "truncated" else 0)))
                    h.end_headers()
                    h.wfile.write(body)
                    h.close_connection = True
                    return None
            return do_post(h)

        handler.do_POST = odd_post


@pytest.mark.parametrize("raw", [b"<html>OK</html>", "truncated", b"[1, 2]"])
def test_a_finish_answered_with_an_unreadable_200_is_retried_then_the_job_fails_cleanly(
    app, monkeypatch, raw
):
    import fiden.worker as wk

    monkeypatch.setattr(wk, "FINISH_BACKOFF_MAX", 0.01)
    root, st = app
    production(st, n=6)
    cloud = Odd({"/finish": raw})
    try:
        cloud.jobs.append(
            {"id": "job_1", "kind": "tick", "project": "tiny-sql", "params": {}, "lease_s": 600}
        )
        w = worker_for(cloud, st, root)
        w.hello()
        assert w.run_job(w.claim()) is False  # never counted as done: its traffic is read again
        assert sum(p.endswith("/finish") for p, _ in cloud.calls) == wk.FINISH_ATTEMPTS
        # and the worker itself goes on: run_forever survives the same reply
        cloud.jobs.append(
            {"id": "job_2", "kind": "tick", "project": "tiny-sql", "params": {}, "lease_s": 600}
        )
        stop = threading.Event()
        t = threading.Thread(target=w.run_forever, args=(stop,), daemon=True)
        t.start()
        for _ in range(200):
            if sum(p.endswith("job_2/finish") for p, _ in cloud.calls) >= wk.FINISH_ATTEMPTS:
                break
            stop.wait(0.05)
        assert t.is_alive()
        stop.set()
        t.join(5)
    finally:
        cloud.server.shutdown()


def test_a_heartbeat_answered_with_html_keeps_the_lease_thread_alive(app):
    root, st = app
    production(st, n=6)
    cloud = Odd({})
    try:
        cloud.jobs.append(
            {"id": "job_1", "kind": "tick", "project": "tiny-sql", "params": {}, "lease_s": 600}
        )
        w = worker_for(cloud, st, root, heartbeat_s=0.02)
        w.hello()
        job = w.claim()
        cloud.bad["/heartbeat"] = b"<html>busy</html>"  # after the first (confirming) beat
        real = w.client.call
        beats = []

        def call(path, body=None, timeout=None):
            if path.endswith("/heartbeat") and not beats:
                beats.append(path)
                cloud.bad.pop("/heartbeat")  # the confirmation is read fine...
                try:
                    return real(path, body, timeout)
                finally:
                    cloud.bad["/heartbeat"] = b"<html>busy</html>"  # ...the beats after it are not
            return real(path, body, timeout)

        w.client.call = call
        assert w.run_job(job) is True and cloud.finished["job_1"]["ok"]
    finally:
        cloud.server.shutdown()


def test_nested_fields_and_error_text_are_shaped_and_scrubbed_before_they_leave(app, cloud):
    from fiden.worker import error_text

    raw = "RAW customer text ana@example.com"
    report = {"traces_new": 1, "types": [{"key": "k", "label": "L", "examples": [raw], "trace": raw}],
              "window": {"total": 1, "examples": [raw]}, "tests": {"draft": 1, "last_input": raw},
              "sample": {"note": raw, "random": {"total": 1, "rows": [raw]}},
              "graph": {"runs": 1, "nodes": [{"id": "n", "prompt": raw, "clusters": [{"key": "c", "text": raw}],
                                              "params": ["temperature"], "replay": {"hits": 1, "raw": raw}}],
                        "attached": {"project": "shop", "blame": {"raw": raw}}},
              "optimize": {"verdict": "ACCEPTED", "change": {"prompt": "be brief", "nested": {"raw": raw}},
                           "next_step": "fiden gate --continue /Users/ana/work/.fiden/gate"},
              "labeling": {"queue": 3, "strata": {"uncertain": 2, "deep": {"raw": raw}}},
              "latency": {"n": 2, "buckets": [["<1s", 2]]}}  # fmt: skip
    out = summary(report, Redactor().redact)
    text = json.dumps(out)
    assert "RAW" not in text and "examples" not in text and "/Users/ana" not in text
    assert out["graph"]["nodes"][0] == {"id": "n", "clusters": [{"key": "c"}], "params": ["temperature"],
                                        "replay": {"hits": 1}}  # fmt: skip
    assert out["optimize"]["change"] == {"prompt": "be brief", "nested": None}
    assert out["labeling"]["strata"] == {"uncertain": 2, "deep": None}
    assert out["latency"]["buckets"] == [["<1s", 2]] and out["window"] == {"total": 1}
    # the error channel: redacted, its paths cut, one line, short; the full text stays in the log
    try:
        raise ValueError(
            "could not parse customer message: 'my SSN is 078-05-1120'\n in /Users/me/proj/agent.py"
        )
    except ValueError as exc:
        err = error_text(exc, Redactor().redact)
    assert err == "ValueError: could not parse customer message: 'my SSN is <ssn_1>' in …/agent.py"
    # and with the Worker's defaults (no redactor given), through a job
    root, st = app

    def boom(project, params, on_event, **lease):
        raise ValueError("bad row for ana@example.com at C:\\Users\\ana\\agent.py")

    cloud.jobs.append({"id": "job_1", "kind": "tick", "project": "tiny-sql", "params": {}, "lease_s": 600})
    w = Worker(Client(cloud.url, TOKEN), "w1", {"tiny-sql": st.project}, boom, log=lambda m: None)
    w.hello()
    assert w.run_job(w.claim())
    assert cloud.finished["job_1"]["error"] == "ValueError: bad row for <email_1> at …/agent.py"
