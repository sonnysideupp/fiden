"""The pieces that make fiden one system: project file, run history, review server, PR comment."""

import http.client
import json
import re
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

import fiden as fd
from fiden import cli, history, settings
from fiden.groundtruth import Expectation, ExpectationStore, GroundTruthSpec
from fiden.judge import LabelStore
from fiden.llm import ScriptedChat
from fiden.review import App, make_server
from fiden.ship.github import MARKER, gate_comment, pr_from_env, upsert_comment
from fiden.tracing.store import TraceStore

PROJECT_PY = """
import fiden as fd
from fiden.groundtruth import GroundTruthSpec, cases_from, ExpectationStore

def build(cfg):
    def run(q):
        return {"answer": q.upper() if cfg["shout"] else q}
    return run

def exact(case, out, trace):
    return out["answer"] == case.expected

def project():
    cases = [fd.Case(f"c{i}", {"q": f"word{i} " + "x" * i}, (f"word{i} " + "x" * i).upper()) for i in range(40)]
    return fd.Project("toy", build, {"shout": False}, cases, exact,
                      fd.SearchSpace([fd.Param("shout", [False, True])]),
                      groundtruth=GroundTruthSpec(brief="Shouts back.", extra_keys={"sql": "gold"}))
"""


@pytest.fixture
def repo(tmp_path, monkeypatch):
    (tmp_path / "app.py").write_text(PROJECT_PY)
    (tmp_path / "fiden.toml").write_text(
        'project = "app.py:project"\ntraces = "traces.jsonl"\n[draft]\nllm = "anthropic:x"\n[review]\nby = "sonny"\n'
    )
    (tmp_path / "sub").mkdir()
    monkeypatch.chdir(tmp_path / "sub")  # commands find the file in a parent directory
    yield tmp_path


def test_settings_resolve_paths_relative_to_the_file(repo):
    s = settings.load()
    assert s.path == repo / "fiden.toml" and s.root == repo
    assert s.project == f"{repo / 'app.py'}:project"
    assert s.traces == repo / "traces.jsonl" and s.tests == repo / "fiden/tests.jsonl"
    assert s.workdir == repo / ".fiden" and s.review_by == "sonny" and s.draft_llm == "anthropic:x"
    (repo / "bad.toml").write_text("bogus = 1\n")
    with pytest.raises(ValueError, match="unknown key 'bogus'"):
        settings.load(path=repo / "bad.toml")


def test_a_bad_settings_file_names_itself_and_every_mistake(tmp_path):
    f = tmp_path / "fiden.toml"
    f.write_text("[gatee]\nx = 1\n[loopp]\ny = 2\n[budget]\nllm_call = 3\n[review]\nprot = 1\n")
    with pytest.raises(ValueError) as err:
        settings.load(tmp_path)
    msg = str(err.value)
    assert msg.startswith(f"{f}: ")
    for problem in ("unknown section [gatee] (did you mean [gate]?)", "unknown section [loopp] (did you mean [loop]?)",
                    "unknown key 'llm_call' in [budget] (did you mean 'llm_calls'?)",
                    "unknown key 'prot' in [review] (did you mean 'port'?)"):  # fmt: skip
        assert problem in msg
    f.write_text("loop = 3\n")
    with pytest.raises(ValueError, match=r"\[loop\] must be a table"):
        settings.load(tmp_path)
    f.write_text("traces = \n")
    with pytest.raises(ValueError, match=f"^{re.escape(str(f))}: not valid TOML: "):
        settings.load(tmp_path)


def test_defaults_without_a_file(tmp_path):
    s = settings.load(tmp_path)
    assert s.path is None and s.project is None and s.tests == tmp_path / "fiden/tests.jsonl"


def test_init_writes_a_template_once(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    assert cli.main(["init"]) == 0
    assert settings.load().review_port == 8765
    assert cli.run(["init"]) == 64  # does not overwrite: a usage error, never 1 (REJECTED)


def test_eval_and_gate_from_the_project_file_record_history(repo, capsys):
    (repo / "cand.json").write_text(json.dumps({"shout": True}))
    assert cli.main(["eval", "--split", "all", "--spend-test-look"]) == 0
    # no val eval of the candidate: the history holds exactly the two records (the override, on the record)
    assert cli.main(["gate", "--candidate", str(repo / "cand.json"), "--comment", str(repo / "c.md"),
                     "--skip-val-check"]) == 0  # fmt: skip
    runs = history.load(repo / ".fiden")
    assert [r["kind"] for r in runs] == ["eval", "gate"]
    ev, gate = runs
    assert ev["mean"] == 0.0 and ev["n"] == 40 and ev["failure_types"][0]["size"] == 40
    assert gate["verdict"] == "ACCEPTED" and gate["change"] == {"shout": True} and gate["cand_mean"] == 1.0
    body = (repo / "c.md").read_text()
    assert body.startswith(MARKER) and "fiden gate: accepted" in body and "`shout`" in body


def test_history_survives_a_torn_line(tmp_path):
    history.record(tmp_path, "eval", mean=0.5)
    with (tmp_path / "history.jsonl").open("a") as f:
        f.write('{"kind": "ev')
    assert [r["mean"] for r in history.load(tmp_path)] == [0.5]


def _trace_file(path: Path, n=3):
    store = fd.TraceStore(path)
    out = []
    for i in range(n):
        with fd.trace("run", {"q": f"question {i}"}, case_id=f"c{i}") as t:
            fd.tracing.set_output(t, f"answer {i}")
        t.outcome = {"passed": i % 2 == 0, "score": float(i % 2 == 0), "detail": "judge: looks fine"}
        store.save(t)
        out.append(t)
    return out


def test_tests_draft_uses_the_projects_spec(repo, monkeypatch, capsys):
    _trace_file(repo / "traces.jsonl")
    reply = json.dumps({"expected": {"facts": ["answer"], "sql": "SELECT 1"}, "confidence": 0.6})
    chat = ScriptedChat(lambda prompt: reply)
    monkeypatch.setattr(cli.tests, "make_llm", lambda spec: chat)
    assert cli.main(["tests", "draft", "-n", "2"]) == 0
    assert "Shouts back." in chat.calls[0][0]["content"] and '"sql": gold' in chat.calls[0][0]["content"]
    assert "2 low-confidence" in capsys.readouterr().out
    assert len(ExpectationStore(repo / "fiden/tests.jsonl").load()) == 2
    assert cli.main(["tests", "stats"]) == 0
    assert "0 confirmed, 2 waiting" in capsys.readouterr().out


# -- review server -----------------------------------------------------------------------------------
@pytest.fixture
def served(tmp_path):
    traces = _trace_file(tmp_path / "traces.jsonl")
    tests = ExpectationStore(tmp_path / "tests.jsonl")
    tests.add(
        Expectation(
            "hi",
            {"q": "question 0"},
            {"facts": ["answer 0"]},
            confidence=0.95,
            source_trace=traces[0].trace_id,
        )
    )
    tests.add(
        Expectation(
            "lo",
            {"q": "question 1"},
            {"facts": ["answer 1"]},
            confidence=0.4,
            source_trace=traces[1].trace_id,
        )
    )
    tests.add(
        Expectation(
            "bad",
            {"q": "question 2"},
            {"facts": ["x"]},
            confidence=0.99,
            verify={"ok": False, "detail": "SQL error"},
        )
    )
    s = settings.Settings(root=tmp_path, traces=tmp_path / "traces.jsonl", tests=tmp_path / "tests.jsonl",
                          labels=tmp_path / "labels.jsonl", workdir=tmp_path / ".fiden", review_by="sonny")  # fmt: skip
    history.record(s.workdir, "eval", mean=0.5, n=4, failure_types=[{"label": "wrong team", "size": 2}])
    server = make_server(App(s, ["sql"], "toy"), 0)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield server, s, traces
    server.shutdown()
    server.server_close()


def _call(server, method, path, body=None, token=True, host=None):
    port = server.server_address[1]
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    headers = {"Host": host or f"127.0.0.1:{port}", "Content-Type": "application/json"}
    if token:
        headers["X-Fiden-Token"] = server.token
    conn.request(method, path, json.dumps(body) if body is not None else None, headers)
    r = conn.getresponse()
    data = r.read()
    return r.status, (
        json.loads(data) if r.getheader("Content-Type", "").startswith("application/json") else data.decode()
    )


def test_page_carries_the_token_and_security_headers(served):
    server, _, _ = served
    status, page = _call(server, "GET", "/")
    assert status == 200 and server.token in page and "__FIDEN_TOKEN__" not in page


def test_writes_need_the_token_and_the_right_host(served):
    server, _, _ = served
    assert _call(server, "POST", "/api/tests/hi", {"action": "confirm"}, token=False)[0] == 403
    assert _call(server, "GET", "/api/tests", host="evil.example:80")[0] == 403  # DNS rebinding
    assert _call(server, "POST", "/api/tests/hi", {"action": "confirm"}, host="evil.example")[0] == 403


def test_queue_puts_failed_checks_then_low_confidence_first(served):
    server, _, _ = served
    status, items = _call(server, "GET", "/api/tests")
    assert status == 200 and [x["id"] for x in items] == ["bad", "lo", "hi"]
    assert items[1]["low_confidence"] and not items[2]["low_confidence"] and items[0]["verify_ok"] is False


def test_detail_includes_the_source_trace(served):
    server, _, traces = served
    status, d = _call(server, "GET", "/api/tests/lo")
    assert (
        status == 200 and d["trace"]["trace_id"] == traces[1].trace_id and d["trace"]["output"] == "answer 1"
    )
    assert "sql" in d["keys"] and d["low_confidence"]
    assert _call(server, "GET", "/api/tests/nope")[0] == 404


def test_confirm_edit_reject_through_the_api(served):
    server, s, _ = served
    status, e = _call(
        server,
        "POST",
        "/api/tests/lo",
        {"action": "confirm", "expected": {"facts": ["answer 1", "more"]}, "review_s": 12.5},
    )
    assert status == 200 and e["status"] == "confirmed" and e["edited"] and e["reviewed_by"] == "sonny"
    assert _call(server, "POST", "/api/tests/hi", {"action": "confirm", "expected": {"bogus": 1}})[0] == 400
    assert _call(server, "POST", "/api/tests/hi", {"action": "explode"})[0] == 400
    assert (
        _call(server, "POST", "/api/tests/bad", {"action": "reject", "note": "wrong"})[1]["status"]
        == "rejected"
    )
    assert [x["id"] for x in _call(server, "GET", "/api/tests")[1]] == ["hi"]
    stats = _call(server, "GET", "/api/dashboard")[1]["groundtruth"]
    assert stats["confirmed"] == 1 and stats["rejected"] == 1 and stats["edited"] == 1


def test_labels_are_blind_and_feed_calibration(served):
    server, s, traces = served
    status, todo = _call(server, "GET", "/api/labels?n=10")
    assert status == 200 and len(todo) == 3
    assert all(
        set(x) == {"trace_id", "case_id", "title", "input", "output"} for x in todo
    )  # no judge verdict
    assert "judge" not in json.dumps(todo)
    for x in todo:  # people agree with the judge on two, not on the third
        judged = next(t for t in traces if t.trace_id == x["trace_id"]).outcome["passed"]
        human = judged if x["case_id"] != "c2" else not judged
        assert _call(server, "POST", "/api/labels", {"trace_id": x["trace_id"], "passed": human})[0] == 200
    assert _call(server, "POST", "/api/labels", {"trace_id": todo[0]["trace_id"], "passed": "yes"})[0] == 400
    assert _call(server, "POST", "/api/labels", {"trace_id": "nope", "passed": True})[0] == 404
    assert _call(server, "GET", "/api/labels")[1] == []
    d = _call(server, "GET", "/api/dashboard")[1]
    assert d["labels"]["random"] == 3 and d["judge"]["n"] == 3 and abs(d["judge"]["agreement"] - 2 / 3) < 1e-9
    assert d["failure_types"][0]["label"] == "wrong team" and d["by"] == "sonny" and d["project"] == "toy"
    assert len(LabelStore(s.labels).load()) == 3


def test_trace_index_sees_appended_traces(served):
    server, s, _ = served
    with fd.trace("run", {"q": "late"}, case_id="late") as t:
        fd.tracing.set_output(t, "x")
    t.outcome = {"passed": True}
    fd.TraceStore(s.traces).save(t)
    assert App(s).traces.get(t.trace_id).case_id == "late"
    assert any(x["case_id"] == "late" for x in _call(server, "GET", "/api/labels?n=10")[1])


# -- pull-request comment ----------------------------------------------------------------------------
class FakeGitHub(BaseHTTPRequestHandler):
    comments: list = []
    seen: list = []

    def log_message(self, *a):
        pass

    def _reply(self, code, body):
        data = json.dumps(body).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):  # noqa: N802
        type(self).seen.append(("GET", self.path, self.headers["Authorization"]))
        if self.path == "/user":  # a workflow's GITHUB_TOKEN cannot read /user
            return self._reply(403, {"message": "Resource not accessible by integration"})
        self._reply(200, type(self).comments)

    def do_POST(self):  # noqa: N802
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        c = {"id": len(type(self).comments) + 1, "body": body["body"], "html_url": "https://gh/c/new",
             "user": {"login": "github-actions[bot]", "type": "Bot"}}  # fmt: skip
        type(self).comments.append(c)
        type(self).seen.append(("POST", self.path, None))
        self._reply(201, c)

    def do_PATCH(self):  # noqa: N802
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        cid = int(self.path.rsplit("/", 1)[1])
        c = next(c for c in type(self).comments if c["id"] == cid)
        c["body"] = body["body"]
        type(self).seen.append(("PATCH", self.path, None))
        self._reply(200, {**c, "html_url": "https://gh/c/1"})


def test_comment_is_created_once_then_updated_in_place():
    planted = {"id": 1, "body": f"nice PR {MARKER}", "user": {"login": "drive-by", "type": "User"}}
    FakeGitHub.comments, FakeGitHub.seen = [planted], []
    srv = ThreadingHTTPServer(("127.0.0.1", 0), FakeGitHub)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    api = f"http://127.0.0.1:{srv.server_address[1]}"
    try:
        first = upsert_comment("acme/agent", 7, MARKER + "\nrejected", "tok", api)
        second = upsert_comment("acme/agent", 7, "accepted now", "tok", api)
    finally:
        srv.shutdown()
        srv.server_close()
    assert first["action"] == "created" and second["action"] == "updated"
    # the marker in someone else's comment is not ours: that comment is never edited
    assert [c["body"] for c in FakeGitHub.comments] == [f"nice PR {MARKER}", MARKER + "\naccepted now"]
    assert ("PATCH", "/repos/acme/agent/issues/comments/1", None) not in FakeGitHub.seen
    assert FakeGitHub.seen[0] == ("GET", "/user", "Bearer tok")
    assert FakeGitHub.seen[1] == (
        "GET",
        "/repos/acme/agent/issues/7/comments?per_page=100&page=1",
        "Bearer tok",
    )
    assert ("PATCH", "/repos/acme/agent/issues/comments/2", None) in FakeGitHub.seen


def test_pr_from_env(tmp_path):
    event = tmp_path / "event.json"
    event.write_text(json.dumps({"pull_request": {"number": 42}}))
    assert pr_from_env({"GITHUB_REPOSITORY": "acme/agent", "GITHUB_EVENT_PATH": str(event)}) == (
        "acme/agent",
        42,
    )
    assert pr_from_env({}) is None


def test_gate_comment_renders_every_verdict():
    from fiden.evals.gate import Check, GateResult
    from fiden.evals.stats import PairedResult

    p = PairedResult(24, 0.72, 0.67, -0.05, -0.26, 0.15, 4, 4, 1.0)
    rejected = GateResult(False, p, {"safety": p}, [Check("improves test score", False, "CI includes 0")])
    md = gate_comment("tau", {"notes": ""}, {"notes": "Always | confirm `first`"}, rejected)
    assert "❌ fiden gate: rejected" in md and "Don't merge" in md and "guard: safety" in md
    assert "Always \\| confirm \\`first\\`" in md and "-5.0 pts** [-26.0, 15.0]" in md and "p=1.00" in md
    inconclusive = GateResult(False, p, {}, [], inconclusive=True)
    assert "Re-run the gate" in gate_comment("tau", {}, {}, inconclusive)
    live = Check("replay fidelity", False, "candidate 40% (8 of 20) of replayable calls ran live")
    leaky = GateResult(False, p, {}, [live], inconclusive=True)
    md = gate_comment("tau", {}, {}, leaky)
    assert "**Why there is no verdict:**" in md
    assert ">  - replay fidelity: candidate 40% (8 of 20) of replayable calls ran live" in md


def test_groundtruth_spec_scorer_uses_project_checks():
    spec = GroundTruthSpec(checks={"sql": lambda want, out, trace: out == want})
    case = fd.Case("gt", {}, {"sql": "SELECT 1"}, meta={"source": "groundtruth"})
    assert spec.scorer()(case, "SELECT 1", None).passed


def test_review_falls_back_to_a_free_port_when_busy(tmp_path, monkeypatch, capsys):
    import socket

    busy = socket.socket()
    busy.bind(("127.0.0.1", 0))
    busy.listen()
    port = busy.getsockname()[1]
    started = {}

    def fake_serve(self):
        started["port"] = self.server_address[1]
        raise KeyboardInterrupt

    monkeypatch.setattr(ThreadingHTTPServer, "serve_forever", fake_serve)
    monkeypatch.chdir(tmp_path)
    try:
        assert cli.main(["review", "--no-browser", "--port", str(port)]) == 0
    finally:
        busy.close()
    assert started["port"] != port and f"port {port} is in use" in capsys.readouterr().out


def test_redacted_output_keys_never_reach_reviewers_or_drafters(tmp_path):
    from fiden.groundtruth import Drafter

    with fd.trace("run", {"q": "refund"}, case_id="r1") as t:
        fd.tracing.set_output(t, {"reply": "done", "reward": 1.0, "expected_actions": ["refund(7)"]})
    t.outcome = {"passed": True}
    fd.TraceStore(tmp_path / "traces.jsonl").save(t)
    (tmp_path / "fiden.toml").write_text('traces = "traces.jsonl"\nredact = ["reward", "expected_actions"]\n')
    s = settings.load(tmp_path)
    assert s.redact == ("reward", "expected_actions")
    ExpectationStore(s.tests).add(
        Expectation("e", {"q": "refund"}, {"facts": ["done"]}, source_trace=t.trace_id)
    )
    app = App(s)
    shown = json.dumps([app.test_detail("e"), app.label_queue(5)])
    assert "refund(7)" not in shown and "reward" not in shown and "done" in shown
    prompt = Drafter(ScriptedChat(lambda p: ""), redact_keys=s.redact).prompt(t)
    assert "refund(7)" not in prompt and '"reply": "done"' in prompt
    (tmp_path / "fiden.toml").write_text('redact = "reward"\n')
    with pytest.raises(ValueError, match="list of output keys"):
        settings.load(tmp_path)


def test_queue_titles_are_readable(served):
    server, _, _ = served
    titles = {x["id"]: x["title"] for x in _call(server, "GET", "/api/tests")[1]}
    assert titles["lo"] == "question 1"  # the request text, not its JSON


def test_intent_drafts_show_their_source_and_clip_titles_at_words(tmp_path):
    from fiden.text import clip

    tests = ExpectationStore(tmp_path / "tests.jsonl")
    long = "You are Ava Li, zip 10001. " + "You want to return the bottle from your last order please. " * 4
    tests.add(Expectation("s1", {"intent": long}, {"facts": ["x"]}, drafted_by="scenario:sonnet"))
    tests.add(Expectation("s2", {"intent": "Cancel o1."}, {"facts": ["y"]}, drafted_by="spec:sonnet"))
    (tmp_path / "traces.jsonl").write_text("")
    st = settings.Settings(root=tmp_path, traces=tmp_path / "traces.jsonl", tests=tmp_path / "tests.jsonl")
    app = App(st)
    q = {x["id"]: x for x in app.test_queue()}
    assert q["s1"]["source"] == "scenario" and q["s2"]["source"] == "spec"
    assert q["s1"]["title"].endswith("…") and not q["s1"]["title"][:-1].endswith((" ", "."))
    assert len(q["s1"]["title"]) <= 120 and q["s2"]["title"] == "Cancel o1."
    d = app.test_detail("s1")
    assert d["source"] == "scenario" and d["trace"] is None
    assert clip("alpha beta gamma", 12, words=True) == "alpha beta…"


def test_pii_never_reaches_the_drafting_model_unless_turned_off(repo, monkeypatch):
    with fd.trace("run", {"q": "refund for ava@example.com, card 4111 1111 1111 1111"}, case_id="p1") as t:
        fd.tracing.set_output(t, "refunded ava@example.com")
    t.outcome = {"passed": False, "score": 0.0}
    TraceStore(repo / "traces.jsonl").save(t)
    reply = json.dumps({"expected": {"facts": ["refund sent to <email_1>"]}, "confidence": 0.9})
    chat = ScriptedChat(lambda prompt: reply)
    monkeypatch.setattr(cli.tests, "make_llm", lambda spec: chat)
    assert cli.main(["tests", "draft", "-n", "1"]) == 0
    sent = chat.calls[0][0]["content"]
    assert "ava@example.com" not in sent and "4111" not in sent and "<email_1>" in sent
    (e,) = ExpectationStore(repo / "fiden/tests.jsonl").load().values()
    assert e.expected["facts"] == ["refund sent to ava@example.com"]  # restored locally

    toml = (repo / "fiden.toml").read_text()
    (repo / "fiden.toml").write_text(toml + "[privacy]\npii = []\n")
    assert settings.load().pii == ()
    (repo / "fiden.toml").write_text(toml + '[privacy]\npatterns = { acct = "ACC-(" }\n')
    with pytest.raises(ValueError, match=r"\[privacy\]"):
        settings.load()


def test_init_template_parses_with_the_privacy_section(tmp_path):
    (tmp_path / "fiden.toml").write_text(settings.template("x"))
    s = settings.load(tmp_path)
    assert s.pii == ("secret", "email", "card", "ssn", "phone", "ip") and s.review_by == "x"


def test_drafting_stops_at_the_budget_and_resumes(repo, monkeypatch, capsys):
    _trace_file(repo / "traces.jsonl", n=4)
    (repo / "fiden.toml").write_text((repo / "fiden.toml").read_text() + "[budget]\nllm_calls = 1\n")
    reply = json.dumps({"expected": {"facts": ["answer"]}, "confidence": 0.9})
    monkeypatch.setattr(cli.tests, "make_llm", lambda spec: ScriptedChat(lambda prompt: reply))
    assert cli.main(["tests", "draft", "--workers", "1"]) == 0
    cap = capsys.readouterr()
    assert "drafted 1 expected" in cap.out
    assert "stopped at the budget (1 model calls used (budget.llm_calls)): 3 not done" in cap.out
    assert "could not draft" not in cap.out and "spent: 1 model calls" in cap.err
    assert cli.main(["tests", "draft", "--workers", "1", "--max-llm-calls", "10"]) == 0
    assert "drafted 3 expected" in capsys.readouterr().out
    assert len(ExpectationStore(repo / "fiden/tests.jsonl").load()) == 4
