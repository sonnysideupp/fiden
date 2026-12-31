"""fiden loop on its own: new traces -> failure types -> drafted tests -> people confirm -> a gated
search -> a branch or pull request -> merged. The example SQL agent stands in for production; a
scripted model stands in for the classifier, the namer and the drafter."""

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from loop_support import git, loop_for, model, production

import fiden as fd
from fiden.budget import Budget, BudgetChat
from fiden.groundtruth import ExpectationStore
from fiden.llm import ScriptedChat
from fiden.loop import Loop, LoopPolicy, LoopState
from fiden.ship.shippers import BranchShipper, GitHubShipper


def test_the_loop_finds_types_drafts_tests_and_ships_a_gated_fix_people_merge(app):
    root, st = app
    seen = []
    shipper = BranchShipper(root, "agent_config.json")
    production(st)
    lp = loop_for(st, BudgetChat(ScriptedChat(model), Budget()), shipper=shipper, on_event=seen.append)

    r = lp.tick()
    assert r["traces_new"] == 48 and r["window"]["failed"] == 36
    assert r["cost"]["llm_calls"] > 0 and r["cost"]["agent_runs"] == 0  # what this run spent
    assert r["recent"] == {"total": 48, "passed": 12, "failed": 36, "unscored": 0}
    labels = {t["label"]: t for t in r["types"]}
    assert labels["Misspelled column"]["status"] == "new" and labels["Wrong filter"]["status"] == "new"
    kinds = [e["kind"] for e in seen]
    assert kinds.count("new_failure_type") == 2 and "drafted_tests" in kinds and "needs_review" in kinds
    assert r["tests"]["draft"] == 20 and r["optimize"] is None  # nothing confirmed: no search
    # the system graph of the new traffic, with the failure types through each node
    g = r["graph"]
    assert g["runs"] == 48 and g["fingerprint"] and g["nodes"]
    typed = [c for n in g["nodes"] for c in n["clusters"]]
    assert {c["label"] for c in typed} >= {"Misspelled column", "Wrong filter"}

    again = lp.tick()
    assert again["traces_new"] == 0 and again["graph"] is None  # read once; nothing new, no graph
    assert not [e for e in seen[len(kinds) :] if e["kind"] == "new_failure_type"]  # reported once

    store = ExpectationStore(st.tests)  # people confirm some drafts in fiden review
    for e in store.with_status("draft")[:6]:
        store.review(e.id, "confirm", by="ana")
    r = loop_for(st, ScriptedChat(model), shipper=shipper, on_event=seen.append).tick()
    assert r["optimize"]["verdict"] == "ACCEPTED" and r["optimize"]["change"]
    change = r["change"]
    assert change["kind"] == "branch" and change["state"] == "open"
    shipped = json.loads(git(root, "show", f"{change['branch']}:agent_config.json"))
    assert shipped == {**json.loads((root / "agent_config.json").read_text()), **r["optimize"]["change"]}
    assert git(root, "rev-parse", "--abbrev-ref", "HEAD") == "main"  # left on the branch it started on

    for e in store.with_status("draft")[:6]:  # more confirmed tests, but a shipped change is open
        store.review(e.id, "confirm", by="ana")
    r = loop_for(st, ScriptedChat(model), shipper=shipper, on_event=seen.append).tick()
    assert r["optimize"] is None and r["change"]["state"] == "open"

    git(root, "merge", "-q", "--no-edit", change["branch"])  # a person merges it
    r = loop_for(st, ScriptedChat(model), shipper=shipper, on_event=seen.append).tick()
    assert "change_merged" in [e["kind"] for e in seen] and LoopState.load(lp.state_path).change is None
    events = [e["kind"] for e in lp.events(100)]
    assert events.index("change_accepted") < events.index("change_shipped") < events.index("change_merged")


def test_unscored_traffic_is_sampled_for_the_judge_and_partial_lines_wait(app):
    root, st = app
    production(st, unscored=True)
    with open(st.traces, "a") as f:
        f.write('{"trace_id": "half-writ')  # the collector is mid-write
    import dataclasses

    from fiden.project import load_project

    verdict = '{"reasoning": "r", "verdict": "fail", "confidence": 0.9}'
    judge = fd.llm_judge(ScriptedChat(lambda p: verdict), "Answers the question asked.")
    live = lambda: dataclasses.replace(load_project(st.project, fresh=True), scorer=judge)  # noqa: E731
    r = Loop(st, live, None, LoopPolicy(judge_sample=0.5)).tick()
    assert r["traces_new"] == 48 and 10 < r["scored"] < 40  # about half, deterministic per trace
    assert r["window"]["unscored"] == 48 - r["scored"] and r["window"]["failed"] == r["scored"]
    state = LoopState.load(Path(st.workdir) / "loop" / "state.json")
    assert state.offset == Path(st.traces).stat().st_size - len('{"trace_id": "half-writ')
    assert not [t for t in r["types"] if t["key"].startswith("type:")]  # no model: signatures only


def test_a_replaced_trace_file_is_read_from_the_start(app):
    root, st = app
    production(st, n=8)
    lp = loop_for(st)
    assert lp.tick()["traces_new"] == 8
    Path(st.traces).rename(root / "old.jsonl")
    production(st, n=4)
    assert lp.tick()["traces_new"] == 4


def test_a_budget_stops_the_tick_cleanly_and_the_rest_waits(app):
    root, st = app
    production(st)
    seen = []
    llm = BudgetChat(ScriptedChat(model), Budget(llm_calls=1))
    r = loop_for(st, llm, on_event=seen.append).tick()
    assert "budget_stopped" in [e["kind"] for e in seen]
    assert r["traces_new"] == 48  # what ran is kept; state saved
    assert LoopState.load(Path(st.workdir) / "loop" / "state.json").offset > 0


def test_alerts_go_to_the_webhook(app):
    root, st = app
    got = []

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_POST(self):  # noqa: N802
            got.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
            self.send_response(200)
            self.end_headers()

    srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        production(st)
        loop_for(st, webhook=f"http://127.0.0.1:{srv.server_address[1]}/hook").tick()
    finally:
        srv.shutdown()
    assert got and all(g["text"].startswith("fiden: ") for g in got)
    assert any("New failure type" in g["text"] for g in got)


class FakeGitHub:
    def __init__(self):
        self.prs, fake = {}, self

        class H(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def _send(self, body, status=200):
                data = json.dumps(body).encode()
                self.send_response(status)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def do_POST(self):  # noqa: N802
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                assert self.headers["Authorization"] == "Bearer test-token"
                n = len(fake.prs) + 1
                fake.prs[n] = {**body, "number": n, "state": "open", "merged_at": None,
                               "html_url": f"https://github.test/acme/agent/pull/{n}"}  # fmt: skip
                self._send(fake.prs[n], 201)

            def do_GET(self):  # noqa: N802
                self._send(fake.prs[int(self.path.rsplit("/", 1)[1])])

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), H)
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()


def test_github_shipper_pushes_the_branch_opens_a_pull_request_and_follows_it(app, tmp_path_factory):
    root, st = app
    remote = tmp_path_factory.mktemp("remote")
    git(remote, "init", "-q", "--bare")
    git(root, "remote", "add", "origin", str(remote))
    gh = FakeGitHub()
    try:
        shipper = GitHubShipper(root, "agent_config.json", "acme/agent", "test-token", api=gh.url)
        production(st)
        store = ExpectationStore(st.tests)
        lp = loop_for(st, ScriptedChat(model), shipper=shipper)
        lp.tick()
        for e in store.with_status("draft")[:6]:
            store.review(e.id, "confirm", by="ana")
        r = lp.tick()
        change = r["change"]
        assert change["kind"] == "pull_request" and change["url"].endswith("/pull/1")
        pr = gh.prs[1]
        assert pr["head"] == change["branch"] and pr["base"] == "main" and "fiden: change" in pr["title"]
        assert change["branch"] in git(remote, "branch", "--list", change["branch"])  # pushed
        assert lp.tick()["change"]["state"] == "open"
        pr["state"] = "closed"  # someone closes it unmerged
        lp.tick()
        assert LoopState.load(lp.state_path).change is None
        assert "change_closed" in [e["kind"] for e in lp.events()]
    finally:
        gh.server.shutdown()


def test_a_type_that_stops_happening_fades_at_once_and_made_up_keys_become_labels(app):
    root, st = app

    def chat(prompt):
        if "Put each run in one failure type" in prompt:  # a key that does not exist yet, then nothing
            return json.dumps([{"run": i, "type": "type:wrong-sort"} if i % 2 else {"run": i}
                               for i in range(prompt.count("## Run "))])  # fmt: skip
        return model(prompt)

    production(st)
    lp = loop_for(st, ScriptedChat(chat))
    types = lp.tick()["types"]
    labels, keys = {t["label"] for t in types}, {t["key"] for t in types}
    assert "Wrong sort" in labels and "unnamed failure" not in labels
    assert any(k.startswith(("wrong: ", "tool:")) for k in keys)  # runs the model skipped: signatures
    production(st, n=12)  # only the headcount questions now: the misspelled column stops happening
    r = lp.tick()
    for t in r["types"]:
        assert (t["status"] == "fading") == (t["recent"] == 0)
    assert any(t["status"] == "fading" and t["count"] > 0 for t in r["types"])


def test_the_loops_search_gates_with_the_gate_design_in_its_settings(app):
    import dataclasses

    from fiden.evals.design import PairedV2

    root, st = app
    st = dataclasses.replace(st, gate={"design": "paired-v2", "draws": 1000})
    assert loop_for(st).gate == {"design": "paired-v2", "paired": PairedV2(draws=1000)}
    assert loop_for(st, gate={"design": "paired-v1"}).gate == {"design": "paired-v1"}  # `--design paired-v1`
    production(st)
    loop_for(st, ScriptedChat(model)).tick()
    store = ExpectationStore(st.tests)
    for e in store.with_status("draft")[:6]:
        store.review(e.id, "confirm", by="ana")
    r = loop_for(st, ScriptedChat(model)).tick()
    assert r["optimize"]["verdict"] in ("ACCEPTED", "REJECTED", "INCONCLUSIVE", "INSUFFICIENT_EVIDENCE")
    gate = json.loads((Path(r["optimize"]["gate_dir"]) / "gate.json").read_text())
    assert gate["design"]["name"] == "paired-v2" and gate["design"]["settings"]["draws"] == 1000


def test_fiden_loop_and_the_worker_read_the_gate_design_and_the_flag_overrides_it(tmp_path, monkeypatch):
    from fiden import cli

    (tmp_path / "fiden.toml").write_text('[gate]\ndesign = "paired-v2"\ndraws = 1000\n')
    monkeypatch.chdir(tmp_path)
    got = {}
    monkeypatch.setattr(cli.loop, "cmd_loop", lambda a: got.setdefault("loop", a) and 0)
    monkeypatch.setattr(cli.worker, "cmd_worker", lambda a: got.setdefault("worker", a) and 0)
    cli.main(["loop", "--once"])
    assert cli._loop(got.pop("loop")).gate["design"] == "paired-v2"
    cli.main(["loop", "--once", "--design", "paired-v1"])
    assert cli._loop(got.pop("loop")).gate == {"design": "paired-v1"}
    cli.main(["worker", "--server", "http://127.0.0.1:1"])  # a cloud job runs this machine's design
    assert cli._loop(got["worker"], {"rounds": 1}).gate["paired"].draws == 1000
