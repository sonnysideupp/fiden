"""Write-back to LangSmith: `fiden push langsmith` and `fiden gate --push langsmith`, against a local
fake. Every request body is checked against the request schema of LangSmith's OpenAPI spec
(fixtures/langsmith/openapi_write.json, cut from https://api.smith.langchain.com/openapi.json),
strictly: a field the spec does not name is answered 422 and fails the test. No real LangSmith account
is used.

What the spec leaves open, the fake decides one way and a test covers the other: a POST of a feedback
id that exists is answered 409 (then fiden replaces it with PATCH), or accepted as an upsert."""

import copy
import itertools
import json
from pathlib import Path

import pytest
from spec_check import Spec
from writeback_support import GATE, GOOD, FakeAPI, leaked, run_gate

from fiden import cli
from fiden.judge import Label, LabelStore
from fiden.sinks import push_gate
from fiden.sinks.base import PromptVersion, Score, Scrub
from fiden.sinks.langsmith import LangSmithSink, feedback_payload, replace_prompt, template_variables
from fiden.tracing.importers import from_langsmith
from fiden.tracing.langsmith_api import LangSmithAPI, LangSmithError
from fiden.tracing.store import TraceStore

SPEC = Spec("langsmith")
FIX = Path(__file__).parent / "fixtures" / "langsmith"
KEY = "lsv2_pt_test-SECRET-do-not-print_0000"
PROJECT = "b3f1c0de-0000-4000-8000-000000000001"
REPO_ID = "0a000000-0000-4000-8000-000000000001"
TENANT = "0a000000-0000-4000-8000-0000000000ff"
NOW = "2026-12-20T10:00:00.000000Z"
TEXT_MANIFEST = {
    "lc": 1, "type": "constructor", "id": ["langchain", "prompts", "prompt", "PromptTemplate"],
    "kwargs": {"input_variables": [], "template": "You are terse.", "template_format": "f-string"},
}  # fmt: skip


class FakeLangSmith(FakeAPI):
    spec = SPEC
    operations = [
        ("POST", r"/api/v1/feedback", "/api/v1/feedback"),
        ("PATCH", r"/api/v1/feedback/[^/]+", "/api/v1/feedback/{feedback_id}"),
        ("POST", r"/api/v1/datasets/upload-experiment", "/api/v1/datasets/upload-experiment"),
        ("POST", r"/api/v1/commits/[^/]+/[^/]+", "/api/v1/commits/{owner}/{repo}"),
        ("POST", r"/api/v1/repos/[^/]+/[^/]+/tags", "/api/v1/repos/{owner}/{repo}/tags"),
        ("PATCH", r"/api/v1/repos/[^/]+/[^/]+/tags/[^/]+", "/api/v1/repos/{owner}/{repo}/tags/{tag_name}"),
    ]

    def __init__(self, *, upsert: bool = False, manifest: dict | None = None):
        super().__init__()
        self.upsert = upsert
        self.feedback: dict[str, dict] = {}
        self.sessions: dict[str, dict] = {}
        self.datasets: dict[str, dict] = {}
        self.uploads: list[dict] = []
        self._n = itertools.count(1)
        first = {"id": self._uuid(), "commit_hash": "c0ffee01", "manifest": manifest or TEXT_MANIFEST,
                 "description": "first", "parent_commit_hash": None}  # fmt: skip
        self.repos = {"support-system": {"commits": [first], "tags": {"production": first}}}

    def _uuid(self):
        return f"0c000000-0000-4000-8000-{next(self._n):012x}"

    def repo(self, name):
        r = self.repos[name]
        last = r["commits"][-1]
        return {
            "repo_handle": name, "id": REPO_ID, "tenant_id": TENANT, "created_at": NOW, "updated_at": NOW,
            "is_public": False, "is_archived": False, "tags": [], "repo_type": "prompt", "owner": None,
            "full_name": name, "num_likes": 0, "num_downloads": 0, "num_views": 0, "num_commits": len(r["commits"]),
            "last_commit_hash": last["commit_hash"],
            "latest_commit_manifest": {"commit_hash": last["commit_hash"], "manifest": last["manifest"]},
        }  # fmt: skip

    def tag(self, name, tag, commit):
        return {"id": REPO_ID, "repo_id": REPO_ID, "commit_id": commit["id"], "commit_hash": commit["commit_hash"],
                "tag_name": tag, "created_at": NOW, "updated_at": NOW}  # fmt: skip

    def route(self, req):
        if req["headers"].get("x-api-key") != KEY:
            # it echoes the key back, as some servers do: fiden must mask it
            return 401, {"detail": f"Invalid token {req['headers'].get('x-api-key')}"}
        m, path, q, body = req["method"], req["path"], req["query"], req["body"]
        parts = path.strip("/").split("/")
        if m == "POST" and path == "/api/v1/feedback":
            if body["id"] in self.feedback and not self.upsert:
                return 409, {"detail": "Feedback already exists"}
            self.feedback[body["id"]] = dict(body)
            return {**body, "id": body["id"], "key": body["key"]}
        if m == "PATCH" and parts[:3] == ["api", "v1", "feedback"]:
            fb = self.feedback.get(parts[3])
            if fb is None:
                return None
            fb.update(body)
            return {"id": fb["id"], "key": fb["key"]}
        if m == "GET" and path == "/api/v2/sessions":
            name = (q.get("name") or [None])[0]
            items = [
                {"id": s["id"], "name": s["name"]}
                for s in self.sessions.values()
                if name in (None, s["name"])
            ]
            return {"items": items, "next_cursor": None}
        if m == "POST" and path == "/api/v1/datasets/upload-experiment":
            self.uploads.append(body)
            ds = self.datasets.setdefault(
                body["dataset_id"], {"id": body["dataset_id"], "name": body["dataset_name"]}
            )
            if body["experiment_name"] in self.sessions:
                return 409, {"detail": "experiment exists"}
            s = {"id": self._uuid(), "name": body["experiment_name"], "upload": body}
            self.sessions[s["name"]] = s
            return {"dataset": ds, "experiment": {"id": s["id"], "name": s["name"]}}
        if parts[:3] == ["api", "v1", "repos"] and len(parts) >= 5:
            repo = self.repos.get(parts[4])
            if repo is None:
                return None
            if m == "GET" and len(parts) == 5:
                return {"repo": self.repo(parts[4])}
            if m == "GET" and len(parts) == 7:
                c = repo["tags"].get(parts[6])
                return self.tag(parts[4], parts[6], c) if c else None
            commit = next((c for c in repo["commits"] if c["id"] == (body or {}).get("commit_id")), None)
            if m == "POST" and len(parts) == 6:
                if body["tag_name"] in repo["tags"]:
                    return 409, {"detail": "tag exists"}
                repo["tags"][body["tag_name"]] = commit
                return self.tag(parts[4], body["tag_name"], commit)
            if m == "PATCH" and len(parts) == 7:
                repo["tags"][parts[6]] = commit
                return self.tag(parts[4], parts[6], commit)
        if parts[:3] == ["api", "v1", "commits"] and len(parts) >= 5:
            repo = self.repos.get(parts[4])
            if repo is None:
                return None
            if m == "GET" and len(parts) == 6:
                c = repo["commits"][-1] if parts[5] == "latest" else next(
                    (c for c in repo["commits"] if c["commit_hash"] == parts[5]), None)  # fmt: skip
                # CommitManifestResponse: the hash and the manifest, no description
                return (
                    {"commit_hash": c["commit_hash"], "manifest": c["manifest"], "examples": []}
                    if c
                    else None
                )
            if m == "POST" and len(parts) == 5:
                last = repo["commits"][-1]
                if body.get("parent_commit") not in (None, last["commit_hash"]):
                    return 409, {"detail": "parent is not the latest commit"}
                if body["manifest"] == last["manifest"]:
                    return 409, {"detail": "Nothing to commit"}
                c = {"id": self._uuid(), "commit_hash": f"c0ffee{len(repo['commits']) + 1:02d}",
                     "manifest": copy.deepcopy(body["manifest"]), "description": body.get("description"),
                     "parent_commit_hash": last["commit_hash"]}  # fmt: skip
                repo["commits"].append(c)
                return 201, {"commit": {"id": c["id"], "commit_hash": c["commit_hash"], "manifest": c["manifest"],
                                        "repo_id": REPO_ID, "parent_commit_hash": c["parent_commit_hash"]}}  # fmt: skip
        return None


@pytest.fixture
def ls():
    f = FakeLangSmith()
    yield f
    f.close()


@pytest.fixture
def env(ls, monkeypatch):
    monkeypatch.setenv("LANGSMITH_API_KEY", KEY)
    monkeypatch.setenv("LANGSMITH_ENDPOINT", ls.url)


def sink(fake, **kw):
    return LangSmithSink(LangSmithAPI(fake.url, KEY, per_minute=0, sleep=lambda s: None), **kw)


# -- a gate run as two experiments ---------------------------------------------------------------------
def test_gate_push_uploads_two_experiments_and_commits_a_certified_prompt(proj, ls, env, capsys):
    args = [*GATE, "--push", "langsmith", "--push-prompt", "support-system=system_prompt", "--push-rate", "0",
            "--report-url", "https://github.com/acme/agent/pull/7"]  # fmt: skip
    assert cli.main(args) == 0
    out = capsys.readouterr()
    assert "PUSH  written: 3" in out.out and "rejected: 0" in out.out and not out.err
    assert KEY not in out.out + out.err and not ls.invalid

    rec = json.loads((proj / "g" / "gate_run.json").read_text())
    run = rec["run_id"]
    base, cand = ls.uploads
    assert (base["experiment_name"], cand["experiment_name"]) == (
        f"fiden-gate-{run}-baseline",
        f"fiden-gate-{run}-candidate",
    )
    assert (
        base["dataset_id"] == cand["dataset_id"]
        and cand["dataset_name"] == f"fiden-test-{rec['fingerprint']}"
    )
    by_case = lambda u: {(r["inputs"]["case"], r["row_id"]) for r in u["results"]}  # noqa: E731
    assert by_case(base) == by_case(cand)  # one row id per item, on both sides: compared item by item
    assert len(cand["results"]) == 20 and cand["experiment_metadata"]["fiden_verdict"] == "ACCEPTED"
    (gate,) = cand["summary_experiment_scores"]
    assert gate["key"] == "fiden.gate" and gate["value"] == "accepted" and "permutation p" in gate["comment"]
    assert "summary_experiment_scores" not in base
    row = next(r for r in base["results"] if r["inputs"]["case"] == "c1")
    assert row["inputs"] == {"case": "c1", "trial": 0} and row["actual_outputs"]["passed"] is True
    assert {s["key"]: s["score"] for s in row["evaluation_scores"]} == {
        "fiden.score": 1.0,
        "fiden.verdict": True,
    }
    assert (
        base["experiment_start_time"] <= row["start_time"] <= row["end_time"] <= base["experiment_end_time"]
    )
    failed = [r for r in base["results"] if not r["actual_outputs"]["passed"]]
    assert len(failed) == 10
    assert not leaked(json.dumps([r["body"] for r in ls.requests]))

    # the certified prompt: a commit on the latest one, the template replaced, tagged fiden-certified
    repo = ls.repos["support-system"]
    new = repo["commits"][-1]
    assert len(repo["commits"]) == 2 and new["parent_commit_hash"] == "c0ffee01"
    assert new["manifest"]["kwargs"] == {
        "input_variables": [],
        "template": GOOD,
        "template_format": "f-string",
        "metadata": {"fiden": {"run": run, "at": rec["at"]}},  # read back by the next push
    }
    assert new["description"].startswith("fiden gate " + run) and "pull/7" in new["description"]
    assert repo["tags"]["fiden-certified"] is new and repo["tags"]["production"]["commit_hash"] == "c0ffee01"
    assert "tag it production in LangSmith when you choose" in out.out


def test_pushing_a_gate_run_again_duplicates_nothing(proj, ls, env, capsys):
    rec = run_gate(proj, capsys)
    args = ["push", "langsmith", "--run", "g", "--prompt", "support-system=system_prompt", "--rate", "0"]
    assert cli.main(args) == 0
    capsys.readouterr()
    assert cli.main(args) == 0
    out = capsys.readouterr().out
    assert len(ls.uploads) == 2 and len(ls.repos["support-system"]["commits"]) == 2
    assert f"experiment fiden-gate-{rec['run_id']}-candidate is already in LangSmith" in out
    assert "already certified by run" in out
    # a later accepted run moves the tag to its own commit
    later = {**rec, "run_id": "later", "at": rec["at"] + 60,
             "candidate": {**rec["candidate"], "system_prompt": GOOD + " Be kind."}}  # fmt: skip
    res = push_gate(sink(ls), later, prompts={"support-system": "system_prompt"})
    assert not res.errors
    repo = ls.repos["support-system"]
    assert len(repo["commits"]) == 3 and repo["tags"]["fiden-certified"] is repo["commits"][-1]
    assert any(r["method"] == "PATCH" and r["path"].endswith("/tags/fiden-certified") for r in ls.requests)


def test_dry_run_prints_the_requests_and_ids_and_reads_no_key(proj, ls, monkeypatch, capsys):
    run_gate(proj, capsys)
    monkeypatch.delenv("LANGSMITH_API_KEY", raising=False)
    monkeypatch.delenv("LANGCHAIN_API_KEY", raising=False)
    assert (
        cli.main(["push", "langsmith", "--run", "g", "--prompt", "support-system=system_prompt", "--dry-run"])
        == 0
    )
    out = capsys.readouterr().out
    assert ls.requests == []
    assert "dry run: nothing was sent and no key was read" in out
    assert (
        "POST /api/v1/datasets/upload-experiment  experiment fiden-gate-" in out
        and "20 rows, 40 scores" in out
    )
    assert "the verdict as a summary score" in out and "no content" in out
    assert "POST /api/v1/commits/-/support-system  prompt support-system: a new text commit" in out
    assert GOOD not in out and not leaked(out)


def test_the_gate_fails_fast_without_a_key(proj, monkeypatch):
    monkeypatch.delenv("LANGSMITH_API_KEY", raising=False)
    monkeypatch.delenv("LANGCHAIN_API_KEY", raising=False)
    with pytest.raises(SystemExit, match="LANGSMITH_API_KEY"):
        cli.main([*GATE, "--push", "langsmith"])
    assert not (proj / ".fiden" / "cache").exists()


def test_include_content_sends_scrubbed_inputs_and_outputs(proj, ls, capsys):
    rec = run_gate(proj, capsys)
    res = push_gate(sink(ls, scrub=Scrub(["email"])), rec, include_content=True)
    assert not res.errors and not ls.invalid
    blob = json.dumps(ls.uploads)
    assert "question" in blob and "<email_" in blob and "bob@example.com" not in blob


def test_prompts_fiden_does_not_manage_are_not_created(proj, ls, capsys):
    rec = run_gate(proj, capsys)
    res = push_gate(sink(ls), rec, prompts={"acme/nope": "system_prompt"})
    assert "is not in LangSmith: create it there first" in res.errors[-1]
    assert any(r["path"] == "/api/v1/repos/acme/nope" for r in ls.requests)
    chat = {"lc": 1, "type": "constructor", "id": ["langchain", "prompts", "chat", "ChatPromptTemplate"],
            "kwargs": {"input_variables": [], "messages": []}}  # fmt: skip
    ls.repos["support-system"]["commits"][-1]["manifest"] = chat
    res = push_gate(sink(ls), rec, prompts={"support-system": "system_prompt"})
    assert "is a chat prompt" in res.errors[-1] and len(ls.repos["support-system"]["commits"]) == 1


def test_a_commit_is_never_sent_twice_on_a_server_error(proj, ls, capsys):
    rec = run_gate(proj, capsys)
    ls.fail[("POST", "/api/v1/commits/{owner}/{repo}")] = 500
    s = LangSmithSink(LangSmithAPI(ls.url, KEY, per_minute=0, retries=3, sleep=lambda x: None))
    res = push_gate(s, rec, prompts={"support-system": "system_prompt"})
    assert len(ls.calls("POST", r"/api/v1/commits/.+")) == 1 and "HTTP 500" in res.errors[-1]


# -- manifests -----------------------------------------------------------------------------------------
def test_a_chat_manifest_under_a_model_keeps_the_model_and_the_format():
    msg = lambda cls, t: {"lc": 1, "type": "constructor", "id": ["langchain", "prompts", "chat", cls],  # noqa: E731
                          "kwargs": {"prompt": {"lc": 1, "type": "constructor",
                                                "id": ["langchain", "prompts", "prompt", "PromptTemplate"],
                                                "kwargs": {"input_variables": [], "template": t,
                                                           "template_format": "mustache"}}}}  # fmt: skip
    model = {"lc": 1, "type": "constructor", "id": ["langchain", "chat_models", "anthropic", "ChatAnthropic"],
             "kwargs": {"model": "claude-x", "temperature": 0.2}}  # fmt: skip
    seq = {"lc": 1, "type": "constructor", "id": ["langchain", "schema", "runnable", "RunnableSequence"],
           "kwargs": {"first": {"lc": 1, "type": "constructor", "id": ["langchain", "prompts", "chat", "ChatPromptTemplate"],
                                "kwargs": {"input_variables": [], "messages": [msg("SystemMessagePromptTemplate", "old")]}},
                      "last": model}}  # fmt: skip
    v = PromptVersion(
        "p",
        [{"role": "system", "content": "Hi {{name}}"}, {"role": "user", "content": "{{q}}"}],
        "r",
        "m",
        {},
    )
    out = replace_prompt(seq, v)
    assert (
        out["kwargs"]["last"] == model
        and seq["kwargs"]["first"]["kwargs"]["messages"][0]["kwargs"]["prompt"]["kwargs"]["template"] == "old"
    )
    first = out["kwargs"]["first"]["kwargs"]
    assert first["input_variables"] == ["name", "q"]
    sys_, user = first["messages"]
    assert sys_["id"][-1] == "SystemMessagePromptTemplate" and user["id"][-1] == "HumanMessagePromptTemplate"
    assert user["kwargs"]["prompt"]["kwargs"] == {
        "input_variables": ["q"],
        "template": "{{q}}",
        "template_format": "mustache",
    }
    assert template_variables("Order {order.id} for {name}, {{literal}}", "f-string") == ["order", "name"]
    with pytest.raises(ValueError, match="is a chat prompt"):
        replace_prompt(seq, PromptVersion("p", "text", "r", "m", {}))


# -- feedback on imported traces -----------------------------------------------------------------------
def imported(tmp_path):
    runs = [r for i in (1, 2, 3) for r in json.loads((FIX / f"runs_page{i}.json").read_text())["items"]]
    traces = from_langsmith(runs, feedback="user_score")
    path = tmp_path / "traces.jsonl"
    TraceStore(path).save_all(traces)
    return {t.trace_id: t for t in traces}, path


def test_push_scores_files_feedback_on_each_run_and_replaces_it_on_a_repush(
    tmp_path, ls, env, monkeypatch, capsys
):
    monkeypatch.chdir(tmp_path)
    traces, path = imported(tmp_path)
    t = next(t for t in traces.values() if t.passed is False)
    LabelStore(tmp_path / "labels.jsonl").add(
        Label(t.trace_id, t.output, True, by="ana", note="fine, ana@x.io")
    )
    args = ["push", "langsmith", "--scores", str(path), "--labels", "labels.jsonl", "--rate", "0"]
    assert cli.main(args) == 0
    out = capsys.readouterr().out
    assert "fiden scores on" in out and KEY not in out and not ls.invalid
    got = {(f["trace_id"], f["key"]): f for f in ls.feedback.values()}
    v = got[(t.trace_id, "fiden.verdict")]
    assert v["score"] is True and v["run_id"] == t.trace_id and v["session_id"] == PROJECT
    assert v["comment"].startswith("a person's label (ana)") and "<email_1>" in v["comment"]
    assert v["feedback_source"] == {"type": "api", "metadata": {"writer": "fiden"}}
    assert got[(t.trace_id, "fiden.judge_disagrees")]["score"] is True
    # its failure is a provider rate limit: infra, so no failure type of the agent's, but its error class
    assert (t.trace_id, "fiden.failure_type") not in got
    assert got[(t.trace_id, "fiden.error_class")]["value"] == "infra/rate_limit"
    first = copy.deepcopy(ls.feedback)
    assert cli.main(args) == 0  # again: 409 for each id, replaced in place, nothing added
    assert ls.feedback == first and not ls.invalid
    assert len(ls.calls("PATCH", r"/api/v1/feedback/.+")) == len(first)


def test_a_server_that_upserts_feedback_ids_gets_no_patch(tmp_path):
    f = FakeLangSmith(upsert=True)
    try:
        traces, _ = imported(tmp_path)
        t = next(iter(traces.values()))
        scores = [Score("fiden.verdict", True, "boolean", trace_id=t.trace_id, container=PROJECT, at=1.0)]
        for _ in range(2):
            res = sink(f).post_scores(scores)
            assert res.written == 1 and not res.errors
        assert len(f.feedback) == 1 and not f.calls("PATCH", r".*")
    finally:
        f.close()


def test_feedback_payloads_follow_the_spec_and_ids_are_deterministic():
    s = Score("fiden.failure_type", "refund loop", "categorical", trace_id="t1", observation_id="r2", comment="why",
              container=PROJECT, at=1798000000.0)  # fmt: skip
    body = feedback_payload(s)
    SPEC.check(body, SPEC.request("POST", "/api/v1/feedback"))
    assert (
        body["value"] == "refund loop"
        and "score" not in body
        and body["run_id"] == "r2"
        and body["trace_id"] == "t1"
    )
    assert body["created_at"] == "2026-12-23T04:26:40.000Z" and body["id"] == feedback_payload(s)["id"]
    res = LangSmithSink(None, dry_run=True).post_scores(
        [Score("fiden.verdict", True, "boolean", trace_id="x")]
    )
    assert "without a LangSmith project id" in res.notes[0] and res.requests == []


def test_errors_and_reprs_never_show_the_key(ls):
    assert KEY not in repr(sink(ls))
    with pytest.raises(LangSmithError):
        LangSmithSink.from_env(environ={})
    assert LangSmithSink.from_env(dry_run=True, environ={}).api is None
    bad = LangSmithSink(LangSmithAPI(ls.url, "nope-" + KEY, per_minute=0))
    res = bad.post_scores([Score("fiden.verdict", True, "boolean", trace_id="x", container=PROJECT)])
    assert res.rejected == 1 and KEY not in json.dumps(res.errors)


def test_the_importer_skips_what_fiden_wrote(tmp_path):
    """fiden's feedback, read back from LangSmith, is never feedback; runs of its experiments never traffic."""
    runs = [r for i in (1, 2, 3) for r in json.loads((FIX / f"runs_page{i}.json").read_text())["items"]]
    feedback = json.loads((FIX / "feedback.json").read_text())
    before = {t.trace_id: t.to_dict() for t in from_langsmith(runs + feedback, feedback="thumbs")}
    ours = [{**f, "id": f"0195fb00-0000-7000-8000-0000000009{i:02d}", "key": "fiden.verdict", "score": 0}
            for i, f in enumerate(feedback)]  # fmt: skip
    ours += [{**f, "id": f"0195fb00-0000-7000-8000-0000000008{i:02d}", "key": "fiden.gate"}
             for i, f in enumerate(feedback)]  # fmt: skip
    exp_run = {**runs[0], "id": "01940000-0000-7000-8000-0000000000f1", "trace_id": "01940000-0000-7000-8000-0000000000f1",
               "parent_run_id": None, "extra": {"metadata": {"fiden_run": "g1"}}}  # fmt: skip
    after = {
        t.trace_id: t.to_dict() for t in from_langsmith(runs + [exp_run] + feedback + ours, feedback="thumbs")
    }
    assert after == before
