"""LangSmith v2: traces rebuilt from flat run rows in any order, upper-case run types, cancelled and
interrupted runs left unscored, threads as the grouping unit, feedback attached most specific first,
the cursor-paginated API client against a local fake server, and `Client.list_runs` dumps still read.

The fixtures in fixtures/langsmith are built from the documented shapes (query.RunResponse,
query.QueryRunsResponseBody, FeedbackSchema and ListSessionsV2Response in
https://api.smith.langchain.com/openapi.json, and langsmith 0.18.3's generated client); no real
account is used."""

import json
import random
import threading
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from fiden import cli
from fiden.evals.cases import cases_from_traces, split
from fiden.tracing import langsmith_api
from fiden.tracing.codec import plain
from fiden.tracing.importers import detect, from_langsmith, import_file, read_json_records
from fiden.tracing.langsmith_api import RUN_SELECTS, LangSmithAPI, LangSmithError, api_base, fetch
from fiden.tracing.store import TraceStore

FIX = Path(__file__).parent / "fixtures" / "langsmith"
KEY = "lsv2_pt_test-SECRET-do-not-print_0000"
PROJECT = "b3f1c0de-0000-4000-8000-000000000001"
THREAD = "0193f000-aaaa-7000-8000-000000000001"


def _load(name):
    return json.loads((FIX / name).read_text())


def u(n):
    return f"01940000-0000-7000-8000-{n:012x}"


T1, L1, K1, G1, P1, C1 = (u(n) for n in (0xA1, 0xA2, 0xA3, 0xA4, 0xA5, 0xA6))
T2, T3, L3, T4, X4, T5 = (u(n) for n in (0xB1, 0xC1, 0xC2, 0xD1, 0xD2, 0xE1))
RUN_PAGES = [_load(f"runs_page{i}.json") for i in (1, 2, 3)]
RUNS = [r for p in RUN_PAGES for r in p["items"]]
FEEDBACK = _load("feedback.json")
SESSIONS = _load("sessions.json")


def _by_id(traces):
    return {t.trace_id: t for t in traces}


# -- reconstruction ------------------------------------------------------------------------------------
def test_v2_rows_rebuild_each_trace_tree():
    t = _by_id(from_langsmith(RUNS))[T1]
    assert (t.name, plain(t.inputs), plain(t.output)) == (
        "support",
        {"question": "refund order 7"},
        {"answer": "Refund issued."},
    )
    assert t.meta["langsmith_api"] == "v2" and t.meta["project"] == PROJECT and t.meta["tags"] == ["prod"]
    spans = {s.span_id: s for s in t.spans}
    assert T1 not in spans  # the chain root is the run itself; its children become top-level
    # upper-case run types map to fiden kinds; the tree comes from parent_run_ids, or dotted_order alone
    assert {k: (s.kind, s.parent_id) for k, s in spans.items()} == {
        L1: ("llm", None), K1: ("tool", L1), G1: ("retriever", None), P1: ("component", L1), C1: ("tool", None),
    }  # fmt: skip
    assert spans[P1].attrs["langsmith_type"] == "parser" and spans[G1].attrs["langsmith_type"] == "retriever"
    g = spans[L1]
    assert g.model == "claude-x" and g.attrs["cost_usd"] == 0.0021 and g.attrs["ttft_s"] == 0.25
    assert plain(g.usage) == {
        "input_tokens": 120, "output_tokens": 30, "total_tokens": 150, "input_details": {"cache_read": 100},
    }  # fmt: skip
    assert plain(g.inputs) == {"messages": [{"role": "user", "content": "refund order 7"}]}
    assert round(g.duration_s, 3) == 0.9 and (t.end - t.start) == 4.0
    assert t.meta["cost_usd"] == 0.0021  # the model call's cost, not again the root's subtree total
    assert [s.span_id for s in t.spans] == [G1, L1, P1, C1, K1]  # by start time, then end


def test_bare_model_call_is_its_own_trace():
    t2 = _by_id(from_langsmith(RUNS))[T2]
    assert [s.span_id for s in t2.spans] == [T2] and t2.spans[0].kind == "llm"
    assert plain(t2.spans[0].usage) == {
        "input_tokens": 200,
        "output_tokens": 12,
        "total_tokens": 212,
    }
    assert t2.meta["cost_usd"] == 0.001


def test_rows_in_any_order_with_duplicates_and_orphans():
    want = {t.trace_id: t.to_dict() for t in from_langsmith(RUNS)}
    rows = list(RUNS)
    for seed in range(5):
        random.Random(seed).shuffle(rows)
        assert {t.trace_id: t.to_dict() for t in from_langsmith(rows)} == want
    k1 = next(s for s in _by_id(from_langsmith(RUNS))[T1].spans if s.span_id == K1)
    assert k1.duration_s == 1.0 and "status" not in k1.attrs  # the finished copy beat the pending one
    t4 = _by_id(from_langsmith(RUNS))[T4]
    (x4,) = t4.spans  # its parent was never read: it hangs off the nearest ancestor that was (the root)
    assert x4.span_id == X4 and x4.parent_id is None and t4.meta["orphan_spans"] == 1


def test_parent_found_from_whichever_field_a_row_has():
    root = {"id": "r", "trace_id": "r", "run_type": "chain", "start_time": "2026-12-01T10:00:00Z"}
    mid = {"id": "m", "trace_id": "r", "run_type": "llm", "start_time": "2026-12-01T10:00:01Z"}
    by_list = {**mid, "id": "a", "parent_run_ids": ["r", "m"]}
    by_parent = {**mid, "id": "b", "parent_run_id": "m"}
    by_dots = {
        **mid,
        "id": "c",
        "dotted_order": "20261201T100000000000Zr.20261201T100001000000Zm.20261201T100002000000Zc",
    }
    rows = [{**mid, "parent_run_ids": ["r"]}, by_list, by_parent, by_dots, root]
    (t,) = from_langsmith(rows)
    assert {s.span_id: s.parent_id for s in t.spans} == {"m": None, "a": "m", "b": "m", "c": "m"}
    # without trace_id the trace is the first ancestor (a lone parent_run_id names only the parent)
    bare = [{k: v for k, v in r.items() if k != "trace_id" or r is by_parent} for r in rows]
    (t,) = from_langsmith(bare)
    assert t.trace_id == "r" and len(t.spans) == 4


def test_error_rows():
    traces = _by_id(from_langsmith(RUNS, feedback="thumbs"))
    t1 = traces[T1]
    tool = next(s for s in t1.spans if s.span_id == K1)
    assert tool.error == "order 7 already refunded" and t1.error is None  # a failed tool is not a crash
    assert t1.errored_spans() == [tool]
    t4 = traces[T4]  # an ERROR root is the run crashing: it fails whatever the feedback
    assert t4.error == "RateLimitError: upstream 429" and t4.meta["status"] == "error"
    assert t4.passed is False and t4.outcome["detail"].startswith("crashed: RateLimitError")


def test_cancelled_and_interrupted_runs_are_unscored_not_errors():
    traces = _by_id(from_langsmith(RUNS + FEEDBACK, feedback="thumbs"))
    cancelled = next(s for s in traces[T1].spans if s.span_id == C1)  # a cancelled branch of a good run
    assert cancelled.error is None and cancelled.status == "cancelled"
    assert cancelled.attrs["status_detail"] == "Cancelled" and cancelled not in traces[T1].errored_spans()
    t5 = traces[T5]
    assert (t5.error, t5.passed, t5.outcome["unavailable"]) == (None, None, True)
    assert t5.outcome["detail"] == "cancelled, did not finish"
    t3 = traces[T3]  # interrupted for a human: unscored even though its thumbs is 0
    assert (
        t3.passed is None and t3.outcome["unavailable"] is True and t3.outcome["feedback"] == {"thumbs": 0.0}
    )
    cases = cases_from_traces(list(traces.values()))
    assert {c.meta["source_trace"] for c in cases} == {T1, T4}  # never drafted as failures


# -- feedback ------------------------------------------------------------------------------------------
def test_feedback_attaches_to_its_trace_most_specific_first():
    traces = _by_id(from_langsmith(RUNS + FEEDBACK, feedback="thumbs"))
    t1, t2 = traces[T1], traces[T2]
    # T1's own thumbs (0, from its root's feedback_stats) beats its thread's thumbs (1); a score on its
    # model call (correctness) applies when the trace has none of its own
    assert t1.outcome["feedback"] == {"thumbs": 0.0, "correctness": 0.2}
    assert t1.passed is False and t1.outcome["detail"] == "thumbs = 0"
    assert t1.outcome["feedback_labels"] == {"topic": "refunds"}  # categorical stats: the commonest label
    # T2 has no thumbs of its own: the thread's applies. Of two correctness rows the newest wins.
    assert t2.outcome["feedback"] == {"thumbs": 1.0, "correctness": 0.9} and t2.passed is True
    assert t2.outcome["expected"] == {"answer": "Order 8 was refunded on Dec 3."}  # a reviewer's correction
    assert traces[T3].outcome["feedback_labels"] == {"note": "asked twice"}
    assert (
        "feedback" not in traces[T4].outcome and "feedback" not in traces[T5].outcome
    )  # project-level: none
    no_feedback = _by_id(from_langsmith(RUNS + FEEDBACK))[T2]
    assert no_feedback.passed is None and no_feedback.outcome["feedback"]["thumbs"] == 1.0  # unscored


def test_feedback_rows_naming_only_a_run_find_its_trace():
    rows = [{"key": "correctness", "score": 0.4, "run_id": L1, "feedback_source": {"type": "model"}},
            {"key": "thumbs", "score": True, "run_id": T2, "feedback_source": {"type": "app"}}]  # fmt: skip
    traces = _by_id(from_langsmith(RUNS + rows, feedback="thumbs"))
    assert traces[T1].outcome["feedback"]["correctness"] == 0.4
    assert traces[T2].outcome["feedback"] == {"thumbs": 1.0} and traces[T2].passed is True  # booleans: 0/1


# -- threads -------------------------------------------------------------------------------------------
def test_thread_is_the_grouping_unit_for_splits_and_the_bootstrap():
    traces = from_langsmith(RUNS + FEEDBACK, feedback="thumbs")
    by = _by_id(traces)
    assert by[T1].meta["group"] == by[T2].meta["group"] == f"langsmith-thread:{THREAD}"
    assert by[T3].meta["thread"] == "sess-9"  # from the session_id metadata key, without v2's thread_id
    cases = {c.meta["source_trace"]: c for c in cases_from_traces(traces, only_failed=False)}
    assert cases[T1].group == cases[T2].group == f"langsmith-thread:{THREAD}"
    assert cases[T4].group == cases[T4].id  # no thread: the trace is its own unit
    for salt in map(str, range(20)):  # whatever the salt, a thread never straddles splits
        s = split(list(cases.values()), salt=salt, text=None)
        sides = {name for name in ("train", "val", "test") for c in s[name] if c.group.endswith(THREAD)}
        assert len(sides) == 1


# -- old dumps and files -------------------------------------------------------------------------------
LIST_RUNS = [  # Client.list_runs(...) dumped with run.dict(): lower case, parent_run_id, extra.metadata
    {"id": "c1", "trace_id": "R", "parent_run_id": "R", "name": "ChatOpenAI", "run_type": "llm",
     "session_id": "proj-uuid", "status": "success", "inputs": {"messages": ["hi"]}, "outputs": {"t": "yo"},
     "start_time": "2026-10-01T10:00:01.000000", "end_time": "2026-10-01T10:00:02.000000",
     "extra": {"invocation_params": {"model": "gpt-x"}, "metadata": {"conversation_id": "conv-1"}},
     "prompt_tokens": 9, "completion_tokens": 3, "total_tokens": 12, "total_cost": "0.0004",
     "feedback": [{"key": "helpful", "score": 0}]},
    {"id": "R", "trace_id": "R", "parent_run_id": None, "name": "agent", "run_type": "chain",
     "session_id": "proj-uuid", "status": "error", "error": "CancelledError()",  # before cancelled existed
     "inputs": {"q": "hi"}, "outputs": None, "total_tokens": 12, "total_cost": "0.0004",
     "start_time": "2026-10-01T10:00:00.000000", "end_time": "2026-10-01T10:00:03.000000",
     "extra": {"metadata": {"conversation_id": "conv-1"}}, "feedback_stats": {"helpful": {"n": 1, "avg": 1.0}}},
]  # fmt: skip


def test_list_runs_dumps_still_import(tmp_path):
    (t,) = from_langsmith(LIST_RUNS, feedback="helpful")
    (llm,) = t.spans
    assert (llm.kind, llm.model, llm.attrs["cost_usd"]) == ("llm", "gpt-x", 0.0004)
    assert plain(llm.usage) == {"input_tokens": 9, "output_tokens": 3, "total_tokens": 12}
    assert t.meta["langsmith_api"] == "v1" and t.meta["project"] == "proj-uuid"
    # the top-level session_id is the project; the thread is in the metadata
    assert t.meta["group"] == "langsmith-thread:conv-1" and t.meta["cost_usd"] == 0.0004
    assert t.error == "CancelledError()" and t.passed is False  # an old dump's error stays an error
    assert t.outcome["feedback"] == {"helpful": 1.0}  # the root's own feedback beats its model call's


def test_formats_are_detected_from_any_langsmith_file(tmp_path):
    bundle = {"source": "langsmith", "api": "v2", "runs": RUNS, "feedback": FEEDBACK}
    files = {
        "pages.jsonl": "\n".join(json.dumps(p) for p in RUN_PAGES) + "\n" + json.dumps(FEEDBACK),
        "rows.jsonl": "\n".join(json.dumps(r) for r in RUNS + FEEDBACK),
        "rows.json": json.dumps(RUNS + FEEDBACK),
        "bundle.json": json.dumps(bundle),
    }
    want = None
    for name, text in files.items():
        (tmp_path / name).write_text(text)
        assert detect(read_json_records(tmp_path / name)) == "langsmith", name
        fmt, traces = import_file(tmp_path / name, feedback="thumbs")
        got = {t.trace_id: t.to_dict() for t in traces}
        assert fmt == "langsmith" and len(got) == 5 and (want is None or got == want), name
        want = got
    assert detect(FEEDBACK) == "langsmith" and detect(LIST_RUNS) == "langsmith"
    (tmp_path / "mixed.jsonl").write_text("\n".join(json.dumps(r) for r in LIST_RUNS + RUNS))
    traces = _by_id(import_file(tmp_path / "mixed.jsonl")[1])  # old and new rows in one file
    assert traces["R"].meta["langsmith_api"] == "v1" and traces[T1].meta["langsmith_api"] == "v2"


# -- the API client ------------------------------------------------------------------------------------
class FakeLangSmith:
    """A local stand-in for LangSmith Cloud: run pages by cursor, feedback by offset, projects by name.
    Records every request."""

    def __init__(self, throttle: int = 0, status: int | None = None, retry_after: str | None = "0"):
        self.requests: list[dict] = []
        self.throttle, self.status, self.retry_after = throttle, status, retry_after
        fake = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def _record(self, body=None):
                url = urllib.parse.urlsplit(self.path)
                q = urllib.parse.parse_qs(url.query)
                fake.requests.append({"method": self.command, "path": url.path, "query": q,
                                      "headers": dict(self.headers), "body": body})  # fmt: skip
                if fake.status:
                    self._send(
                        fake.status, {"title": "Unauthorized", "detail": "invalid API key", "status": 401}
                    )
                    return None
                if fake.throttle:
                    fake.throttle -= 1
                    h = {"Retry-After": fake.retry_after} if fake.retry_after is not None else {}
                    self._send(429, {"detail": "Too Many Requests"}, h)
                    return None
                return url.path, q

            def do_GET(self):
                got = self._record()
                if got is None:
                    return
                path, q = got
                if path == "/api/v2/sessions":
                    name = q.get("name", [None])[0]
                    return self._send(200, {"items": [p for p in SESSIONS["items"] if p["name"] == name],
                                            "next_cursor": None})  # fmt: skip
                if path == "/api/v1/feedback":
                    off, lim = int(q["offset"][0]), int(q["limit"][0])
                    return self._send(200, FEEDBACK[off : off + lim])
                self._send(404, {"detail": "Not Found"})

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                got = self._record(body)
                if got is None:
                    return
                if got[0] != "/api/v2/runs/query":
                    return self._send(404, {"detail": "Not Found"})
                cursors = [None] + [p["next_cursor"] for p in RUN_PAGES]
                self._send(200, RUN_PAGES[cursors.index(body.get("cursor"))])

            def _send(self, code, body, headers=None):
                data = json.dumps(body).encode()
                self.send_response(code)
                self.send_header(
                    "Content-Type", "application/json" if code < 400 else "application/problem+json"
                )
                for k, v in (headers or {}).items():
                    self.send_header(k, v)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def close(self):
        self.server.shutdown()
        self.server.server_close()

    def paths(self, path):
        return [r for r in self.requests if r["path"] == path]


@pytest.fixture
def fake():
    f = FakeLangSmith()
    yield f
    f.close()


def _api(url, **kw):
    kw.setdefault("per_minute", 0)
    kw.setdefault("sleep", lambda s: None)
    return LangSmithAPI(url, KEY, **kw)


def test_cursor_pages_are_followed_to_the_end(fake):
    api = _api(fake.url)
    rows = list(api.runs({"project_ids": [PROJECT], "min_start_time": "2026-12-20T00:00:00.000Z"}))
    assert len(rows) == len(RUNS)  # through the empty page that still had a cursor
    reqs = fake.paths("/api/v2/runs/query")
    assert [r["method"] for r in reqs] == ["POST"] * 3
    assert [r["body"].get("cursor") for r in reqs] == [None, "Y3Vyc29yLTE=", "Y3Vyc29yLTI="]
    b = reqs[0]["body"]
    assert b["selects"] == RUN_SELECTS and b["page_size"] == 1000 and b["project_ids"] == [PROJECT]
    assert {"PARENT_RUN_IDS", "DOTTED_ORDER", "THREAD_ID", "FEEDBACK_STATS", "STATUS"} <= set(b["selects"])
    assert "SHARE_URL" not in b["selects"] and "ATTACHMENTS" not in b["selects"]  # links that grant access
    assert all(r["body"]["min_start_time"] == "2026-12-20T00:00:00.000Z" for r in reqs)  # same filters
    h = {k.lower(): v for k, v in reqs[0]["headers"].items()}
    assert h["x-api-key"] == KEY and h["content-type"] == "application/json" and "x-tenant-id" not in h
    assert len(list(_api(fake.url).runs({"project_ids": [PROJECT]}, max_rows=3))) == 3
    assert len(fake.paths("/api/v2/runs/query")) == 4  # max_rows stopped within the first page


def test_feedback_offset_pages(fake, monkeypatch):
    monkeypatch.setattr(langsmith_api, "FEEDBACK_PAGE", 3)
    rows = list(_api(fake.url).feedback(session=[PROJECT], min_created_at="2026-12-20T00:00:00.000Z"))
    assert rows == FEEDBACK
    reqs = fake.paths("/api/v1/feedback")
    assert [r["query"]["offset"] for r in reqs] == [["0"], ["3"], ["6"]]  # 3, 3, then a short page of 2
    assert reqs[0]["query"]["session"] == [PROJECT] and reqs[0]["query"]["limit"] == ["3"]


def test_fetch_resolves_the_project_window_and_one_thread(fake):
    bundle = fetch(_api(fake.url), 1_766_188_800, 1_766_275_200, project="support-bot", thread=THREAD)
    (s,) = fake.paths("/api/v2/sessions")
    assert s["query"]["name"] == ["support-bot"]
    b = fake.paths("/api/v2/runs/query")[0]["body"]
    assert b["project_ids"] == [PROJECT] and b["trace_filter"] == f'thread_id:"{THREAD}"'
    assert (b["min_start_time"], b["max_start_time"]) == (
        "2025-12-20T00:00:00.000Z",
        "2025-12-21T00:00:00.000Z",
    )
    assert "trace_id" not in b  # unset filters are not sent
    fq = fake.paths("/api/v1/feedback")[0]["query"]
    assert fq["min_created_at"] == ["2025-12-20T00:00:00.000Z"] and "max_created_at" not in fq
    assert bundle["project"] == {"id": PROJECT, "name": "support-bot"} and bundle["api"] == "v2"
    # only feedback about what was read: its runs, its traces, its thread
    assert {f["id"][-1] for f in bundle["feedback"]} == {"1", "2", "3", "4", "5", "6"}
    with pytest.raises(LangSmithError, match="no project named 'nope'"):
        fetch(_api(fake.url), 1_766_188_800, project="nope")
    with pytest.raises(LangSmithError, match="at most 401 days"):
        fetch(_api(fake.url), 0, 500 * 86400, project=PROJECT)


def test_429_is_retried_after_retry_after_and_requests_are_paced():
    f = FakeLangSmith(throttle=2)
    try:
        waits, now = [], [0.0]

        def sleep(s):
            waits.append(round(s, 3))
            now[0] += s

        api = LangSmithAPI(f.url, KEY, per_minute=60, sleep=sleep, clock=lambda: now[0])
        assert len(list(api.feedback())) == len(FEEDBACK)
        assert api.requests == 3 and len(f.paths("/api/v1/feedback")) == 3
        # two 429s with Retry-After: 0 wait the backoff (1 s, then 2 s: never less than exponential),
        # which already covers the 1 s spacing of 60 requests a minute
        assert waits == [1.0, 2.0]
    finally:
        f.close()
    f = FakeLangSmith(throttle=2, retry_after=None)  # no Retry-After: exponential backoff
    try:
        waits = []
        assert len(list(_api(f.url, sleep=waits.append).feedback())) == len(FEEDBACK)
        assert waits == [1.0, 2.0]
    finally:
        f.close()


def test_errors_name_the_problem_never_the_key():
    f = FakeLangSmith(status=401)
    try:
        with pytest.raises(LangSmithError) as e:
            list(_api(f.url).runs({"project_ids": [PROJECT]}))
        assert (
            e.value.status == 401
            and "LANGSMITH_API_KEY" in str(e.value)
            and "invalid API key" in str(e.value)
        )
        assert KEY not in str(e.value) and KEY not in repr(_api(f.url))
    finally:
        f.close()
    with pytest.raises(LangSmithError, match="set LANGSMITH_API_KEY"):
        LangSmithAPI.from_env({})
    api = LangSmithAPI.from_env({"LANGCHAIN_API_KEY": KEY})  # the older name still works
    assert api.host == "https://api.smith.langchain.com" and KEY not in repr(api)
    api = LangSmithAPI.from_env(
        {"LANGSMITH_API_KEY": KEY, "LANGSMITH_ENDPOINT": "https://eu.api.smith.langchain.com/api/v1/"}
    )
    assert api.host == "https://eu.api.smith.langchain.com"  # the SDK's /api/v1 form, trimmed
    assert api_base("https://ls.example.com/api") == "https://ls.example.com"


def test_workspace_header_for_org_scoped_keys(fake):
    api = LangSmithAPI.from_env(
        {"LANGSMITH_API_KEY": KEY, "LANGSMITH_ENDPOINT": fake.url, "LANGSMITH_WORKSPACE_ID": "ws-1"},
        per_minute=0,
    )
    api.project_id("support-bot")
    h = {k.lower(): v for k, v in fake.requests[0]["headers"].items()}
    assert h["x-tenant-id"] == "ws-1" and h["x-api-key"] == KEY


def test_cli_import_langsmith_end_to_end(fake, tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("LANGSMITH_API_KEY", KEY)
    monkeypatch.setenv("LANGSMITH_ENDPOINT", fake.url)
    monkeypatch.setenv("LANGSMITH_PROJECT", "support-bot")
    out, raw = tmp_path / "traces.jsonl", tmp_path / "raw.json"
    args = ["import", "langsmith", "--out", str(out), "--since", "30d", "--feedback", "thumbs",
            "--rate", "0", "--save-raw", str(raw)]  # fmt: skip
    assert cli.main(args) == 0
    text = capsys.readouterr().out
    assert f"reading {fake.url} (v2 API), project support-bot" in text
    assert f"{len({r['id'] for r in RUNS})} runs from 5 traces" in text and "8 feedback" in text
    assert "imported 5 traces from langsmith API" in text
    assert "2 failed of 3 scored" in text  # T1 (thumbs 0) and T4 (crashed) fail; T2 passes; T3, T5 unscored
    stored = _by_id(TraceStore(out).load())
    assert stored[T2].meta["group"] == f"langsmith-thread:{THREAD}" and stored[T5].outcome["unavailable"]
    saved = raw.read_text()
    assert KEY not in text and KEY not in saved  # the key is never printed or saved
    fmt, again = import_file(raw, feedback="thumbs")  # the saved rows import again, offline, the same
    assert fmt == "langsmith" and {t.trace_id: t.to_dict() for t in again} == {
        k: v.to_dict() for k, v in stored.items()
    }
    assert cli.main(args) == 0 and "imported 0 traces" in capsys.readouterr().out  # already there
    assert cli.main([*args[:4], "--project", PROJECT, "--trace", T1, "--max-runs", "2", "--rate", "0"]) == 0
    b = fake.paths("/api/v2/runs/query")[-1]["body"]
    assert b["project_ids"] == [PROJECT] and b["trace_id"] == T1  # an id needs no lookup


def test_cli_import_langsmith_without_a_key_says_which(tmp_path, monkeypatch):
    for k in ("LANGSMITH_API_KEY", "LANGCHAIN_API_KEY"):
        monkeypatch.delenv(k, raising=False)
    with pytest.raises(SystemExit) as e:
        cli.main(["import", "langsmith", "--out", str(tmp_path / "t.jsonl")])
    assert "LANGSMITH_API_KEY" in str(e.value)


def test_cli_errors_never_print_the_key(tmp_path, monkeypatch, capsys):
    f = FakeLangSmith(status=401)
    try:
        monkeypatch.setenv("LANGSMITH_API_KEY", KEY)
        monkeypatch.setenv("LANGSMITH_ENDPOINT", f.url)
        with pytest.raises(SystemExit) as e:
            cli.main(
                [
                    "import",
                    "langsmith",
                    "--out",
                    str(tmp_path / "t.jsonl"),
                    "--rate",
                    "0",
                    "--project",
                    PROJECT,
                ]
            )
        assert "HTTP 401" in str(e.value) and KEY not in str(e.value) and KEY not in capsys.readouterr().out
    finally:
        f.close()


def test_show_marks_runs_that_did_not_finish_and_nests_by_parent():
    traces = _by_id(from_langsmith(RUNS + FEEDBACK, feedback="thumbs"))
    lines = traces[T1].summary().splitlines()
    spans = [ln for ln in lines if ln.lstrip().startswith("- ")]
    assert spans == [  # each run under its parent, siblings by start time
        "- retriever:kb -> {'documents': [{'page_content': 'refund policy'}]}",
        "- llm:ChatAnthropic -> {'generations': [{'text': 'call refund'}]}",
        "  - component:parse -> None",
        "  - tool:refund -> ERROR order 7 already refunded",
        "- tool:lookup -> CANCELLED",
    ]
    assert "verdict: NOT RUN (cancelled, did not finish)" in traces[T5].summary()
    assert (
        "verdict: UNSCORED" in _by_id(from_langsmith(RUNS + FEEDBACK))[T2].summary()
    )  # no --feedback: not FAIL
