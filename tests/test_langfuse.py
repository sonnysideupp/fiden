"""Langfuse v4: traces rebuilt from flat observation rows, scores attached, sessions as the grouping
unit, the cursor-paginated API client against a local fake server, and old v3 exports still read.

The fixtures in fixtures/langfuse are built from the documented shapes (ObservationV2, ScoreV3 and
ExperimentItem in https://cloud.langfuse.com/generated/api/openapi.yml); no real account is used."""

import base64
import json
import random
import threading
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from fiden import cli
from fiden.evals.cases import cases_from_traces, split
from fiden.groundtruth import Drafter
from fiden.tracing.codec import plain
from fiden.tracing.importers import detect, from_langfuse, import_file, read_json_records
from fiden.tracing.langfuse_api import OBSERVATION_FIELDS, LangfuseAPI, LangfuseError, fetch
from fiden.tracing.production import UserIds, apply_user_ids
from fiden.tracing.store import TraceStore

FIX = Path(__file__).parent / "fixtures" / "langfuse"
PUBLIC, SECRET = "pk-lf-test-public", "sk-lf-test-SECRET-do-not-print"


def _page(name):
    return json.loads((FIX / name).read_text())


OBS_PAGES = [_page(f"observations_page{i}.json") for i in (1, 2, 3)]
SCORE_PAGES = [_page("scores_page1.json"), _page("scores_page2.json")]
ITEMS = _page("experiment_items_page1.json")
ROWS = [r for p in OBS_PAGES for r in p["data"]]
SCORES = [s for p in SCORE_PAGES for s in p["data"]]


def _by_id(traces):
    return {t.trace_id: t for t in traces}


# -- reconstruction ------------------------------------------------------------------------------------
def test_flat_rows_rebuild_each_trace_tree():
    t = _by_id(from_langfuse(ROWS))["T1"]
    assert (t.name, plain(t.inputs), plain(t.output)) == (
        "support",
        {"question": "refund order 7"},
        "Refund issued.",
    )
    assert t.meta["langfuse_api"] == "v4" and t.meta["user"] == "u-7" and t.meta["tags"] == ["prod"]
    assert (t.meta["environment"], t.meta["release"]) == ("production", "2026.12.1")
    spans = {s.span_id: s for s in t.spans}
    assert "a1" not in spans  # the agent root is the run itself; its children become top-level
    assert {k: (s.kind, s.parent_id) for k, s in spans.items()} == {
        "g1": ("llm", None), "k1": ("tool", "g1"), "r1": ("retriever", None),
        "gr1": ("component", None), "e1": ("component", None),
    }  # fmt: skip
    assert (
        spans["gr1"].attrs["langfuse_type"] == "guardrail" and spans["e1"].attrs["langfuse_type"] == "event"
    )
    g = spans["g1"]
    assert g.model == "claude-x" and g.attrs["cost_usd"] == 0.0021 and g.attrs["ttft_s"] == 0.25
    assert plain(g.usage) == {"input_tokens": 120, "output_tokens": 30, "total_tokens": 150}
    assert g.attrs["prompt"] == {"name": "support/system", "version": 4}
    assert plain(g.inputs) == [{"role": "user", "content": "refund order 7"}]  # raw strings parsed
    assert round(g.duration_s, 3) == 0.9 and spans["e1"].duration_s == 0  # an event has no end
    assert (t.end - t.start, t.meta["cost_usd"]) == (4.0, 0.0021)
    assert [s.span_id for s in t.spans] == ["g1", "k1", "r1", "gr1", "e1"]  # by start time


def test_bare_model_call_root_and_trace_without_observations():
    traces = _by_id(from_langfuse(ROWS))
    t2 = traces["T2"]
    assert [s.span_id for s in t2.spans] == ["g2"] and t2.spans[0].kind == "llm" and t2.name == "support"
    assert plain(t2.spans[0].usage) == {"input_tokens": 200, "output_tokens": 12}
    t4 = traces["T4"]  # the API's t-<traceId> row: a trace with no observations of its own
    assert (t4.name, t4.spans, t4.error) == ("nightly-sync", [], None) and "session" not in t4.meta


def test_rows_in_any_order_with_duplicates_and_orphans():
    want = {t.trace_id: t.to_dict() for t in from_langfuse(ROWS)}
    rows = list(ROWS)
    for seed in range(5):
        random.Random(seed).shuffle(rows)
        assert {t.trace_id: t.to_dict() for t in from_langfuse(rows)} == want
    k1 = next(s for s in _by_id(from_langfuse(ROWS))["T1"].spans if s.span_id == "k1")
    assert k1.duration_s == 1.0  # the stale copy (endTime not yet written) lost to the newer one
    t3 = _by_id(from_langfuse(ROWS))["T3"]
    x3 = next(s for s in t3.spans if s.span_id == "x3")
    assert x3.parent_id is None and t3.meta["orphan_spans"] == 1  # its parent was never exported


def test_error_rows():
    traces = _by_id(from_langfuse(ROWS, feedback="thumbs"))
    t1 = traces["T1"]
    tool = next(s for s in t1.spans if s.span_id == "k1")
    assert tool.error == "order 7 already refunded" and t1.error is None  # a failed tool is not a crash
    assert next(s for s in t1.spans if s.span_id == "gr1").attrs["warning"] == "email address in output"
    assert t1.errored_spans() == [tool]
    t3 = traces["T3"]  # an ERROR-level root is the run crashing: it fails whatever the feedback
    assert t3.error == "RateLimitError: upstream 429"
    assert t3.passed is False and t3.outcome["detail"].startswith("crashed: RateLimitError")


# -- scores --------------------------------------------------------------------------------------------
def test_scores_attach_to_their_trace_most_specific_first():
    traces = _by_id(from_langfuse(ROWS + SCORES, feedback="thumbs"))
    t1, t2, t3 = traces["T1"], traces["T2"], traces["T3"]
    # T1's own thumbs (0, an annotation) beats its session's thumbs (1); booleans become 0/1
    assert t1.outcome["feedback"] == {"thumbs": 0.0, "user_feedback": 0.0}
    assert t1.passed is False and t1.outcome["detail"] == "thumbs = 0"
    assert t1.outcome["feedback_labels"] == {"topic": "refunds"}  # categorical, kept as text
    # T2 has no thumbs of its own: the session's applies. Of two observation scores the newest wins,
    # including one whose subject named only the observation (traceId is optional there).
    assert t2.outcome["feedback"] == {"thumbs": 1.0, "correctness": 0.9} and t2.passed is True
    assert t2.outcome["expected"] == "Order 8 was refunded on Dec 3."  # a reviewer's correction
    assert t3.outcome["feedback_labels"] == {"note": "asked twice"} and "feedback" not in t3.outcome
    assert "feedback" not in traces["T4"].outcome  # experiment-level scores belong to no trace
    no_feedback = _by_id(from_langfuse(ROWS + SCORES))["T2"]
    assert no_feedback.passed is None and no_feedback.outcome["feedback"]["thumbs"] == 1.0  # unscored


def test_observation_only_score_resolves_to_its_trace():
    only = [s for s in SCORES if s["id"] == "s5"]
    (t2,) = [t for t in from_langfuse(ROWS + only) if t.trace_id == "T2"]
    assert t2.outcome["feedback"] == {"correctness": 0.2}


def test_experiment_items_name_the_run_and_its_expected_output():
    t2 = _by_id(from_langfuse(ROWS + ITEMS["data"]))["T2"]
    assert t2.meta["experiment"] == {"id": "exp-1", "name": "prompt v5", "item": "item-8"}
    assert t2.outcome["expected"] == "Order 8 was refunded on Dec 3."


# -- sessions ------------------------------------------------------------------------------------------
def test_session_is_the_grouping_unit_for_splits_and_the_bootstrap():
    traces = from_langfuse(ROWS + SCORES, feedback="thumbs")
    by = _by_id(traces)
    assert by["T1"].meta["group"] == by["T2"].meta["group"] == "langfuse-session:sess-1"
    assert by["T3"].meta["group"] == "langfuse-session:sess-2"
    cases = {c.meta["source_trace"]: c for c in cases_from_traces(traces, only_failed=False)}
    assert cases["T1"].group == cases["T2"].group == "langfuse-session:sess-1"
    assert cases["T4"].group == cases["T4"].id  # no session: the trace is its own unit
    for salt in map(str, range(20)):  # whatever the salt, a session never straddles splits
        s = split(list(cases.values()), salt=salt, text=None)
        sides = {name for name in ("train", "val", "test") for c in s[name] if c.group.endswith("sess-1")}
        assert len(sides) == 1


def test_drafted_expectations_keep_the_session_group():
    t1 = _by_id(from_langfuse(ROWS))["T1"]

    class Echo:
        def complete(self, messages, **kw):
            return json.dumps({"expected": {"facts": ["refund"]}, "rationale": "r", "confidence": 0.9})

    e = Drafter(Echo()).draft(t1)
    assert e.group == "langfuse-session:sess-1"


# -- formats and files ---------------------------------------------------------------------------------
LEGACY_TRACE = {  # GET /api/public/traces/{id} before 2026-11-16: observations and scores nested
    "id": "F", "name": "support", "timestamp": "2026-12-01T10:00:00.000Z", "input": "refund 7",
    "output": "Done", "sessionId": "s9", "userId": "u1",
    "scores": [{"name": "correct", "value": 1, "dataType": "NUMERIC", "traceId": "F"}],
    "observations": [
        {"id": "g", "traceId": "F", "type": "GENERATION", "name": "chat", "model": "claude-x",
         "input": [{"role": "user"}], "output": "call refund", "parentObservationId": None,
         "usage": {"input": 9, "output": 3, "total": 12, "unit": "TOKENS"}, "calculatedTotalCost": 0.001,
         "startTime": "2026-12-01T10:00:00.100Z", "endTime": "2026-12-01T10:00:01Z"},
    ],
}  # fmt: skip
LEGACY_OBS = [  # observations exported separately (GET /api/public/observations, v1 pages)
    {"id": "k", "traceId": "F", "parentObservationId": "g", "type": "TOOL", "name": "refund", "input": {"o": 7},
     "level": "ERROR", "statusMessage": "already refunded",
     "startTime": "2026-12-01T10:00:01Z", "endTime": "2026-12-01T10:00:02Z"},
]  # fmt: skip


def test_old_v3_exports_still_import(tmp_path):
    (t,) = from_langfuse([LEGACY_TRACE], LEGACY_OBS, feedback="correct")
    gen, tool = t.spans
    assert (gen.kind, gen.model, tool.parent_id, tool.error) == (
        "llm",
        "claude-x",
        "g",
        "already refunded",
    )
    assert plain(gen.usage) == {"input_tokens": 9, "output_tokens": 3, "total_tokens": 12}
    assert gen.attrs["cost_usd"] == 0.001 and t.meta["langfuse_api"] == "v3"
    assert t.passed is True and t.meta["group"] == "langfuse-session:s9" and t.meta["user"] == "u1"
    (tmp_path / "traces.json").write_text(json.dumps({"data": [LEGACY_TRACE], "meta": {"page": 1}}))
    (tmp_path / "obs.jsonl").write_text("\n".join(json.dumps(o) for o in LEGACY_OBS))
    fmt, (again,) = import_file(tmp_path / "traces.json", observations=tmp_path / "obs.jsonl")
    assert fmt == "langfuse" and [s.span_id for s in again.spans] == ["g", "k"]


def test_formats_are_detected_from_any_langfuse_file(tmp_path):
    files = {
        "pages.jsonl": "\n".join(json.dumps(p) for p in OBS_PAGES + SCORE_PAGES),  # API pages as read
        "rows.jsonl": "\n".join(json.dumps(r) for r in ROWS + SCORES),  # one row per line
        "rows.json": json.dumps(ROWS + SCORES),
        "bundle.json": json.dumps({"source": "langfuse", "observations": ROWS, "scores": SCORES}),
    }
    want = None
    for name, text in files.items():
        (tmp_path / name).write_text(text)
        assert detect(read_json_records(tmp_path / name)) == "langfuse", name
        fmt, traces = import_file(tmp_path / name, feedback="thumbs")
        got = {t.trace_id: t.to_dict() for t in traces}
        assert len(got) == 4 and (want is None or got == want), name
        want = got
    assert detect([SCORES[0]]) == "langfuse" and detect([{"scores": SCORES}]) == "langfuse"


# -- the API client ------------------------------------------------------------------------------------
class FakeLangfuse:
    """A local stand-in for Langfuse Cloud serving the fixture pages by cursor, recording requests."""

    def __init__(self, throttle: int = 0, status: int | None = None):
        self.requests: list[dict] = []
        self.throttle, self.status = throttle, status
        routes = {
            "/api/public/v2/observations": OBS_PAGES,
            "/api/public/v3/scores": SCORE_PAGES,
            "/api/public/experiment-items": [ITEMS],
        }
        fake = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def do_GET(self):
                url = urllib.parse.urlsplit(self.path)
                q = urllib.parse.parse_qs(url.query)
                fake.requests.append({"path": url.path, "query": q, "headers": dict(self.headers)})
                if fake.status:
                    return self._send(fake.status, {"message": "Invalid credentials"})
                if fake.throttle:
                    fake.throttle -= 1
                    return self._send(429, {"message": "Rate limit exceeded"}, {"Retry-After": "0"})
                pages = routes.get(url.path)
                if pages is None:
                    return self._send(404, {"message": "not found"})
                cursors = [None] + [p["meta"].get("cursor") for p in pages]
                cursor = (q.get("cursor") or [None])[0]
                self._send(200, pages[cursors.index(cursor)])

            def _send(self, code, body, headers=None):
                data = json.dumps(body).encode()
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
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
    f = FakeLangfuse()
    yield f
    f.close()


def _api(url, **kw):
    kw.setdefault("per_minute", 0)
    kw.setdefault("sleep", lambda s: None)
    return LangfuseAPI(url, PUBLIC, SECRET, **kw)


def test_cursor_pages_are_followed_to_the_end(fake):
    api = _api(fake.url)
    rows = list(api.observations(fromStartTime="2026-12-20T00:00:00.000Z"))
    assert len(rows) == len(ROWS)  # through the empty page that still had a cursor
    reqs = fake.paths("/api/public/v2/observations")
    assert [r["query"].get("cursor", [None])[0] for r in reqs] == [None, "Y3Vyc29yLTE=", "Y3Vyc29yLTI="]
    q = reqs[0]["query"]
    assert q["fields"] == [OBSERVATION_FIELDS] and q["limit"] == ["1000"]
    assert all(r["query"]["fromStartTime"] == ["2026-12-20T00:00:00.000Z"] for r in reqs)  # same filters
    auth = reqs[0]["headers"]["Authorization"]
    assert auth == "Basic " + base64.b64encode(f"{PUBLIC}:{SECRET}".encode()).decode()
    assert len(list(api.scores())) == len(SCORES)
    sq = fake.paths("/api/public/v3/scores")[0]["query"]
    assert sq["fields"] == ["subject,details"] and sq["limit"] == ["100"]
    assert len(list(_api(fake.url).observations(max_rows=3))) == 3
    assert len(fake.paths("/api/public/v2/observations")) == 4  # max_rows stopped after one more page


def test_repeated_list_params_and_one_trace_filters(fake):
    bundle = fetch(
        _api(fake.url), 1_766_188_800, 1_766_275_200, trace="T1", environment=["production", "dev"]
    )
    oq = fake.paths("/api/public/v2/observations")[0]["query"]
    assert oq["environment"] == ["production", "dev"] and oq["traceId"] == ["T1"]
    assert (oq["fromStartTime"], oq["toStartTime"]) == (
        ["2025-12-20T00:00:00.000Z"],
        ["2025-12-21T00:00:00.000Z"],
    )
    sq = fake.paths("/api/public/v3/scores")[0]["query"]
    assert sq["traceId"] == ["T1"] and sq["environment"] == ["production,dev"] and "toTimestamp" not in sq
    assert "sessionId" not in sq  # traceId and sessionId are mutually exclusive on /v3/scores
    assert (
        bundle["api"] == "v4" and len(bundle["observations"]) == len(ROWS) and "experimentItems" not in bundle
    )


def test_429_is_retried_after_retry_after_and_requests_are_paced():
    f = FakeLangfuse(throttle=2)
    try:
        waits, now = [], [0.0]

        def sleep(s):
            waits.append(round(s, 3))
            now[0] += s

        api = LangfuseAPI(f.url, PUBLIC, SECRET, per_minute=30, sleep=sleep, clock=lambda: now[0])
        assert len(list(api.scores())) == len(SCORES)
        assert api.requests == 4 and [r["path"] for r in f.requests].count("/api/public/v3/scores") == 4
        # two 429s with Retry-After: 0 wait the backoff (1 s, then 2 s: never less than exponential),
        # which the 2 s spacing of 30 requests a minute tops up to 2 s each
        assert waits == [1.0, 1.0, 2.0, 2.0]
    finally:
        f.close()


def test_errors_name_the_problem_never_the_keys():
    f = FakeLangfuse(status=401)
    try:
        with pytest.raises(LangfuseError) as e:
            list(_api(f.url).observations())
        assert e.value.status == 401 and "LANGFUSE_SECRET_KEY" in str(e.value)
        assert SECRET not in str(e.value) and PUBLIC not in str(e.value)
        assert SECRET not in repr(_api(f.url))
    finally:
        f.close()
    with pytest.raises(LangfuseError, match="LANGFUSE_PUBLIC_KEY and LANGFUSE_SECRET_KEY"):
        LangfuseAPI.from_env({})
    api = LangfuseAPI.from_env({"LANGFUSE_PUBLIC_KEY": PUBLIC, "LANGFUSE_SECRET_KEY": SECRET})
    assert api.host == "https://cloud.langfuse.com"


def test_cli_import_langfuse_end_to_end(fake, tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("LANGFUSE_PUBLIC_KEY", PUBLIC)
    monkeypatch.setenv("LANGFUSE_SECRET_KEY", SECRET)
    monkeypatch.setenv("LANGFUSE_HOST", fake.url)
    out, raw = tmp_path / "traces.jsonl", tmp_path / "raw.json"
    args = ["import", "langfuse", "--out", str(out), "--since", "30d", "--feedback", "thumbs",
            "--rate", "0", "--experiments", "--save-raw", str(raw)]  # fmt: skip
    assert cli.main(args) == 0
    text = capsys.readouterr().out
    assert (
        f"reading {fake.url} (v4 API)" in text
        and f"{len({r['id'] for r in ROWS})} observations from 4 traces" in text
    )
    assert "imported 4 traces from langfuse API" in text and "1 experiment item\n" in text
    assert "2 failed of 3 scored" in text  # T1 (thumbs 0) and T3 (crashed) fail; T2 passes; T4 unscored
    assert SECRET not in text and PUBLIC not in text
    stored = _by_id(TraceStore(out).load())
    assert stored["T2"].meta["experiment"]["id"] == "exp-1" and stored["T1"].meta["session"] == "sess-1"
    # the saved rows import again, offline, to the same traces
    fmt, again = import_file(raw, feedback="thumbs")
    apply_user_ids(again, UserIds())  # as `fiden import` stores them: user ids hashed
    assert fmt == "langfuse" and {t.trace_id: t.to_dict() for t in again} == {
        k: v.to_dict() for k, v in stored.items()
    }
    assert cli.main(args) == 0 and "imported 0 traces" in capsys.readouterr().out  # already there


def test_cli_import_langfuse_without_keys_says_which(tmp_path, monkeypatch):
    monkeypatch.delenv("LANGFUSE_PUBLIC_KEY", raising=False)
    monkeypatch.setenv("LANGFUSE_SECRET_KEY", SECRET)
    with pytest.raises(SystemExit) as e:
        cli.main(["import", "langfuse", "--out", str(tmp_path / "t.jsonl")])
    assert "LANGFUSE_PUBLIC_KEY" in str(e.value) and SECRET not in str(e.value)
