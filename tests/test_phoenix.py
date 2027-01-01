"""Phoenix: spans, annotations, datasets and experiments read over Phoenix's REST API from a local
fake server (cursor pages, time range, id batches, 429, auth and redaction), and the same records
imported offline.

The fixtures in fixtures/phoenix follow the documented shapes (Span, SpanAnnotation,
TraceAnnotation, SessionAnnotation, Dataset, DatasetExample and Experiment in schemas/openapi.json
of https://github.com/Arize-ai/phoenix, and the rows of GET /v1/experiments/{id}/json in
src/phoenix/server/api/routers/v1/experiments.py). spans.json holds the traces of
fixtures/openinference as Phoenix stores them. No real Phoenix or account is used."""

import base64
import json
import threading
import urllib.parse
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from fiden import cli
from fiden.tracing import phoenix_api
from fiden.tracing.codec import plain
from fiden.tracing.importers import detect, from_otlp, from_phoenix, import_file, read_json_records
from fiden.tracing.phoenix_api import PhoenixAPI, PhoenixError, fetch, project_from_env
from fiden.tracing.production import UserIds, apply_user_ids
from fiden.tracing.store import TraceStore

FIX = Path(__file__).parent / "fixtures" / "phoenix"
SPANS = json.loads((FIX / "spans.json").read_text())
NOTES = json.loads((FIX / "annotations.json").read_text())
DATA = json.loads((FIX / "datasets.json").read_text())
KEY = "phx-test-SECRET-do-not-print"
SINCE, UNTIL = 1_766_188_800, 1_766_275_200  # 2025-12-20 and 2025-12-21, 00:00 UTC


def _ts(text):
    return datetime.fromisoformat(text.replace("Z", "+00:00")).timestamp()


class FakePhoenix:
    """A local stand-in for a Phoenix server: the REST routes fiden reads, with server-side filters
    and cursor paging, recording every request. `legacy` behaves like Phoenix v13.0, whose span list
    knew only the time bounds and ignored other filters."""

    def __init__(self, key=None, throttle=0, legacy=False):
        self.key, self.throttle, self.legacy = key, throttle, legacy
        self.requests: list[dict] = []
        self.projects = {"default": SPANS, DATA["experiments"][0]["project_name"]: DATA["experiment_spans"]}
        fake = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def do_GET(self):
                url = urllib.parse.urlsplit(self.path)
                q = urllib.parse.parse_qs(url.query)
                path = urllib.parse.unquote(url.path)
                fake.requests.append({"path": path, "query": q, "headers": dict(self.headers)})
                if fake.key and self.headers.get("Authorization") != f"Bearer {fake.key}":
                    # echo what arrived, as a careless proxy might: fiden must mask it
                    return self._text(401, f"Invalid token: {self.headers.get('Authorization')}")
                if fake.throttle:
                    fake.throttle -= 1
                    return self._text(429, "Too many requests.", {"Retry-After": "0"})
                try:
                    code, body = fake.route(path, q)
                except LookupError as exc:
                    return self._text(404, str(exc))
                except ValueError as exc:
                    return self._text(422, str(exc))
                self._json(code, body)

            def _json(self, code, body):
                self._send(code, json.dumps(body).encode(), "application/json")

            def _text(self, code, text, headers=None):
                self._send(code, text.encode(), "text/plain", headers)

            def _send(self, code, data, ctype, headers=None):
                self.send_response(code)
                self.send_header("Content-Type", ctype)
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

    def paths(self, suffix):
        return [r for r in self.requests if r["path"].endswith(suffix)]

    @staticmethod
    def _page(rows, q, default):
        limit = int((q.get("limit") or [default])[0])
        start = int(base64.b64decode(q["cursor"][0]).decode()) if q.get("cursor") else 0
        end = start + limit
        nxt = base64.b64encode(str(end).encode()).decode() if end < len(rows) else None
        return 200, {"data": rows[start:end], "next_cursor": nxt}

    def route(self, path, q):
        parts = path.strip("/").split("/")
        if parts[:2] == ["v1", "projects"] and len(parts) == 4:
            project, what = parts[2], parts[3]
            if project not in self.projects:
                raise LookupError(f"Project with identifier {project} not found")
            spans = self.projects[project]
            if what == "spans":
                return self._page(self._spans(spans, q), q, 100)
            scope = what.removesuffix("_annotations")
            ids = set(q.get(f"{scope}_ids") or [])
            if not ids:
                raise ValueError(f"At least one of {scope}_ids or identifier must be supplied")
            if len(ids) > 1000:
                raise ValueError("Too many ids")
            rows = [a for a in NOTES[what] if a[f"{scope}_id"] in ids]
            if scope == "span" and not ids & {s["context"]["span_id"] for s in spans}:
                raise LookupError("None of the supplied span_ids exist in this project")
            return self._page(rows, q, 10)
        if path == "/v1/datasets":
            names = q.get("name")
            return self._page([DATA["dataset"]] if not names or names[0] == "refunds" else [], q, 10)
        ds = DATA["dataset"]["id"]
        if path == f"/v1/datasets/{ds}/examples":
            return 200, DATA["examples"]
        if path == f"/v1/datasets/{ds}/experiments":
            return self._page(DATA["experiments"], q, 50)
        if path == f"/v1/experiments/{DATA['experiments'][0]['id']}/json":
            return 200, DATA["runs"]
        raise LookupError("Not Found")

    def _spans(self, spans, q):
        rows = list(spans)
        if q.get("start_time"):
            rows = [s for s in rows if _ts(s["start_time"]) >= _ts(q["start_time"][0])]
        if q.get("end_time"):
            rows = [s for s in rows if _ts(s["start_time"]) < _ts(q["end_time"][0])]
        if not self.legacy:
            if q.get("trace_id"):
                rows = [s for s in rows if s["context"]["trace_id"] in q["trace_id"]]
            for f in q.get("attribute") or []:
                key, _, value = f.partition(":")
                rows = [s for s in rows if s["attributes"].get(key) == json.loads(value)]
        return list(reversed(rows))  # newest first, like the default sort


@pytest.fixture
def fake():
    f = FakePhoenix(key=KEY)
    yield f
    f.close()


def _api(url, **kw):
    kw.setdefault("per_minute", 0)
    kw.setdefault("sleep", lambda s: None)
    return PhoenixAPI(url, kw.pop("key", KEY), **kw)


def _by_id(traces):
    return {t.trace_id: t for t in traces}


def _bundle(**kw):
    return {"source": "phoenix", "spans": SPANS, **NOTES, **kw}


DATASET_ENTRY = {
    "dataset": DATA["dataset"],
    "examples": DATA["examples"]["data"]["examples"],
    "experiments": [{"experiment": DATA["experiments"][0], "runs": DATA["runs"]}],
    "spans": DATA["experiment_spans"],
}


# -- the records --------------------------------------------------------------------------------------
def test_phoenix_spans_import_like_the_same_spans_over_otlp():
    otlp = {
        t.trace_id: t
        for t in from_otlp(read_json_records(FIX.parent / "openinference" / "otlp_export.jsonl"))
    }
    phoenix = _by_id(from_phoenix([{"source": "phoenix", "spans": SPANS}]))
    assert set(phoenix) == {"T1", "T2", "T4", "T5"}  # T3, a post-hoc carrier, is not in Phoenix's spans
    for tid, t in phoenix.items():
        for s in otlp[
            tid
        ].spans:  # Phoenix reports a span without a kind as UNKNOWN: it cannot keep the difference
            if s.attrs.get("openinference.span.kind") == "UNKNOWN":
                del s.attrs["openinference.span.kind"]
        want = otlp[tid].to_dict()
        got = t.to_dict()
        assert got["spans"] == want["spans"] and got.get("blobs") == want.get("blobs"), tid
        prod = want["meta"].pop("production", {})
        prod.pop("service", None)  # a resource attribute, which Phoenix's rows lack
        if prod:
            want["meta"]["production"] = prod
        assert {k: v for k, v in got["meta"].items() if k not in ("source", "annotators")} == {
            k: v for k, v in want["meta"].items() if k not in ("source", "service", "annotators")
        }
        assert t.meta["source"] == "phoenix"


def test_annotations_are_feedback_most_specific_first():
    traces = _by_id(from_phoenix([_bundle()], feedback="thumbs"))
    t1, t2 = traces["T1"], traces["T2"]
    # T1: a reviewer's thumbs-down on its root span beats the session's newest thumbs-up; the API's
    # hallucination annotation on the model call, newer than the inline evaluation, replaces it
    assert t1.outcome["feedback"] == {"thumbs": 0.0, "hallucination": 1.0, "correct": 0.0}
    assert t1.outcome["feedback_labels"] == {
        "thumbs": "down",
        "hallucination": "hallucinated",
        "correct": "incorrect",
    }
    assert t1.passed is False and t1.meta["annotators"]["thumbs"] == "HUMAN"
    # T2: no thumbs of its own, so the session's; of the session's two, the newest
    assert t2.outcome["feedback"] == {"thumbs": 1.0} and t2.passed is True
    assert t2.outcome["feedback_labels"] == {"thumbs": "up", "topic": "refunds"}  # a label-only result
    assert "note" not in t1.outcome["feedback"] and "note" not in t1.outcome.get("feedback_labels", {})
    assert traces["T5"].passed is None  # no feedback: unscored


def test_datasets_and_experiments():
    traces = _by_id(from_phoenix([_bundle(datasets=[DATASET_ENTRY])], feedback="correctness"))
    t1 = traces["T1"]  # the example was curated from T1's root span
    assert t1.meta["dataset"] == {
        "id": "RGF0YXNldDox",
        "name": "refunds",
        "example": "RGF0YXNldEV4YW1wbGU6MQ==",
    }
    assert t1.outcome["expected"] == {"answer": "Order 7 was already refunded."}
    e1 = traces["E1"]  # a run whose spans were read from the experiment's project
    assert e1.meta["experiment"] == {"id": "RXhwZXJpbWVudDox", "name": "prompt v5", "dataset": "refunds",
                                     "example": "RGF0YXNldEV4YW1wbGU6MQ==", "repetition": 1}  # fmt: skip
    assert e1.outcome["expected"] == {"answer": "Order 7 was already refunded."}
    assert e1.passed is True and e1.outcome["feedback_labels"] == {"correctness": "correct"}
    assert [s.model for s in e1.spans] == ["claude-y"]
    (failed,) = [
        t for t in traces.values() if t.trace_id.startswith("phoenix-run:")
    ]  # no trace: the run is one
    assert failed.error == "TimeoutError: model did not answer" and failed.passed is False
    assert failed.meta["experiment"]["repetition"] == 2 and plain(failed.inputs) == {
        "question": "refund order 7"
    }


def test_files_of_phoenix_records_are_detected(tmp_path):
    pages = [{"data": SPANS[:7], "next_cursor": "Yw=="}, {"data": SPANS[7:], "next_cursor": None},
             {"data": NOTES["trace_annotations"], "next_cursor": None}]  # fmt: skip
    files = {
        "pages.jsonl": "\n".join(json.dumps(p) for p in pages),
        "rows.jsonl": "\n".join(json.dumps(r) for r in SPANS + NOTES["trace_annotations"]),
        "bundle.json": json.dumps(
            {"source": "phoenix", "spans": SPANS, "trace_annotations": NOTES["trace_annotations"]}
        ),
    }
    want = None
    for name, text in files.items():
        (tmp_path / name).write_text(text)
        assert detect(read_json_records(tmp_path / name)) == "phoenix", name
        fmt, traces = import_file(tmp_path / name)
        got = {t.trace_id: t.to_dict() for t in traces}
        assert fmt == "phoenix" and len(got) == 4 and (want is None or got == want), name
        want = got
    langfuse_page = {"data": [{"id": "o", "traceId": "T", "startTime": "2026-12-01T00:00:00Z"}], "meta": {}}
    assert detect([langfuse_page]) == "langfuse"  # Langfuse pages look alike but have no next_cursor


# -- the API client -----------------------------------------------------------------------------------
def test_cursor_pages_and_the_time_range(fake):
    api = _api(fake.url)
    rows = list(
        api.spans(
            "default", limit=4, start_time="2025-12-20T00:00:00.000Z", end_time="2025-12-20T10:02:00.000Z"
        )
    )
    assert len(rows) == 14  # T1 and T2 (T4 and T5 started later)
    reqs = fake.paths("/spans")
    assert len(reqs) == 4 and [r["query"].get("cursor") for r in reqs][0] is None
    assert all(
        r["query"]["start_time"] == ["2025-12-20T00:00:00.000Z"] for r in reqs
    )  # same filters each page
    assert reqs[0]["path"] == "/v1/projects/default/spans" and reqs[0]["query"]["limit"] == ["4"]
    assert reqs[0]["headers"]["Authorization"] == f"Bearer {KEY}"
    assert len(list(_api(fake.url).spans("default", max_rows=3, limit=2))) == 3


def test_annotation_ids_go_in_batches_that_fit_a_url(fake, monkeypatch):
    monkeypatch.setattr(phoenix_api, "URL_BUDGET", 60)  # about five span ids a request
    api = _api(fake.url)
    span_ids = [s["context"]["span_id"] for s in SPANS]
    rows = list(api.annotations("default", "span", span_ids))
    assert sorted(r["id"] for r in rows) == sorted(a["id"] for a in NOTES["span_annotations"])
    reqs = fake.paths("/span_annotations")
    assert len(reqs) > 1 and all(sum(len(i) + 10 for i in r["query"]["span_ids"]) <= 60 for r in reqs)
    assert sorted(i for r in reqs for i in r["query"]["span_ids"]) == sorted(span_ids)
    assert reqs[0]["query"]["limit"] == [str(phoenix_api.ANNOTATION_PAGE)]
    assert list(api.annotations("default", "span", ["deleted-by-retention"])) == []  # a 404 batch: skipped
    with pytest.raises(PhoenixError):  # but a missing project for spans is an error
        list(api.spans("deleted"))


def test_fetch_everything_then_import(fake):
    progress = []
    bundle = fetch(_api(fake.url), "default", SINCE, UNTIL, dataset="refunds", experiments=True,
                   progress=progress.append)  # fmt: skip
    assert progress[0] == f"{len(SPANS)} spans from 4 traces"
    assert progress[1] == "annotations: 3 span, 2 trace, 2 session"
    assert progress[2] == "dataset refunds: 1 example, 1 experiment, 2 runs (2 spans)"
    assert bundle["project"] == "default" and bundle["window"] == {
        "start_time": "2025-12-20T00:00:00.000Z",
        "end_time": "2025-12-21T00:00:00.000Z",
    }
    session_q = fake.paths("/session_annotations")[0]["query"]
    assert session_q["session_ids"] == ["conv-9", "sess-1"]  # session.id, or the GenAI conversation id
    run_q = fake.paths("/v1/projects/Experiment-a1b2/spans")[0]["query"]
    assert run_q["trace_id"] == ["E1"]  # a run's spans, from the experiment's own project
    offline = _by_id(from_phoenix([_bundle(datasets=[DATASET_ENTRY])], feedback="thumbs"))
    online = _by_id(from_phoenix([bundle], feedback="thumbs"))
    assert {k: v.to_dict() for k, v in online.items()} == {k: v.to_dict() for k, v in offline.items()}


@pytest.mark.parametrize("legacy", [False, True])
def test_one_trace_or_one_session(legacy):
    f = FakePhoenix(key=KEY, legacy=legacy)
    try:
        api = _api(f.url)
        one = fetch(api, "default", SINCE, UNTIL, trace="T2", annotations=False)
        assert {s["context"]["trace_id"] for s in one["spans"]} == {"T2"}
        assert f.paths("/spans")[0]["query"]["trace_id"] == ["T2"]
        session = fetch(api, "default", SINCE, UNTIL, session="sess-1", annotations=False)
        assert {s["context"]["trace_id"] for s in session["spans"]} == {"T1", "T2"}
        assert len(session["spans"]) == 14  # every span of the session's traces
        assert f.paths("/spans")[1]["query"]["attribute"] == ['session.id:"sess-1"']
    finally:
        f.close()


def test_429_waits_for_retry_after_and_requests_are_paced():
    f = FakePhoenix(throttle=2)
    try:
        waits, now = [], [0.0]

        def sleep(s):
            waits.append(round(s, 3))
            now[0] += s

        api = PhoenixAPI(f.url, per_minute=60, sleep=sleep, clock=lambda: now[0])
        assert len(list(api.spans("default", limit=11))) == len(SPANS)  # two pages
        assert api.requests == 4 and len(f.paths("/spans")) == 4
        # two 429s with Retry-After: 0 wait the backoff (1 s, then 2 s: never less than exponential),
        # which already covers the 1 s spacing of 60 requests a minute
        assert waits == [1.0, 2.0, 1.0]
    finally:
        f.close()


def test_errors_say_what_to_do_and_never_show_the_key(fake):
    with pytest.raises(PhoenixError) as e:
        list(_api(fake.url, key="wrong-SECRET-key").spans("default"))
    msg = str(e.value)
    assert e.value.status == 401 and "check PHOENIX_API_KEY" in msg
    assert "wrong-SECRET-key" not in msg and "Bearer ***" in msg  # the echoed header, masked
    with pytest.raises(PhoenixError, match="auth enabled: set PHOENIX_API_KEY"):
        list(_api(fake.url, key=None).spans("default"))
    with pytest.raises(PhoenixError) as e:
        list(_api(fake.url).spans("nope"))
    assert e.value.status == 404 and "Project with identifier nope not found" in str(e.value)
    with pytest.raises(PhoenixError, match="no dataset named 'missing'"):
        _api(fake.url).dataset("missing")
    assert KEY not in repr(_api(fake.url))


def test_configuration_comes_from_the_environment():
    def url(env):
        return PhoenixAPI.from_env(env).host

    assert url({}) == "http://localhost:6006"
    assert url({"PHOENIX_BASE_URL": "https://phx.internal"}) == "https://phx.internal"
    collector = {"PHOENIX_COLLECTOR_ENDPOINT": "https://app.phoenix.arize.com/s/team/v1/traces"}
    assert url({**collector, "PHOENIX_BASE_URL": "https://other"}) == "https://app.phoenix.arize.com/s/team"
    assert url({**collector, "PHOENIX_ENDPOINT": "https://canonical/"}) == "https://canonical"
    api = PhoenixAPI.from_env({"PHOENIX_API_KEY": KEY})
    assert api.authenticated and KEY not in repr(api)
    assert not PhoenixAPI.from_env({"PHOENIX_API_KEY": "  "}).authenticated
    with pytest.raises(PhoenixError, match="PHOENIX_BASE_URL must be a URL"):
        PhoenixAPI.from_env({"PHOENIX_BASE_URL": "phoenix:6006"})
    assert project_from_env({}) == "default"
    assert project_from_env({"PHOENIX_PROJECT_NAME": "b"}) == "b"
    assert project_from_env({"PHOENIX_PROJECT": "a", "PHOENIX_PROJECT_NAME": "b"}) == "a"


def test_cli_import_phoenix_end_to_end(fake, tmp_path, monkeypatch, capsys):
    for k in ("PHOENIX_ENDPOINT", "PHOENIX_BASE_URL", "PHOENIX_PROJECT", "PHOENIX_PROJECT_NAME"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("PHOENIX_COLLECTOR_ENDPOINT", fake.url + "/v1/traces")
    monkeypatch.setenv("PHOENIX_API_KEY", KEY)
    out, raw = tmp_path / "traces.jsonl", tmp_path / "raw.json"
    args = ["import", "phoenix", "--out", str(out), "--since", "2025-12-20", "--until", "2025-12-21",
            "--feedback", "thumbs", "--rate", "0", "--dataset", "refunds", "--experiments",
            "--save-raw", str(raw)]  # fmt: skip
    assert cli.main(args) == 0
    text = capsys.readouterr().out
    assert f"reading {fake.url} (project default)" in text and f"{len(SPANS)} spans from 4 traces" in text
    assert "imported 6 traces from phoenix API" in text  # 4 traces, a run's trace, a failed run
    assert "2 failed of 3 scored" in text  # T1 (thumbs 0) and the failed run fail; T2 passes
    assert KEY not in text and KEY not in raw.read_text()
    stored = _by_id(TraceStore(out).load())
    assert (
        stored["T1"].meta["group"] == "session:sess-1"
        and stored["E1"].meta["experiment"]["name"] == "prompt v5"
    )
    fmt, again = import_file(raw, feedback="thumbs")  # the saved rows import again, offline
    apply_user_ids(again, UserIds())  # as fiden import stores them: user ids hashed
    assert fmt == "phoenix" and {t.trace_id: t.to_dict() for t in again} == {
        k: v.to_dict() for k, v in stored.items()
    }
    assert cli.main(args) == 0 and "imported 0 traces" in capsys.readouterr().out  # already there


def test_cli_import_phoenix_explains_its_mistakes(fake, tmp_path, monkeypatch):
    monkeypatch.setenv("PHOENIX_ENDPOINT", fake.url)
    monkeypatch.setenv("PHOENIX_API_KEY", "not-the-key-SECRET")
    with pytest.raises(SystemExit) as e:
        cli.main(["import", "phoenix", "--out", str(tmp_path / "t.jsonl"), "--rate", "0"])
    assert "HTTP 401" in str(e.value) and "not-the-key-SECRET" not in str(e.value)
    with pytest.raises(SystemExit, match="--experiments reads a dataset's experiments: add --dataset"):
        cli.main(["import", "phoenix", "--out", str(tmp_path / "t.jsonl"), "--experiments"])
