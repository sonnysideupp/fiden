"""Raindrop in and out: events, spans and exports as traces (`fiden.tracing.sources.raindrop`), the
Query API read (`fiden import raindrop`) and signals written back (`fiden push raindrop`). Offline:
a local fake server stands in for Raindrop; fixtures follow the Query API's OpenAPI document and the
export schema in Raindrop's docs. Keys are built at run time."""

from __future__ import annotations

import json
import secrets
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import pytest

from fiden.cli import main
from fiden.judge import Label, LabelStore
from fiden.sinks.base import Score
from fiden.sinks.raindrop import RaindropSink, signals_of
from fiden.tracing import atif
from fiden.tracing.codec import plain
from fiden.tracing.production import hash_user, production
from fiden.tracing.raindrop_api import RaindropError, RaindropIngestAPI, RaindropQueryAPI
from fiden.tracing.sources import detect, import_file, read_json_records
from fiden.tracing.sources.raindrop import from_raindrop
from fiden.tracing.store import TraceStore

FIX = Path(__file__).parent / "fixtures" / "raindrop"


def page(name: str) -> dict:
    return json.loads((FIX / name).read_text())


def bundle() -> dict:
    return {"source": "raindrop", "events": page("events_page.json")["data"],
            "spans": {"ev-1": page("traces_ev1.json")["data"]}, "signals": page("signals.json")["data"]}  # fmt: skip


def test_an_event_with_its_trace():
    t, t2 = from_raindrop([bundle()], feedback="thumbs_down")
    assert (t.trace_id, t.name, t.inputs, t.output) == ("ev-1", "chat_message", "Where is my order 7?",
                                                        "It shipped yesterday.")  # fmt: skip
    root, llm, tool = t.spans
    assert (root.kind, llm.kind, tool.kind) == ("component", "llm", "tool")
    assert llm.parent_id == "s-root" and plain(llm.usage) == {"input_tokens": 812, "output_tokens": 14}
    assert llm.model == "gpt-5" and plain(llm.attrs["tools"])[0]["name"] == "lookup_order"
    assert plain(tool.inputs) == {"order": 7} and plain(tool.output) == {"status": "shipped"}
    assert t.meta["raindrop"]["trace_id"] == "4bf92f3577b34da6a3ce929d0e0e4736"
    # a NEGATIVE signal is feedback 0: --feedback thumbs_down fails it; fiden's own signals are not read back
    assert t.outcome["feedback"] == {"thumbs_down": 0.0} and t.passed is False
    p = production(t)
    assert (p.session, p.commit, p.branch, p.environment, p.flags) == (
        "convo-7",
        "4b825dc642cb6eb9a060e54bf8d69288fbee4904",
        "main",
        "production",
        {"new_ranker": "on"},
    )
    assert t.meta["user"] == "user-42"  # raw until `fiden import` applies [privacy] user_ids
    assert t.meta["group"] == "raindrop-convo:convo-7" and t.meta["raindrop"]["properties"] == {"plan": "pro"}
    # without its trace: the event is one model call with its tool calls, a failed one an error
    llm2, cancel = t2.spans
    assert (llm2.kind, cancel.name, cancel.error, plain(cancel.output)) == ("llm", "cancel_order", "error",
                                                                           "order already shipped")  # fmt: skip
    assert t2.passed is None and "session" not in t2.meta


def test_pages_and_exports_are_detected_and_read(tmp_path):
    assert detect([page("events_page.json")]) == "raindrop"
    assert detect([bundle()]) == "raindrop"
    events = read_json_records(FIX / "export_events.jsonl")
    assert detect(events) == "raindrop"
    fmt, (t,) = import_file(FIX / "export_events.jsonl", observations=FIX / "export_spans.jsonl")
    assert fmt == "raindrop" and t.trace_id == "ev-9" and t.inputs == "Summarize my account"
    (s,) = t.spans
    assert (s.kind, s.model, round(s.end - s.start, 3)) == ("llm", "claude-sonnet-4-5", 1.5)  # microseconds
    assert production(t).environment == "staging" and t.outcome["feedback"] == {"thumbs_up": 1.0}
    assert "x@example.com" not in json.dumps(t.to_dict())  # user traits are not read
    mixed = tmp_path / "mixed.jsonl"
    mixed.write_text((FIX / "export_events.jsonl").read_text() + (FIX / "export_spans.jsonl").read_text())
    assert [len(t.spans) for t in import_file(mixed)[1]] == [1]


def test_span_rows_without_their_event_say_how_to_read_them():
    with pytest.raises(Exception, match="fiden import raindrop"):
        from_raindrop([page("traces_ev1.json")])


def test_a_raindrop_atif_download_writes_back_to_its_events():
    doc = [{"type": "meta", "meta": {"schema_version": "ATIF-v2.0", "document_type": "trajectories"}},
           {"type": "trajectory", "trajectory_id": "rt", "trajectory": {
               "agent": {"name": "chat_message"},
               "extensions": {"ai.raindrop": {"trace_id": "rt", "event_ids": ["ev-1", "ev-2"]}}}}]  # fmt: skip
    (t,) = atif.from_atif(doc)
    s = Score("fiden.verdict", False, "boolean", trace_id=t.trace_id, container=t.meta["container"])
    assert [x["event_id"] for x in signals_of(s)] == ["ev-1", "ev-2"]


# -- signals -----------------------------------------------------------------------------------------


def test_scores_become_signals():
    ok = signals_of(Score("fiden.verdict", True, "boolean", trace_id="ev-1", comment="matched the reference"))
    bad = signals_of(Score("fiden.verdict", False, "boolean", trace_id="ev-1"))
    kind = signals_of(Score("fiden.failure_type", "wrong order", "categorical", trace_id="ev-1"))
    assert (ok[0]["signal_name"], ok[0]["sentiment"]) == ("fiden_pass", "POSITIVE")
    assert ok[0]["properties"]["comment"] == "matched the reference" and ok[0]["properties"]["fiden_id"]
    assert (bad[0]["signal_name"], bad[0]["sentiment"]) == ("fiden_fail", "NEGATIVE")
    assert (kind[0]["signal_name"], kind[0]["sentiment"], kind[0]["properties"]["value"]) == (
        "fiden_failure_type",
        "OTHER",
        "wrong order",
    )
    assert signals_of(Score("fiden.judge_disagrees", False, "boolean", trace_id="ev-1")) == []


def test_a_dry_run_reads_no_key(monkeypatch):
    monkeypatch.delenv("RAINDROP_WRITE_KEY", raising=False)
    sink = RaindropSink.from_env(dry_run=True)
    res = sink.post_scores([Score("fiden.verdict", True, "boolean", trace_id="ev-1")])
    assert res.written == 0 and "fiden_pass" in res.requests[0][2]
    assert "no public API" in sink.post_experiment({}).notes[0]
    with pytest.raises(RaindropError, match="RAINDROP_WRITE_KEY"):
        RaindropIngestAPI.from_env({})
    with pytest.raises(RaindropError, match="RAINDROP_QUERY_API_KEY"):
        RaindropQueryAPI.from_env({})


# -- against a fake Raindrop ---------------------------------------------------------------------------


class FakeRaindrop:
    def __init__(self, key: str):
        self.key, self.calls, self.signals = key, [], []
        fake = self

        class H(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def _send(self, code, body=None):
                raw = json.dumps(body).encode() if body is not None else b""
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def _auth(self):
                fake.calls.append((self.command, self.path, dict(self.headers)))
                if self.headers.get("Authorization") != f"Bearer {fake.key}":
                    self._send(401, {"error": "unauthorized"})
                    return False
                return True

            def do_GET(self):
                if not self._auth():
                    return
                u = urlparse(self.path)
                q = parse_qs(u.query)
                if u.path == "/v1/events":
                    self._send(200, page("events_page.json"))
                elif u.path == "/v1/traces":
                    rows = (
                        page("traces_ev1.json")
                        if q.get("event_id") == ["ev-1"]
                        else {"data": [], "meta": {"cursor": None, "has_more": False}}
                    )
                    self._send(200, rows)
                elif u.path == "/v1/signals":
                    self._send(200, page("signals.json"))
                else:
                    self._send(404, {"error": "not found"})

            def do_POST(self):
                if not self._auth():
                    return
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                fake.signals += body
                self._send(204)

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), H)
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()


@pytest.fixture
def fake():
    f = FakeRaindrop("rk_" + secrets.token_hex(12))
    yield f
    f.server.shutdown()


def test_fiden_import_raindrop_then_push(fake, tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("FIDEN_USER_ID_SALT", raising=False)
    monkeypatch.setenv("RAINDROP_QUERY_API_KEY", fake.key)
    monkeypatch.setenv("RAINDROP_QUERY_URL", fake.url)
    out, raw = tmp_path / "t.jsonl", tmp_path / "raw.json"
    assert main(["import", "raindrop", "--project", "support-prod", "--since", "30d", "--rate", "0",
                 "--feedback", "thumbs_down", "--out", str(out), "--save-raw", str(raw)]) == 0  # fmt: skip
    text = capsys.readouterr().out
    assert "imported 2 traces from raindrop API" in text and fake.key not in text
    assert all(h.get("X-Raindrop-Project-Id") == "support-prod" for _, _, h in fake.calls)
    stored = {t.trace_id: t for t in TraceStore(out).load()}
    assert production(stored["ev-1"]).user == hash_user("user-42") and "user-42" not in out.read_text()
    assert len(stored["ev-1"].spans) == 3 and stored["ev-1"].passed is False
    assert detect(read_json_records(raw)) == "raindrop"

    monkeypatch.setenv("RAINDROP_WRITE_KEY", fake.key)
    monkeypatch.setenv("RAINDROP_API_URL", fake.url)
    labels = tmp_path / "labels.jsonl"
    LabelStore(labels).add(Label("ev-1", stored["ev-1"].output, passed=True, by="sonny"))
    assert main(["push", "raindrop", "--scores", str(out), "--labels", str(labels), "--rate", "0"]) == 0
    text = capsys.readouterr().out
    assert fake.key not in text and "written:" in text, text
    assert {s["event_id"] for s in fake.signals} <= {"ev-1", "ev-2"} and fake.signals
    assert all(s["signal_name"].startswith("fiden_") and s["properties"]["fiden_id"] for s in fake.signals)
    names = {(s["event_id"], s["signal_name"]) for s in fake.signals}
    assert ("ev-1", "fiden_pass") in names and ("ev-1", "fiden_judge_disagrees") in names


def test_a_wrong_key_is_named_not_shown(fake, tmp_path, monkeypatch):
    wrong = "rk_" + secrets.token_hex(12)
    monkeypatch.setenv("RAINDROP_QUERY_API_KEY", wrong)
    monkeypatch.setenv("RAINDROP_QUERY_URL", fake.url)
    with pytest.raises(SystemExit) as exc:
        main(["import", "raindrop", "--rate", "0", "--out", str(tmp_path / "t.jsonl")])
    assert "RAINDROP_QUERY_API_KEY" in str(exc.value) and wrong not in str(exc.value)
