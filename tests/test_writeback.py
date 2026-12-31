"""Write-back to Langfuse: `fiden push langfuse` and `fiden gate --push langfuse`, against a local fake.

The payloads are checked against the request schemas of Langfuse's OpenAPI spec (info.version 4),
copied to fixtures/langfuse/openapi_write.json, strictly: a field the spec does not name is an error.
No real Langfuse account is used."""

import base64
import json
import threading
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest
from writeback_support import GATE, GOOD, run_gate

from fiden import cli
from fiden.blame import Blame, SwapRun
from fiden.judge import Label, LabelStore, output_key
from fiden.sinks import push_gate
from fiden.sinks.base import PromptVersion, Score, Scrub, item_ids
from fiden.sinks.langfuse import LangfuseSink, otel_payload, prompt_payload, score_payload
from fiden.sinks.records import experiments, load_gate_record, prompt_versions, trace_scores
from fiden.tracing.importers import from_langfuse
from fiden.tracing.langfuse_api import LangfuseAPI, LangfuseError
from fiden.tracing.store import TraceStore

FIX = Path(__file__).parent / "fixtures" / "langfuse"
SPEC = json.loads((FIX / "openapi_write.json").read_text())
PUBLIC, SECRET = "pk-lf-test-public", "sk-lf-test-SECRET-do-not-print"


def _page(name):
    return json.loads((FIX / name).read_text())


ROWS = [r for i in (1, 2, 3) for r in _page(f"observations_page{i}.json")["data"]]
SCORES = [s for n in ("scores_page1.json", "scores_page2.json") for s in _page(n)["data"]]


# -- the spec's shapes ----------------------------------------------------------------------------------
def spec_errors(value, schema, path="$") -> list[str]:
    """Where `value` breaks an OpenAPI 3.0 schema from the spec. Stricter than the spec on one point:
    an object key that the schema does not list is an error (unless it allows additional properties)."""
    if "$ref" in schema:
        return spec_errors(value, SPEC["schemas"][schema["$ref"].rsplit("/", 1)[1]], path)
    if value is None:
        return (
            []
            if schema.get("nullable") or not schema.get("type") and "oneOf" not in schema
            else [f"{path}: null"]
        )
    if "oneOf" in schema:
        fits = [s for s in schema["oneOf"] if not spec_errors(value, s, path)]
        return [] if len(fits) == 1 else [f"{path}: matches {len(fits)} of oneOf"]
    t = schema.get("type")
    errs: list[str] = []
    if t == "object" or "properties" in schema:
        if not isinstance(value, dict):
            return [f"{path}: not an object"]
        props = schema.get("properties", {})
        errs += [f"{path}.{k}: required" for k in schema.get("required", []) if k not in value]
        if not schema.get("additionalProperties"):
            errs += [f"{path}.{k}: not in the spec" for k in value if k not in props]
        for k, v in value.items():
            if k in props:
                errs += spec_errors(v, props[k], f"{path}.{k}")
        return errs
    if t == "array":
        if not isinstance(value, list):
            return [f"{path}: not an array"]
        return [
            e for i, v in enumerate(value) for e in spec_errors(v, schema.get("items", {}), f"{path}[{i}]")
        ]
    ok = {
        "string": lambda v: isinstance(v, str),
        "number": lambda v: isinstance(v, (int, float)) and not isinstance(v, bool),
        "integer": lambda v: isinstance(v, int) and not isinstance(v, bool),
        "boolean": lambda v: isinstance(v, bool),
    }
    if t in ok and not ok[t](value):
        return [f"{path}: not a {t}"]
    if "enum" in schema and value not in schema["enum"]:
        return [f"{path}: {value!r} not in {schema['enum']}"]
    if "const" in schema and value != schema["const"]:
        return [f"{path}: not {schema['const']!r}"]
    return []


def assert_spec(value, name):
    if name == "CreateScoresRequest":  # the request body is an array of CreateScoreRequest
        schema = {"type": "array", "items": {"$ref": "#/x/CreateScoreRequest"}}
    else:
        schema = {"$ref": f"#/x/{name}"}
    errs = spec_errors(value, schema)
    assert not errs, errs[:10]


def _attrs(span) -> dict:
    return {a["key"]: next(iter(a["value"].values())) for a in span["attributes"]}


# -- a fake Langfuse that keeps what is written ---------------------------------------------------------
class FakeLangfuse:
    def __init__(self, throttle: int = 0, reject: int = 0, prompt_500: bool = False):
        self.requests: list[dict] = []
        self.scores: dict[str, dict] = {}
        self.spans: dict[tuple[str, str], dict] = {}
        self.resources: list[dict] = []
        self.prompts: dict[str, list[dict]] = {
            "support/system": [
                {
                    "name": "support/system",
                    "version": 1,
                    "type": "text",
                    "prompt": "You are terse.",
                    "config": {"model": "claude-x", "temperature": 0.2},
                    "labels": ["production", "latest"],
                    "tags": [],
                    "commitMessage": None,
                }  # fmt: skip
            ]
        }
        self.throttle, self.reject, self.prompt_500 = throttle, reject, prompt_500
        fake = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def _log(self, body=None):
                url = urllib.parse.urlsplit(self.path)
                fake.requests.append({"method": self.command, "path": url.path, "headers": {k.lower(): v for k, v in self.headers.items()},
                                      "query": urllib.parse.parse_qs(url.query), "body": body})  # fmt: skip
                return url

            def do_GET(self):
                url = self._log()
                q = urllib.parse.parse_qs(url.query)
                if url.path == "/api/public/experiments":
                    want = (q.get("id") or [""])[0]
                    found = {_attrs(s)["langfuse.experiment.id"] for s in fake.spans.values()}
                    data = [{"id": want, "name": want, "datasetId": None}] if want in found else []
                    return self._send(200, {"data": data, "meta": {}})
                prefix = "/api/public/v2/prompts/"
                if url.path.startswith(prefix):
                    name = urllib.parse.unquote(url.path[len(prefix) :])
                    label = (q.get("label") or ["production"])[0]
                    hit = [v for v in fake.prompts.get(name, []) if label in v["labels"]]
                    return (
                        self._send(200, hit[0]) if hit else self._send(404, {"message": "Prompt not found"})
                    )
                self._send(404, {"message": "not found"})

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                url = self._log(body)
                if fake.throttle:
                    fake.throttle -= 1
                    return self._send(429, {"message": "Rate limit exceeded"}, {"Retry-After": "0"})
                if url.path == "/api/public/scores":
                    keep = body[: len(body) - fake.reject] if fake.reject else body
                    for s in keep:
                        fake.scores[s["id"]] = s  # an upsert on id
                    if fake.reject:
                        errors = [{"message": f"score {s['id']}: invalid"} for s in body[len(keep) :]]
                        return self._send(
                            207, {"accepted": len(keep), "rejected": fake.reject, "errors": errors}
                        )
                    return self._send(202, {"message": "Accepted"})
                if url.path == "/api/public/otel/v1/traces":
                    for rs in body["resourceSpans"]:
                        fake.resources.append(rs["resource"])
                        for ss in rs["scopeSpans"]:
                            for sp in ss["spans"]:
                                fake.spans[(sp["traceId"], sp["spanId"])] = sp
                    return self._send(200, {})
                if url.path == "/api/public/v2/prompts":
                    if fake.prompt_500:
                        return self._send(500, {"message": "boom"})
                    versions = fake.prompts.setdefault(body["name"], [])
                    for v in versions:  # labels are unique across versions; latest moves too
                        v["labels"] = [x for x in v["labels"] if x not in body["labels"] and x != "latest"]
                    made = {
                        **body,
                        "version": len(versions) + 1,
                        "labels": [*body["labels"], "latest"],
                        "tags": [],
                    }
                    versions.append(made)
                    return self._send(200, made)
                self._send(404, {"message": "not found"})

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

    def posts(self, path):
        return [r for r in self.requests if r["method"] == "POST" and r["path"] == path]


@pytest.fixture
def fake():
    f = FakeLangfuse()
    yield f
    f.close()


def _api(url, **kw):
    return LangfuseAPI(url, PUBLIC, SECRET, per_minute=0, sleep=lambda s: None, **kw)


@pytest.fixture
def keys(fake, monkeypatch):
    monkeypatch.setenv("LANGFUSE_PUBLIC_KEY", PUBLIC)
    monkeypatch.setenv("LANGFUSE_SECRET_KEY", SECRET)
    monkeypatch.setenv("LANGFUSE_HOST", fake.url)


def _gate(tmp_path, capsys):
    return run_gate(tmp_path, capsys)


# -- scores ---------------------------------------------------------------------------------------------
def test_score_payloads_follow_the_spec_and_ids_are_deterministic():
    s = [
        Score("fiden.verdict", False, "boolean", trace_id="T1", comment="a person's label", at=1_766_225_100.5,
              environment="production"),
        Score("fiden.score", 0.75, "numeric", trace_id="a" * 32, observation_id="b" * 16),
        Score("fiden.audit_flag", "judge_missing_input", "categorical", trace_id="T1", key="judge_missing_input"),
        Score("fiden.gate", "accepted", "categorical", experiment_id="fiden-gate-x-candidate", metadata={"delta": 0.1}),
    ]  # fmt: skip
    bodies = [score_payload(x) for x in s]
    assert_spec(bodies, "CreateScoresRequest")
    v, n, c, g = bodies
    assert (v["value"], v["dataType"], v["source"]) == (0, "BOOLEAN", "API")  # BOOLEAN as 1/0, never EVAL
    assert v["timestamp"] == "2025-12-20T10:05:00.500Z" and v["environment"] == "production"
    assert (n["value"], n["observationId"], c["value"]) == (0.75, "b" * 16, "judge_missing_input")
    assert g["datasetRunId"] == "fiden-gate-x-candidate" and "traceId" not in g
    # the id names the subject and the score, never its value: writing it again updates it
    again = Score("fiden.verdict", True, "boolean", trace_id="T1", comment="changed", at=1_766_225_100.5)
    assert again.id == s[0].id and s[0].id != Score("fiden.verdict", False, "boolean", trace_id="T2").id
    flag2 = Score(
        "fiden.audit_flag", "judge_calls_dropped", "categorical", trace_id="T1", key="judge_calls_dropped"
    )
    assert flag2.id != s[2].id  # two flags on one trace are two scores
    with pytest.raises(ValueError, match="needs a trace or an experiment"):
        Score("fiden.verdict", True, "boolean")


def test_a_207_is_reported_not_retried_and_a_429_is_waited_out():
    f = FakeLangfuse(throttle=1, reject=1)
    try:
        sink = LangfuseSink(_api(f.url))
        scores = [Score("fiden.verdict", bool(i % 2), "boolean", trace_id=f"T{i}", at=1.0) for i in range(3)]
        res = sink.post_scores(scores)
        assert (res.written, res.rejected) == (2, 1) and "invalid" in res.errors[0]
        # one 429 (waited out, then sent again), then one 207: not sent a third time
        assert len(f.posts("/api/public/scores")) == 2
        auth = f.requests[0]["headers"]["authorization"]
        assert auth == "Basic " + base64.b64encode(f"{PUBLIC}:{SECRET}".encode()).decode()
    finally:
        f.close()


# -- a gate run as two experiments -----------------------------------------------------------------------
def test_gate_push_writes_experiments_scores_and_a_certified_prompt(proj, fake, keys, capsys):
    args = [*GATE, "--push", "langfuse", "--push-prompt", "support/system=system_prompt", "--push-rate", "0",
            "--report-url", "https://github.com/acme/agent/pull/7"]  # fmt: skip
    assert cli.main(args) == 0  # ACCEPTED: the push never changes the verdict's exit code
    out = capsys.readouterr()
    rec = load_gate_record(proj / "g")
    assert (
        rec["verdict"] == "ACCEPTED" and len(rec["runs"]["baseline"]) == len(rec["runs"]["candidate"]) == 20
    )
    assert "PUSH  written:" in out.out and "rejected: 0" in out.out and not out.err
    assert SECRET not in out.out + out.err and PUBLIC not in out.out + out.err

    # the experiments: one trace per item, a single root span carrying the experiment attributes
    otel = fake.posts("/api/public/otel/v1/traces")
    assert otel and all(r["headers"]["x-langfuse-ingestion-version"] == "4" for r in otel)
    for r in otel:
        assert_spec(r["body"], "OtelTraceRequest")
    spans = list(fake.spans.values())
    assert len(spans) == 40 and len({s["traceId"] for s in spans}) == 40
    by_exp: dict[str, list] = {}
    for s in spans:
        a = _attrs(s)
        by_exp.setdefault(a["langfuse.experiment.id"], []).append(a)
        assert a["langfuse.experiment.item.root_observation_id"] == s["spanId"] and "parentSpanId" not in s
        assert a["langfuse.environment"] == "fiden"
    run = rec["run_id"]
    assert set(by_exp) == {f"fiden-gate-{run}-baseline", f"fiden-gate-{run}-candidate"}
    cand = by_exp[f"fiden-gate-{run}-candidate"]
    assert {a["langfuse.experiment.dataset.id"] for v in by_exp.values() for a in v} == {
        f"fiden-test-{rec['fingerprint']}"
    }  # one dataset: Langfuse compares the two runs item by item
    assert {a["langfuse.experiment.item.id"] for a in cand} == {f"c{i}" for i in range(20)}
    meta = cand[0]
    assert meta["langfuse.experiment.metadata.fiden_verdict"] == "ACCEPTED"
    assert float(meta["langfuse.experiment.metadata.fiden_ci_low"]) > 0
    assert float(meta["langfuse.experiment.metadata.fiden_p_better"]) < 0.05
    # ids, numbers and fiden's reasons only: no input, output or detail of a run, nothing [privacy] catches
    assert json.loads(meta["langfuse.observation.input"]).keys() == {"case", "trial"}
    blob = json.dumps(fake.requests)
    assert "question" not in blob and "bob@example.com" not in blob and "ana@example.com" not in blob

    # scores: each item's score, verdict and error class on its root observation, the verdict on the experiment
    assert_spec(list(fake.scores.values()), "CreateScoresRequest")
    item = [s for s in fake.scores.values() if s.get("observationId")]
    assert len(item) == 90 and all((s["traceId"], s["observationId"]) in fake.spans for s in item)
    assert sorted({s["value"] for s in item if s["name"] == "fiden.error_class"}) == ["quality/failed"]
    failed = [s for s in item if s["name"] == "fiden.verdict" and s["value"] == 0]
    # a scorer's detail quotes the output: it stays local without --include-content
    assert len(failed) == 10 and all("comment" not in s for s in failed)
    gate = [s for s in fake.scores.values() if s["name"] == "fiden.gate"]
    assert len(gate) == 1 and gate[0]["datasetRunId"] == f"fiden-gate-{run}-candidate"
    assert (
        gate[0]["value"] == "accepted"
        and "bounds [" in gate[0]["comment"]
        and "permutation p" in gate[0]["comment"]
    )

    # the certified prompt: a new version, labeled fiden-certified, never production
    (post,) = fake.posts("/api/public/v2/prompts")
    assert_spec(post["body"], "CreatePromptRequest")
    body = post["body"]
    assert body["prompt"] == GOOD and body["type"] == "text" and body["labels"] == ["fiden-certified"]
    assert body["config"]["model"] == "claude-x" and body["config"]["temperature"] == 0.2  # carried over
    ev = body["config"]["fiden"]
    assert ev["run"] == run and ev["verdict"] == "ACCEPTED" and ev["report"].endswith("/pull/7")
    assert ev["experiment"] == f"fiden-gate-{run}-candidate" and ev["ci"][0] > 0
    assert run in body["commitMessage"] and "pull/7" in body["commitMessage"]
    versions = fake.prompts["support/system"]
    assert versions[0]["labels"] == ["production"] and versions[1]["labels"] == ["fiden-certified", "latest"]
    assert not any(r["method"] == "PATCH" for r in fake.requests)


def test_pushing_a_gate_run_again_duplicates_nothing(proj, fake, keys, capsys):
    rec = _gate(proj, capsys)
    args = ["push", "langfuse", "--run", "g", "--prompt", "support/system=system_prompt", "--rate", "0"]
    assert cli.main(args) == 0
    capsys.readouterr()
    scores, spans = dict(fake.scores), dict(fake.spans)
    n_prompts = len(fake.prompts["support/system"])
    assert cli.main(args) == 0
    out = capsys.readouterr().out
    assert fake.scores == scores and fake.spans == spans and len(fake.prompts["support/system"]) == n_prompts
    # the item traces were sent again under the same ids: Langfuse has each once (a failed push repairs)
    assert rec["run_id"] in out
    assert "already certified by run" in out
    # the scores were sent again under the same ids and timestamps: Langfuse updates them in place
    batches = [b for r in fake.posts("/api/public/scores") for b in r["body"]]
    assert len(batches) == 2 * len(scores) and {b["id"] for b in batches} == set(scores)


def test_dry_run_prints_the_requests_and_ids_and_sends_nothing(proj, fake, monkeypatch, capsys):
    rec = _gate(proj, capsys)
    monkeypatch.delenv("LANGFUSE_PUBLIC_KEY", raising=False)  # a dry run needs no key
    monkeypatch.setenv("LANGFUSE_SECRET_KEY", SECRET)
    monkeypatch.setenv("LANGFUSE_HOST", fake.url)
    args = ["push", "langfuse", "--run", "g", "--prompt", "support/system=system_prompt", "--dry-run"]
    assert cli.main(args) == 0
    out = capsys.readouterr().out
    assert fake.requests == []
    assert "dry run: nothing was sent and no key was read" in out
    assert "POST /api/public/otel/v1/traces  experiment fiden-gate-" in out and "no content" in out
    assert "POST /api/public/scores  91 scores" in out
    assert "POST /api/public/v2/prompts  prompt support/system: a new text version" in out
    trace_id, span_id = item_ids(rec["run_id"], "candidate", "c0")
    assert f"trace {trace_id} observation {span_id}" in out  # each score with its id and subject
    assert SECRET not in out and GOOD not in out and "question" not in out and "@example.com" not in out


def test_only_an_accepted_gate_certifies_and_never_a_prompt_with_private_data(proj, capsys):
    rec = _gate(proj, capsys)
    scrub = Scrub(["email", "secret"])
    rejected = {**rec, "verdict": "REJECTED"}
    assert prompt_versions(rejected, {"p": "system_prompt"}, scrub) == (
        [], ["no prompt certified: the gate's verdict is REJECTED"]
    )  # fmt: skip
    leaky = {**rec, "candidate": {**rec["candidate"], "system_prompt": "Escalate to ops@acme.com"}}
    versions, notes = prompt_versions(leaky, {"p": "system_prompt"}, scrub)
    assert versions == [] and "contains email" in notes[0]  # not redacted either: not written at all
    versions, notes = prompt_versions(rec, {"p": "temperature"}, scrub)
    assert versions == [] and "does not change temperature" in notes[0]
    with pytest.raises(ValueError, match="no config key"):
        prompt_versions(rec, {"p": "nope"}, scrub)
    with pytest.raises(ValueError, match="promotion is a human step"):
        PromptVersion("p", "text", "r", "m", {}, labels=["fiden-certified", "production"])
    chat = PromptVersion("p", [{"role": "system", "content": "hi"}], "r", "m", {"run": "r"})
    assert_spec(prompt_payload(chat, {"model": "m"}), "CreatePromptRequest")


def test_a_prompt_write_is_never_sent_twice_on_a_server_error(proj, capsys):
    rec = _gate(proj, capsys)
    f = FakeLangfuse(prompt_500=True)
    try:
        res = push_gate(
            LangfuseSink(_api(f.url, retries=3)), rec, prompts={"support/system": "system_prompt"}
        )
        assert len(f.posts("/api/public/v2/prompts")) == 1 and "HTTP 500" in res.errors[-1]
        missing = push_gate(LangfuseSink(_api(f.url)), rec, prompts={"support/typo": "system_prompt"})
        assert "is not in Langfuse: create it there first" in missing.errors[-1]
    finally:
        f.close()


def test_include_content_sends_scrubbed_inputs_and_outputs(proj, capsys):
    rec = _gate(proj, capsys)
    (exp,) = [e for e in experiments(rec, Scrub(["email"]), include_content=True) if e.side == "baseline"]
    span = otel_payload(exp)["resourceSpans"][0]["scopeSpans"][0]["spans"][0]
    a = _attrs(span)
    assert "question" in a["langfuse.observation.input"] and "<email_" in a["langfuse.observation.input"]
    assert "bob@example.com" not in json.dumps(span)


def test_the_gate_fails_fast_without_keys(proj, monkeypatch):
    monkeypatch.delenv("LANGFUSE_PUBLIC_KEY", raising=False)
    monkeypatch.setenv("LANGFUSE_SECRET_KEY", SECRET)
    with pytest.raises(SystemExit) as e:
        cli.main([*GATE, "--push", "langfuse"])
    assert "LANGFUSE_PUBLIC_KEY" in str(e.value) and SECRET not in str(e.value)
    assert not (proj / ".fiden" / "cache").exists()  # nothing ran


# -- scores on imported production traces ---------------------------------------------------------------
def _imported(tmp_path):
    traces = from_langfuse(ROWS + SCORES, feedback="thumbs")
    path = tmp_path / "traces.jsonl"
    TraceStore(path).save_all(traces)
    return {t.trace_id: t for t in traces}, path


def test_push_scores_corrects_verdicts_and_tags_failures(tmp_path, fake, keys, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    traces, path = _imported(tmp_path)
    t1 = traces["T1"]  # the evaluator said fail (thumbs 0); a person says it passed
    LabelStore(tmp_path / "labels.jsonl").add(
        Label(t1.trace_id, t1.output, True, by="ana", note="ok, see ana@x.io")
    )
    args = ["push", "langfuse", "--scores", str(path), "--labels", "labels.jsonl", "--rate", "0"]
    assert cli.main(args) == 0
    out = capsys.readouterr().out
    assert "fiden scores on" in out and "fiden.verdict 1" in out
    assert_spec(list(fake.scores.values()), "CreateScoresRequest")
    got = {(s["traceId"], s["name"]): s for s in fake.scores.values()}
    v = got[("T1", "fiden.verdict")]
    assert v["value"] == 1 and v["environment"] == "production" and "<email_1>" in v["comment"]
    assert v["timestamp"].startswith("2026-12-20")  # the trace's own start: fixed, so a re-push updates
    d = got[("T1", "fiden.judge_disagrees")]
    assert d["value"] == 1 and d["comment"].startswith("the evaluator said fail")
    assert ("T1", "fiden.failure_type") in got
    # the crashed run's rate limit is infra: no failure type of the agent's, but its error class
    assert ("T3", "fiden.failure_type") not in got and got[("T3", "fiden.error_class")][
        "value"
    ] == "infra/rate_limit"
    assert got[("T1", "fiden.error_class")]["value"] == "tool/raised"
    assert all(s["name"].startswith("fiden.") for s in fake.scores.values())
    first = dict(fake.scores)
    assert cli.main(args) == 0  # again: the same ids, nothing added
    assert fake.scores.keys() == first.keys()


def test_audit_flags_blame_and_observation_scores(tmp_path):
    traces, _ = _imported(tmp_path)
    t1 = traces["T1"]
    blame = Blame(["refund", "plan"], ["T1"], [SwapRun("T1", None, "g", "refund", "passing", "", fixed=1.0),
                                             SwapRun("T1", None, "g", "plan", "passing", "", fixed=0.0)])  # fmt: skip
    made = trace_scores([t1], Scrub(), view=lambda t: "the answer only", blame=blame, clusters=False)
    by = {(s.name, s.value): s for s in made.scores}
    assert by[("fiden.blame", "refund")].comment == "swapping each component fixed it: plan 0%, refund 100%"
    flag = by[("fiden.audit_flag", "judge_calls_dropped")]  # its tool call is not in what the judge saw
    assert (
        flag.comment == "1 of 1 tool calls are not in the judge's input" and flag.key == "judge_calls_dropped"
    )
    # --component: the verdict is about that call, so it lands on its observation
    plan = next(s for s in t1.spans if s.name == "plan")
    labels = {output_key("T1", plan.output): Label("T1", plan.output, True)}
    comp = trace_scores([t1, traces["T4"]], Scrub(), labels=labels, component="plan", clusters=False)
    assert {(s.name, s.value, s.observation_id) for s in comp.scores} == {
        ("fiden.verdict", True, plan.span_id), ("fiden.judge_disagrees", True, plan.span_id)
    }  # fmt: skip
    assert comp.skipped == {"no call 0 of plan": 1}  # T4 has no such call


def test_the_importer_skips_what_fiden_wrote(proj, fake, keys, capsys):
    """fiden's scores and experiment traces, read back from Langfuse, are never feedback or traffic."""
    rec = _gate(proj, capsys)
    push_gate(LangfuseSink(_api(fake.url)), rec)
    t1_scores = [Score("fiden.verdict", True, "boolean", trace_id="T1", at=1.0)]
    LangfuseSink(_api(fake.url)).post_scores(t1_scores)
    as_v3 = [{**s, "value": s["value"], "subject": {"kind": "observation", "id": s["observationId"],
              "traceId": s["traceId"]} if s.get("observationId") else {"kind": "trace", "id": s["traceId"]}}
             for s in fake.scores.values() if s.get("traceId")]  # fmt: skip
    rows = [{"id": sp["spanId"], "traceId": sp["traceId"], "type": "SPAN", "name": sp["name"],
             "environment": "fiden", "startTime": "2026-12-20T10:00:00.000Z"} for sp in fake.spans.values()]  # fmt: skip
    before = {t.trace_id: t.to_dict() for t in from_langfuse(ROWS + SCORES, feedback="thumbs")}
    after = {t.trace_id: t.to_dict() for t in from_langfuse(ROWS + SCORES + as_v3 + rows, feedback="thumbs")}
    assert after == before  # T1 still fails on its thumbs; no experiment trace became a trace


def test_errors_and_reprs_never_show_the_keys():
    f = FakeLangfuse()
    try:
        sink = LangfuseSink(_api(f.url))
        assert SECRET not in repr(sink) and PUBLIC not in repr(sink)
    finally:
        f.close()
    with pytest.raises(LangfuseError):
        LangfuseSink.from_env(environ={})
    assert LangfuseSink.from_env(dry_run=True, environ={}).api is None


def test_a_paired_v2_gate_is_written_back_with_the_statistic_it_was_decided_on():
    """Under paired-v2 the verdict is the permutation test's, so the one-line summary and the metadata
    a platform shows name it, not the sign test (paired-v1's records read as before)."""
    from fiden.sinks.records import decided_on, gate_line

    primary = {"baseline": 0.2, "candidate": 0.9, "delta": 0.7, "ci_low": 0.5, "ci_high": 0.9, "p_better": 0.001,
               "n": 13, "wins": 10, "losses": 1}  # fmt: skip
    test = {
        "groups": 13,
        "mean": 0.7,
        "ci_low": 0.52,
        "ci_high": 0.88,
        "p": 0.0002,
        "alpha": 0.05,
        "p_worse": 1.0,
    }
    v2 = {
        "verdict": "ACCEPTED",
        "primary": primary,
        "design": {"name": "paired-v2", "statistics": {"test": test}},
    }
    line = gate_line(v2)
    assert "permutation p = 0.0002" in line and "one-sided 95% bounds [+0.520, +0.880]" in line
    assert "sign test" not in line
    assert decided_on(v2) == {"design": "paired-v2", "permutation_p": "0.0002", "bound_low": "0.52",
                              "bound_high": "0.88"}  # fmt: skip
    v1 = {"verdict": "ACCEPTED", "primary": primary}
    assert "one-sided sign test p = 0.001" in gate_line(v1) and decided_on(v1) == {}
