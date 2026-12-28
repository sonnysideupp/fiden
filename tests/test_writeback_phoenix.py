"""Write-back to Arize Phoenix: `fiden push phoenix` and `fiden gate --push phoenix`, against a local
fake. Every request body is checked against the request schema of Phoenix's REST API spec
(fixtures/phoenix/openapi_write.json, cut from schemas/openapi.json in github.com/Arize-ai/phoenix),
strictly: a field the spec does not name is answered 422 and fails the test. No Phoenix server is run.

The fake does what the spec says: an annotation with an `identifier` that exists is updated; an
upload with `action: create` of a name that exists is 409; a second run of the same example and
repetition is 409; an experiment's runs are listed; experiment evaluations are upserted; a tag moves
to the newest version."""

import base64
import copy
import itertools
import json

import pytest
from spec_check import Spec
from writeback_support import GATE, GOOD, FakeAPI, leaked, run_gate

from fiden import cli
from fiden.judge import Label, LabelStore
from fiden.sinks import push_gate
from fiden.sinks.base import Score, Scrub
from fiden.sinks.phoenix import PhoenixSink, annotation_payload
from fiden.tracing.importers import from_phoenix
from fiden.tracing.phoenix_api import PhoenixAPI, PhoenixError
from fiden.tracing.store import TraceStore

SPEC = Spec("phoenix")
KEY = "phx-test-SECRET-do-not-print"
NOW = "2026-12-20T10:00:00+00:00"
PROMPT_V1 = {
    "id": "UHJvbXB0VmVyc2lvbjox", "description": "the first", "model_provider": "ANTHROPIC",
    "model_name": "claude-x", "template": {"type": "string", "template": "You are terse."},
    "template_type": "STR", "template_format": "F_STRING",
    "invocation_parameters": {"type": "anthropic", "anthropic": {"max_tokens": 1024, "temperature": 0.2}},
    "metadata": {"team": "support"}, "created_at": NOW, "tag_names": ["production"],
}  # fmt: skip


class FakePhoenix(FakeAPI):
    spec = SPEC
    operations = [
        ("POST", r"/v1/span_annotations", "/v1/span_annotations"),
        ("POST", r"/v1/trace_annotations", "/v1/trace_annotations"),
        ("POST", r"/v1/datasets/upload", "/v1/datasets/upload"),
        ("POST", r"/v1/datasets/[^/]+/experiments", "/v1/datasets/{dataset_id}/experiments"),
        ("POST", r"/v1/experiments/[^/]+/runs", "/v1/experiments/{experiment_id}/runs"),
        ("POST", r"/v1/experiment_evaluations", "/v1/experiment_evaluations"),
        ("POST", r"/v1/prompts/[^/]+/versions", "/v1/prompts/{prompt_identifier}/versions"),
    ]

    def __init__(self):
        super().__init__()
        self._n = itertools.count(1)
        self.annotations: dict[str, dict] = {}  # identifier -> annotation
        self.datasets: dict[str, dict] = {}  # id -> {dataset, examples}
        self.experiments: dict[str, dict] = {}
        self.runs: dict[str, dict] = {}
        self.evaluations: dict[tuple[str, str], dict] = {}
        self.prompts = {"support-system": [copy.deepcopy(PROMPT_V1)]}

    def gid(self, kind):
        """A Relay global id, as Phoenix's are: base64 of `Kind:n`."""
        return base64.b64encode(f"{kind}:{next(self._n)}".encode()).decode()

    def route(self, req):
        if req["headers"].get("authorization") != f"Bearer {KEY}":
            # it echoes the key back, as some servers do: fiden must mask it
            return 401, {"detail": f"Unauthorized: {req['headers'].get('authorization')}"}
        m, path, q, body = req["method"], req["path"], req["query"], req["body"]
        parts = path.strip("/").split("/")
        if m == "POST" and path in ("/v1/span_annotations", "/v1/trace_annotations"):
            out = []
            for a in body["data"]:
                key = a.get("identifier") or self.gid("annotation")
                have = self.annotations.get(key)
                self.annotations[key] = {**a, "id": have["id"] if have else self.gid("SpanAnnotation")}
                out.append({"id": self.annotations[key]["id"]})
            return {"data": out}
        if m == "GET" and path == "/v1/datasets":
            name = (q.get("name") or [None])[0]
            rows = [d["dataset"] for d in self.datasets.values() if name in (None, d["dataset"]["name"])]
            return {"data": rows, "next_cursor": None}
        if m == "GET" and parts[:2] == ["v1", "datasets"] and len(parts) == 3:
            d = self.datasets.get(parts[2])
            return {"data": d["dataset"]} if d else None
        if m == "POST" and path == "/v1/datasets/upload":
            found = next((d for d in self.datasets.values() if d["dataset"]["name"] == body["name"]), None)
            if body.get("action", "create") == "create" and found:
                return 409, {"detail": f"Dataset with name {body['name']} already exists"}
            if found is None:
                ds = {"id": self.gid("Dataset"), "name": body["name"], "description": body.get("description"),
                      "metadata": {}, "created_at": NOW, "updated_at": NOW, "example_count": 0}  # fmt: skip
                found = self.datasets[ds["id"]] = {"dataset": ds, "examples": []}
            ids = body.get("example_ids") or [None] * len(body["inputs"])
            for i, inp in enumerate(body["inputs"]):
                found["examples"].append({"id": ids[i] or self.gid("DatasetExample"), "node_id": self.gid("node"), "input": inp,
                                          "output": body["outputs"][i], "metadata": body["metadata"][i], "updated_at": NOW})  # fmt: skip
            found["dataset"]["example_count"] = len(found["examples"])
            return {"data": {"dataset_id": found["dataset"]["id"], "version_id": self.gid("DatasetVersion"),
                             "num_created_examples": len(body["inputs"]), "num_updated_examples": 0,
                             "num_deleted_examples": 0}}  # fmt: skip
        if parts[:2] == ["v1", "datasets"] and len(parts) == 4:
            d = self.datasets.get(parts[2])
            if d is None:
                return None
            if m == "GET" and parts[3] == "examples":
                return {"data": {"dataset_id": parts[2], "version_id": "v", "examples": d["examples"]}}
            if m == "GET" and parts[3] == "experiments":
                return {
                    "data": [e for e in self.experiments.values() if e["dataset_id"] == parts[2]],
                    "next_cursor": None,
                }
            if m == "POST" and parts[3] == "experiments":
                e = {"id": self.gid("Experiment"), "dataset_id": parts[2], "dataset_version_id": "v",
                     "name": body.get("name"), "description": body.get("description"),
                     "repetitions": body.get("repetitions", 1), "metadata": body.get("metadata") or {},
                     "project_name": "Experiment-x", "created_at": NOW, "updated_at": NOW,
                     "example_count": len(d["examples"]), "successful_run_count": 0, "failed_run_count": 0,
                     "missing_run_count": len(d["examples"])}  # fmt: skip
                self.experiments[e["id"]] = e
                return {"data": e}
        if m == "GET" and parts[:2] == ["v1", "experiments"] and parts[3:] == ["runs"]:
            if parts[2] not in self.experiments:
                return None
            return {
                "data": [r for r in self.runs.values() if r["experiment_id"] == parts[2]],
                "next_cursor": None,
            }
        if m == "POST" and parts[:2] == ["v1", "experiments"] and parts[3:] == ["runs"]:
            if parts[2] not in self.experiments:
                return None
            key = (parts[2], body["dataset_example_id"], body["repetition_number"])
            if any(
                (r["experiment_id"], r["dataset_example_id"], r["repetition_number"]) == key
                for r in self.runs.values()
            ):
                return 409, {"detail": "run already exists"}
            run = {**body, "id": self.gid("ExperimentRun"), "experiment_id": parts[2]}
            self.runs[run["id"]] = run
            return {"data": {"id": run["id"]}}
        if m == "POST" and path == "/v1/experiment_evaluations":
            key = (body["experiment_run_id"], body["name"])
            have = self.evaluations.get(key)
            self.evaluations[key] = {**body, "id": have["id"] if have else self.gid("ExperimentEvaluation")}
            return {"data": {"id": self.evaluations[key]["id"]}}
        if parts[:2] == ["v1", "prompts"] and len(parts) >= 4:
            versions = self.prompts.get(parts[2])
            if m == "GET" and parts[3] == "latest":
                return {"data": versions[-1]} if versions else None
            if m == "GET" and parts[3] == "tags":
                hit = next((v for v in reversed(versions or []) if parts[4] in v["tag_names"]), None)
                return {"data": hit} if hit else None
            if m == "POST" and parts[3] == "versions":
                names = [t["name"] for t in body.get("tags") or []]
                for v in versions or []:  # tags are unique within a prompt: they move
                    v["tag_names"] = [t for t in v["tag_names"] if t not in names]
                v = {
                    **body["version"],
                    "id": self.gid("PromptVersion"),
                    "created_at": NOW,
                    "tag_names": names,
                }
                self.prompts.setdefault(parts[2], []).append(v)
                return {"data": v}
        return None


@pytest.fixture
def px():
    f = FakePhoenix()
    yield f
    f.close()


@pytest.fixture
def env(px, monkeypatch):
    monkeypatch.setenv("PHOENIX_API_KEY", KEY)
    monkeypatch.setenv("PHOENIX_ENDPOINT", px.url)


def sink(fake, **kw):
    return PhoenixSink(PhoenixAPI(fake.url, KEY, per_minute=0, sleep=lambda s: None), **kw)


# -- a gate run as two experiments on one dataset ------------------------------------------------------
def test_gate_push_writes_a_dataset_two_experiments_and_a_certified_prompt(proj, px, env, capsys):
    args = [*GATE, "--push", "phoenix", "--push-prompt", "support-system=system_prompt", "--push-rate", "0",
            "--report-url", "https://github.com/acme/agent/pull/7"]  # fmt: skip
    assert cli.main(args) == 0
    out = capsys.readouterr()
    assert "PUSH  written: 3" in out.out and "rejected: 0" in out.out and not out.err
    assert KEY not in out.out + out.err and not px.invalid

    rec = json.loads((proj / "g" / "gate_run.json").read_text())
    run = rec["run_id"]
    (ds,) = px.datasets.values()
    assert ds["dataset"]["name"] == f"fiden-test-{rec['fingerprint']}" and len(ds["examples"]) == 20
    assert {e["input"]["case"] for e in ds["examples"]} == {f"c{i}" for i in range(20)}
    base, cand = sorted(px.experiments.values(), key=lambda e: e["name"])
    assert (base["name"], cand["name"]) == (f"fiden-gate-{run}-baseline", f"fiden-gate-{run}-candidate")
    assert (
        cand["metadata"]["fiden_verdict"] == "ACCEPTED" and float(cand["metadata"]["fiden_p_better"]) < 0.05
    )
    runs = [r for r in px.runs.values() if r["experiment_id"] == base["id"]]
    assert len(runs) == 20 and {r["dataset_example_id"] for r in runs} == {e["id"] for e in ds["examples"]}
    evals = [e for (rid, _), e in px.evaluations.items() if px.runs[rid]["experiment_id"] == base["id"]]
    assert len(evals) == 40
    verdicts = [e for e in evals if e["name"] == "fiden.verdict"]
    assert sum(e["result"]["label"] == "false" for e in verdicts) == 10
    assert all(e["annotator_kind"] == "CODE" for e in evals)
    assert not leaked(json.dumps([r["body"] for r in px.requests]))

    # the certified prompt: a new version, the latest one's model settings, tagged, never production
    v1, v2 = px.prompts["support-system"]
    assert v2["template"] == {"type": "string", "template": GOOD} and v2["template_type"] == "STR"
    assert (v2["model_provider"], v2["model_name"]) == ("ANTHROPIC", "claude-x")
    assert v2["invocation_parameters"] == PROMPT_V1["invocation_parameters"]
    assert v2["metadata"]["team"] == "support" and v2["metadata"]["fiden"]["run"] == run
    assert v2["metadata"]["fiden"]["report"].endswith("/pull/7") and v2["description"].startswith(
        f"fiden gate {run}"
    )
    assert v2["tag_names"] == ["fiden-certified"] and v1["tag_names"] == ["production"]
    assert "tag it production in Phoenix when you choose" in out.out


def test_pushing_a_gate_run_again_duplicates_nothing(proj, px, env, capsys):
    rec = run_gate(proj, capsys)
    args = ["push", "phoenix", "--run", "g", "--prompt", "support-system=system_prompt", "--rate", "0"]
    assert cli.main(args) == 0
    capsys.readouterr()
    state = (
        copy.deepcopy(px.datasets),
        dict(px.experiments),
        dict(px.runs),
        len(px.prompts["support-system"]),
    )
    assert cli.main(args) == 0
    out = capsys.readouterr().out
    assert (px.datasets, px.experiments, px.runs, len(px.prompts["support-system"])) == state
    assert f"experiment fiden-gate-{rec['run_id']}-candidate is already in Phoenix" in out
    assert "already certified by run" in out
    assert len(px.calls("POST", "/v1/datasets/upload")) == 1  # every item was there: nothing uploaded


def test_a_half_written_experiment_is_completed_not_doubled(proj, px, capsys):
    """A push cut off after some runs: the runs already there are 409, the rest are written."""
    rec = run_gate(proj, capsys)
    push_gate(sink(px), rec)
    (ds,) = px.datasets.values()
    cand = next(e for e in px.experiments.values() if e["name"].endswith("candidate"))
    s = sink(px)
    from fiden.sinks.records import experiment_scores, experiments

    exps = experiments(rec, s.scrub)
    scores = {
        (x.observation_id, x.name): x for x in experiment_scores(rec, exps, s.scrub) if x.observation_id
    }
    examples = s._examples(ds["dataset"]["id"])
    from fiden.sinks.base import PushResult

    res = PushResult()
    for it in exps[1].items:
        s._run(cand["id"], examples[it.item], it, scores, False, res)
    assert len(px.runs) == 40 and len(res.notes) == 20 and "already there" in res.notes[0]


def test_dry_run_prints_the_requests_and_ids_and_reads_no_key(proj, px, monkeypatch, capsys):
    run_gate(proj, capsys)
    monkeypatch.delenv("PHOENIX_API_KEY", raising=False)
    assert (
        cli.main(["push", "phoenix", "--run", "g", "--prompt", "support-system=system_prompt", "--dry-run"])
        == 0
    )
    out = capsys.readouterr().out
    assert px.requests == []
    assert "dry run: nothing was sent and no key was read" in out
    assert "POST /v1/datasets/upload  dataset fiden-test-" in out and "no content" in out
    assert "POST /v1/experiments/{id}/runs  experiment fiden-gate-" in out and "20 runs" in out
    assert "POST /v1/prompts/support-system/versions  prompt support-system: a new text version" in out
    assert GOOD not in out and not leaked(out)


def test_include_content_sends_scrubbed_inputs_and_outputs(proj, px, capsys):
    rec = run_gate(proj, capsys)
    res = push_gate(sink(px, scrub=Scrub(["email"])), rec, include_content=True)
    assert not res.errors and not px.invalid
    blob = json.dumps([px.datasets, px.runs])
    assert "question" in blob and "<email_" in blob and "bob@example.com" not in blob


def test_prompts_fiden_does_not_manage_are_not_created(proj, px, capsys):
    rec = run_gate(proj, capsys)
    res = push_gate(sink(px), rec, prompts={"nope": "system_prompt"})
    assert "is not in Phoenix: create it there first" in res.errors[-1] and "nope" not in px.prompts
    px.prompts["support-system"][-1]["template"] = {"type": "chat", "messages": []}
    res = push_gate(sink(px), rec, prompts={"support-system": "system_prompt"})
    assert "is a chat prompt" in res.errors[-1] and len(px.prompts["support-system"]) == 1


def test_a_prompt_version_is_never_sent_twice_on_a_server_error(proj, px, capsys):
    rec = run_gate(proj, capsys)
    px.fail[("POST", "/v1/prompts/{prompt_identifier}/versions")] = 500
    s = PhoenixSink(PhoenixAPI(px.url, KEY, per_minute=0, retries=3, sleep=lambda x: None))
    res = push_gate(s, rec, prompts={"support-system": "system_prompt"})
    assert len(px.calls("POST", r"/v1/prompts/.+/versions")) == 1 and "HTTP 500" in res.errors[-1]


# -- annotations on imported traces --------------------------------------------------------------------
def imported(tmp_path):
    import test_phoenix as tp

    traces = from_phoenix([tp._bundle()], feedback="thumbs")
    path = tmp_path / "traces.jsonl"
    TraceStore(path).save_all(traces)
    return {t.trace_id: t for t in traces}, path


def test_push_scores_annotates_traces_and_updates_them_on_a_repush(tmp_path, px, env, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    traces, path = imported(tmp_path)
    t1 = traces["T1"]  # thumbs down; a person says it passed
    LabelStore(tmp_path / "labels.jsonl").add(
        Label(t1.trace_id, t1.output, True, by="ana", note="fine, ana@x.io")
    )
    args = ["push", "phoenix", "--scores", str(path), "--labels", "labels.jsonl", "--rate", "0"]
    assert cli.main(args) == 0
    out = capsys.readouterr().out
    assert "fiden scores on" in out and KEY not in out and not px.invalid
    got = {(a["trace_id"], a["name"]): a for a in px.annotations.values()}
    v = got[("T1", "fiden.verdict")]
    assert v["result"]["score"] == 1.0 and v["result"]["label"] == "true" and v["annotator_kind"] == "CODE"
    assert (
        v["result"]["explanation"].startswith("a person's label (ana)")
        and "<email_1>" in v["result"]["explanation"]
    )
    assert got[("T1", "fiden.judge_disagrees")]["result"]["label"] == "true"
    assert "label" in got[("T1", "fiden.failure_type")]["result"]
    first = copy.deepcopy(px.annotations)
    assert cli.main(args) == 0  # again: the same identifiers, updated in place
    assert px.annotations == first


def test_annotation_payloads_follow_the_spec():
    span = annotation_payload(
        Score("fiden.verdict", False, "boolean", trace_id="T1", observation_id="p1", comment="no")
    )
    SPEC.check({"data": [span]}, SPEC.request("POST", "/v1/span_annotations"))
    assert (
        span["span_id"] == "p1"
        and "trace_id" not in span
        and span["result"] == {"score": 0.0, "label": "false", "explanation": "no"}
    )
    trace = annotation_payload(Score("fiden.failure_type", "refund loop", "categorical", trace_id="T1"))
    SPEC.check({"data": [trace]}, SPEC.request("POST", "/v1/trace_annotations"))
    assert trace["result"] == {"label": "refund loop"} and trace["identifier"] == annotation_payload(
        Score("fiden.failure_type", "other", "categorical", trace_id="T1"))["identifier"]  # fmt: skip


def test_the_importer_skips_what_fiden_wrote(proj, px, capsys):
    """fiden's annotations and experiments, read back from Phoenix, are never feedback or traffic."""
    import test_phoenix as tp

    rec = run_gate(proj, capsys)
    push_gate(sink(px), rec)
    before = {t.trace_id: t.to_dict() for t in from_phoenix([tp._bundle()], feedback="thumbs")}
    notes = copy.deepcopy(tp.NOTES)
    ours = {**notes["trace_annotations"][0], "id": "TraceAnnotation:999", "name": "fiden.verdict",
            "result": {"label": "true", "score": 1.0, "explanation": None}}  # fmt: skip
    notes["trace_annotations"].append(ours)
    (ds,) = px.datasets.values()
    entry = {"dataset": ds["dataset"], "examples": ds["examples"],
             "experiments": [{"experiment": e, "runs": []} for e in px.experiments.values()], "spans": []}  # fmt: skip
    after = {t.trace_id: t.to_dict() for t in from_phoenix([{"source": "phoenix", "spans": tp.SPANS, **notes,
                                                             "datasets": [entry]}], feedback="thumbs")}  # fmt: skip
    assert after == before


def test_errors_and_reprs_never_show_the_key(px):
    assert KEY not in repr(sink(px))
    assert PhoenixSink.from_env(dry_run=True, environ={}).api is None
    with pytest.raises(PhoenixError, match="must be a URL"):
        PhoenixSink.from_env(environ={"PHOENIX_ENDPOINT": "localhost:6006"})
    bad = PhoenixSink(PhoenixAPI(px.url, "nope-" + KEY, per_minute=0))
    res = bad.post_scores([Score("fiden.verdict", True, "boolean", trace_id="T1")])
    assert res.rejected == 1 and KEY not in json.dumps(res.errors)
