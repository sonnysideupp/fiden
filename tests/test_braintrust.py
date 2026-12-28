"""`fiden import braintrust`: project logs (BTQL, one page per batch of traces), experiments and
datasets (`/fetch`, cursor pages that repeat older versions of a row) read through the shared client,
rebuilt as fiden traces with Braintrust's scores as feedback, and fiden's own write-back skipped.

The fake server (braintrust_fake.py) and its rows follow Braintrust's OpenAPI spec
(fixtures/braintrust/openapi.json, cut from github.com/braintrustdata/braintrust-openapi), which a
test below checks them against; `/btql` follows docs.braintrust.dev/api-reference/query. No real
account is used."""

import json

import pytest
from braintrust_fake import (
    DATASET,
    EXPERIMENT,
    EXPERIMENT_ROWS,
    KEY,
    LOGS,
    PROJECT,
    PROJECT_NAME,
    SPEC,
    T0,
    FakeBraintrust,
    Storage,
)

from fiden import cli
from fiden.tracing.braintrust_api import BraintrustAPI, BraintrustError, fetch
from fiden.tracing.codec import plain
from fiden.tracing.importers import detect, from_braintrust, import_file
from fiden.tracing.store import TraceStore

WEEK = 7 * 86400


@pytest.fixture
def bt():
    f = FakeBraintrust()
    yield f
    f.close()


def api(fake, **kw):
    kw.setdefault("per_minute", 0)
    return BraintrustAPI(fake.url, KEY, sleep=lambda s: None, **kw)


def bundle(fake, **kw):
    kw.setdefault("experiments", ["prompt-v2"])
    kw.setdefault("dataset", "refunds")
    return fetch(api(fake), PROJECT_NAME, T0 - WEEK, T0 + 3600, **kw)


def by_id(traces):
    return {t.trace_id: t for t in traces}


# -- the fixtures are the spec's shapes -----------------------------------------------------------------
def test_the_fake_rows_are_the_specs_shapes():
    for r in LOGS:
        SPEC.check(r, "ProjectLogsEvent")
    for r in EXPERIMENT_ROWS:
        SPEC.check(r, "ExperimentEvent")
    fake = FakeBraintrust()
    try:
        for r in fake.versions[f"dataset:{DATASET}"]:
            SPEC.check(r, "DatasetEvent")
        for e in fake.experiments:
            SPEC.check(e, "Experiment")
        SPEC.check(fake.projects[0], "Project")
        SPEC.check(fake.prompts["support-system"][0], "Prompt")
    finally:
        fake.close()


def test_the_checker_is_strict_about_fields_the_spec_does_not_name():
    assert SPEC.errors({**LOGS[0], "made_up": 1}, SPEC.ref("ProjectLogsEvent"))
    req = SPEC.request("POST", "/v1/project_logs/{project_id}/insert")
    assert not SPEC.errors({"events": [{"id": "a0", "_is_merge": True, "scores": {"x": 1}}]}, req)
    assert SPEC.errors({"events": [{"id": "a0", "comment": "no such field"}]}, req)


# -- the client ----------------------------------------------------------------------------------------
def test_fetch_reads_logs_experiments_and_datasets_through_every_page(bt):
    b = bundle(bt)
    assert b["source"] == "braintrust" and b["project"] == {"id": PROJECT, "name": PROJECT_NAME}
    # logs: the window keeps traces A, B and D (C started a month earlier), one page per two traces
    assert sorted({r["root_span_id"] for r in b["logs"]}) == ["sA", "sB", "sD"]
    queries = [r["body"]["query"] for r in bt.calls("POST", "/btql")]
    assert len(queries) == 2 and "OFFSET '2'" in queries[1] and "shape => 'traces'" in queries[0]
    assert (
        "created >= '2026-12-16T04:26:40.000Z'" in queries[0]
        and "created < '2026-12-23T05:26:40.000Z'" in queries[0]
    )
    # experiment and dataset rows: every /fetch page, older versions of a row dropped
    (exp,) = b["experiments"]
    assert exp["experiment"]["id"] == EXPERIMENT
    assert sorted(e["id"] for e in exp["events"]) == ["e0", "e1", "e2"]
    assert next(e for e in exp["events"] if e["id"] == "e1")["_xact_id"].endswith("101")
    assert len(bt.calls("POST", r"/v1/experiment/[^/]+/fetch")) >= 2
    assert sorted(r["id"] for r in b["datasets"][0]["events"]) == ["rec1", "rec2", "rec3"]
    assert not bt.invalid


def test_one_trace_and_a_span_cap(bt):
    b = fetch(api(bt), PROJECT, T0 - WEEK, trace="sA", experiments=None)
    assert {r["root_span_id"] for r in b["logs"]} == {"sA"}
    assert "root_span_id = 'sA'" in bt.calls("POST", "/btql")[0]["body"]["query"]
    b = fetch(api(bt), PROJECT, T0 - WEEK, T0 + 3600, max_spans=2)
    assert len(b["logs"]) == 2


def test_all_experiments_since_skip_the_ones_fiden_wrote(bt):
    said = []
    b = fetch(
        api(bt), PROJECT_NAME, T0 - WEEK, T0 + 3600, all_experiments=True, logs=False, progress=said.append
    )
    assert [e["experiment"]["name"] for e in b["experiments"]] == ["prompt-v2"]
    assert any("skipped 1 experiment fiden wrote" in m for m in said)
    assert not bt.calls("POST", "/btql")


def test_a_rate_limit_is_waited_out_and_the_key_never_printed(bt):
    bt.throttle = 2
    slept = []
    b = fetch(
        BraintrustAPI(bt.url, KEY, per_minute=0, sleep=slept.append), PROJECT_NAME, T0 - WEEK, T0 + 3600
    )
    assert b["logs"] and slept == [0.0, 0.0]  # Retry-After: 0
    with pytest.raises(BraintrustError) as e:
        fetch(BraintrustAPI(bt.url, "wrong-" + KEY, per_minute=0), PROJECT_NAME, T0 - WEEK)
    assert e.value.status == 401 and KEY not in str(e.value) and "BRAINTRUST_API_KEY" in str(e.value)
    assert KEY not in repr(api(bt))


def test_unknown_projects_and_experiments_are_named():
    fake = FakeBraintrust()
    try:
        with pytest.raises(BraintrustError, match="no project named 'nope'"):
            fetch(api(fake), "nope", T0 - WEEK)
        with pytest.raises(BraintrustError, match="no experiment named 'v9'"):
            fetch(api(fake), PROJECT_NAME, T0 - WEEK, experiments=["v9"])
    finally:
        fake.close()


def test_a_redirect_to_another_host_never_carries_the_key():
    """A large BTQL result is handed over from object storage (a 303 to another host, the cursor in
    x-amz-meta-bt_cursor): the client follows it, without the Authorization header."""
    fake = FakeBraintrust()
    storage = Storage(fake)
    fake.redirect_to = storage.url
    try:
        rows = api(fake).logs(PROJECT, T0 - WEEK, T0 + 3600)
        assert sorted({r["root_span_id"] for r in rows}) == ["sA", "sB", "sD"]
        assert len(storage.seen) == 2  # two pages: the cursor came through the storage header
        assert all("authorization" not in h for h in storage.seen)
        assert all(KEY not in json.dumps(h) for h in storage.seen)
    finally:
        storage.close()
        fake.close()


def test_the_key_and_url_come_from_the_environment():
    with pytest.raises(BraintrustError, match="set BRAINTRUST_API_KEY"):
        BraintrustAPI.from_env({})
    with pytest.raises(BraintrustError, match="must be a URL"):
        BraintrustAPI.from_env({"BRAINTRUST_API_KEY": KEY, "BRAINTRUST_API_URL": "api.braintrust.dev"})
    a = BraintrustAPI.from_env({"BRAINTRUST_API_KEY": KEY, "BRAINTRUST_ORG_NAME": "acme"})
    assert a.host == "https://api.braintrust.dev" and a.org_name == "acme"


# -- the mapping ---------------------------------------------------------------------------------------
def test_rows_rebuild_each_trace_with_kinds_usage_and_errors(bt):
    traces = by_id(from_braintrust([bundle(bt)], feedback="thumbs"))
    a = traces["a0"]
    assert (a.name, plain(a.inputs), plain(a.output)) == ("support", {"question": "refund order 7"},
                                                          {"answer": "Refund issued."})  # fmt: skip
    spans = {s.span_id: s for s in a.spans}
    assert sorted(spans) == [
        "a1",
        "a2",
        "a3",
    ]  # the task root is the run itself; the scorer's span is not the agent's
    llm, tool = spans["a1"], spans["a2"]
    assert (llm.kind, llm.name, llm.parent_id) == ("llm", "chat", None)  # the newest version of a1
    assert (
        llm.attrs["model"] == "claude-x" and llm.attrs["cost_usd"] == 0.0021 and llm.attrs["ttft_s"] == 0.25
    )
    usage = plain(llm.attrs["usage"])
    assert usage == {
        "input_tokens": 120,
        "output_tokens": 30,
        "total_tokens": 150,
        "input_details": {"cache_read": 100},
    }
    assert (tool.kind, tool.parent_id, tool.error) == ("tool", "a1", "order 7 already refunded")
    assert a.meta["container"] == f"project_logs:{PROJECT}" and a.meta["project"] == PROJECT
    assert a.meta["group"] == "braintrust-session:conv-1" and a.meta["tags"] == ["prod"]
    assert traces["d0"].meta["group"] == a.meta["group"]  # one conversation, one statistical unit
    b = traces["b0"]
    assert [s.kind for s in b.spans] == ["llm"]  # a bare model call is its own trace
    assert "c0" not in traces  # outside the window


def test_scores_are_feedback_and_fidens_own_never_are(bt):
    traces = by_id(from_braintrust([bundle(bt)], feedback="thumbs"))
    a, b = traces["a0"], traces["b0"]
    assert a.passed is False and b.passed is True
    assert "fiden_verdict" not in json.dumps(a.outcome) and "Helpful" not in json.dumps(a.outcome)
    assert traces["e2"].passed is None  # no thumbs on experiment rows: unscored, not failed
    exp = by_id(from_braintrust([bundle(bt)], feedback="accuracy"))
    assert exp["e0"].passed is False and exp["e2"].passed is True


def test_experiments_and_datasets_give_expected_outputs(bt):
    traces = by_id(from_braintrust([bundle(bt)]))
    e0, e2, b0 = traces["e0"], traces["e2"], traces["b0"]
    assert e0.meta["experiment"] == {"id": EXPERIMENT, "name": "prompt-v2"}
    assert e0.meta["container"] == f"experiment:{EXPERIMENT}"
    assert e0.outcome["expected"] == {"answer": "Refunded."}  # the row's own
    assert e2.outcome["expected"] == "hello"  # from the dataset record it ran (origin)
    assert e2.meta["dataset"] == {"id": DATASET, "record": "rec2", "name": "refunds"}
    assert b0.outcome["expected"] == "no" and b0.meta["dataset"]["record"] == "rec3"  # curated from it
    assert "f0" not in traces  # fiden's experiment


# -- files and the command line ------------------------------------------------------------------------
def test_saved_bundles_fetch_pages_and_rows_are_detected(bt, tmp_path):
    b = bundle(bt)
    assert detect([b]) == "braintrust"
    page = {"events": EXPERIMENT_ROWS, "cursor": "x"}
    assert detect([page]) == "braintrust" and detect(LOGS) == "braintrust"
    (tmp_path / "raw.json").write_text(json.dumps(b))
    fmt, traces = import_file(str(tmp_path / "raw.json"), None, "thumbs", 0.5, None)
    assert fmt == "braintrust" and {"a0", "b0", "e0"} <= {t.trace_id for t in traces}
    rows = from_braintrust([page])
    assert {t.trace_id for t in rows} == {"e0", "e2"}


def test_fiden_import_braintrust_end_to_end(bt, tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("BRAINTRUST_API_KEY", KEY)
    monkeypatch.setenv("BRAINTRUST_API_URL", bt.url)
    monkeypatch.setenv("BRAINTRUST_PROJECT", PROJECT_NAME)
    since = "2026-12-16"
    args = ["import", "braintrust", "--since", since, "--experiment", "prompt-v2", "--experiment",
            "fiden-gate-g1-candidate", "--dataset", "refunds", "--feedback", "thumbs", "--out", "t.jsonl",
            "--rate", "0", "--save-raw", "raw.json"]  # fmt: skip
    assert cli.main(args) == 0
    out = capsys.readouterr().out
    assert KEY not in out
    assert "skipped 1 experiment fiden wrote" in out and "imported" in out
    ids = {t.trace_id for t in TraceStore(tmp_path / "t.jsonl")}
    assert {"a0", "b0", "d0", "e0", "e2"} <= ids and "f0" not in ids
    assert cli.main(args) == 0  # again: nothing new
    assert "already there" in capsys.readouterr().out
    assert cli.main(["import", str(tmp_path / "raw.json"), "--out", "t2.jsonl"]) == 0
    assert {t.trace_id for t in TraceStore(tmp_path / "t2.jsonl")} == ids


def test_the_command_needs_a_project_and_a_key(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("BRAINTRUST_PROJECT", raising=False)
    monkeypatch.setenv("BRAINTRUST_API_KEY", KEY)
    with pytest.raises(SystemExit, match="--project"):
        cli.main(["import", "braintrust", "--out", "t.jsonl"])
    monkeypatch.delenv("BRAINTRUST_API_KEY")
    with pytest.raises(SystemExit, match="BRAINTRUST_API_KEY"):
        cli.main(["import", "braintrust", "--project", "x", "--out", "t.jsonl"])
