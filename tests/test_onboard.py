"""fiden start, doctor and verify, end to end through the CLI, against local fake servers that speak
the Langfuse, LangSmith and Phoenix APIs (shapes from tests/fixtures/<platform>) and local files. No
real provider, no key, no network."""

import csv
import json
import random
import threading
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from fiden import cli
from fiden.evals.power import cases_needed, detectable_lift, needed_groups, paired_power
from fiden.evals.stats import paired_compare, shows_improvement
from fiden.onboard import platforms as registry
from fiden.onboard.platforms import Platform, Window
from fiden.tracing.codec import encode
from fiden.tracing.coverage import coverage
from fiden.tracing.importers import from_langfuse, from_langsmith, from_phoenix
from fiden.tracing.span import Span, Trace
from fiden.tracing.store import TraceStore

FIX = Path(__file__).parent / "fixtures"
PLATFORM_ENV = (
    "LANGFUSE_PUBLIC_KEY", "LANGFUSE_SECRET_KEY", "LANGFUSE_HOST", "LANGSMITH_API_KEY", "LANGCHAIN_API_KEY",
    "LANGSMITH_ENDPOINT", "LANGCHAIN_ENDPOINT", "LANGSMITH_PROJECT", "LANGCHAIN_PROJECT", "LANGSMITH_WORKSPACE_ID",
    "PHOENIX_API_KEY", "PHOENIX_ENDPOINT", "PHOENIX_COLLECTOR_ENDPOINT", "PHOENIX_BASE_URL", "PHOENIX_PROJECT",
    "PHOENIX_PROJECT_NAME", "ANTHROPIC_API_KEY", "OPENAI_API_KEY", "FIDEN_API_KEY", "BRAINTRUST_API_KEY",
    "BRAINTRUST_API_URL", "BRAINTRUST_ORG_NAME", "BRAINTRUST_PROJECT",
)  # fmt: skip
SECRET = "sk-lf-SECRET-never-printed"


@pytest.fixture(autouse=True)
def clean_env(monkeypatch, tmp_path):
    for k in PLATFORM_ENV:
        monkeypatch.delenv(k, raising=False)
    monkeypatch.chdir(tmp_path)


class Fake:
    """A local HTTP server: `routes` maps (method, path) to fn(query, body) -> (status, json body).
    Every request is recorded."""

    def __init__(self, routes):
        self.routes, self.requests = routes, []
        fake = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def _serve(self, method):
                url = urllib.parse.urlsplit(self.path)
                n = int(self.headers.get("Content-Length") or 0)
                body = json.loads(self.rfile.read(n)) if n else None
                fake.requests.append({"method": method, "path": url.path, "headers": dict(self.headers)})
                route = fake.routes.get((method, urllib.parse.unquote(url.path)))
                code, out = (
                    (404, {"message": "not found"})
                    if route is None
                    else route(urllib.parse.parse_qs(url.query), body)
                )
                data = json.dumps(out).encode()
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def do_GET(self):
                self._serve("GET")

            def do_POST(self):
                self._serve("POST")

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def close(self):
        self.server.shutdown()
        self.server.server_close()


def run_cli(capsys, *argv):
    code = cli.main(list(argv))
    out, err = capsys.readouterr()
    return code, out, err


# -- power ----------------------------------------------------------------------------------------------


def test_power_without_regressions_is_the_gates_exact_rule():
    from fiden.evals.gate import GatePolicy

    need = needed_groups(40, GatePolicy())
    assert paired_power(40, 1.0) == 1.0 and need == 5
    assert detectable_lift(4) is None  # under 5 groups nothing can be accepted
    assert cases_needed(0.05) < cases_needed(0.075, 0.025) < cases_needed(0.04, 0.02)  # churn costs cases
    assert cases_needed(0.10, 0.10) is None  # no net improvement: no number of cases shows one
    # 10% of groups worse is no limit of its own (the gate tests significance, not a share): more cases
    # of a noisy net gain get there, just later than for a clean one
    assert cases_needed(0.06) < cases_needed(0.16, 0.10) < 1000


def test_power_matches_a_simulation_of_the_gate():
    rng = random.Random(3)

    def simulated(n, win, loss, reps=200):
        accepted = 0
        for _ in range(reps):
            b, c = {}, {}
            for i in range(n):
                u = rng.random()
                b[str(i)], c[str(i)] = (0, 1) if u < win else (1, 0) if u < win + loss else (1, 1)
            r = paired_compare(b, c, resamples=400)
            accepted += shows_improvement(r, 0.0, 0.95) and r.losses <= 0.10 * r.n  # the gate's rule
        return accepted / reps

    for n, win, loss in ((80, 0.15, 0.05), (60, 0.10, 0.0)):
        assert abs(paired_power(n, win, loss) - simulated(n, win, loss)) < 0.12


# -- replay coverage ------------------------------------------------------------------------------------


def _trace(tid, tools, passed=True, detail=None, **kw):
    spans = [Span(f"{tid}-{i}", None, name, "tool", encode(args), encode(out), err)
             for i, (name, args, out, err) in enumerate(tools)]  # fmt: skip
    outcome = {"passed": passed, "score": float(passed)} if passed is not None else {}
    if detail:
        outcome["detail"] = detail
    return Trace(tid, "agent", encode(kw.get("inputs", {"q": tid})), encode(kw.get("output", "ok")), spans=spans,
                 outcome=outcome, case_id=kw.get("case_id"), meta=kw.get("meta", {}))  # fmt: skip


def test_coverage_finds_cut_missing_and_capped_results():
    capped = [_trace(f"c{i}", [("search", {"q": i}, "x" * 1990 + f"{i:010d}", None)]) for i in range(3)]
    traces = capped + [
        _trace("m", [("lookup", {"id": 1}, None, None)]),
        _trace("t", [("lookup", {"id": 2}, "a long page ... [truncated]", None)]),
        _trace("e", [("lookup", {"id": 3}, None, "Timeout")]),
        _trace("ok", [("lookup", {"id": 4}, {"plan": "pro"}, None)]),
    ]
    cov = coverage(traces)
    assert (cov.calls, cov.replayable, cov.truncated, cov.missing_output) == (7, 2, 4, 1)
    assert cov.caps == [2000] and cov.worst_tools()[0][0] == "search"


def test_coverage_does_not_call_one_result_fetched_three_times_a_cap():
    page = "same page " * 50
    cov = coverage([_trace(f"t{i}", [("read", {"p": 1}, page, None)]) for i in range(3)])
    assert cov.caps == [] and cov.replayable == 3


# -- verify ---------------------------------------------------------------------------------------------


def write_csv(path, rows):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    return str(path)


def ab(tmp_path, pattern, ids=True):
    """Two CSVs from a list of (A, B) per-case scores."""
    rows = [({"case_id": f"c{i}"} if ids else {}) | {"input": f"question {i}"} for i in range(len(pattern))]
    a = write_csv(tmp_path / "a.csv", [r | {"accuracy": p[0]} for r, p in zip(rows, pattern, strict=True)])
    b = write_csv(tmp_path / "b.csv", [r | {"accuracy": p[1]} for r, p in zip(rows, pattern, strict=True)])
    return a, b


def test_verify_a_naive_gain_that_is_not_shown(tmp_path, capsys):
    # +6 pts on a dashboard: 3 more cases pass of 50, from 7 better and 4 worse
    a, b = ab(tmp_path, [(1, 1)] * 23 + [(0, 0)] * 16 + [(0, 1)] * 7 + [(1, 0)] * 4)
    code, out, _ = run_cli(capsys, "verify", a, b)
    assert code == 2
    assert "your dashboard says +6.0 pts (54.0 -> 60.0" in out
    # decided as the default gate design decides: paired-v2's one-sided permutation test
    assert ("fiden: not shown to help (+6.0 pts, one-sided 95% bounds [\u22124.5, +17.4], permutation p = 0.27)"
            in out)  # fmt: skip
    assert "sign test" not in out
    assert "7 cases better, 4 worse, 39 the same, of 50 paired" in out
    assert "about 405 paired cases (you have 50)" in out  # gate-statistics.md: "about 405" under paired-v2
    data = json.loads(run_cli(capsys, "verify", a, b, "--json")[1])
    m = data["metrics"][0]
    assert m["verdict"] == "not shown to help" and m["paired"]["wins"] == 7 and m["cases_needed_80"] == 405
    assert m["design"] == "paired-v2" and abs(m["test"]["p"] - 0.27) < 0.01
    assert abs(m["dashboard"]["delta"] - 0.06) < 1e-9


def test_verify_has_no_limit_on_the_share_of_cases_made_worse(tmp_path, capsys):
    # the permutation test passes with 8 of 60 cases (13%) worse: a net gain on a noisy agent, shown, as
    # the gate shows it (fiden 0.1's "at most 10% worse" blocked it, whatever the evidence)
    a, b = ab(tmp_path, [(1, 1)] * 10 + [(0, 0)] * 12 + [(0, 1)] * 30 + [(1, 0)] * 8)
    code, out, _ = run_cli(capsys, "verify", a, b, "--quiet")
    assert code == 0 and "fiden: shown to help" in out and "the gate's limit" not in out
    # 8 better and 5 worse of 50: not shown, and more such cases would show it
    a, b = ab(tmp_path, [(1, 1)] * 22 + [(0, 0)] * 15 + [(0, 1)] * 8 + [(1, 0)] * 5)
    code, out, _ = run_cli(capsys, "verify", a, b, "--quiet")
    assert (
        code == 2
        and "to show a change this size at 80% power: about" in out
        and "the gate's limit" not in out
    )


def test_verify_decides_as_the_gate_does_on_the_permutation_test_not_the_sign_test(tmp_path, capsys):
    # 6 cases fixed outright, 6 a tenth worse: as many better as worse, so paired-v1's sign test (p = 0.61)
    # can't show it, while the default gate's permutation test on the differences does (p = 0.016)
    a, b = ab(tmp_path, [(0, 1)] * 6 + [(0.5, 0.4)] * 6 + [(1, 1)] * 8)
    code, out, _ = run_cli(capsys, "verify", a, b, "--quiet")
    assert code == 0 and "fiden: shown to help (+27.0 pts" in out and "permutation p = 0.016" in out
    code, out, _ = run_cli(capsys, "verify", b, a, "--quiet")  # mirrored: the same test, the other way
    assert (
        code == 1
        and "fiden: shown to hurt (\u221227.0 pts" in out
        and "permutation p = 0.016, B worse" in out
    )


def test_verify_shown_to_help_and_shown_to_hurt(tmp_path, capsys):
    a, b = ab(tmp_path, [(1, 1)] * 20 + [(0, 1)] * 12)
    code, out, _ = run_cli(capsys, "verify", a, b, "--quiet")
    assert code == 0 and "fiden: shown to help" in out and "80% power" not in out
    code, out, _ = run_cli(capsys, "verify", b, a, "--quiet")
    assert code == 1 and "fiden: shown to hurt" in out


def test_verify_shows_hurt_at_the_gate_s_harm_level_not_at_alpha(tmp_path, capsys):
    """5 cases worse, none better: the mirrored p is about 1/32, under 0.05 but over the harm level
    0.025, so B is not shown to hurt (as the gate would not REJECT it)."""
    a, b = ab(tmp_path, [(1, 0)] * 5 + [(1, 1)] * 20 + [(0, 0)] * 10)
    code, out, _ = run_cli(capsys, "verify", a, b, "--quiet")
    assert code == 2 and "shown to hurt" not in out.replace("not shown to hurt", ""), out


def test_verify_pairs_by_input_averages_repetitions_and_counts_crashes(tmp_path, capsys):
    a = write_csv(
        tmp_path / "a.csv", [{"input": "q1", "s": 1}, {"input": "q2", "s": 0}, {"input": "q3", "s": 1}]
    )
    b = write_csv(tmp_path / "b.csv", [
        {"input": "q1", "s": 1, "error": ""}, {"input": "q1", "s": 0, "error": ""},  # two repetitions: 0.5
        {"input": "q2", "s": "", "error": "TimeoutError"},  # crashed: counts as 0
        {"input": "q4", "s": 1, "error": ""},  # only in B: left out
    ])  # fmt: skip
    code, out, _ = run_cli(capsys, "verify", a, b, "--json", "--quiet")
    data = json.loads(out)
    assert data["paired_by"] == "input" and data["paired_cases"] == 2
    m = data["metrics"][0]
    assert m["paired"]["baseline"] == 0.5 and m["paired"]["candidate"] == 0.25
    assert m["crashed_runs"] == 1 and m["repetitions_averaged"] and m["only_b"] == 1


def test_verify_reads_json_rows_score_maps_and_traces(tmp_path, capsys):
    rows = [{"id": f"c{i}", "scores": {"helpful": i % 2, "safe": 1}} for i in range(10)]
    (tmp_path / "a.jsonl").write_text("\n".join(json.dumps(r) for r in rows))
    (tmp_path / "b.json").write_text(json.dumps({f"c{i}": 1 for i in range(10)}))
    code, out, err = run_cli(capsys, "verify", str(tmp_path / "a.jsonl"), str(tmp_path / "b.json"))
    assert code == 4 and "share no score" in err  # helpful/safe vs score
    traces = tmp_path / "t.jsonl"
    TraceStore(traces).save_all([_trace(f"t{i}", [], passed=bool(i % 3), case_id=f"c{i}") for i in range(10)])
    code, out, err = run_cli(capsys, "verify", str(traces), str(traces), "--metric", "score", "--quiet")
    assert code == 2 and "no difference shown" in out and "10 cases in both" in out
    code, _, err = run_cli(
        capsys, "verify", str(tmp_path / "a.jsonl"), str(tmp_path / "a.jsonl"), "--metric", "x"
    )
    assert code == 4 and "on both: helpful, safe" in err


def test_verify_demo_needs_nothing(capsys):
    code, out, _ = run_cli(capsys, "verify", "--demo", "--quiet")
    assert code == 2 and "your dashboard says +6.0 pts" in out and "not shown to help" in out


def test_verify_names_each_file_once(capsys):
    code, out, err = run_cli(capsys, "verify", "--demo")
    assert code == 2 and (out + err).count("baseline.csv") == 1 and (out + err).count("candidate.csv") == 1


def langfuse_experiment_server(scores_comment=None):
    def item(i, exp, trace):
        return {"id": f"ei-{exp}-{i}", "traceId": trace, "startTime": "2026-12-20T10:01:00.000Z",
                "endTime": "2026-12-20T10:01:02.000Z", "level": "DEFAULT", "environment": "sdk-experiment",
                "experimentId": f"exp-{exp}", "experimentName": f"prompt {exp}", "experimentItemId": f"item-{i}",
                "experimentDatasetId": "ds-1", "input": json.dumps(f"question {i}"), "output": json.dumps("answer"),
                "expectedOutput": json.dumps("gold")}  # fmt: skip

    pattern = [(1, 1)] * 22 + [(0, 0)] * 15 + [(0, 1)] * 8 + [(1, 0)] * 5
    items, scores = [], []
    for i, p in enumerate(pattern):
        for exp, v in (("v4", p[0]), ("v5", p[1])):
            tid = f"T-{exp}-{i}"
            items.append(item(i, exp, tid))
            scores.append({"id": f"s-{tid}", "name": "correctness", "dataType": "NUMERIC", "value": v,
                           "comment": scores_comment, "timestamp": "2026-12-20T10:05:00.000Z",
                           "subject": {"kind": "trace", "id": tid}})  # fmt: skip
    scores.append({"id": "s-other", "name": "correctness", "value": 0, "dataType": "NUMERIC",
                   "subject": {"kind": "trace", "id": "unrelated"}, "timestamp": "2026-12-20T10:05:00.000Z"})  # fmt: skip
    return Fake({
        ("GET", "/api/public/experiment-items"): lambda q, b: (200, {"data": items, "meta": {}}),
        ("GET", "/api/public/v3/scores"): lambda q, b: (200, {"data": scores, "meta": {}}),
    })  # fmt: skip


def test_verify_langfuse_experiments(monkeypatch, capsys):
    fake = langfuse_experiment_server()
    try:
        monkeypatch.setenv("LANGFUSE_PUBLIC_KEY", "pk-lf-test")
        monkeypatch.setenv("LANGFUSE_SECRET_KEY", SECRET)
        monkeypatch.setenv("LANGFUSE_HOST", fake.url)
        code, out, err = run_cli(capsys, "verify", "langfuse:prompt v4", "langfuse:exp-v5", "--rate", "0")
    finally:
        fake.close()
    assert code == 2, err
    assert "A = Langfuse experiment 'prompt v4'" in out and "50 cases in both, matched by id" in out
    assert "your dashboard says +6.0 pts" in out and "not shown to help" in out
    assert SECRET not in out + err
    assert all(r["method"] == "GET" for r in fake.requests)  # verify only reads


def test_verify_langfuse_unknown_experiment_lists_what_exists(monkeypatch, capsys):
    fake = langfuse_experiment_server()
    try:
        monkeypatch.setenv("LANGFUSE_PUBLIC_KEY", "pk-lf-test")
        monkeypatch.setenv("LANGFUSE_SECRET_KEY", SECRET)
        monkeypatch.setenv("LANGFUSE_HOST", fake.url)
        code, _, err = run_cli(capsys, "verify", "langfuse:prompt v9", "langfuse:prompt v5", "--rate", "0")
    finally:
        fake.close()
    assert code == 4 and "no Langfuse experiment named 'prompt v9'" in err and "prompt v4, prompt v5" in err


def test_verify_langsmith_experiments(monkeypatch, capsys):
    pattern = [(1, 1)] * 10 + [(0, 1)] * 7
    projects = {
        "exp-a": "b3f1c0de-0000-4000-8000-00000000000a",
        "exp-b": "b3f1c0de-0000-4000-8000-00000000000b",
    }
    runs = {pid: [] for pid in projects.values()}
    feedback = []
    for i, p in enumerate(pattern):
        for side, pid in enumerate(projects.values()):
            rid = f"0194{side:04d}-0000-7000-8000-{i:012d}"
            runs[pid].append({"id": rid, "name": "target", "run_type": "CHAIN", "status": "SUCCESS",
                              "start_time": "2026-12-20T10:04:00.000Z", "end_time": "2026-12-20T10:04:01.000Z",
                              "trace_id": rid, "parent_run_ids": [], "is_root": True, "project_id": pid,
                              "dotted_order": f"20261220T100400000000Z{rid}", "inputs": {"question": f"q{i}"},
                              "outputs": {"answer": "a"}, "reference_example_id": f"ex-{i}", "metadata": {}})  # fmt: skip
            feedback.append({"id": f"f-{rid}", "key": "correct", "score": p[side], "run_id": rid, "trace_id": rid,
                             "session_id": pid, "created_at": "2026-12-20T10:05:00.000Z",
                             "modified_at": "2026-12-20T10:05:00.000Z", "comment": "graded"})  # fmt: skip

    def sessions(q, b):
        name = q["name"][0]
        return 200, {
            "items": [{"id": projects[name], "name": name}] if name in projects else [],
            "next_cursor": None,
        }

    def query(q, b):
        return 200, {"items": runs[b["project_ids"][0]], "next_cursor": None}

    def fb(q, b):
        pid = q["session"][0]
        return 200, [f for f in feedback if f["session_id"] == pid][int(q["offset"][0]) :][
            : int(q["limit"][0])
        ]

    fake = Fake({("GET", "/api/v2/sessions"): sessions, ("POST", "/api/v2/runs/query"): query,
                 ("GET", "/api/v1/feedback"): fb})  # fmt: skip
    try:
        monkeypatch.setenv("LANGSMITH_API_KEY", "lsv2-test-key")
        monkeypatch.setenv("LANGSMITH_ENDPOINT", fake.url)
        code, out, err = run_cli(
            capsys, "verify", "langsmith:exp-a", "langsmith:exp-b", "--rate", "0", "--quiet"
        )
    finally:
        fake.close()
    assert code == 0, err
    assert "17 cases in both, matched by id" in out and "fiden: shown to help" in out


def test_verify_phoenix_experiments(monkeypatch, capsys):
    data = json.loads((FIX / "phoenix" / "datasets.json").read_text())
    ds = data["dataset"]
    exps = [
        dict(data["experiments"][0], id="EXP-A", name="baseline"),
        dict(data["experiments"][0], id="EXP-B", name="candidate"),
    ]
    pattern = [(1, 1)] * 6 + [(0, 1)] * 2 + [(1, 0)] * 1

    def runs_of(side):
        return [dict(data["runs"][0], example_id=f"ex-{i}", trace_id=None, input={"question": f"q{i}"},
                     annotations=[dict(data["runs"][0]["annotations"][0], score=float(p[side]), explanation="ok")])
                for i, p in enumerate(pattern)]  # fmt: skip

    fake = Fake({
        ("GET", "/v1/datasets"): lambda q, b: (200, {"data": [ds], "next_cursor": None}),
        ("GET", f"/v1/datasets/{ds['id']}/experiments"): lambda q, b: (200, {"data": exps, "next_cursor": None}),
        ("GET", "/v1/experiments/EXP-A/json"): lambda q, b: (200, runs_of(0)),
        ("GET", "/v1/experiments/EXP-B/json"): lambda q, b: (200, runs_of(1)),
    })  # fmt: skip
    try:
        monkeypatch.setenv("PHOENIX_ENDPOINT", fake.url)
        code, out, err = run_cli(
            capsys, "verify", "phoenix:refunds/baseline", "phoenix:EXP-B", "--rate", "0", "--quiet"
        )
    finally:
        fake.close()
    assert code == 2, err
    assert "9 cases in both" in out and "2 cases better, 1 worse" in out and "correctness" in out


# -- importers: what verify and start need from them ------------------------------------------------------


def test_langfuse_items_without_observations_become_traces_with_reasons():
    item = json.loads((FIX / "langfuse" / "experiment_items_page1.json").read_text())["data"][0]
    score = {"id": "s", "name": "correctness", "dataType": "NUMERIC", "value": 0, "comment": "wrong date",
             "timestamp": "2026-12-20T10:05:00.000Z", "subject": {"kind": "trace", "id": item["traceId"]}}  # fmt: skip
    (t,) = from_langfuse([{"source": "langfuse", "experimentItems": [item], "scores": [score]}])
    assert t.trace_id == "T2" and t.meta["experiment"]["item"] == "item-8" and t.spans == []
    assert (
        t.outcome["feedback"] == {"correctness": 0.0}
        and t.outcome["feedback_reasons"]["correctness"] == "wrong date"
    )
    assert t.outcome["expected"] == "Order 8 was refunded on Dec 3."


def test_platform_reasons_are_imported():
    runs = json.loads((FIX / "langsmith" / "runs_page1.json").read_text())["items"]
    root = next(r for r in runs if r.get("is_root") and r["status"] == "SUCCESS")
    fb = {"id": "f", "key": "correct", "score": 0, "comment": "cites the wrong policy", "run_id": root["id"],
          "trace_id": root["trace_id"], "created_at": "2026-12-20T10:05:00.000Z"}  # fmt: skip
    traces = from_langsmith([{"runs": runs, "feedback": [fb]}])
    t = next(t for t in traces if t.trace_id == root["trace_id"])
    assert t.outcome["feedback_reasons"]["correct"] == "cites the wrong policy"
    bundle = json.loads((FIX / "phoenix" / "datasets.json").read_text())
    entry = {
        "dataset": bundle["dataset"],
        "experiments": [{"experiment": bundle["experiments"][0], "runs": bundle["runs"]}],
    }
    ph = [t for t in from_phoenix([{"source": "phoenix", "datasets": [entry]}]) if t.trace_id == "E1"]
    assert ph[0].outcome["feedback_reasons"] == {"correctness": "matches"}


# -- start ----------------------------------------------------------------------------------------------


def test_start_cuts_a_long_failure_type_at_a_word(capsys):
    _, out, _ = run_cli(capsys, "start", "--demo")
    assert "the billing policy it retrieved says 30 days…" in out  # was "... says 30 days. Wro…"
    assert "is not supported by the tool…" in out


def test_start_demo_reports_every_section(tmp_path, capsys):
    code, out, err = run_cli(capsys, "start", "--demo")
    assert code == 0
    assert out.startswith("fiden start: 150 traces from the bundled demo")
    assert "verdicts: score 'correctness'" in out and "44 of 150 runs failed" in out
    assert "after: tool get_account returned" in out and "in 12/12 failing runs, 0/106 passing" in out
    assert "10 of them cite facts that are in the agent's tool results" in out
    assert "could certify a fix of" in out and "to certify +5 pts: about" in out
    assert "16 results stop at exactly 2,000 characters" in out
    assert out.count("\n  fiden ") == 3 and "fiden verify --demo" in out
    assert "Sent: nothing; no model calls." in out
    assert "[1/5] reading traces" in err and "[5/5]" in err
    report = json.loads((tmp_path / ".fiden" / "start" / "report.json").read_text())
    assert report["failed"] == 44 and report["coverage"]["truncated"] == 16
    assert len(TraceStore(tmp_path / ".fiden" / "start" / "traces.jsonl").load()) == 150


def test_start_on_a_local_file_audits_fd_llm_judge_verdicts(tmp_path, capsys):
    page = "The default max_iter is 25. " + "Other settings follow. " * 40
    traces = [
        _trace(f"t{i}", [("search_docs", {"q": "max_iter"}, page, None)], passed=i % 2 == 0, case_id=f"c{i % 6}",
               detail=None if i % 2 == 0 else "The default of 25 is not supported by the docs shown.",
               output="The default is 25.", meta={"verdict": "judged"})
        for i in range(12)
    ]  # fmt: skip
    path = tmp_path / "runs.jsonl"
    TraceStore(path).save_all(traces)
    code, out, _ = run_cli(capsys, "start", "--traces", str(path), "--quiet")
    assert code == 0
    assert "verdicts: the verdicts recorded in the traces" in out and "6 of 12 runs failed" in out
    assert "6 of 6 failed verdicts say support was missing; 6 of them cite facts" in out
    assert "the judge's input (fd.llm_judge's default view" in out and "it sees 100% of the facts" in out
    assert "6 case groups" in out


def test_start_errors_say_what_to_do(tmp_path, capsys):
    # a setup error is a usage error (64): it was 2, which reads as INCONCLUSIVE
    code, _, err = run_cli(capsys, "start")
    assert code == 64 and "no trace platform is configured" in err and "LANGFUSE_PUBLIC_KEY" in err
    assert "fiden start --demo" in err
    code, _, err = run_cli(capsys, "start", "--demo", "--feedback", "thumbs")
    assert code == 64 and "no trace has a score named 'thumbs'" in err and "correctness" in err
    code, _, err = run_cli(capsys, "start", "langfuse")
    assert code == 64 and "Langfuse is not configured" in err


def test_start_and_import_exit_70_when_the_platform_cannot_be_reached(tmp_path, capsys, monkeypatch):
    import socket

    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()  # nothing listens: refused
    monkeypatch.setenv("LANGFUSE_HOST", f"http://127.0.0.1:{port}")
    monkeypatch.setenv("LANGFUSE_PUBLIC_KEY", "pk-lf-test")
    monkeypatch.setenv("LANGFUSE_SECRET_KEY", "sk-lf-test")
    monkeypatch.setattr("time.sleep", lambda s: None)
    for argv in (["start", "langfuse"], ["import", "langfuse", "--out", str(tmp_path / "t.jsonl")]):
        code = cli.run(argv)  # the installed command: its exit-code mapping included
        err = capsys.readouterr().err
        assert code == 70 and "Connection refused" in err and "Traceback" not in err, (argv, err)


def langfuse_trace_server():
    pages = [
        json.loads((FIX / "langfuse" / f).read_text())["data"]
        for f in ("observations_page1.json", "observations_page3.json")
    ]
    scores = [
        s
        for f in ("scores_page1.json", "scores_page2.json")
        for s in json.loads((FIX / "langfuse" / f).read_text())["data"]
    ]
    return Fake({
        ("GET", "/api/public/v2/observations"): lambda q, b: (200, {"data": pages[0] + pages[1], "meta": {}}),
        ("GET", "/api/public/v3/scores"): lambda q, b: (200, {"data": scores, "meta": {}}),
    })  # fmt: skip


def test_start_detects_langfuse_and_keeps_content_local(monkeypatch, tmp_path, capsys):
    fake = langfuse_trace_server()
    try:
        monkeypatch.setenv("LANGFUSE_PUBLIC_KEY", "pk-lf-test")
        monkeypatch.setenv("LANGFUSE_SECRET_KEY", SECRET)
        monkeypatch.setenv("LANGFUSE_HOST", fake.url)
        monkeypatch.setenv("LANGSMITH_API_KEY", "lsv2-also")  # configured too: named, not read
        code, out, err = run_cli(capsys, "start", "--rate", "0", "--since", "3650d")
    finally:
        fake.close()
    assert code == 0, err
    assert f"traces from Langfuse ({fake.url})" in out and "also configured: langsmith" in out
    assert "fiden verify langfuse:BASELINE langfuse:CANDIDATE" in out
    assert SECRET not in out + err
    assert {r["method"] for r in fake.requests} == {"GET"}  # read only: nothing was sent
    assert (tmp_path / ".fiden" / "start" / "traces.jsonl").exists()


JUDGE = """
import json


class Chat:
    calls = 0

    def complete(self, messages, **kw):
        Chat.calls += 1
        prompt = messages[-1]["content"]
        verdict = "fail" if "refund" in prompt else "pass"
        return json.dumps({"reasoning": "scripted", "verdict": verdict, "problem": "refund" if verdict == "fail" else "",
                           "confidence": 0.9})
"""


def test_start_with_a_scripted_judge_then_cached(tmp_path, capsys):
    (tmp_path / "judge.py").write_text(JUDGE)
    traces = [_trace(f"t{i}", [("lookup", {"id": i}, f"record {i}", None)], passed=None,
                     inputs={"q": "refund please" if i < 4 else "hello"}) for i in range(10)]  # fmt: skip
    path = tmp_path / "unscored.jsonl"
    TraceStore(path).save_all(traces)
    args = ("start", "--traces", str(path), "--judge", "judge.py:Chat")
    code, out, err = run_cli(capsys, *args)
    assert code == 0 and "4 of 10 runs failed" in out and "fiden's judge on up to 50 unscored traces" in out
    assert "judged 10 of 10 (0 from the cache)" in err
    assert "Sent: 11 model calls (judge, failure labels), through the [privacy] filter; nothing else" in out
    assert "the judge's input (the judge this run used)" in out
    code, out, err = run_cli(
        capsys, *args
    )  # the verdicts come from the cache; only the labels are asked again
    assert code == 0 and "4 of 10 runs failed" in out and "judged 10 of 10 (10 from the cache)" in err
    assert "Sent: 1 model call (judge, failure labels)" in out


# -- the registry ---------------------------------------------------------------------------------------


def test_a_registered_platform_is_found_and_used(monkeypatch, capsys):
    rows = [_trace(f"x{i}", [], passed=i % 4 != 0, case_id=f"c{i}") for i in range(8)]
    exp = {
        "old": [_trace(f"o{i}", [], passed=i < 3, case_id=f"c{i}") for i in range(8)],
        "new": [_trace(f"n{i}", [], passed=True, case_id=f"c{i}") for i in range(8)],
    }
    from fiden.plugins import PLATFORMS

    monkeypatch.setattr(PLATFORMS, "_registered", {})
    monkeypatch.setattr(PLATFORMS, "_loaded", dict(PLATFORMS._loaded))
    registry.register(Platform("acme", "Acme Traces", secrets=("ACME_KEY",), required=(("ACME_KEY",),),
                               setup="export ACME_KEY=...", experiment_syntax="acme:<run>",
                               recent=lambda w: rows, experiment=lambda name, w: exp[name]))  # fmt: skip
    monkeypatch.setenv("ACME_KEY", "k")
    code, out, _ = run_cli(capsys, "start", "--quiet")
    assert code == 0 and "8 traces from Acme Traces (acme)" in out and "2 of 8 runs failed" in out
    code, out, _ = run_cli(capsys, "verify", "acme:old", "acme:new", "--quiet")
    assert code == 0 and "A = Acme Traces experiment 'old'" in out and "5 cases better, 0 worse" in out
    assert [p.name for p in registry.detect()] == ["acme"]
    assert registry.get("acme").configured() and not registry.get("langfuse").configured()


def test_platform_window_default_reads_os_environ(monkeypatch):
    monkeypatch.setenv("LANGFUSE_HOST", "http://example.invalid")
    assert Window(0).env["LANGFUSE_HOST"] == "http://example.invalid"


# -- doctor ---------------------------------------------------------------------------------------------


def test_doctor_in_an_empty_directory_warns_with_fixes(capsys):
    code, out, _ = run_cli(capsys, "doctor")
    assert code == 0
    assert out.startswith("PASS  python: Python 3.")
    assert "WARN  fiden.toml: none" in out and "fix: fiden init" in out
    assert "WARN  platforms: no trace platform configured" in out
    assert "WARN  project: none configured" in out
    assert out.rstrip().endswith("0 failed")


def test_doctor_never_prints_a_key_and_flags_half_set_platforms(monkeypatch, capsys):
    monkeypatch.setenv("LANGFUSE_SECRET_KEY", SECRET)
    monkeypatch.setenv("LANGSMITH_API_KEY", "lsv2-VALUE-never-printed")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-VALUE-never-printed")
    code, out, _ = run_cli(capsys, "doctor", "--json")
    assert code == 1
    assert "never-printed" not in out and SECRET not in out
    checks = {c["name"]: c for c in json.loads(out)["checks"]}
    assert (
        checks["platform langfuse"]["status"] == "FAIL"
        and "LANGFUSE_PUBLIC_KEY not set" in checks["platform langfuse"]["detail"]
    )
    assert (
        checks["platform langsmith"]["status"] == "PASS"
        and "LANGSMITH_API_KEY set" in checks["platform langsmith"]["detail"]
    )
    assert "anthropic" in checks["models"]["detail"]


def test_doctor_checks_project_coverage_ledger_and_cache(example, tmp_path, capsys, monkeypatch):
    from fiden.evals.gate import GateLedger, project_fingerprint

    workdir = tmp_path / ".fiden"
    (tmp_path / "fiden.toml").write_text(
        f'project = "{example.spec}"\n'
        f'traces = "runs.jsonl"\nworkdir = "{workdir}"\n[draft]\nllm = "anthropic:claude-x"\n'
    )
    TraceStore(tmp_path / "runs.jsonl").save_all([_trace("t", [("q", {"a": 1}, None, None)])])
    p = example.project  # the same cases and scorer doctor loads from the copy
    fp = project_fingerprint(p, p.splits().test)
    ledger = GateLedger(workdir)
    for i in range(9):
        ledger.record(fp, {"c": i})
    assert (workdir / "cache" / "runs.sqlite").exists()  # the looks live beside the cached runs
    (workdir / "verdicts.sqlite").write_bytes(b"this is not a database at all, just bytes " * 100)
    code, out, _ = run_cli(capsys, "doctor")
    assert code == 1
    assert "PASS  project: tiny-sql: 48 cases" in out
    assert "FAIL  models:" in out and "export ANTHROPIC_API_KEY=..." in out
    assert "WARN  replay coverage:" in out and "0 of 1 tool calls" in out
    assert "WARN  test-set ledger: 9 of 10 looks used on this test set (1 left)" in out
    assert "FAIL  cache:" in out and "verdicts.sqlite" in out and "mv FILE FILE.bad" in out


def test_doctor_says_which_line_of_a_traces_file_is_not_a_trace(tmp_path, capsys):
    (tmp_path / "fiden.toml").write_text('traces = "runs.jsonl"\n')
    TraceStore(tmp_path / "runs.jsonl").save_all([_trace("t", [("q", {"a": 1}, None, None)])])
    with (tmp_path / "runs.jsonl").open("a") as f:
        f.write("<html>a page saved by mistake</html>\n")
    code, out, _ = run_cli(capsys, "doctor")
    line = next(ln for ln in out.splitlines() if "replay coverage:" in ln)
    assert code == 1 and line == (
        f"FAIL  replay coverage: {tmp_path / 'runs.jsonl'}: not a traces file (JSON Lines, one trace per "
        "line): line 2 is not JSON (Expecting value)"
    )


def test_doctor_reports_a_project_that_does_not_load(tmp_path, capsys):
    (tmp_path / "broken.py").write_text("raise RuntimeError('missing OPENAI client')\n")
    code, out, _ = run_cli(capsys, "doctor", "--project", "broken.py:project")
    assert (
        code == 1
        and "FAIL  project: broken.py:project does not load: RuntimeError: missing OPENAI client" in out
    )


def test_a_model_file_wins_over_a_same_named_module_loaded_before(tmp_path, monkeypatch):
    import sys
    import types

    from fiden.llm import make_llm

    monkeypatch.setitem(sys.modules, "judge", types.ModuleType("judge"))  # another `judge`, imported earlier
    (tmp_path / "judge.py").write_text(JUDGE)
    assert make_llm(f"{tmp_path / 'judge.py'}:Chat").complete([{"content": "hello"}]).startswith("{")


# -- Braintrust: a platform registered through the fiden.platforms entry point -----------------------


@pytest.fixture
def braintrust(monkeypatch):
    import copy

    import braintrust_fake as bf

    fake = bf.FakeBraintrust()
    second = "0e000000-0000-4000-8000-000000000002"
    fake.experiments.append({**bf.EXPERIMENTS[0], "id": second, "name": "prompt-v3", "created": bf.when(15)})
    for r in bf.EXPERIMENT_ROWS:  # the same dataset records, run again: rec1 now passes
        r = copy.deepcopy(r) | {"experiment_id": second}
        if "scores" in r:
            r["scores"] = {"accuracy": 1}
        fake.versions.setdefault(f"experiment:{second}", []).append(r)
    monkeypatch.setenv("BRAINTRUST_API_KEY", bf.KEY)
    monkeypatch.setenv("BRAINTRUST_API_URL", fake.url)
    monkeypatch.setenv("BRAINTRUST_PROJECT", bf.PROJECT_NAME)
    yield fake, bf
    fake.close()


def test_braintrust_comes_in_through_the_entry_point():
    from importlib.metadata import entry_points

    (ep,) = [ep for ep in entry_points(group=registry.ENTRY_POINT_GROUP) if ep.name == "braintrust"]
    assert ep.load() is registry.get("braintrust")


def test_start_reads_braintrust_logs(braintrust, capsys):
    fake, bf = braintrust
    code, out, err = run_cli(capsys, "start", "braintrust", "--rate", "0", "--feedback", "thumbs")
    assert code == 0, err
    assert f"traces from Braintrust ({fake.url}, project {bf.PROJECT_NAME})" in out
    assert "fiden verify braintrust:BASELINE braintrust:CANDIDATE" in out
    assert bf.KEY not in out + err


def test_verify_braintrust_experiments_pairs_by_dataset_record(braintrust, capsys):
    fake, bf = braintrust
    code, out, err = run_cli(capsys, "verify", "braintrust:prompt-v2", f"braintrust:{bf.PROJECT_NAME}/prompt-v3",
                             "--rate", "0", "--json", "--quiet")  # fmt: skip
    assert code == 2, err
    data = json.loads(out)
    assert data["paired_by"] == "id" and data["paired_cases"] == 2
    (m,) = data["metrics"]
    assert m["metric"] == "accuracy" and m["paired"]["wins"] == 1 and m["paired"]["losses"] == 0
    assert bf.KEY not in out + err
    code, _, err = run_cli(capsys, "verify", "braintrust:prompt-v9", "braintrust:prompt-v2", "--rate", "0")
    assert code == 4 and "no experiment named 'prompt-v9'" in err


def test_doctor_names_a_missing_braintrust_project(monkeypatch, capsys):
    monkeypatch.setenv("BRAINTRUST_API_KEY", "bt-VALUE-never-printed")
    code, out, _ = run_cli(capsys, "doctor")
    assert code == 1 and "FAIL  platform braintrust: partly configured: BRAINTRUST_PROJECT not set" in out
    assert "never-printed" not in out


def test_start_says_how_the_failures_add_up_and_names_a_reasonless_failure(tmp_path, capsys):
    """The demo's 146 verdicts and 150 runs: the 4 crashed runs are failures with no verdict. A failure
    with no reason is named for that ("wrong: wrong output" said nothing), and with no judge there is
    no judge to audit, so no --judge-view hint."""
    _, out, _ = run_cli(capsys, "start", "--demo")
    assert (
        "44 of 150 runs failed (29%, 95% CI 23%-37%): 40 of the 146 with a verdict, and the 4 that crashed"
        in out
    )
    assert "its input is unknown: --judge-view" in out  # a judge graded the demo's failures
    traces = [_trace(f"t{i}", [], passed=i % 3 != 0, case_id=f"c{i}") for i in range(6)]  # bare pass/fail
    path = tmp_path / "bare.jsonl"
    TraceStore(path).save_all(traces)
    code, out, _ = run_cli(capsys, "start", "--traces", str(path))
    assert code == 0
    assert "2 of 6 runs failed (33%, 95% CI 10%-70%)\n" in out  # nothing crashed: nothing to add up
    assert "wrong: no reason given (the verdict is a bare fail)" in out and "wrong output" not in out
    assert (
        "no judge graded these runs (verdicts: the verdicts recorded in the traces): nothing to audit" in out
    )
    assert "--judge-view" not in out


def test_start_and_doctor_find_the_traces_the_project_records_locally(tmp_path, capsys):
    """No platform keys and no --traces: `fiden start` reads traces/prod.jsonl (where
    fd.configure is pointed in the quickstart), and a run of crashes alone is counted over every run,
    with a real example in place of the masked pattern."""
    traces = [_trace(f"t{i}", [], passed=None) for i in range(8)]
    for t in traces[:2]:
        t.error = f"KeyError: 'order {t.trace_id} not found'"
    (tmp_path / "traces").mkdir()
    TraceStore(tmp_path / "traces" / "prod.jsonl").save_all(traces)
    code, out, err = run_cli(capsys, "start")
    assert code == 0
    assert "reading the local traces in" in err and "prod.jsonl" in out
    assert "2 of 8 runs crashed (25%, 95% CI" in out
    assert "failures (25% of runs" in out and "crash: KeyError: 'order t" in out and "<lit>" not in out
    code, out, _ = run_cli(capsys, "doctor")
    line = next(ln for ln in out.splitlines() if "replay coverage:" in ln)
    assert "prod.jsonl" in line and "no traces file" not in line
