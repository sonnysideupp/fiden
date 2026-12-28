"""fiden.monitor: the summaries a loop run reports beside quality, and the settings that feed them."""

import json

import pytest
from loop_support import model

from fiden import monitor, settings
from fiden.judge import Label, LabelStore
from fiden.llm import ScriptedChat
from fiden.loop import Loop, LoopPolicy
from fiden.redact import Redactor
from fiden.tracing.span import Span, Trace
from fiden.tracing.store import TraceStore
from fiden.worker import summary


def trace(i, secs=10.0, passed=None, reason=None, error=None, failure=None, meta=None, spans=()):
    labels = {k: v for k, v in (("sample_reason", reason), ("failure", failure)) if v is not None}
    outcome = ({"passed": passed, "detail": "wrong"} if passed is not None else {}) | (
        {"labels": labels} if labels else {}
    )
    return Trace(f"t{i}", "turn", inputs=f"q{i}", output=f"a{i} 1234", error=error, start=1000.0 + i,
                 end=1000.0 + i + secs, outcome=outcome, meta=meta or {}, spans=list(spans))  # fmt: skip


def test_latency_percentiles_and_histogram_leave_out_cancelled_and_errored_runs():
    ts = [trace(i, secs=float(i + 1)) for i in range(100)]
    ts.append(trace(100, secs=999, failure="canceled before an answer", passed=False))
    ts.append(trace(101, secs=999, error="RuntimeError: boom"))
    ts.append(trace(102, secs=999, meta={"cancelled": True}))
    s = monitor.run_stats(ts)
    lat = s["latency"]
    assert lat["n"] == 100 and (lat["p50_s"], lat["p90_s"], lat["p99_s"]) == (50.0, 90.0, 99.0)
    assert sum(n for _, n in lat["buckets"]) == 100
    assert s["outcomes"] == {"total": 103, "cancelled": 2, "errored": 1}
    assert s["period"] == {"start": 1000.0, "end": 1102.0 + 999}


def test_histogram_buckets_are_fixed_so_runs_add_up():
    for secs in (0.05, 0.1, 0.99, 1.0, 25.4, 3600):
        k = monitor.latency_bucket(secs)
        lo = monitor.bucket_upper(k - 1) if k else 0
        assert lo <= secs < monitor.bucket_upper(k) * 1.0000001


def test_tokens_and_cost_come_from_meta_or_spans_and_are_unknown_otherwise():
    llm = Span(
        "s1",
        None,
        "chat",
        "llm",
        attrs={"usage": {"prompt_tokens": 100, "completion_tokens": 20}, "cost_usd": 0.01},
    )
    ts = [trace(0, meta={"input_tokens": 1000, "output_tokens": 50}), trace(1, spans=[llm]), trace(2)]
    u = monitor.run_stats(ts)["usage"]
    assert u["runs"] == 2 and (u["input_tokens"], u["output_tokens"]) == (1100, 70)
    assert u["cost_runs"] == 1 and u["usd"] == pytest.approx(0.01)
    assert monitor.run_stats([trace(0)])["usage"] is None


def test_the_random_sample_is_kept_apart_from_traces_picked_because_they_looked_bad():
    ts = [trace(0, passed=True, reason="random"), trace(1, passed=False, reason="random"),
          trace(2, passed=False, reason="det_fail"), trace(3, passed=False, reason="thumbs_down"),
          trace(4, passed=False, reason="none"), trace(5)]  # fmt: skip
    s = monitor.run_stats(ts)["sample"]
    assert s == {"random": {"total": 2, "passed": 1, "failed": 1}, "targeted": 2, "unknown": 1}
    # traces that do not say how they were picked: no rate claims to be from a random sample
    assert monitor.run_stats([trace(0, passed=False), trace(1, passed=True)])["sample"] is None
    # traces the loop scored itself are a random sample
    assert monitor.run_stats([trace(0, passed=True)], scored_here=["t0"])["sample"]["random"]["total"] == 1


@pytest.mark.parametrize(("model", "family"), [
    ("gpt-6-luna", "openai"), ("openai:o4-mini", "openai"), ("claude-code:sonnet", "anthropic"),
    ("anthropic:claude-sonnet-5-5", "anthropic"), ("gemini-3-pro", "google"),
    ("openrouter/meta-llama/llama-4-maverick", "meta"), ("qwen3-32b", "alibaba"), ("my-finetune", None),
    ("fiden:judge", None), (None, None),
])  # fmt: skip
def test_model_family(model, family):
    assert monitor.model_family(model) == family


def write_settings(tmp_path, body=""):
    (tmp_path / "view.py").write_text(
        "def view(trace):\n    return 'the answer only: ' + str(trace.output)\n"
    )
    (tmp_path / "fiden.toml").write_text('name = "chat"\ntraces = "traces.jsonl"\nworkdir = ".fiden"\n'
                                         'labels = "labels.jsonl"\n' + body)  # fmt: skip
    return settings.load(path=tmp_path / "fiden.toml")


def test_judge_health_reports_family_audit_and_calibration(tmp_path):
    st = write_settings(tmp_path, '[judge]\nmodel = "gpt-6-luna"\nview = "view.py:view"\n')
    assert st.judge["view"] == str(tmp_path / "view.py") + ":view" and st.name == "chat"
    tool = Span("x", None, "odds", "tool", output={"price": 1450})
    ts = [trace(i, passed=i % 2 == 0, meta={"model": "gpt-6-luna"}, spans=[tool]) for i in range(10)]
    TraceStore(st.traces).save_all(ts)
    store = LabelStore(st.labels)
    for t in ts[:6]:
        store.add(Label(t.trace_id, t.output, passed=True))
    store.add(Label("t7", ts[7].output, passed=False, sampled="targeted"))  # not random: left out
    h = monitor.judge_health(st, ts)
    assert (h["model"], h["agent_model"], h["same_family"]) == ("gpt-6-luna", "gpt-6-luna", True)
    a = h["audit"]
    assert a["judged"] == 10 and a["evidence_short"] == 10 and a["view"] == "view.py:view"
    c = h["calibration"]
    assert c["labels"] == 6 and c["agreement"] == pytest.approx(0.5) and c["false_fail"] == pytest.approx(0.5)
    assert 0 <= c["corrected"]["ci"][0] <= c["corrected"]["pass_rate"] <= c["corrected"]["ci"][1] <= 1


def test_judge_health_says_unknown_when_nothing_is_configured(tmp_path):
    st = write_settings(tmp_path)
    h = monitor.judge_health(st, [trace(0, passed=True)])
    assert h["model"] is None and h["same_family"] is None and h["audit"] is None and h["calibration"] is None


def test_label_queue_reads_a_triaged_plan_first_then_the_random_sample(tmp_path):
    st = write_settings(tmp_path, "[review]\nport = 8790\n")
    q = monitor.labeling(st)
    assert (q["source"], q["queue"], q["target"]) == ("random", 100, 100)
    assert q["review_url"] == "http://127.0.0.1:8790/#labels"
    LabelStore(st.labels).add(Label("t1", "a1", passed=True))
    assert monitor.labeling(st)["queue"] == 99
    lab = Label("t2", "a2", passed=False, sampled="triage:disputed")
    LabelStore(st.labels).add(lab)
    st.workdir.mkdir(parents=True, exist_ok=True)
    (st.workdir / "label_plan.json").write_text(json.dumps({"strata": {"disputed": 4, "agreed": 90}, "items": [
        {"trace_id": "t2", "key": lab.key, "stratum": "disputed", "weight": 2.0},
        {"trace_id": "t3", "key": "k3", "stratum": "disputed", "weight": 2.0},
        {"trace_id": "t4", "key": "k4", "stratum": "agreed", "weight": 90.0}]}))  # fmt: skip
    q = monitor.labeling(st)
    assert (q["source"], q["queue"], q["labeled"], q["target"]) == ("plan", 2, 1, 3)
    assert q["strata"] == {"disputed": 1, "agreed": 1}


def test_settings_reject_unknown_judge_and_worker_keys(tmp_path):
    with pytest.raises(ValueError, match=r"\[judge\]"):
        write_settings(tmp_path, '[judge]\nmodle = "x"\n')
    with pytest.raises(ValueError, match=r"\[worker\]"):
        write_settings(tmp_path, "[worker]\nexample = true\n")
    with pytest.raises(ValueError, match="examples"):
        write_settings(tmp_path, '[worker]\nexamples = "yes"\n')


def test_a_monitoring_only_tick_reports_the_new_summaries(tmp_path):
    st = write_settings(tmp_path, '[judge]\nmodel = "claude-code:sonnet"\nview = "view.py:view"\n')
    ts = [trace(i, secs=5.0 + i, passed=i % 3 != 0, reason="random", meta={"model": "gpt-6-luna",
          "input_tokens": 100, "output_tokens": 10}) for i in range(12)]  # fmt: skip
    TraceStore(st.traces).save_all(ts)
    r = Loop(st, None, None, LoopPolicy(min_cases=2)).tick()
    assert r["project"] == "chat" and r["traces_new"] == 12
    assert r["latency"]["n"] == 12 and r["usage"]["input_tokens"] == 1200
    assert r["sample"]["random"] == {"total": 12, "passed": 8, "failed": 4}
    assert r["judge"]["same_family"] is False and r["judge"]["audit"]["judged"] == 12
    assert r["labeling"]["source"] == "random"
    assert all("examples" in t for t in r["types"])  # local report only
    out = summary(r, Redactor(["email"]).redact)
    assert all("examples" not in t for t in out["types"]) and out["latency"]["p50_s"] == r["latency"]["p50_s"]
    json.dumps(out)  # every field is plain data
    # nothing new: the next tick reports no period and no latency, not the last one's
    again = Loop(st, None, None, LoopPolicy(min_cases=2)).tick()
    assert again["traces_new"] == 0 and again["period"] is None and again["latency"] is None


def test_examples_leave_only_when_the_project_opts_in_redacted_and_short():
    rep = {"types": [{"key": "k", "label": "l", "count": 2, "rate": 0.1, "status": "new",
                      "examples": ["mail ana@acme.com " + "x" * 900, "two", "three"]}]}  # fmt: skip
    assert "examples" not in summary(rep, Redactor(["email"]).redact)["types"][0]
    ex = summary(rep, Redactor(["email"]).redact, examples=True)["types"][0]["examples"]
    assert len(ex) == 2 and "ana@acme.com" not in ex[0] and len(ex[0]) <= 501


def test_a_worker_can_run_a_monitoring_only_project_by_name(tmp_path, monkeypatch):
    from fiden import cli

    (tmp_path / "fiden.toml").write_text(
        'name = "chat"\ntraces = "t.jsonl"\n[worker]\nexamples = true\n[budget]\nllm_calls = 50\n'
    )
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("FIDEN_WORKER_TOKEN", "fdw_x")
    made = {}

    class FakeWorker:
        def __init__(self, client, name, projects, make_loop, redact, examples, **kw):
            made.update(
                projects=projects,
                examples=examples,
                loop=make_loop("chat", {}, None),
                kinds=sorted(kw["runners"]),
            )

        def run_forever(self):
            return None

    monkeypatch.setattr("fiden.worker.Worker", FakeWorker)
    assert cli.main(["worker", "--server", "http://127.0.0.1:1"]) == 0
    assert made["projects"] == {"chat": ""} and made["examples"] is True and made["loop"].project() is None
    assert made["kinds"] == ["improve", "monitor"]


def test_the_workers_own_settings_are_not_mangled_by_the_trace_redactor():
    rep = {"types": [], "labeling": {"queue": 3, "review_url": "http://127.0.0.1:8792/#labels"},
           "judge": {"model": "gpt-6-luna", "agent_model": "gpt-6-luna", "audit": {"judged": 2, "view": "views.py:v5"}}}  # fmt: skip
    out = summary(rep, Redactor(["ip", "email"]).redact)
    assert out["labeling"] == {"queue": 3, "review_url": "http://127.0.0.1:8792/#labels"}
    assert out["judge"]["model"] == "gpt-6-luna" and out["judge"]["audit"]["view"] == "views.py:v5"
    assert rep["labeling"]["review_url"] == "http://127.0.0.1:8792/#labels"  # the report itself is untouched


def test_draft_per_tick_zero_drafts_nothing(tmp_path):
    from fiden.groundtruth import ExpectationStore, draft_many

    class Drafter:
        inputs_of = None

        def draft(self, t):
            raise AssertionError("no drafting at limit 0")

    assert (
        draft_many([trace(0, passed=False)], Drafter(), ExpectationStore(tmp_path / "t.jsonl"), limit=0) == []
    )
    st = write_settings(tmp_path)
    TraceStore(st.traces).save_all([trace(i, passed=False) for i in range(6)])
    calls = []

    def scripted(prompt):
        calls.append(prompt)
        return model(prompt)

    lp = Loop(st, None, ScriptedChat(scripted), LoopPolicy(min_cases=2, draft_per_tick=0))
    r = lp.tick()
    assert [t["status"] for t in r["types"]] == ["new"]  # typed, so drafting was reached
    assert not any("Put each run" not in c and "share one failure signature" not in c for c in calls)
    assert not st.tests.exists() and "drafted_tests" not in [e["kind"] for e in lp.events()]


def test_review_shows_the_top_level_name(tmp_path):
    from fiden.review import App

    (tmp_path / "traces.jsonl").write_text("")
    base = {"root": tmp_path, "traces": tmp_path / "traces.jsonl", "tests": tmp_path / "tests.jsonl"}
    assert App(settings.Settings(**base, name="hof-chat")).project_name == "hof-chat"
    assert App(settings.Settings(**base)).project_name == tmp_path.name
