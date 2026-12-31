"""fiden.integrations.deepeval: a DeepEval metric as a fiden scorer. Most tests use a stand-in that
mirrors DeepEval's documented interface (deepeval_fake); the last runs only with deepeval installed."""

import importlib.util
import json
import sys

import pytest
from deepeval_fake import ContainsMetric, Judge, ToolsMetric, TraceOnlyMetric, install

import fiden as fd
from fiden.evals.gate import fingerprint
from fiden.tracing.span import Span, Trace

HAS_DEEPEVAL = importlib.util.find_spec("deepeval") is not None


@pytest.fixture
def de(monkeypatch):
    return install(monkeypatch)


def _trace(output="Order 7 is refunded.", case_id="c1"):
    t = Trace("t1", "run", {"q": "refund order 7"}, output, case_id=case_id)
    t.spans = [
        Span(
            "s0",
            None,
            "kb.search",
            "retriever",
            inputs={"q": "refund"},
            output=[{"page_content": "Refunds go to the original card."}, "Delivered orders only."],
        ),  # fmt: skip
        Span(
            "s1",
            None,
            "tool.get_order",
            "tool",
            inputs={"id": 7},
            output={"status": "delivered", "total": 42.5},
        ),
        Span("s2", None, "Agent.refund", "tool", inputs={"id": 7}, error="PermissionError: no"),
    ]
    return t


def _case(expected=None):
    return fd.Case("c1", {"q": "refund order 7"}, expected if expected is not None else "refunded")


def test_a_run_becomes_an_llm_test_case(de):
    from fiden.integrations.deepeval import metric_scorer

    scorer = metric_scorer(ContainsMetric())
    case = _case({"output": "refunded", "expected_tools": ["get_order", {"name": "refund", "args": {"id": 7}}],
                  "context": ["Policy: refunds within 30 days."], "rubric": "polite"})  # fmt: skip
    tc = scorer.test_case(case, "Order 7 is refunded.", _trace())
    assert isinstance(tc, de.test_case.LLMTestCase)
    assert tc.input == "refund order 7"  # one string input: the value itself
    assert tc.actual_output == "Order 7 is refunded."
    assert tc.expected_output == "refunded"
    assert tc.context == ["Policy: refunds within 30 days."]
    assert tc.retrieval_context == ["Refunds go to the original card.", "Delivered orders only."]
    assert [(t.name, t.input_parameters, t.output) for t in tc.tools_called] == [
        ("get_order", {"id": 7}, {"status": "delivered", "total": 42.5}),
        ("refund", {"id": 7}, "ERROR PermissionError: no"),
    ]
    assert [(t.name, t.input_parameters) for t in tc.expected_tools] == [
        ("get_order", None),
        ("refund", {"id": 7}),
    ]


def test_inputs_outputs_and_expected_values_that_are_not_text_are_json(de):
    from fiden.integrations.deepeval import metric_scorer

    scorer = metric_scorer(ContainsMetric())
    case = fd.Case("c2", {"q": "top", "k": 3}, {"rows": [["Ana", 1]], "tools": ["sql"]})
    tc = scorer.test_case(case, [["Ana", 1]], None)
    assert json.loads(tc.input) == {"q": "top", "k": 3}
    assert tc.actual_output == '[["Ana", 1]]'
    assert json.loads(tc.expected_output) == {"rows": [["Ana", 1]]}  # without the tool list
    assert tc.tools_called is None and tc.retrieval_context is None
    assert [t.name for t in tc.expected_tools] == ["sql"]


def test_fields_sets_or_replaces_test_case_fields(de):
    from fiden.integrations.deepeval import metric_scorer

    scorer = metric_scorer(
        ContainsMetric(), fields=lambda case, output, trace: {"input": "custom", "tags": ["x"]}
    )
    tc = scorer.test_case(_case(), "ok", None)
    assert (tc.input, tc.tags) == ("custom", ["x"])


def test_the_metrics_score_threshold_and_reason_are_the_verdict(de):
    from fiden.integrations.deepeval import metric_scorer

    scorer = metric_scorer(ContainsMetric(threshold=0.5))
    ok = scorer(_case(), "Order 7 is refunded.", _trace())
    assert (ok.value, ok.passed, ok.detail) == (1.0, True, "refund order 7: contains the answer")
    assert ok.labels == {"metric": "Contains", "threshold": 0.5}
    bad = scorer(_case("cancelled"), "Order 7 is refunded.", _trace())
    assert (bad.value, bad.passed) == (0.0, False) and "missing 'cancelled'" in bad.detail
    assert metric_scorer(ContainsMetric(threshold=0.0))(_case("cancelled"), "x", None).passed  # its threshold


def test_each_run_measures_a_fresh_copy_so_parallel_runs_do_not_mix(de):
    from fiden.integrations.deepeval import metric_scorer

    metric = ContainsMetric(delay=0.01)
    scorer = metric_scorer(metric, cache=False)
    cases = [fd.Case(f"c{i}", {"q": f"question {i}"}, f"answer {i}") for i in range(16)]
    run = fd.evaluate(lambda cfg: lambda q: q.replace("question", "answer") if q[-1] in "02468" else "no",
                      {}, cases, scorer, workers=8)  # fmt: skip
    by_case = {t.case_id: t.outcome for t in run.traces}
    for i in range(16):
        assert by_case[f"c{i}"]["passed"] is (i % 2 == 0)
        assert by_case[f"c{i}"]["detail"].startswith(f"question {i}:")
    assert metric.score is None and metric.evaluation_steps is None  # the metric itself is never measured


def test_a_metric_that_errs_or_skips_fails_the_run(de):
    from fiden.integrations.deepeval import MetricError, metric_scorer

    run = fd.evaluate(
        lambda cfg: lambda q: "x", {}, [fd.Case("c1", {"q": "q"}, None)], metric_scorer(ContainsMetric())
    )
    out = run.traces[0].outcome
    assert out["scorer_raised"] and out["score"] == 0.0 and out["passed"] is False
    assert "expected_output is required" in out["detail"]

    class Skips(ContainsMetric):
        def measure(self, test_case, *a, **k):
            self.skipped = True

    with pytest.raises(MetricError, match="skipped"):
        metric_scorer(Skips())(_case(), "x", None)


def test_a_metric_needs_a_threshold_and_a_test_case_it_can_grade(de):
    from fiden.integrations.deepeval import metric_scorer

    with pytest.raises(ValueError, match="no threshold"):
        metric_scorer(ContainsMetric(threshold=None))
    with pytest.raises(ValueError, match="evaluation_params"):
        metric_scorer(TraceOnlyMetric())
    metric_scorer(TraceOnlyMetric(evaluation_params=["input", "actual_output"]))
    with pytest.raises(TypeError, match="not a DeepEval metric"):
        metric_scorer(object())


def test_without_deepeval_the_error_says_how_to_install_it(monkeypatch):
    # every deepeval module, not only the package: with deepeval installed, a submodule imported
    # earlier (deepeval.test_case) is found in sys.modules without its parent being looked at
    for name in [m for m in sys.modules if m == "deepeval" or m.startswith("deepeval.")] + ["deepeval"]:
        monkeypatch.setitem(sys.modules, name, None)
    from fiden.integrations.deepeval import metric_scorer

    with pytest.raises(ImportError, match=r"pip install 'fiden\[deepeval\]'"):
        metric_scorer(ContainsMetric())


def test_the_metrics_class_settings_and_model_are_in_the_gate_fingerprint(de):
    from fiden.integrations.deepeval import metric_scorer

    cases = [_case()]

    def fp(metric):
        return fingerprint(cases, metric_scorer(metric))

    base = fp(ContainsMetric())
    assert fp(ContainsMetric()) == base  # the same metric, the same fingerprint, in any process
    for changed in (ContainsMetric(criteria="mentions the order"), ContainsMetric(threshold=0.7),
                    ContainsMetric(strict_mode=True), ContainsMetric(model=Judge("bigger-judge")),
                    ContainsMetric(evaluation_steps=["a", "b"]), TraceOnlyMetric(evaluation_params=["input"])):  # fmt: skip
        assert fp(changed) != base
    assert (
        fp(ContainsMetric(async_mode=False, verbose_mode=True)) == base
    )  # how it runs, not what it measures
    assert fingerprint(cases, metric_scorer(ContainsMetric(), fields=lambda c, o, t: {})) != base

    scorer = metric_scorer(ContainsMetric())
    before = fingerprint(cases, scorer)
    scorer(_case(), "refunded", None)  # measuring drafts evaluation steps on a copy, not on the metric
    assert fingerprint(cases, scorer) == before


def test_verdicts_are_cached_in_the_work_dir_by_exactly_what_the_metric_is_given(de, tmp_path):
    from fiden.integrations.deepeval import metric_scorer

    scorer = metric_scorer(ContainsMetric())
    scorer.bind_workdir(tmp_path)
    t1, t2 = _trace(), _trace()
    first = scorer(_case(), "Order 7 is refunded.", t1)
    again = scorer(_case(), "Order 7 is refunded.", t2)
    assert (first.passed, first.detail) == (again.passed, again.detail)
    assert ContainsMetric.measured == 1 and (t1.meta["verdict"], t2.meta["verdict"]) == ("judged", "cached")
    scorer(_case(), "Order 7 is refunded!", _trace())
    assert ContainsMetric.measured == 2
    fresh = metric_scorer(ContainsMetric())  # a new process: the cache is on disk
    fresh.bind_workdir(tmp_path)
    fresh(_case(), "Order 7 is refunded.", _trace())
    assert ContainsMetric.measured == 2


def test_the_view_is_the_fields_the_metric_reads(de):
    from fiden.integrations.deepeval import metric_scorer

    case = _case({"output": "refunded", "expected_tools": ["get_order"]})
    full = metric_scorer(ContainsMetric()).view(case, "Order 7 is refunded.", _trace())
    assert "retrieval_context:\n- Refunds go to the original card." in full
    assert '- get_order({"id": 7})\n  -> {"status": "delivered", "total": 42.5}' in full
    tools = metric_scorer(ToolsMetric()).view(case, "Order 7 is refunded.", _trace())
    assert (
        tools.startswith("input:\nrefund order 7") and "tools_called:" in tools and "expected_tools:" in tools
    )
    assert "actual_output" not in tools and "retrieval_context" not in tools
    geval = metric_scorer(TraceOnlyMetric(evaluation_params=["actual_output", "expected_output"]))
    assert geval.view(case, "done", None) == "actual_output:\ndone\n\nexpected_output:\nrefunded"


def test_tool_correctness_reads_tools_from_the_trace(de):
    from fiden.integrations.deepeval import metric_scorer

    scorer = metric_scorer(ToolsMetric())
    assert scorer(_case({"expected_tools": ["get_order", "refund"]}), "x", _trace()).passed
    miss = scorer(_case({"expected_tools": ["get_order", "cancel"]}), "x", _trace())
    assert (miss.value, miss.passed) == (0.5, False)


# -- the judge commands ------------------------------------------------------------------------------------
PROJECT = """
import fiden as fd
from deepeval_fake import ContainsMetric
from fiden.integrations.deepeval import metric_scorer

project = fd.Project("p", build=lambda cfg: (lambda q: q), base_config={}, cases=[],
                     scorer=metric_scorer(ContainsMetric(), cache=False))
"""


def _judged_traces(tmp_path):
    from fiden.integrations.deepeval import metric_scorer
    from fiden.tracing.store import TraceStore

    scorer = metric_scorer(ContainsMetric(), cache=False)
    cases = [fd.Case(f"c{i}", {"q": f"order {10 + i} total 4{i}.50"}, f"order {10 + i}") for i in range(6)]
    traces = []
    for i, case in enumerate(cases):
        t = Trace(f"t{i}", "run", case.inputs, f"order {10 + i}" if i % 2 else "no idea", case_id=case.id)
        t.spans = [
            Span("s", None, "tool.lookup", "tool", inputs={"id": 10 + i}, output={"total": f"4{i}.50"})
        ]
        s = scorer(case, t.output, t)
        t.outcome = {"score": s.value, "passed": s.passed, "detail": s.detail, "expected": case.expected}
        traces.append(t)
    path = tmp_path / "traces.jsonl"
    store = TraceStore(path)
    for t in traces:
        store.save(t)
    return path


def test_fiden_judge_audit_and_reference_run_on_a_deepeval_metric(de, tmp_path, monkeypatch, capsys):
    from fiden.cli import main

    monkeypatch.chdir(tmp_path)
    (tmp_path / "proj.py").write_text(PROJECT)
    traces = _judged_traces(tmp_path)
    assert main(["judge", "audit", "--traces", str(traces), "--project", "proj.py:project"]) == 0
    out = capsys.readouterr().out
    assert "6 judged traces" in out and "tool calls not shown at all: 0 (0%)" in out

    assert main(["judge", "reference", "--traces", str(traces), "--project", "proj.py:project",
                 "--samples", "1"]) == 0  # fmt: skip
    votes = [json.loads(line) for line in (tmp_path / ".fiden" / "reference.jsonl").read_text().splitlines()]
    assert len(votes) == 6
    assert "graded by the reference judge" in capsys.readouterr().out


def test_fiden_judge_calibrate_and_agreement_check_a_deepeval_metric_against_people(
    de, tmp_path, monkeypatch, capsys
):
    from fiden.cli import main
    from fiden.judge import Label, LabelStore
    from fiden.tracing.store import TraceStore

    monkeypatch.chdir(tmp_path)
    (tmp_path / "proj.py").write_text(PROJECT)
    traces = _judged_traces(tmp_path)
    labels = LabelStore(tmp_path / "labels.jsonl")
    for t in TraceStore(traces).load():  # people agree with the metric, except on c0
        labels.add(Label(t.case_id, t.output, bool(t.passed) != (t.case_id == "c0"), by="ann"))
    assert (
        main(["judge", "calibrate", "--traces", str(traces), "--labels", str(tmp_path / "labels.jsonl")]) == 0
    )
    out = capsys.readouterr().out
    assert "agreement" in out.lower() and "pass rate: judge says 50.0%" in out

    common = ["--traces", str(traces), "--project", "proj.py:project"]
    assert main(["judge", "reference", *common, "--samples", "1"]) == 0
    assert (
        main(
            ["judge", "plan", "--traces", str(traces), "--labels", str(tmp_path / "labels.jsonl"), "-n", "6"]
        )
        == 0
    )
    assert (
        main(["judge", "agreement", "--traces", str(traces), "--labels", str(tmp_path / "labels.jsonl")]) == 0
    )
    out = capsys.readouterr().out
    assert "production judge" in out and "reference judge" in out


# -- the real thing ----------------------------------------------------------------------------------------
@pytest.mark.skipif(not HAS_DEEPEVAL, reason="deepeval is not installed (pip install 'fiden[deepeval]')")
def test_a_real_deepeval_metric_scores_a_run():
    from deepeval.metrics import BaseMetric
    from deepeval.test_case import LLMTestCase, ToolCall

    from fiden.integrations.deepeval import metric_scorer

    class Mentions(BaseMetric):
        def __init__(self, word: str, threshold: float = 0.5):
            self.word, self.threshold = word, threshold

        def measure(self, test_case: LLMTestCase, *args, **kwargs) -> float:
            self.score = float(self.word in test_case.actual_output)
            self.reason = f"{'mentions' if self.score else 'does not mention'} {self.word}"
            self.success = self.score >= self.threshold
            return self.score

        async def a_measure(self, test_case: LLMTestCase, *args, **kwargs) -> float:
            return self.measure(test_case)

        def is_successful(self) -> bool:
            return bool(self.success)

        @property
        def __name__(self):
            return "Mentions"

    scorer = metric_scorer(Mentions("refunded"))
    tc = scorer.test_case(_case({"expected_tools": ["get_order"]}), "Order 7 is refunded.", _trace())
    assert isinstance(tc, LLMTestCase) and all(isinstance(t, ToolCall) for t in tc.tools_called)
    assert tc.tools_called[0].input_parameters == {"id": 7}
    score = scorer(_case(), "Order 7 is refunded.", _trace())
    assert (score.passed, score.detail) == (True, "mentions refunded")
    assert not scorer(_case(), "Order 7 is open.", _trace()).passed
    assert fingerprint([_case()], scorer) != fingerprint([_case()], metric_scorer(Mentions("cancelled")))
