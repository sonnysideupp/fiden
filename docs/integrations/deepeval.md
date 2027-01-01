# DeepEval metrics

Any single-turn [DeepEval](https://github.com/confident-ai/deepeval) metric can be a fiden scorer:
GEval, DAG, tool correctness, task completion, the RAG metrics, or your own `BaseMetric`. Install the
extra with `pip install 'fiden[deepeval] @ git+https://github.com/sonnysideupp/fiden'` (`pip install
'fiden[deepeval]'` from the first PyPI release).

```python
from deepeval.metrics import GEval, ToolCorrectnessMetric
from deepeval.test_case import SingleTurnParams
from fiden.integrations.deepeval import metric_scorer

correctness = metric_scorer(
    GEval(
        name="Correctness",
        criteria="The answer agrees with the expected output and every figure in it comes from a tool result.",
        evaluation_params=[
            SingleTurnParams.INPUT,
            SingleTurnParams.ACTUAL_OUTPUT,
            SingleTurnParams.EXPECTED_OUTPUT,
            SingleTurnParams.TOOLS_CALLED,
        ],
        evaluation_steps=[
            "Compare the figures in the answer with the expected output.",
            "Check each figure against the tool outputs.",
        ],
        threshold=0.7,
    )
)
project = fd.Project(..., scorer=correctness)
guards = [fd.Suite("tools", tool_cases, metric_scorer(ToolCorrectnessMetric()))]
```

- **The test case** is built from the case and the run: `input` from the case's inputs, `actual_output`
  from the output, `expected_output` from `case.expected`, `retrieval_context` from the run's
  `@fd.retriever` spans, and `tools_called` from its tool spans (name, arguments, output or error).
  `expected_tools` comes from `case.expected["expected_tools"]`, given as names or as dicts with
  `name`, `input_parameters` and `output`. `fields=(case, output, trace) -> dict` sets or replaces any
  `LLMTestCase` field.
- **The verdict is the metric's.** The score comes from `measure()`, pass or fail from
  `is_successful()` against the metric's `threshold`, and the reason from `reason`. Each run measures a
  fresh copy of the metric (DeepEval's `evaluate()` copies metrics the same way), so parallel runs don't
  share state. A metric that errs or skips fails the run (it scores the bottom of the scale): a gate
  never lets a side's output that its scorer cannot grade drop out. Only a typed provider error from
  the metric's judge (`fiden.errors.ScorerUnavailable`, `ProviderError`, a provider SDK's own error
  types) leaves the run out, and only on both sides at once (see `fiden.evals.exclusion`).
- **It is part of the tamper check.** The metric's class, its configuration (criteria, evaluation
  steps, rubric, DAG, threshold, strict mode, evaluation params), its judge model and the DeepEval
  version all go into the gate's fingerprint. A pull request that loosens the metric fails the gate. When
  GEval has no `evaluation_steps`, it drafts new steps from `criteria` at every measurement, so pass
  them explicitly to keep the judge fixed between runs. GEval without `evaluation_params` grades a
  DeepEval trace, which fiden does not produce, so it is refused when the scorer is built.
- **It is checked like any judge.** Verdicts are cached in `.fiden/verdicts.sqlite`. `fiden judge
  calibrate`, `audit`, `reference` and `agreement` work with `--project` as they do for `fd.llm_judge`
  (see [Checking the judge](../concepts/judge-audit.md)). For the audit, the metric's view is the test case
  fields it reads (GEval's `evaluation_params`, otherwise the fields the metric requires), so it shows
  whether a metric that ignores the tool calls is grading claims it cannot check.

Conversational and arena metrics are not supported yet: they grade a whole conversation, not one run.
