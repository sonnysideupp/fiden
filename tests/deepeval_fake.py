"""A stand-in for the `deepeval` package, for tests that run without it. It mirrors the documented
interface fiden uses (deepeval 4.3: `deepeval/test_case/llm_test_case.py`, `deepeval/metrics/base_metric.py`):
`LLMTestCase` and `ToolCall` with their field names and type checks, and metrics with `measure()`,
`a_measure()`, `score`, `reason`, `threshold`, `error`, `is_successful()`, constructor arguments kept
as same-named attributes, and the `__name__` property."""

from __future__ import annotations

import asyncio
import sys
import time
import types
from dataclasses import dataclass, field
from typing import Any


@dataclass(eq=False)
class ToolCall:
    name: str
    description: str | None = None
    reasoning: str | None = None
    output: Any = None
    input_parameters: dict | None = None

    def __eq__(self, other):  # as DeepEval's: name, input parameters and output
        return isinstance(other, ToolCall) and (self.name, self.input_parameters, self.output) == (
            other.name,
            other.input_parameters,
            other.output,
        )


@dataclass
class LLMTestCase:
    input: str
    actual_output: str | None = None
    expected_output: str | None = None
    context: list[str] | None = None
    retrieval_context: list[str] | None = None
    tools_called: list[ToolCall] | None = None
    expected_tools: list[ToolCall] | None = None
    metadata: dict | None = None
    tags: list[str] | None = field(default=None)

    def __post_init__(self):  # the checks DeepEval's validate_input makes
        if not isinstance(self.input, str):
            raise TypeError("'input' must be a string")
        if self.actual_output is not None and not isinstance(self.actual_output, str):
            raise TypeError("'actual_output' must be a string")
        for name in ("context", "retrieval_context"):
            value = getattr(self, name)
            if value is not None and not (isinstance(value, list) and all(isinstance(v, str) for v in value)):
                raise TypeError(f"'{name}' must be None or a list of strings")
        for name in ("tools_called", "expected_tools"):
            value = getattr(self, name)
            if value is not None and not all(isinstance(v, ToolCall) for v in value):
                raise TypeError(f"'{name}' must be None or a list of `ToolCall`")


class BaseMetric:
    threshold: float | None = None
    score: float | None = None
    reason: str | None = None
    success: bool | None = None
    error: str | None = None
    skipped = False
    strict_mode = False
    async_mode = True
    verbose_mode = True
    evaluation_model: str | None = None

    def is_successful(self) -> bool | None:
        if self.threshold is None:
            self.success = None
        elif self.error is not None:
            self.success = False
        else:
            try:
                self.success = self.score >= self.threshold
            except TypeError:
                self.success = False
        return self.success

    @property
    def __name__(self):
        return "Base Metric"


class Judge:
    """A scripted judge model: `get_model_name()`, as DeepEval's models have."""

    def __init__(self, name: str = "scripted-judge"):
        self.name = name

    def get_model_name(self) -> str:
        return self.name


class ContainsMetric(BaseMetric):
    """Scores 1 when the actual output contains the expected output (a scripted 'LLM judge'). Every
    measurement writes its result in steps, slowly, so a metric shared by parallel runs mixes them up."""

    measured = 0  # measurements across every instance

    def __init__(self, threshold: float = 0.5, criteria: str = "contains the answer", model=None,
                 strict_mode: bool = False, async_mode: bool = True, verbose_mode: bool = False,
                 evaluation_steps: list[str] | None = None, delay: float = 0.0):  # fmt: skip
        self.threshold = 1 if strict_mode else threshold
        self.criteria = criteria
        self.model = model if model is not None else Judge()
        self.evaluation_model = self.model.get_model_name()
        self.strict_mode, self.async_mode, self.verbose_mode = strict_mode, async_mode, verbose_mode
        self.evaluation_steps = evaluation_steps
        self.delay = delay

    def measure(self, test_case: LLMTestCase, *args, **kwargs) -> float:
        type(self).measured += 1
        if self.evaluation_steps is None:  # as GEval: drafts its steps into the metric it measures
            self.evaluation_steps = [f"check: {self.criteria}"]
        if test_case.expected_output is None:
            self.error = "expected_output is required"
            raise ValueError(self.error)
        self.score = None
        self.reason = f"looking at {test_case.input}"
        time.sleep(self.delay)
        hit = test_case.expected_output in (test_case.actual_output or "")
        self.score = 1.0 if hit else 0.0
        time.sleep(self.delay)
        self.reason = f"{test_case.input}: " + (
            "contains the answer" if hit else f"missing {test_case.expected_output!r}"
        )
        self.success = self.is_successful()
        return self.score

    async def a_measure(self, test_case: LLMTestCase, *args, **kwargs) -> float:
        await asyncio.sleep(0)
        return self.measure(test_case)

    @property
    def __name__(self):
        return "Contains"


class ToolsMetric(BaseMetric):
    """Tool correctness: the share of expected tools that were called."""

    _required_params = ["input", "tools_called", "expected_tools"]  # as SingleTurnParams values

    def __init__(self, threshold: float = 1.0, model=None):
        self.threshold = threshold
        self.model = model if model is not None else Judge()

    def measure(self, test_case: LLMTestCase, *args, **kwargs) -> float:
        called = {t.name for t in test_case.tools_called or []}
        expected = [t.name for t in test_case.expected_tools or []]
        self.score = sum(n in called for n in expected) / len(expected) if expected else 1.0
        self.reason = f"called {sorted(called)}, expected {expected}"
        return self.score

    async def a_measure(self, test_case, *args, **kwargs) -> float:
        return self.measure(test_case)


class TraceOnlyMetric(ContainsMetric):
    """As GEval with no evaluation_params: it grades a DeepEval trace."""

    def __init__(self, evaluation_params=None, **kw):
        super().__init__(**kw)
        self.evaluation_params = evaluation_params

    @property
    def requires_trace(self) -> bool:
        return not self.evaluation_params


def install(monkeypatch) -> types.ModuleType:
    """Put this module in place of `deepeval` (and `deepeval.test_case`) for one test."""
    pkg = types.ModuleType("deepeval")
    pkg.__path__ = []
    test_case = types.ModuleType("deepeval.test_case")
    test_case.LLMTestCase, test_case.ToolCall = LLMTestCase, ToolCall
    pkg.test_case = test_case
    monkeypatch.setitem(sys.modules, "deepeval", pkg)
    monkeypatch.setitem(sys.modules, "deepeval.test_case", test_case)
    monkeypatch.delitem(sys.modules, "deepeval.metrics", raising=False)
    monkeypatch.delitem(sys.modules, "deepeval.metrics.base_metric", raising=False)
    ContainsMetric.measured = 0
    return pkg
