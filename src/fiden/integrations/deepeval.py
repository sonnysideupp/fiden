"""DeepEval metrics as fiden scorers: GEval, DAG, tool correctness, task completion, RAG metrics, any
single-turn `BaseMetric`.

    from deepeval.metrics import GEval
    from deepeval.test_case import SingleTurnParams
    from fiden.integrations.deepeval import metric_scorer

    correct = GEval(name="Correctness", criteria="The answer agrees with the expected output.",
                    evaluation_params=[SingleTurnParams.ACTUAL_OUTPUT, SingleTurnParams.EXPECTED_OUTPUT])
    project = fd.Project(..., scorer=metric_scorer(correct))

Each run becomes an `LLMTestCase`:
- `input`: the case's inputs (the value itself when there is one string input, else JSON);
- `actual_output`: the run's output (text as is, anything else as JSON);
- `expected_output`: `case.expected` when it is text; for a dict, its "expected_output" or "output"
  key, else the dict without the keys below, as JSON;
- `context`: `case.expected["context"]` (the ideal context, for hallucination metrics);
- `retrieval_context`: what the run's retriever spans returned (`@fd.retriever`), one string per
  document;
- `tools_called`: the run's tool spans in order, each a `ToolCall` with its name, input parameters
  and output (or error);
- `expected_tools`: `case.expected["expected_tools"]` (or "tools", or `case.meta["expected_tools"]`):
  tool names, or dicts with "name" and optional "input_parameters" and "output".
`fields=(case, output, trace) -> dict` sets or replaces any `LLMTestCase` field.

The verdict is the metric's own: `measure()` sets `score` and `reason`, and `is_successful()` compares
the score with the metric's `threshold`. Every run measures a fresh copy of the metric, rebuilt from its
constructor arguments as DeepEval's own `evaluate()` does, so parallel runs never share its state. A
metric that errs or skips leaves the run unscored, not failed: the measurement broke, not the agent.

The metric's class, its configuration (criteria, evaluation steps, rubric, DAG, threshold, strict mode,
evaluation params), its judge model and the installed DeepEval version are the scorer's version, which
the gate's fingerprint includes: loosening the metric in the same change as the agent fails the tamper
check. GEval writes its own evaluation steps from `criteria` on each measurement when none are given;
pass `evaluation_steps=` to keep the judge the same from run to run.

It is a judge like `fd.llm_judge`: verdicts are cached in the project's work dir, and `fiden judge
calibrate`, `audit`, `reference` and `agreement` check it against people. Its view, for the audit, is
the test case fields the metric reads.

DeepEval is an optional extra: `pip install 'fiden[deepeval]'`."""

from __future__ import annotations

import contextlib
import enum
import hashlib
import inspect
import json
import threading
from collections.abc import Callable
from pathlib import Path
from typing import Any

from fiden.evals.cases import Case
from fiden.evals.scoring import Score
from fiden.tracing.codec import plain
from fiden.tracing.span import Trace

VERSION = "deepeval-adapter-v1"  # how runs map to test cases; part of every scorer's version

# Settings that change how a metric reports, not what it measures: left out of its version.
_NOT_MEASURED = {"async_mode", "verbose_mode", "flaky", "_show_indicator", "_in_component"}
# LLMTestCase fields fiden fills, in the order the view shows them.
FIELDS = ("input", "actual_output", "expected_output", "context", "retrieval_context", "tools_called",
          "expected_tools")  # fmt: skip
_EXPECTED_KEYS = {"rubric", "context", "expected_tools", "tools"}  # never part of expected_output


class MetricError(RuntimeError):
    """The metric could not measure the run (it erred, or skipped it)."""


def _deepeval():
    """DeepEval's test case types, imported on first use."""
    try:
        from deepeval.test_case import LLMTestCase, ToolCall
    except ImportError as exc:
        from fiden.onboard.install import install_command

        raise ImportError(
            f"fiden.integrations.deepeval needs deepeval: {install_command('deepeval')}"
        ) from exc
    return LLMTestCase, ToolCall


def _deepeval_version() -> str:
    from importlib.metadata import PackageNotFoundError, version

    try:
        return version("deepeval")
    except PackageNotFoundError:
        return "unknown"


def _text(value: Any) -> str:
    value = plain(value)
    if value is None:
        return ""
    return value if isinstance(value, str) else json.dumps(value, default=str, ensure_ascii=False)


def _stable(value: Any, depth: int = 0, seen: set | None = None) -> Any:
    """A JSON-able, run-to-run stable form of a metric setting: enums by name, classes and functions by
    qualified name, pydantic models and plain objects (DAG nodes, rubrics) by their fields."""
    seen = set() if seen is None else seen
    if value is None or isinstance(value, bool | int | float | str):
        return value
    if isinstance(value, enum.Enum):
        return f"{type(value).__qualname__}.{value.name}"
    if inspect.isclass(value) or inspect.isfunction(value) or inspect.ismethod(value):
        return f"{getattr(value, '__module__', '')}.{getattr(value, '__qualname__', repr(value))}"
    if depth > 40 or id(value) in seen:
        return f"<{type(value).__qualname__}>"
    seen = seen | {id(value)}
    if isinstance(value, dict):
        return {
            str(k): _stable(v, depth + 1, seen) for k, v in sorted(value.items(), key=lambda kv: str(kv[0]))
        }
    if isinstance(value, list | tuple):
        return [_stable(v, depth + 1, seen) for v in value]
    if isinstance(value, set | frozenset):
        return sorted((_stable(v, depth + 1, seen) for v in value), key=repr)
    name = getattr(value, "get_model_name", None)  # a DeepEval model: which model it is, not its client
    if callable(name):
        with contextlib.suppress(Exception):
            return {"model": f"{type(value).__module__}.{type(value).__qualname__}", "name": str(name())}
    dump = getattr(value, "model_dump", None)  # pydantic
    if callable(dump):
        with contextlib.suppress(Exception):
            return {type(value).__qualname__: _stable(dump(), depth + 1, seen)}
    fields = getattr(value, "__dict__", None)
    if isinstance(fields, dict):  # public fields only: private ones are derived (parent links, run state)
        own = {k: v for k, v in fields.items() if not k.startswith("_")}
        return {type(value).__qualname__: _stable(own, depth + 1, seen)}
    return repr(value)


def _init_params(cls: type) -> list[str]:
    """Every constructor parameter of the class and its bases (what DeepEval's copy_metrics reads)."""
    names: list[str] = []
    for klass in cls.__mro__:
        with contextlib.suppress(TypeError, ValueError):
            for p in inspect.signature(klass.__init__).parameters.values():
                if (
                    p.name != "self"
                    and p.kind not in (p.VAR_POSITIONAL, p.VAR_KEYWORD)
                    and p.name not in names
                ):
                    names.append(p.name)
    return names


def init_kwargs(metric: Any) -> dict:
    """The constructor arguments a metric keeps as attributes (as DeepEval's copy_metrics reads them)."""
    attrs = vars(metric)
    return {k: attrs[k] for k in _init_params(type(metric)) if k in attrs}


def metric_settings(metric: Any) -> dict:
    """The constructor arguments a metric keeps, as stable data: what it measures and how."""
    return {k: _stable(v) for k, v in init_kwargs(metric).items() if k not in _NOT_MEASURED}


def metric_name(metric: Any) -> str:
    name = getattr(metric, "__name__", None)  # DeepEval metrics name themselves with this property
    return name if isinstance(name, str) and name != "Base Metric" else type(metric).__name__


def _fields_read(metric: Any) -> tuple[str, ...]:
    """The test case fields the metric reads: GEval's `evaluation_params`, else the metric's required
    params, else every field fiden fills."""
    for params in (
        getattr(metric, "evaluation_params", None),
        getattr(type(metric), "_required_params", None),
    ):
        if isinstance(params, list | tuple) and params:
            names = [getattr(p, "value", p) for p in params]
            if all(n in FIELDS or n in ("metadata", "tags") for n in names) and any(
                n in FIELDS for n in names
            ):
                return tuple(n for n in FIELDS if n in names)
    return FIELDS


def _tool_dict(t: Any) -> dict:
    if isinstance(t, dict):
        return t
    dump = getattr(t, "model_dump", None)  # a ToolCall given by `fields`
    return plain(dump()) if callable(dump) else dict(vars(t))


def _tool_name(span_name: str) -> str:
    return span_name.rsplit(".", 1)[-1]  # "tool.lookup", "Agent.lookup", "make.<locals>.lookup": "lookup"


def tool_calls(trace: Trace | None) -> list[dict]:
    """The run's tool calls in order: name, input parameters and output (an error as "ERROR ...")."""
    out = []
    for s in trace.spans if trace is not None else []:
        if s.kind != "tool":
            continue
        args = plain(s.inputs)
        out.append({
            "name": _tool_name(s.name),
            "input_parameters": args if isinstance(args, dict) else ({} if args is None else {"input": args}),
            "output": f"ERROR {s.error}" if s.error else plain(s.output),
        })  # fmt: skip
    return out


def _document(doc: Any) -> str:
    if isinstance(doc, dict):
        for key in ("page_content", "text", "content", "document"):
            if isinstance(doc.get(key), str):
                return doc[key]
    return _text(doc)


def retrieved(trace: Trace | None) -> list[str] | None:
    """What the run's retrievers returned, one string per document (None when nothing was retrieved)."""
    docs: list[str] = []
    for s in trace.spans if trace is not None else []:
        if s.kind == "retriever" and not s.error:
            out = plain(s.output)
            docs += [_document(d) for d in out] if isinstance(out, list) else [_document(out)]
    return docs or None


def _expected_tools(case: Case) -> list[dict] | None:
    exp = case.expected if isinstance(case.expected, dict) else {}
    tools = exp.get("expected_tools", exp.get("tools", case.meta.get("expected_tools")))
    if not tools:
        return None
    out = []
    for t in tools:
        if isinstance(t, str):
            out.append({"name": t})
        elif isinstance(t, dict) and t.get("name"):
            args = t.get("input_parameters", t.get("args", t.get("arguments")))
            out.append(
                {
                    "name": t["name"],
                    "input_parameters": args,
                    **({"output": t["output"]} if "output" in t else {}),
                }
            )
        else:
            raise ValueError(f"case {case.id}: an expected tool is a name or a dict with 'name', not {t!r}")
    return out


def _expected_output(case: Case) -> str | None:
    exp = plain(case.expected)
    if exp is None or exp == "":
        return None
    if isinstance(exp, dict):
        for key in ("expected_output", "output"):
            if key in exp:
                return _text(exp[key])
        rest = {k: v for k, v in exp.items() if k not in _EXPECTED_KEYS}
        return _text(rest) if rest else None
    return _text(exp)


def _input(case: Case) -> str:
    inputs = plain(case.inputs)
    if isinstance(inputs, dict) and len(inputs) == 1 and isinstance(next(iter(inputs.values())), str):
        return next(iter(inputs.values()))
    return _text(inputs)


class DeepEvalScorer:
    """A DeepEval metric as a fiden scorer. Build one with `metric_scorer`."""

    def __init__(
        self,
        metric: Any,
        fields: Callable[[Case, Any, Trace | None], dict] | None = None,
        cache: bool = True,
    ):
        _deepeval()  # a clear error now, not on the first run, when DeepEval is missing
        if not callable(getattr(metric, "measure", None)):
            raise TypeError(f"{type(metric).__name__} is not a DeepEval metric: it has no measure()")
        self._check_single_turn(metric)
        name = metric_name(metric)
        if getattr(metric, "threshold", None) is None:
            raise ValueError(f"{name} has no threshold: give it one, so a run can pass or fail")
        grades_traces = getattr(metric, "requires_trace", False) is True  # GEval with no evaluation_params
        if grades_traces and hasattr(metric, "evaluation_params") and not metric.evaluation_params:
            raise ValueError(
                f"{name} has no evaluation_params, so it grades a DeepEval trace, and fiden passes it an "
                "LLMTestCase: give it evaluation_params (e.g. [SingleTurnParams.INPUT, SingleTurnParams."
                "ACTUAL_OUTPUT, SingleTurnParams.TOOLS_CALLED])"
            )
        self.metric, self.fields, self.cache = metric, fields, cache
        self.name = name
        self.kind = f"DeepEval metric {name}"
        self._lock = threading.Lock()
        # The metric as it is now, before any measurement (GEval writes the evaluation steps it drafts
        # into the metric it measures): every run measures a fresh copy built from these arguments.
        self._kwargs = init_kwargs(metric)
        try:
            self._fresh()
            self._rebuildable = True
        except Exception:  # noqa: BLE001 - a custom metric whose attributes are not its arguments
            self._rebuildable = False  # then it is measured itself, one run at a time
        cls = type(metric)
        source = ""
        if not cls.__module__.startswith("deepeval."):  # your own metric: its code is what it measures
            with contextlib.suppress(OSError, TypeError):
                source = inspect.getsource(cls)
        ident = {
            "adapter": VERSION,
            "class": f"{cls.__module__}.{cls.__qualname__}",
            "deepeval": _deepeval_version() if cls.__module__.startswith("deepeval.") else None,
            "source": source,
            "settings": metric_settings(metric),
            "model": _stable(getattr(metric, "model", None)),
            "evaluation_model": _stable(getattr(metric, "evaluation_model", None)),
            "fields": getattr(fields, "__qualname__", None) if fields else None,  # its body: the code version
        }
        self.settings = ident
        self.scorer_version = hashlib.sha256(
            json.dumps(ident, sort_keys=True, default=str).encode()
        ).hexdigest()[:16]
        self._store = None
        self.stats = {"judged": 0, "cached": 0}

    def _fresh(self) -> Any:
        return type(self.metric)(**self._kwargs)

    @staticmethod
    def _check_single_turn(metric: Any) -> None:
        try:
            from deepeval.metrics.base_metric import BaseArenaMetric, BaseConversationalMetric
        except ImportError:
            return
        if isinstance(metric, BaseConversationalMetric | BaseArenaMetric):
            raise TypeError(
                f"{type(metric).__name__} grades conversations or arenas, not one run: "
                "metric_scorer takes single-turn metrics (BaseMetric)"
            )

    def bind_workdir(self, workdir: str | Path) -> None:
        """Project binds scorers that keep state to its work dir: verdicts are cached there."""
        if self.cache:
            from fiden.evals.verdicts import VerdictStore

            self._store = VerdictStore(Path(workdir) / "verdicts.sqlite")

    # -- the test case -------------------------------------------------------------------------------
    def test_case_fields(self, case: Case, output: Any, trace: Trace | None) -> dict:
        """The `LLMTestCase` arguments for this run, as plain data (tool calls as dicts)."""
        values: dict[str, Any] = {
            "input": _input(case),
            "actual_output": _text(output),
            "expected_output": _expected_output(case),
            "context": None,
            "retrieval_context": retrieved(trace),
            "tools_called": tool_calls(trace) or None,
            "expected_tools": _expected_tools(case),
        }
        exp = plain(case.expected)
        if isinstance(exp, dict) and exp.get("context"):
            ctx = exp["context"]
            values["context"] = [_text(c) for c in ctx] if isinstance(ctx, list) else [_text(ctx)]
        if self.fields is not None:
            values.update(self.fields(case, output, trace) or {})
        return {k: v for k, v in values.items() if v is not None}

    def test_case(self, case: Case, output: Any, trace: Trace | None = None):
        """The run as a DeepEval `LLMTestCase`."""
        return self._build(self.test_case_fields(case, output, trace))

    @staticmethod
    def _build(values: dict):
        LLMTestCase, ToolCall = _deepeval()
        values = dict(values)
        for key in ("tools_called", "expected_tools"):
            if key in values:
                values[key] = [t if isinstance(t, ToolCall) else ToolCall(**t) for t in values[key]]
        return LLMTestCase(**values)

    def view(self, case: Case, output: Any, trace: Trace | None) -> str:
        """The test case fields the metric reads, as text: what `fiden judge audit` compares with what
        the agent saw."""
        values = self.test_case_fields(case, output, trace)
        parts = []
        for name in _fields_read(self.metric):
            if name not in values:
                continue
            value = values[name]
            if name in ("tools_called", "expected_tools"):
                lines = []
                for t in map(_tool_dict, value):
                    line = f"- {t.get('name')}({_text(t.get('input_parameters') or {})})"
                    if t.get("output") is not None:
                        line += f"\n  -> {_text(t['output'])}"
                    lines.append(line)
                text = "\n".join(lines)
            elif isinstance(value, list):
                text = "\n".join(f"- {_text(v)}" for v in value)
            else:
                text = _text(value)
            parts.append(f"{name}:\n{text}")
        return "\n\n".join(parts)

    # -- scoring -------------------------------------------------------------------------------------
    def _measure(self, test_case) -> Score:
        if self._rebuildable:
            metric = self._fresh()
            metric.measure(test_case)
            return self._score(metric)
        with self._lock:  # one metric, one measurement at a time
            self.metric.measure(test_case)
            return self._score(self.metric)

    def _score(self, metric: Any) -> Score:
        if getattr(metric, "error", None):
            raise MetricError(f"{self.name}: {metric.error}")
        if getattr(metric, "skipped", False):
            raise MetricError(f"{self.name} skipped the run")
        if metric.score is None:
            raise MetricError(f"{self.name} measured no score")
        passed = metric.is_successful()
        if passed is None:
            raise MetricError(f"{self.name} has no threshold to pass or fail against")
        labels: dict = {"metric": self.name, "threshold": metric.threshold}
        if getattr(metric, "confidence", None) is not None:
            labels["judge_confidence"] = metric.confidence
        reason = getattr(metric, "reason", None)
        return Score(float(metric.score), bool(passed), str(reason)[:1000] if reason else None, labels)

    def __call__(self, case: Case, output: Any, trace: Trace | None = None) -> Score:
        values = self.test_case_fields(case, output, trace)
        test_case = self._build(values)
        key = None
        if self._store is not None:  # cached by exactly what the metric is given
            body = json.dumps(_stable({k: values[k] for k in sorted(values)}), sort_keys=True, default=str)
            key = hashlib.sha256(f"{self.scorer_version}\n{body}".encode()).hexdigest()
            if (hit := self._store.get(key)) is not None:
                with self._lock:
                    self.stats["cached"] += 1
                if trace is not None:
                    trace.meta["verdict"] = "cached"
                return hit
        score = self._measure(test_case)
        with self._lock:
            self.stats["judged"] += 1
        if trace is not None:
            trace.meta["verdict"] = "judged"
        if self._store is not None:
            self._store.put(key, score)
        return score


def metric_scorer(
    metric: Any,
    *,
    fields: Callable[[Case, Any, Trace | None], dict] | None = None,
    cache: bool = True,
) -> DeepEvalScorer:
    """A DeepEval metric (any single-turn `BaseMetric`) as a fiden scorer. `fields(case, output, trace)`
    returns `LLMTestCase` fields to set or replace; `cache=False` measures every run, even an output
    measured before. See the module doc for how a run becomes a test case."""
    return DeepEvalScorer(metric, fields, cache)


__all__ = ["DeepEvalScorer", "MetricError", "metric_scorer", "retrieved", "tool_calls"]
