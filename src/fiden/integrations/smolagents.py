"""smolagents on fiden: a smolagents `Model` served by any fiden ChatModel, and the agent's runs
traced into the active fiden trace.

    from fiden.integrations.smolagents import FidenModel, instrument

    instrument()                                   # once per process
    model = FidenModel(make_llm("claude-code:haiku"))
    with fd.trace("run", {"question": q}, case_id=case.id):
        CodeAgent(tools=[], model=model, managed_agents=[...]).run(q)

- `FidenModel` needs no tool-calling shim: a CodeAgent writes code in text, and a ToolCallingAgent
  whose model returns no native tool calls parses the `Action: {...}` blob its own prompt asks for.
  Stop sequences ("Observation:", "</code>") are passed to the model, so a CLI-backed model is
  stopped there instead of writing the observation itself and playing out an imagined run.
- `instrument()` turns on OpenInference's smolagents instrumentation with spans going to
  `fiden.integrations.otel.FidenSpanProcessor`: every agent run (manager and managed agents), step,
  model call (with tokens) and tool call becomes a span, and so does each code execution (which
  OpenInference does not trace).

Notes from running it: OpenInference only traces Model classes exported by the `smolagents`
package, so `FidenModel` is exported there by this module. smolagents' code-execution timeout (30 s
by default) includes managed-agent calls; with a slow model, raise it
(`executor_kwargs={"timeout_seconds": 1200}`) or a delegation times out and the managed agent keeps
running in an orphaned thread.

Needs `smolagents`; `instrument()` also needs `opentelemetry-sdk` and
`openinference-instrumentation-smolagents`."""

from __future__ import annotations

import json
from typing import Any

try:
    import smolagents
    from smolagents.models import ChatMessage, MessageRole, Model, TokenUsage
except ImportError as exc:  # pragma: no cover - exercised only without the extra installed
    raise ImportError("fiden.integrations.smolagents needs smolagents: pip install smolagents") from exc

from fiden.llm import complete, cut_at_stop
from fiden.toolcall import model_label


class FidenModel(Model):
    """A smolagents Model over a fiden ChatModel (text in, text out)."""

    def __init__(self, chat: Any, model_id: str | None = None, max_tokens: int | None = None, **kwargs: Any):
        super().__init__(flatten_messages_as_text=True, model_id=model_id or model_label(chat), **kwargs)
        self.chat, self.max_tokens = chat, max_tokens

    def generate(
        self,
        messages: list,
        stop_sequences: list[str] | None = None,
        response_format: dict[str, str] | None = None,
        tools_to_call_from: list | None = None,
        **kwargs: Any,
    ) -> ChatMessage:
        kw = self._prepare_completion_kwargs(messages=messages, stop_sequences=None, **kwargs)
        plain = [
            {"role": str(getattr(m["role"], "value", m["role"])), "content": _text(m.get("content"))}
            for m in kw["messages"]
        ]
        last_usage = getattr(self.chat, "last_usage", None)
        if callable(last_usage):
            last_usage()
        text = cut_at_stop(
            complete(self.chat, plain, stop=stop_sequences, max_tokens=self.max_tokens), stop_sequences
        )
        used = last_usage() if callable(last_usage) else None
        i, o = (used[0], used[1]) if used else (0, 0)
        return ChatMessage(role=MessageRole.ASSISTANT, content=text, raw=text, token_usage=TokenUsage(i, o))


def _text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(str(c.get("text", "")) if isinstance(c, dict) else str(c) for c in content)
    return "" if content is None else str(content)


# OpenInference wraps `generate` only on Model subclasses exported by the `smolagents` package.
smolagents.FidenModel = FidenModel

_PROVIDER = None


def instrument(tracer_provider: Any = None) -> Any:
    """OpenInference's smolagents instrumentation, with spans recorded into fiden traces (and code
    executions as tool spans). Idempotent; returns the TracerProvider used."""
    global _PROVIDER
    if _PROVIDER is not None:
        return _PROVIDER
    from openinference.instrumentation.smolagents import SmolagentsInstrumentor
    from opentelemetry.sdk.trace import TracerProvider
    from smolagents.local_python_executor import LocalPythonExecutor

    from fiden.integrations.otel import FidenSpanProcessor

    provider = tracer_provider or TracerProvider()
    provider.add_span_processor(FidenSpanProcessor(source="smolagents"))
    SmolagentsInstrumentor().instrument(tracer_provider=provider)
    tracer = provider.get_tracer("fiden.integrations.smolagents")
    original = LocalPythonExecutor.__call__

    def traced_call(self, code_action: str, *args: Any, **kw: Any):
        with tracer.start_as_current_span(
            "python_interpreter", attributes={"fiden.kind": "tool", "input.value": code_action}
        ) as span:
            out = original(self, code_action, *args, **kw)
            span.set_attribute("output.value", json.dumps({
                "logs": getattr(out, "logs", ""), "output": repr(getattr(out, "output", out))[:4000],
                "is_final_answer": getattr(out, "is_final_answer", False),
            }))  # fmt: skip
            return out

    LocalPythonExecutor.__call__ = traced_call
    _PROVIDER = provider
    return provider
