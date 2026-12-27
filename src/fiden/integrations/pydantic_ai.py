"""Run pydantic-ai agents on any fiden ChatModel, and trace them into fiden.

    from fiden.integrations.pydantic_ai import instrument, prompted_model

    processor = instrument()                       # once: pydantic-ai's OTel spans -> fiden
    agent = Agent(prompted_model(make_llm("claude-code:haiku"), processor=processor), ...)
    with fd.trace("run", {"q": q}, case_id=case.id):
        agent.run_sync(q)

- `prompted_model(chat)` is a pydantic-ai `FunctionModel` served by a fiden ChatModel with
  `fiden.toolcall`. Function tools *and* output tools (pydantic-ai's structured output is a set of
  `final_result_*` tools) are listed in the system prompt; the reply's calls become `ToolCallPart`s,
  so pydantic-ai validates, retries and runs tools as with a native model. A call whose arguments
  can't be read is passed on as written, so the model gets pydantic-ai's precise "invalid arguments
  for tool X" retry rather than a misleading "invalid JSON output" one.
- `instrument()` turns on pydantic-ai's OpenTelemetry instrumentation with a
  `fiden.integrations.otel.FidenSpanProcessor`: agent runs, model requests (with tokens) and tool
  calls become fiden spans. Given the processor, the model also attaches the exact text prompt and
  reply, and its text tool-call trouble, to its model-request span. With logfire, pass the processor
  to `logfire.configure(additional_span_processors=[processor])` instead.

Needs `pydantic-ai`; `instrument()` also needs `opentelemetry-sdk`."""

from __future__ import annotations

import asyncio
from typing import Any

try:
    from pydantic_ai.messages import ModelMessage, ModelResponse, TextPart, ToolCallPart
    from pydantic_ai.models.function import AgentInfo, FunctionModel
    from pydantic_ai.usage import RequestUsage
except ImportError as exc:  # pragma: no cover - exercised only without the extra installed
    raise ImportError("fiden.integrations.pydantic_ai needs pydantic-ai: pip install pydantic-ai") from exc

from fiden import toolcall
from fiden.integrations._convert import pydantic_ai_messages
from fiden.integrations.otel import FidenSpanProcessor


def prompted_model(
    chat: Any,
    name: str | None = None,
    processor: FidenSpanProcessor | None = None,
    max_tokens: int | None = None,
    reprompts: int = 1,
) -> FunctionModel:
    """A pydantic-ai model served by a fiden ChatModel, with tool calls and structured output in text."""
    label = name or toolcall.model_label(chat)

    async def call(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        plain = pydantic_ai_messages(
            messages, info.instructions, info.function_tools, info.output_tools, info.allow_text_output
        )
        names = [t.name for t in [*info.function_tools, *info.output_tools]]
        span_id = _current_otel_span_id()
        turn = await asyncio.to_thread(
            toolcall.complete_tools,
            chat,
            plain,
            names,
            model=label,
            reprompts=reprompts,
            max_tokens=max_tokens,
        )
        reply = turn.reply
        parts: list = []
        if reply.content or not reply.calls:
            parts.append(TextPart(reply.content))
        parts += [ToolCallPart(c.name, c.arguments, tool_call_id=c.id) for c in reply.calls]
        i, o, _ = turn.usage
        if processor is not None and span_id is not None:
            processor.annotate(span_id, inputs={"messages": plain}, output=turn.text, model=label,
                               usage={"input_tokens": i, "output_tokens": o}, **turn.attrs())  # fmt: skip
        return ModelResponse(parts=parts, usage=RequestUsage(input_tokens=i, output_tokens=o))

    return FunctionModel(call, model_name=label)


def _current_otel_span_id() -> int | None:
    try:
        from opentelemetry import trace
    except ImportError:
        return None
    ctx = trace.get_current_span().get_span_context()
    return ctx.span_id if ctx.is_valid else None


def instrument(tracer_provider: Any = None) -> FidenSpanProcessor:
    """pydantic-ai's OTel instrumentation for every Agent, with spans recorded into fiden traces.
    Returns the processor (hand it to `prompted_model` for exact prompts on llm spans)."""
    from opentelemetry.sdk.trace import TracerProvider
    from pydantic_ai import Agent
    from pydantic_ai.models.instrumented import InstrumentationSettings

    processor = FidenSpanProcessor(source="pydantic-ai")
    provider = tracer_provider or TracerProvider()
    provider.add_span_processor(processor)
    Agent.instrument_all(InstrumentationSettings(tracer_provider=provider))
    return processor
