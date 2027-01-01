# Tracing

Mark component boundaries with decorators:

```python
import fiden as fd


class Agent:
    @fd.retriever
    def search(self, q: str, k: int): ...

    @fd.llm
    def generate(self, prompt: str) -> str:
        fd.set_attrs(model="claude-sonnet-5-5", temperature=0)
        ...

    @fd.tool
    def run_sql(self, sql: str): ...

    @fd.agent
    def ask(self, question: str): ...
```

To leave the agent's source untouched, instrument existing classes from outside instead:

```python
fd.instrument(ReadOnlyDB, "execute", kind="tool")
fd.instrument(ExampleRetriever, "search", kind="retriever")
```

## Who, which conversation, which build

Production traces can say who the run was for, which conversation it belongs to and which flags
were on; `fiden.configure(..., release="auto")` adds the commit, branch and deploy id. User ids are
hashed before they are stored. See [Production context](../concepts/production-context.md).

```python
fd.configure("traces.jsonl", environment="production")
fd.set_context(user=user_id, session=conversation_id, flags={"new_ranker": "on"})  # inside a run
fd.set_tools(tools)  # inside a model call
fd.feedback("thumbs", thumbs_up)  # inside a run: the user's verdict, 0 to 1 (or True/False)
```

`fd.feedback` is what `fiden start` counts failures from when no other verdict is given (over
OpenTelemetry it is the `fiden.feedback.<name>` attribute). A TypeScript agent records the same
fields with [fiden's TypeScript SDK](../quickstart/typescript.md), under the same names.

## Traces you already have

No re-instrumenting: import from where your traces already live, or point an OpenTelemetry
exporter at fiden.

```bash
fiden import langsmith --since 7d --feedback thumbs       # LangSmith's API (v2), see below
fiden import langfuse --since 7d --feedback thumbs        # Langfuse's API (v4), see below
fiden import phoenix --since 7d --feedback thumbs         # Arize Phoenix's REST API, see below
fiden import braintrust --since 7d --feedback thumbs      # Braintrust's REST API, see below
fiden import raindrop --since 7d --feedback thumbs_down   # Raindrop's Query API (docs/integrations/raindrop.md)
fiden import run.atif.jsonl                               # ATIF 2.0: Harbor, Claude Code, Codex, ... (docs/integrations/atif.md)
fiden import otel_export.json                             # OTLP/JSON: OpenInference, OTel GenAI, OpenLLMetry
fiden collect --port 4318                                 # live OTLP/HTTP endpoint, any language
```

The format is detected. `--feedback NAME` turns production feedback into verdicts: a trace whose
score of that name is below `--threshold` (default 0.5; thumbs down is 0) fails, so failure types
come from what users actually disliked. Crashed traces fail regardless; the rest stay unscored
rather than counted as passes. Re-importing adds the traces the file lacks and refreshes the ones
it has with feedback and scores that arrived since (a verdict `fiden rescore` gave stands).

## LangChain and LangGraph

A LangChain or LangGraph agent needs no decorators. Pass the tracer in the run's callbacks
(`pip install 'fiden[langchain] @ git+https://github.com/sonnysideupp/fiden'`):

```python
from fiden.integrations.langchain import FidenTracer

with fd.trace("run", question, case_id=case.id):
    graph.invoke({"messages": [("user", question)]}, config={"callbacks": [FidenTracer()]})
```

Model calls (messages, tool calls, token usage), tool calls (arguments and results), retriever calls,
the graph and its named nodes all become spans. Callbacks can only observe, so these tool spans are
not replayable; to replay, wrap the tool functions with `fd.tool` before building the tools. For a
LangGraph graph, `fiden.integrations.langgraph` does more: replayable tool calls, nodes as components,
and per-node tests from a checkpoint (see [LangGraph](../integrations/langgraph.md)).
`PromptedToolChat(chat=...)` runs a LangChain agent on any fiden `ChatModel` (tool calls in
text, see below), e.g. on the local Claude Code CLI during development.

## Text tool calling

`fiden.toolcall` (standard library only) is the protocol every integration uses to run a tool-using
agent on a model with no native tool calling here: tool schemas in the system prompt,
`<tool_call>{json}</tool_call>` blocks back. The parser accepts what models actually write:
Claude's native `<invoke name=...><parameter ...>` markup and its variants, a missing opening or
closing tag, and JSON with a brace or quote left off (repaired). Calls written after a tool result
the model invented are dropped (and the model is stopped before it writes one), unreadable markup
becomes an invalid call or a re-prompt rather than the agent's answer, and text after the calls is
flagged. Each llm span records the trouble as `tool_protocol`, and `fiden eval` prints it per model,
so a harness problem can't decide a model comparison.

## OpenAI Agents SDK, pydantic-ai, smolagents, and any OpenTelemetry instrumentation

Each is a thin optional module (install the framework yourself) that runs the agent on any fiden
`ChatModel` through `fiden.toolcall` and records its steps into the active `fd.trace`:

```python
from fiden.integrations.openai_agents import FidenModelProvider, use_fiden_tracing

use_fiden_tracing()  # the SDK's spans go to fiden instead of OpenAI's exporter
Runner.run_sync(agent, q, run_config=RunConfig(model_provider=FidenModelProvider(chat)))  # optional

from fiden.integrations.pydantic_ai import instrument, prompted_model

processor = instrument()  # pydantic-ai's OTel spans -> fiden
agent = Agent(prompted_model(chat, processor=processor), output_type=Flight)

from fiden.integrations.smolagents import FidenModel, instrument

instrument()  # OpenInference spans and code executions -> fiden
CodeAgent(tools=[...], model=FidenModel(chat))
```

Handoffs are tool calls, pydantic-ai's structured output is output tools, and smolagents' stop
sequences reach the model. `fiden.integrations.otel.FidenSpanProcessor` is the general piece: add it
to any OpenTelemetry `TracerProvider` (OpenInference, OpenLLMetry, logfire, GenAI conventions) and
the spans land in the active fiden trace with kinds, inputs, outputs and token counts, no collector
needed. To write your own integration, `fd.tracing.start_span` / `end_span` open and close spans
from callbacks, nested by span id.

To watch runs as they happen, run `fiden ui` and set `FIDEN_LIVE=http://127.0.0.1:4318`: spans
show in the page as they start and end, and `fd.stream_text(chunk)` streams a model's text. See
[Watching runs live](live-ui.md).

In production, `fd.configure("traces/prod.jsonl")` appends every `@fd.agent` call as one trace. A
`with fd.trace(...)` block saves only to its own `store=`, so the runs fiden makes itself never land
in production traces.
`fiden otlp traces.jsonl out.json` exports traces as OTLP/JSON spans using GenAI semantic
conventions.

## Failures that repeat

Agents sample, and simulated users vary, so one failed run is weak evidence. `fiden eval
--repeat-failures K` re-runs each failing case K more times and reports which failures repeat;
failure types, the dashboard and `tests generate --aim` then use only those. On τ-bench retail, 3 of
an agent's 5 train failures never recurred in 3 re-runs, and the 2 that did came from a quirk of the
benchmark's answer key. Set `Project(trials=3)` to score every case over several runs.
