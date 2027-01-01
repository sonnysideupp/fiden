---
name: fiden-instrument
description: Add fiden tracing to an AI agent and show the user the ways it fails, from its own runs. Use when the user says "instrument my agent", "add tracing", "set up fiden", "trace this agent", "why does my agent fail", or runs /fiden-instrument, in a repository with an agent in Python, TypeScript, Go or any language with OpenTelemetry. Not for an agent already traced into fiden (then use the fiden skill).
---

# Instrumenting an agent with fiden

Your goal: the agent's next real runs land in a fiden traces file, and the user sees what fiden
finds in them (failure types, the system graph) within minutes. Do the smallest change that gets
one useful run recorded, prove it, then enrich.

Say what phase you are in and what you found, in a sentence or two, as you go. Before editing a file,
say what you will change and how risky it is. Never print API keys or `.env` values.

## Phase 0: orient (read only, a few minutes at most)

1. Check fiden: `fiden --version` and `fiden doctor`. If `fiden` is missing, tell the user to run
   `curl -fsSL https://raw.githubusercontent.com/sonnysideupp/fiden/main/install.sh | sh` and stop.
2. Find the agent's entry point (the function, route, worker or CLI that runs one task), its
   language and its framework, where its tools run, and how to run it once locally. If there are
   several entry points, ask which one to trace first.
3. Look for telemetry it already has: `opentelemetry`, `NodeSDK`, `TracerProvider`,
   `registerOTel`, Langfuse, LangSmith, Phoenix, Braintrust, Sentry, Datadog. Do not create a
   second global tracer provider next to one that exists.
4. If the traces already live in Langfuse, LangSmith, Phoenix or Braintrust, no code change is
   needed: `fiden start` reads them with the platform's keys from the environment
   (`fiden start --help`). Go to Phase 2.

## Phase 1: record one run

Pick the path that fits. Keep the agent's behavior identical.

### Python, no framework (or one fiden has no integration for)

```python
import fiden as fd

fd.configure(store="traces/prod.jsonl")  # once, at startup: every @fd.agent call becomes a trace


@fd.tool  # each tool the agent calls: recorded, and replayable in a gate
def lookup_order(order_id: str) -> dict: ...


@fd.agent  # the entry point: one call, one trace
def answer(question: str) -> str: ...
```

Mark model calls with `@fd.llm` (and `fd.set_attrs(model=...)` inside) when the agent calls a
model directly. To leave a class untouched, `fd.instrument(MyAgent, "run", kind="agent")` from the
module that starts the agent. fiden's core has no dependencies, so adding it to the agent's
environment never conflicts. Use the project's own tool (`uv add`, `poetry add`, `pip install`
into its venv). Until fiden is on PyPI (`pip index versions fiden` finds nothing, or a package
whose home page is not github.com/sonnysideupp/fiden), install it from the repository:
`uv add 'fiden @ git+https://github.com/sonnysideupp/fiden'`.

### Python frameworks

- **LangChain / LangGraph**: `from fiden.integrations.langchain import FidenTracer`, pass
  `config={"callbacks": [FidenTracer()]}` to `invoke`, inside `with fd.trace("run", inputs,
  store=fd.TraceStore("traces/prod.jsonl")):`. For LangGraph, `fiden init --from-langgraph
  module:graph` does more (docs/integrations/langgraph.md).
- **OpenAI Agents SDK**: `from fiden.integrations.openai_agents import use_fiden_tracing;
  use_fiden_tracing()` once, and `@fd.agent` (or `fd.trace`) around `Runner.run`.
- **pydantic-ai / smolagents**: `fiden.integrations.pydantic_ai.instrument()` /
  `fiden.integrations.smolagents.instrument()`.
- **The app already has an OpenTelemetry TracerProvider**: add
  `fiden.integrations.otel.FidenSpanProcessor()` to it; do not make another provider.

### TypeScript, Go, or any other language: OpenTelemetry into `fiden collect`

fiden runs a local OTLP/HTTP endpoint; the agent exports to it. Start it in a second terminal (or in
the background) and leave it running:

```bash
fiden collect --out traces/prod.jsonl          # http://127.0.0.1:4318/v1/traces
```

`fiden ui --traces traces/prod.jsonl` takes the same exports on the same port and also shows each
run live in a local page (spans, model messages, tool calls, the graph): use it instead of
`fiden collect` when the user is watching. Never both on one port.

Then the agent's process needs `OTEL_EXPORTER_OTLP_ENDPOINT=http://127.0.0.1:4318` and
`OTEL_SERVICE_NAME=<agent name>`, and an exporter that speaks OTLP/HTTP with JSON
(`@opentelemetry/exporter-trace-otlp-http` in Node; Go's `otlptracehttp` sends protobuf, which
needs `fiden[otlp]`). Read the installed package's README before writing code: versions move.

- **Vercel AI SDK 7+**: OpenTelemetry moved to `@ai-sdk/otel`: `registerTelemetry(new
  OpenTelemetry())` once, with a `NodeSDK` whose `traceExporter` is an `OTLPTraceExporter()`.
  Give each call `telemetry: { functionId: "<agent name>" }` (that names the run in fiden).
  AI SDK 5 and 6: `experimental_telemetry: { isEnabled: true, functionId: "<agent name>" }` instead.
- **OpenAI Agents SDK (JS)**: `@arizeai/openinference-instrumentation-openai-agents`:
  `new OpenAIAgentsInstrumentation({ tracerProvider }).manuallyInstrument(agents)`.
- **Anything else**: the framework's OpenInference or OpenTelemetry GenAI instrumentation, or
  manual spans with `gen_ai.*` attributes. What fiden reads is in docs/integrations/otel.md.
- A short-lived process must flush before it exits (`await sdk.shutdown()` in Node).

Working examples, runnable without API keys: `examples/typescript-ai-sdk` and
`examples/typescript-openai-agents` in the fiden repository.

### Check Phase 1

Run the agent once, the way the user does. Then:

```bash
fiden show traces/prod.jsonl --limit 1      # the run: its input, output, model and tool calls
```

If nothing arrived: the entry point you traced is not the one that ran; the process did not get
the environment variables; `fiden collect` is not running (or is on another port); the process
exited before flushing; or spans went to another provider. Fix the cause; do not add more
instrumentation on top. If `fiden show` prints the run but its input or output is empty, it is not
useful yet: fix that before going on.

## Phase 2: the first insight

Record more runs (ten or more real ones: the agent's test inputs, a batch of production requests,
or the user's own script), then:

```bash
fiden start                      # reads traces/prod.jsonl (or the platform configured)
fiden graph traces/prod.jsonl    # each component and tool: calls, errors, latency, tokens
fiden clusters traces/prod.jsonl # the failure types, with evidence
```

To look at the runs themselves, tell the user about `fiden ui --traces traces/prod.jsonl`: a local
page (this machine only) with every run's spans, model messages and tool calls, the graph and the
failure types. Python agents stream into it live with `FIDEN_LIVE=http://127.0.0.1:4318` set.

Show the user the failure types and the graph's error column, and say what they mean in a
sentence each. Crashes and tool errors are failures without any grading. For failures that are
wrong answers, runs need verdicts:

- production feedback already on the traces (thumbs, scores): `fiden start --feedback NAME`;
  over OpenTelemetry, a span attribute `fiden.feedback.<name>` (0 to 1) on the run;
- a judge model grades a sample: `fiden start --judge claude-code:haiku` (or `anthropic:<model>`).
  This makes model calls: say how many (`--judge-sample`, 50 by default) and ask first.

## Handoff

- Verified: "Traced. I ran the agent N times; fiden sees <the top failure types / the graph>.
  Next: /fiden-setup wires the agent up so fiden can re-run it and certify a fix."
- Needs the user: "Traced, but I could not run the agent here (<why>). Run `<command>`; the runs
  land in traces/prod.jsonl; then `fiden start`."
- Blocked: say exactly what failed and the evidence, and stop. Do not guess at APIs.

Add `traces/` and `.fiden/` to `.gitignore` when they are not: traces are customer data.
