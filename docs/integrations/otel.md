# OpenTelemetry: agents in any language

An agent in Go or any other language, or one that already exports OpenTelemetry, sends its traces to
fiden over OpenTelemetry. `fiden collect` is a local OTLP/HTTP endpoint: point the exporter at it and
every run lands in a traces file that `fiden start`, `clusters`, `graph`, `show` and `tests draft`
read.

A TypeScript agent can use fiden's [TypeScript SDK](../quickstart/typescript.md) instead, which
sends this same contract with nothing else to set up; next to an OpenTelemetry setup the app already
has, its `FidenSpanProcessor` adds fiden to the existing tracer provider
([below](#an-existing-opentelemetry-setup-in-node)). Python agents use fiden's Python SDK
([tracing](../guides/tracing.md)), or `fiden.integrations.otel.FidenSpanProcessor` likewise.

```bash
fiden collect --out traces/prod.jsonl          # http://127.0.0.1:4318/v1/traces
OTEL_EXPORTER_OTLP_ENDPOINT=http://127.0.0.1:4318 node agent.ts
fiden start --traces traces/prod.jsonl         # failure types, judge trust, power
fiden graph traces/prod.jsonl                  # the agent's components and where runs fail
```

`fiden ui` accepts the same exports on the same port and shows the runs live in a local page
([the live UI](../guides/live-ui.md)); everything below applies to it too.

Runnable examples, with no API key (a scripted model stands in), each also traced with the SDK
(`agent.ts`):

- [`examples/typescript-ai-sdk`](https://github.com/sonnysideupp/fiden/tree/main/examples/typescript-ai-sdk):
  `agent-otel.ts`, the Vercel AI SDK 7 with `@ai-sdk/otel`.
- [`examples/typescript-openai-agents`](https://github.com/sonnysideupp/fiden/tree/main/examples/typescript-openai-agents):
  `agent-otel.ts`, the OpenAI Agents SDK with OpenInference's instrumentation.

Each has the export it sends recorded in `recorded/otel.json` (and the SDK's in `recorded/sdk.json`);
`fiden import recorded/otel.json --out t.jsonl --feedback thumbs` reads it without running node.

To let fiden **run** the agent (eval, gate, blame), serve it over HTTP as well:
[HTTP agents](http-agents.md).

## Setting up the exporter

### Vercel AI SDK 7

```ts
import { OpenTelemetry } from "@ai-sdk/otel";
import { OTLPTraceExporter } from "@opentelemetry/exporter-trace-otlp-http";
import { NodeSDK } from "@opentelemetry/sdk-node";
import { registerTelemetry } from "ai";

const sdk = new NodeSDK({ serviceName: "support-agent", traceExporter: new OTLPTraceExporter() });
sdk.start();
registerTelemetry(new OpenTelemetry());
// on each call: generateText({ ..., telemetry: { functionId: "support-agent" } })
// before a short-lived process exits: await sdk.shutdown()
```

AI SDK 5 and 6 emit spans without `@ai-sdk/otel`: pass
`experimental_telemetry: { isEnabled: true, functionId: "support-agent" }` on each call.

### OpenAI Agents SDK (JS)

```ts
import * as agents from "@openai/agents";
import { OpenAIAgentsInstrumentation } from "@arizeai/openinference-instrumentation-openai-agents";
import { OTLPTraceExporter } from "@opentelemetry/exporter-trace-otlp-http";
import { NodeSDK } from "@opentelemetry/sdk-node";

const sdk = new NodeSDK({ serviceName: "refund-agent", traceExporter: new OTLPTraceExporter() });
sdk.start();
new OpenAIAgentsInstrumentation().manuallyInstrument(agents);
```

### An existing OpenTelemetry setup in Node

An app that already has a tracer provider keeps it: fiden's TypeScript SDK adds a span processor
to it, beside the app's other exporters, and sends the spans to `fiden collect` or `fiden ui`
(`FIDEN_ENDPOINT`), production context and hashed user ids included:

```ts
import * as fd from "fiden";
import { FidenSpanProcessor } from "fiden/otel";

fd.init();
const provider = new NodeTracerProvider({ spanProcessors: [new FidenSpanProcessor(), ...yourProcessors] });
```

### Go

```go
exp, _ := otlptracehttp.New(ctx, otlptracehttp.WithEndpoint("127.0.0.1:4318"), otlptracehttp.WithInsecure())
tp := sdktrace.NewTracerProvider(sdktrace.WithBatcher(exp))
otel.SetTracerProvider(tp)
defer tp.Shutdown(ctx)
```

Go's exporter sends protobuf: install fiden with the `otlp` extra (`fiden[otlp]`). This snippet is not run by fiden's tests. Name spans and set
attributes as in the contract below.

## The contract

What `fiden collect` accepts and which attributes it reads. An SDK or instrumentation that follows
it gets every fiden feature; anything else is kept as a plain component span.

### Endpoint

| | |
|---|---|
| URL | `POST http://127.0.0.1:4318/v1/traces` (`--host`, `--port`) |
| Body | OTLP/HTTP `ExportTraceServiceRequest`: `application/json` always; `application/x-protobuf` with `fiden[otlp]` installed. `Content-Encoding: gzip` accepted. At most 32 MiB, before and after decompression. |
| Ids | OTLP/JSON's hex `traceId` / `spanId` / `parentSpanId` |
| Reply | `200 {"partialSuccess": {}}`; when the buffer is full (a million spans waiting) the spans not kept are counted in `partialSuccess.rejectedSpans`. `400` for a malformed body, `404` for another path, `415` for another content type (or protobuf without `fiden[otlp]`), `413` for too large, `403` for a browser request from another origin. |
| Chunked bodies | accepted (Node's exporter sends them); otherwise a `Content-Length` is required |

### A trace is a run

- Spans are grouped by `traceId`. A trace is written once its root span (no `parentSpanId`) has
  arrived and no span of it has come for `--grace` seconds (default 2), or 60 s after its last span
  without a root. Stopping `fiden collect` (Ctrl-C) writes everything buffered.
- **The root span is the run**: its input and output are the run's, its error crashes the run,
  and its children are the run's steps. When several spans lack a parent, the earliest is the root.
  A root that is itself a model or tool call stays a step too.
- **The run's name**, in order: `gen_ai.agent.name`, `ai.telemetry.functionId`,
  `traceloop.workflow.name`, `agent.name` on the root, else the root span's name. Give the run a
  stable name (the AI SDK's `functionId`): the graph and the failure types group by it.
- `service.name` (resource attribute) is kept as the run's service.
- `session.id` or `gen_ai.conversation.id` puts runs into one conversation: its turns share a split
  and count as one case in the statistics. `user.id` and `tag.tags` are kept.

### A span's kind

First match wins:

1. `fiden.kind`: `agent`, `llm`, `tool`, `retriever` or `component`.
2. `openinference.span.kind`: `LLM`, `DECISION` → llm; `TOOL` → tool; `AGENT` → agent;
   `RETRIEVER`, `RERANKER`, `EMBEDDING` → retriever; `CHAIN`, `PROMPT`, `GUARDRAIL`, `EVALUATOR` →
   component.
3. `gen_ai.operation.name`: `chat`, `text_completion`, `generate_content` → llm; `execute_tool` →
   tool; `invoke_agent`, `create_agent` → agent; `embeddings`, `retrieval` → retriever; any other →
   component.
4. `gen_ai.tool.name` or `tool.name` → tool; `gen_ai.request.model`, `llm.model_name`,
   `gen_ai.system`, or a name starting `chat ` → llm; `gen_ai.agent.name` or `agent.name` → agent.
5. Otherwise a component.

A span's name is `gen_ai.tool.name` or `tool.name` when set, the run name keys above for an agent
span, else the span name. Numbers in names (`step 3`) are masked when runs are compared.

### Input, output, error

| | read from, first present |
|---|---|
| Input | `fiden.inputs`, `input.value`, `gen_ai.input.messages`, `gen_ai.tool.call.arguments`, `gen_ai.prompt` |
| Output | `fiden.output`, `output.value`, `gen_ai.output.messages`, `gen_ai.tool.call.result`, `gen_ai.completion` |
| Error | status `ERROR` (code 2): its message, else the `exception` event's `exception.type: exception.message`, else `error.type` |

JSON strings are parsed. A message like `order 7 not found` (no `Class:` prefix) is grouped by
the `exception.type` the span recorded, with its ids and numbers masked, so the same failure on
different inputs is one failure type.

Model calls: `gen_ai.request.model` / `gen_ai.response.model` / `llm.model_name`;
`gen_ai.usage.input_tokens`, `gen_ai.usage.output_tokens` (or OpenInference's
`llm.token_count.*`); `llm.cost.total` when the SDK reports cost.

### Verdicts: which runs failed

fiden needs a verdict per run to count failures. Without one, only crashed runs (root span with
status `ERROR`) count.

- **`fiden.feedback.<name>`** on any span of the trace, a number from 0 to 1 (a boolean as 0/1):
  the user's thumbs, a business outcome, an online evaluator. `fiden start` uses it on its own;
  `fiden collect --feedback <name>` and `fiden import --feedback <name>` mark runs below
  `--threshold` (default 0.5) failed as they are written.
- OpenInference annotations (`annotations.N.annotation.name` / `.score` / `.label`, and the
  `trace.` and `session.` scoped forms) and GenAI `gen_ai.evaluation.result` events are read the
  same way.

### Replays

A span attribute holding a `replayRunId` that `fd.http_agent(..., traces_port=)` sent ties the trace
to that replay run (any attribute with that string value; see [HTTP agents](http-agents.md)).

### Stability

These keys are the contract SDKs target (fiden's TypeScript SDK included): they are only added to.
A key is removed only with a major version and a CHANGELOG entry.
