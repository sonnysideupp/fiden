# fiden for TypeScript

Trace your TypeScript agent into [fiden](https://github.com/sonnysideupp/fiden/tree/main): agents, model calls, tools and retrievers,
with who each run was for, which conversation, which build and which feature flags. Then let fiden's
`eval`, `gate`, `optimize` and `blame` run it.

- No runtime dependencies. Node 20 or later. ESM and CommonJS, with types.
- Integrations for the Vercel AI SDK, the OpenAI and Anthropic SDKs, the OpenAI Agents SDK and
  OpenTelemetry.
- It never throws into your code and never blocks it. If fiden is down, traces are dropped and
  counted, and your agent keeps running.

## Quickstart (2 minutes)

```sh
curl -fsSL https://raw.githubusercontent.com/sonnysideupp/fiden/main/install.sh | sh   # the fiden CLI
fiden ui                     # a local page at http://127.0.0.1:4318, which also collects traces
```

The SDK is not on npm yet. Until its first release, install it from the repository, packed
(`npm pack` builds it first):

```sh
git clone --depth 1 https://github.com/sonnysideupp/fiden ~/fiden
(cd ~/fiden/sdks/typescript && npm ci && npm pack)          # writes fiden-0.2.0.tgz
npm install ~/fiden/sdks/typescript/fiden-0.2.0.tgz         # `npm install fiden` from the first npm release
```

```ts
import * as fd from "fiden";

fd.init(); // sends to `fiden ui` / `fiden collect` on this machine, by default

const lookupOrder = fd.tool(async function lookupOrder(orderId: string) {
  return { orderId, status: "shipped" };
});

const answer = await fd.trace(
  "support",
  { inputs: { question }, user: userId, session: conversationId, flags: { new_ranker: true } },
  async () => {
    const order = await lookupOrder("A-1001");
    return callYourModel(question, order);
  },
);
```

Run it with `FIDEN_LIVE=http://127.0.0.1:4318` set, and the run shows up in the page while it is
still running: each span as it starts and ends, and the model's reply as it streams. A runnable
version is in [examples/quickstart.ts](https://github.com/sonnysideupp/fiden/blob/main/sdks/typescript/examples/quickstart.ts). It needs no API key.

Serverless (Vercel, Lambda): call `await fd.flush()` before the handler returns, or pass it to
`waitUntil`.

## Recording

| | |
| --- | --- |
| `fd.trace(name, options?, fn)` | One run. `fn`'s return value is its output. Options: `inputs`, `user`, `session`, `flags`, `environment`, `tags`, `properties`, `caseId`, `meta`. |
| `fd.agent` `fd.llm` `fd.tool` `fd.retriever` `fd.component` | Wrap a function (sync, async, generator), or decorate a method (`@fd.tool`, TC39 or `experimentalDecorators`). Arguments are recorded by parameter name. `fd.tool({ name })(fn)` names it. |
| `fd.span(name, fn)`, `fd.startSpan` / `fd.endSpan`, `fd.record` | Spans without a wrapper. |
| `fd.setAttrs({ model, provider, usage, finishReason, costUsd, ... })` | On the active span. `usage` can use fiden's names or the provider's. |
| `fd.setTools(tools)` | The tools a model call was given, in any common shape (OpenAI, Anthropic, MCP, AI SDK). `[]` means it was given none. |
| `fd.setContext({...})`, `fd.setFeatureFlag(name, value)` | Production context, from anywhere inside the run. |
| `fd.feedback(name, score or boolean, { label, explanation })` | A score on the run. Give it inside the run, or before the next flush; see [Gaps](#gaps). |
| `fd.streamText(chunk)` | Show a model's streamed text live in `fiden ui`. |
| `fd.flush()`, `fd.shutdown()` | Send what is queued. |

## Integrations

```ts
// Vercel AI SDK (v7): every generateText/streamText/generateObject/embed, its model calls and tools
import { registerTelemetry } from "ai";
import { fidenTelemetry } from "fiden/ai-sdk";
registerTelemetry(fidenTelemetry()); // or per call: telemetry: { integrations: fidenTelemetry() }

// OpenAI / Anthropic SDKs: chat.completions, responses, embeddings, messages; streams too
import { wrapOpenAI } from "fiden/openai";
import { wrapAnthropic } from "fiden/anthropic";
const openai = wrapOpenAI(new OpenAI());
const anthropic = wrapAnthropic(new Anthropic());

// OpenAI Agents SDK
import { addTraceProcessor } from "@openai/agents";
import { FidenTracingProcessor } from "fiden/openai-agents";
addTraceProcessor(new FidenTracingProcessor());

// OpenTelemetry: spans from any instrumentation, next to your other exporters
import { FidenSpanProcessor } from "fiden/otel";
new BasicTracerProvider({ spanProcessors: [new FidenSpanProcessor()] });
```

Outside an `fd.trace`, each integration call becomes its own trace when tracing is on. Inside one,
it nests under the active span. The AI SDK runs a tool's `execute` with the tool's span active, so a
model call inside a tool nests under that tool.

## Letting fiden run your agent

fiden's `eval`, `gate` and `optimize` post each test case to your agent with the config they are
trying. `fiden/server` answers both of fiden's HTTP clients, `fd.http_agent(url)` in a project
(`GET /health`, `POST /replay`: [HTTP agents](https://github.com/sonnysideupp/fiden/blob/main/docs/integrations/http-agents.md)) and the `http`
project template (`fiden init --template http`, which posts to `AGENT_URL`), and returns the tool
calls the run made as `steps`:

```ts
import { serve } from "fiden/server";
const { origin, url } = await serve(async (input, config) => runAgent(input, config), { port: 8000 });
// fd.http_agent("http://127.0.0.1:8000") in the project, or AGENT_URL=http://127.0.0.1:8000/agent
```

[examples/http-agent](https://github.com/sonnysideupp/fiden/tree/main/examples/http-agent) is a complete one, with its project.

`fidenHandler(fn)` gives a fetch-style handler (Next.js, Hono, Bun, Deno), and `fidenNodeHandler(fn)`
gives a Node listener (Express). Requests must carry `X-Fiden-Test: $FIDEN_TEST_SECRET`. Without a
secret set, only `serve` on a loopback address answers. These runs are never sent to your production
traces.

## Configuration

`fd.init(options)`, or environment variables:

| Option | Environment | Default |
| --- | --- | --- |
| `endpoint` | `FIDEN_ENDPOINT` | `http://127.0.0.1:4318` (OTLP/HTTP, JSON; any OpenTelemetry collector works) |
| `headers`, `apiKey` | `FIDEN_HEADERS`, `FIDEN_API_KEY` | none (`apiKey` is sent as a bearer token) |
| `tracesFile` | `FIDEN_TRACES_FILE` | none (fiden's JSONL, written directly) |
| `sampleRate` | `FIDEN_SAMPLE_RATE` | `1` (whole traces, decided by trace id) |
| `pii` | `FIDEN_PII` | `["secret"]`; also `email`, `card`, `ssn`, `phone`, `ip`, or `all` |
| `userIds` | `FIDEN_USER_IDS` | `hash` (`u_` + HMAC-SHA256, key `FIDEN_USER_ID_SALT`); `keep` or `drop` |
| `recordInputs`, `recordOutputs` | `FIDEN_RECORD_INPUTS`, `FIDEN_RECORD_OUTPUTS` | `true` |
| `environment`, `service`, `version` | `FIDEN_ENVIRONMENT`, `FIDEN_SERVICE` (or `OTEL_SERVICE_NAME`), `FIDEN_VERSION` | from CI and hosting variables |
| `release` | | `"auto"`: commit, branch and deploy id from `GITHUB_SHA`, `VERCEL_GIT_COMMIT_SHA`, ... or `.git` |
| `disabled` | `FIDEN_DISABLED` | `false` |
| | `FIDEN_LIVE` | off; the address `fiden ui` prints |

Without `init` and without `FIDEN_ENDPOINT` or `FIDEN_TRACES_FILE` set, runs are recorded in memory
only.

## Field names

These are the attributes on the wire, the same ones fiden's Python SDK writes (`fiden otlp`). fiden reads
them back, and other OpenTelemetry tools read the standard ones. What each means, and the other names
fiden reads for it (OpenTelemetry's `feature_flag.*`, `gen_ai.tool.definitions`, Raindrop's), is in
[production context](https://github.com/sonnysideupp/fiden/blob/main/docs/concepts/production-context.md):

| What | OTLP attribute (the run's root span, or the resource) |
| --- | --- |
| user, and how it is stored | `user.id`, `fiden.user_id` (`hashed` / `raw`) |
| conversation | `session.id`, `gen_ai.conversation.id` |
| environment, deploy | `deployment.environment.name`, `deployment.id` |
| commit, branch, dirty tree | `vcs.ref.head.revision`, `vcs.ref.head.name`, `fiden.commit_dirty` |
| service, version | `service.name`, `service.version` |
| feature flags | `fiden.flags` (JSON object of strings) |
| tags, properties, case | `tag.tags`, `fiden.properties` (JSON object), `fiden.case_id` |
| feedback | `fiden.feedback.<name>` (number) |
| span kind, inputs, output | `fiden.kind`, `fiden.inputs`, `fiden.output` (JSON), `gen_ai.operation.name` |
| model call | `gen_ai.request.model`, `gen_ai.provider.name`, `gen_ai.usage.input_tokens`, `.output_tokens`, `.cache_read.input_tokens`, `.cache_write.input_tokens`, `.reasoning.output_tokens`, `gen_ai.response.finish_reasons`, `gen_ai.output.messages` (tool calls), `llm.cost.total`, `fiden.cost_source` |
| tools it was given | `fiden.tools` (JSON list of `{name, description?, input_schema?}`), `fiden.tools_source` |
| tool call | `gen_ai.tool.name`, `gen_ai.tool.call.id` |
| agent role, retry | `fiden.component`, `fiden.attempt` |

## Gaps

- Feedback given after a run has been sent does not reach fiden yet. `fiden collect` has no way to
  add a score to a stored trace.
- `identify` (user traits) and attachments have no place in fiden's trace model yet. `properties`
  are kept with the run (`meta["properties"]`), and nothing in fiden uses them yet.

## Development

```sh
npm ci
npm run check      # types, lint, unit tests, both builds, the package as a user loads it
npm run test:e2e   # against this checkout's `fiden collect`, `fiden ui` and http template (needs uv)
```
