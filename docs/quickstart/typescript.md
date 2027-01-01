# Quickstart: TypeScript

fiden's TypeScript SDK (`fiden` on npm, from its first release) traces a TypeScript agent into
fiden: each run, its model calls and tool calls, who it was for and which build served it. fiden then
shows the failure types and the system graph, and, with the agent served over HTTP, runs it to gate
a change. It has integrations for the Vercel AI SDK, the OpenAI and Anthropic SDKs, the OpenAI
Agents SDK and OpenTelemetry, and no runtime dependencies.

An agent that already exports OpenTelemetry, or one in another language, can send its spans to fiden
without the SDK: see [OpenTelemetry](../integrations/otel.md).

```bash
curl -fsSL https://raw.githubusercontent.com/sonnysideupp/fiden/main/install.sh | sh   # the fiden CLI
fiden setup               # optional: the skills for your coding agent, then ask it for /fiden-instrument
```

## 1. See it work, with no API key

The examples run a scripted model, so they need only node 22.18 or later. Until the SDK is on npm,
they use the one in the repository, built first:

```bash
git clone --depth 1 https://github.com/sonnysideupp/fiden && cd fiden
(cd sdks/typescript && npm ci && npm run build)
cd examples/typescript-ai-sdk && npm ci
fiden collect --out traces/prod.jsonl &      # an OTLP/HTTP endpoint on 127.0.0.1:4318
node agent.ts                                # ten support questions, with a thumbs verdict on each
kill %1                                      # stopping the collector writes what it holds
fiden start --traces traces/prod.jsonl
```

```
fiden start: 10 traces from traces/prod.jsonl (fiden traces)
  verdicts: score 'thumbs' on 10 traces (below 0.5 fails)
  4 of 10 runs failed (40%, 95% CI 17%-69%)

Failure types
    4 of 4 failures (40% of runs, CI 17%-69%): tool:lookupOrder Error: order <n> not found
       seen tool lookupOrder failed: Error: order 7 not found: in 4/4 failing runs, 0/6 passing
```

`fiden ui --traces traces/prod.jsonl` instead of `fiden collect` shows each run in a local page:
spans, model messages, tool calls, the graph and the failure types. With
`FIDEN_LIVE=http://127.0.0.1:4318` set, a run shows up while it is still running, each span as it
starts and ends and a model's reply as it streams.

```bash
fiden graph traces/prod.jsonl                # the components, and where runs fail
fiden show traces/prod.jsonl --failed --limit 1
```

`examples/typescript-openai-agents` is the same with the OpenAI Agents SDK. In each example,
`agent-otel.ts` is the same agent traced with OpenTelemetry instead of the SDK.

## 2. Your agent

Install the SDK in your agent's project. Until it is on npm, from a packed copy of the repository's
(`npm pack` builds it first):

```bash
git clone --depth 1 https://github.com/sonnysideupp/fiden ~/fiden
(cd ~/fiden/sdks/typescript && npm ci && npm pack)          # writes fiden-0.2.0.tgz
npm install ~/fiden/sdks/typescript/fiden-0.2.0.tgz         # `npm install fiden` from the first npm release
```

Start tracing once, when the process starts, and make each run of the agent one trace:

```ts
import * as fd from "fiden";
import { registerTelemetry } from "ai";
import { fidenTelemetry } from "fiden/ai-sdk";

fd.init(); // to `fiden collect` / `fiden ui` on this machine; FIDEN_ENDPOINT to change it
registerTelemetry(fidenTelemetry()); // every generateText / streamText call, its model calls and tools

const answer = await fd.trace("support-agent", { inputs: { question }, user: userId, session: conversationId }, () =>
  runAgent(question),
);
```

The other integrations are `wrapOpenAI` (`fiden/openai`), `wrapAnthropic` (`fiden/anthropic`),
`FidenTracingProcessor` for the OpenAI Agents SDK (`fiden/openai-agents`) and `FidenSpanProcessor`
for an app that already has an OpenTelemetry tracer provider (`fiden/otel`). Without one, wrap your
own functions: `fd.tool(fn)`, `fd.llm(fn)`, `fd.retriever(fn)`, `fd.agent(fn)`. A short-lived
process calls `await fd.shutdown()` before it exits; a serverless handler, `await fd.flush()`.
Everything the SDK does, with every option, is in
[its README](https://github.com/sonnysideupp/fiden/blob/main/sdks/typescript/README.md).

**Say which runs failed.** fiden counts failures from a verdict per run. Give the user's feedback,
or any 0-to-1 outcome, inside the run:

```ts
fd.feedback("thumbs", thumbsUp); // true/false, or a number from 0 to 1
```

Without one, only crashed runs count. `fiden start --judge SPEC` grades a sample with a model
instead (it calls that model).

In production, send the traces to a `fiden collect` you run (`FIDEN_ENDPOINT`), to your own
OpenTelemetry collector, or to a file (`FIDEN_TRACES_FILE`). User ids are hashed before they leave
the process; [production context](../concepts/production-context.md) has what is recorded.

## 3. Let fiden run it: eval and gate

To gate a change, fiden runs the agent once per case with the config under test. Serve it with
`fiden/server`, and make `fd.http_agent` the project's `build`:

```ts
import { serve } from "fiden/server";

// input: the case's inputs; config: the config fiden is trying (the system prompt, the model, ...)
await serve((input, config) => runAgent(String(input["question"]), config), { port: 61020 });
```

```python
build = fd.http_agent("http://127.0.0.1:61020", command=["node", "server.ts"], cwd=HERE)
```

`examples/http-agent` is a complete one:

```bash
cd ../http-agent && npm ci
fiden eval fiden_project.py:project --split all --spend-test-look                     # 3/6 passed
fiden eval fiden_project.py:project --split all --spend-test-look --config fixed.json # 6/6 passed
```

The tool calls each run made (`fd.tool`) come back as its steps, so a judge can check the agent's
actions and failure types group by the failing tool. [HTTP agents](../integrations/http-agents.md)
has the contract; it is compatible with Raindrop Workshop's replay servers, so one server can serve
both. Then the [full workflow](../guides/workflow.md): test cases from the failing traces,
`fiden optimize`, and `fiden gate`.
