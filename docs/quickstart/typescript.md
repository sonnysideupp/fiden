# Quickstart: TypeScript

A TypeScript agent sends its traces to fiden over OpenTelemetry; fiden reads them and shows the
failure types and the system graph. To gate changes, fiden runs the agent through a small HTTP
server. The Vercel AI SDK and the OpenAI Agents SDK are shown; any OpenTelemetry instrumentation
works the same way ([the contract](../integrations/otel.md)).

```bash
curl -fsSL https://raw.githubusercontent.com/sonnysideupp/fiden/main/install.sh | sh
fiden setup               # optional: the skills for your coding agent, then ask it for /fiden-instrument
```

## 1. See it work, with no API key

The examples run a scripted model, so they need only node 22.18 or later:

```bash
git clone --depth 1 https://github.com/sonnysideupp/fiden && cd fiden/examples/typescript-ai-sdk
npm ci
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
    4 of 4 failures (40% of runs, CI 17%-69%): tool:lookupOrder error: order <n> not found
       seen tool lookupOrder failed: order 7 not found: in 4/4 failing runs, 0/6 passing
```

`fiden ui --traces traces/prod.jsonl` instead of `fiden collect` shows each run as it arrives, in a
local page: spans, model messages, tool calls, the graph and the failure types.

```bash
fiden graph traces/prod.jsonl                # the components, and where runs fail
fiden show traces/prod.jsonl --failed --limit 1
```

`examples/typescript-openai-agents` is the same with the OpenAI Agents SDK.

## 2. Your agent

Install the OpenTelemetry SDK and the exporter:

```bash
npm install @opentelemetry/sdk-node @opentelemetry/exporter-trace-otlp-http @opentelemetry/api
npm install @ai-sdk/otel                      # AI SDK 7; for the OpenAI Agents SDK:
npm install @arizeai/openinference-instrumentation-openai-agents
```

Start tracing before the agent runs (see `tracing.ts` in the AI SDK example, or
[the setup for each SDK](../integrations/otel.md#setting-up-the-exporter)), give each call a stable
name (the AI SDK's `telemetry: { functionId: "support-agent" }`), and call `sdk.shutdown()` before
a short-lived process exits.

**Say which runs failed.** fiden counts failures from a verdict per run. Put the user's feedback,
or any 0-to-1 outcome, on the run's span:

```ts
span.setAttribute("fiden.feedback.thumbs", thumbsUp ? 1 : 0);
```

Without one, only crashed runs count. `fiden start --judge SPEC` grades a sample with a model
instead (it calls that model).

In production, export to your own collector as usual and keep a `fiden collect` next to it, or
send the traces to Langfuse, LangSmith, Phoenix or Braintrust and let `fiden start` read them from
there.

## 3. Let fiden run it: eval and gate

Serve the agent over HTTP (`GET /health`, `POST /replay`) and make `fd.http_agent` the project's
`build`: fiden posts each case with the config under test and scores what comes back.

```bash
cd ../http-agent
fiden eval fiden_project.py:project --split all --spend-test-look                     # 3/6 passed
fiden eval fiden_project.py:project --split all --spend-test-look --config fixed.json # 6/6 passed
```

`server.ts` there is the whole server, with no dependencies; [HTTP agents](../integrations/http-agents.md)
has the contract. It is compatible with Raindrop Workshop's replay servers, so one server can
serve both. Then the [full workflow](../guides/workflow.md): test cases from the failing traces,
`fiden optimize`, and `fiden gate`.
