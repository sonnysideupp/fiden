# HTTP agents: eval, gate and blame for any language

fiden's eval, gate and blame run the agent once per case, with the config under test. A Python
agent is called in process. An agent in any other language runs as a small local server, and
`fd.http_agent` is the project's `build`:

```python
import fiden as fd

build = fd.http_agent("http://127.0.0.1:61020", command=["node", "server.ts"], cwd=HERE)
project = fd.Project("support", build, BASE, cases, score, SPACE)
```

`command=` starts the server when nothing answers on the port, waits for `GET /health`, and stops it
(its whole process group) when fiden exits. Without it, start the server yourself.

## TypeScript: `fiden/server`

fiden's TypeScript SDK implements the server side: `serve` answers the contract below, runs the
agent with the case's inputs and the config under test, and returns the tool calls the run made
(`fd.tool`, or any integration's) as its `steps`.

```ts
import * as fd from "fiden";
import { serve } from "fiden/server";

const lookupOrder = fd.tool(async function lookupOrder(orderId: string) { /* ... */ });

// input: the case's inputs; config: the config under test
await serve((input, config) => runAgent(String(input["question"]), config), { port: 61020, name: "support-agent" });
```

`fidenHandler(fn)` (fetch-style: Next.js, Hono, Bun, Deno) and `fidenNodeHandler(fn)` (Node,
Express) mount the same handler in a server you already have: at `/replay`, and `/health`. See
[the SDK's README](https://github.com/sonnysideupp/fiden/blob/main/sdks/typescript/README.md#letting-fiden-run-your-agent).

The runnable example, [`examples/http-agent`](https://github.com/sonnysideupp/fiden/tree/main/examples/http-agent),
is such a server and a project around it (with the SDK built, as in the
[TypeScript quickstart](../quickstart/typescript.md#1-see-it-work-with-no-api-key)):

```bash
cd examples/http-agent && npm ci
fiden eval fiden_project.py:project --split all --spend-test-look                     # 3/6 passed
fiden eval fiden_project.py:project --split all --spend-test-look --config fixed.json # 6/6 passed
```

In any other language, the server is a few dozen lines: the two routes below.

## The contract

The routes and fields are the ones Raindrop Workshop's replay servers use, so one server answers
both; fiden adds `input`, `config`, `output` and `steps`.

### `GET /health`

```json
{"ok": true, "eventName": "support-agent", "models": ["gpt-5"]}
```

Any 2xx JSON object without `"ok": false` means ready. `eventName`, `port`, `cwd`, `command` and
`models` are optional (Workshop shows them).

### `POST /replay`

fiden sends, per run:

```json
{
  "replayRunId": "fdn-3f2a...",
  "messages": [{"role": "user", "content": "Where is order 7?"}],
  "userMessage": "Where is order 7?",
  "systemPrompt": "You are a support agent. ...",
  "model": "gpt-5",
  "context": {"tier": "gold"},
  "input": {"question": "Where is order 7?", "tier": "gold"},
  "config": {"instructions": "You are a support agent. ...", "model": "gpt-5"}
}
```

- `userMessage` is the case input named `message`, `question`, `prompt`, `query`, `input`, `text`
  or `task` (else its only string, else the inputs as JSON); `context` holds the other inputs.
- `systemPrompt` is the config's `instructions` (or `system_prompt`, `system`: `prompt_keys=`), and
  `model` its `model` (`model_key=`): what fiden's optimizer changes. A server that reads only these
  two follows every candidate. `config` is the whole config under test, for servers that take more.
- With `$FIDEN_TEST_SECRET` set, it is sent as the `X-Fiden-Test` header, so a server can refuse
  other callers. `fiden/server` requires it, except on a loopback address with no secret set.

The server answers:

```json
{
  "status": "done",
  "output": "I can't find order 7.",
  "steps": [
    {"kind": "tool", "name": "lookupOrder", "input": {"orderId": "7"}, "output": null, "error": "order 7 not found"},
    {"kind": "llm", "name": "chat", "input": "...", "output": "...", "model": "gpt-5"}
  ]
}
```

- `output` is the run's answer, which the scorer checks.
- `steps` (optional) are what the agent did: tool and model calls (`kind`: `tool`, `llm`,
  `retriever`, `agent` or `component`; `tool` when there is none, and `tool` is read as `name`, as
  `fiden/server` sends them), recorded as the run's spans, so a judge can check actions,
  failure types group by the failing tool, and blame sees components. They are observed steps:
  fiden never replays them.
- A failed run: a non-2xx status, or `{"status": "error", "message": "..."}`. fiden records it as a
  crashed run with that message.

### Runs read from the agent's traces (Workshop servers)

A Workshop replay server answers `{"replayId": ..., "status": "done"}` with no `output`: its agent's
traces carry the run. Give `traces_port=` and send the agent's OpenTelemetry export there:

```python
build = fd.http_agent("http://127.0.0.1:61020", traces_port=4318)
```

fiden listens on `127.0.0.1:4318/v1/traces` itself (so no `fiden collect` on that port), and the
run is the trace whose spans carry the `replayRunId` as the value of any string attribute (Workshop's
replay skill puts it in the SDK's metadata). Its root span's output is the run's output and its
spans are the run's steps, read as in the [OpenTelemetry contract](otel.md). A trace that has not
arrived after `trace_wait=` seconds (default 30) fails the run with a message saying so.

### Options

| | default | |
|---|---|---|
| `timeout` | 300 | seconds one `POST /replay` may take |
| `start_timeout` | 60 | seconds `command` has to make `/health` answer |
| `headers` | none | extra request headers |
| `secret_env` | `FIDEN_TEST_SECRET` | the variable sent as `X-Fiden-Test` |

### The http template

`fiden init --template http` writes a smaller client instead of `fd.http_agent`: it posts
`{"input": {...}, "config": {...}}` to `$AGENT_URL` (default `http://localhost:8000/agent`) with the
`X-Fiden-Test` header, and reads `output` and `steps` from the reply, as above. `fiden/server`
answers it too, at `/agent`.
