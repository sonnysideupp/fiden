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

The runnable example, [`examples/http-agent`](https://github.com/sonnysideupp/fiden/tree/main/examples/http-agent),
is a TypeScript server with no dependencies and a project around it:

```bash
cd examples/http-agent
fiden eval fiden_project.py:project --split all --spend-test-look                     # 3/6 passed
fiden eval fiden_project.py:project --split all --spend-test-look --config fixed.json # 6/6 passed
```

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
  other callers.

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
  `retriever`, `agent` or `component`), recorded as the run's spans, so a judge can check actions,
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
