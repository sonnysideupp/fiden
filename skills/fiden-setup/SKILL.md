---
name: fiden-setup
description: Wire an AI agent up to fiden so fiden can run it (eval, gate, blame), for agents in Python or, through a small HTTP server, any other language. Use after /fiden-instrument, or when the user asks to "set up fiden evals", "make fiden run my agent", "gate a change", or runs /fiden-setup. Then the fiden skill improves the agent.
---

# Setting an agent up for fiden's eval and gate

Tracing (the fiden-instrument skill) shows how an agent fails. To certify a fix, fiden must also
*run* the agent with a candidate config, on test cases, as many times as a gate needs. That takes
a project: `build(config)` (one run), the config today, what a fix may change, the cases and a
scorer. This skill writes it and checks it, then hands over to the fiden skill.

Say what you are doing as you go. Before editing a file, say what changes and how risky it is.
Nothing here needs to change the agent's behavior.

## 1. Where things stand

```bash
fiden doctor          # PASS/WARN/FAIL for fiden.toml, the project, traces, models, extras
```

No traces yet: run the fiden-instrument skill first (it is how test cases are found).

## 2. The project

### A Python agent

```bash
fiden init --auto --llm claude-code:sonnet     # reads the repository, writes fiden_project.py
```

`--auto` makes model calls (through the local Claude Code CLI with `claude-code:`): ask the user
first. It writes `fiden_project.py`, `agent_config.json` (the config the agent runs with today,
copied exactly), `fiden.toml`, and, when the agent hardcodes its prompt or model, a patch
(`fiden/wire-config.patch`) that makes it read `agent_config.json`. Show the patch; the user applies
it. Without a model: `fiden init --template function` (or `openai-agents`, `langgraph`,
`claude-agent-sdk`) and fill in the TODOs yourself, reading the agent's code.

### An agent in another language (TypeScript, Go, ...): a local HTTP server

fiden drives it through two endpoints, the contract Raindrop Workshop's replay servers also use,
so an existing replay server works as it is:

- `GET /health` answers `{"ok": true, "eventName": "<agent name>"}`.
- `POST /replay` receives `{"replayRunId", "messages", "userMessage", "systemPrompt", "model",
  "context", "input", "config"}`, runs the agent once with that system prompt and model (and
  anything else in `config`), waits for it to finish, and answers `{"status": "done", "output":
  <the answer>, "steps": [{"kind": "tool", "name", "input", "output", "error"}]}`. A failure is a
  non-2xx response, or `{"status": "error", "message"}`.

For TypeScript, fiden's SDK serves this contract: in a new file, `serve` from `fiden/server` (the
SDK is installed as the fiden-instrument skill says), calling the agent's real entry point with the
case's inputs and the config, with its tools wrapped in `fd.tool` so their calls come back as the
steps:

```ts
import { serve } from "fiden/server";
await serve((input, config) => runAgent(String(input["question"]), config), { port: 61020, name: "<agent name>" });
```

In another language, write the smallest server in the project's own language and conventions that
calls the agent's real entry point, in a new file. Pick a port in 61020-61044. Make replay avoid
side effects: no writes to the app's database, no emails or payments; inject test doubles where the
agent allows it. Add a script for it (`npm run agent-server`). `examples/http-agent` in the fiden
repository is a complete one, on `fiden/server`.

Then the project file, in Python, next to `fiden.toml`:

```python
import json
from pathlib import Path

import fiden as fd
from fiden.groundtruth import ExpectationStore, cases_from, expectation_scorer

HERE = Path(__file__).parent
BASE = json.loads((HERE / "agent_config.json").read_text())  # {"instructions": "...", "model": "..."}
build = fd.http_agent("http://127.0.0.1:61020", command="npm run agent-server", cwd=HERE)
scorer = expectation_scorer(fallback=fd.llm_judge("claude-code:haiku", "What a good answer does: ..."))
SPACE = fd.SearchSpace([fd.Param("instructions", text=True), fd.Param("model", [BASE["model"]], model=True)])
project = fd.Project(
    "support", build, BASE, cases_from(ExpectationStore(HERE / "fiden" / "tests.jsonl")), scorer, SPACE
)
```

`command=` starts the server when nothing answers on the port, and stops it afterwards. Copy the
agent's system prompt and model into `agent_config.json` exactly as the code has them today, and
make the server pass `systemPrompt` and `model` through to the agent.

## 3. Test cases

From the traced runs (failures first), drafted by a model and confirmed by a person:

```bash
fiden tests draft --traces traces/prod.jsonl --failed --llm claude-code:sonnet   # model calls: ask first
fiden review                                                                  # the user confirms them
```

Or write a few `fd.Case(...)` by hand in the project file. A gate needs enough of them: `fiden
power` says whether the test split could show any change at all.

## 4. Check it

```bash
fiden doctor --project fiden_project.py:project
fiden eval --split val --repeat-failures 2      # runs the agent: say how many runs, ask first
```

`fiden eval` is the proof that fiden can run the agent: each case runs, is scored, and the failures
that repeat are separated from chance. Then hand over: "fiden can run the agent. The fiden skill
(/fiden) finds a fix and gates it on held-out cases."
