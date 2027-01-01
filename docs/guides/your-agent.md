# Your own agent

Start the project file one of two ways, in the agent's repository:

```bash
fiden init --auto --llm claude-code:sonnet   # reads the repo and writes a project that loads
fiden init --template langgraph              # or: function, http, openai-agents, claude-agent-sdk
```

`--auto` works out the framework from the imports, reads the files where the agent, its prompt and
tools are defined (`.env` files and keys are never read; secrets in code are masked), and writes
`fiden_project.py`. It also writes `agent_config.json` with the prompt and settings the agent runs with
today, copied exactly. It loads the project the way fiden will and repairs it until it does. If the agent hardcodes its
prompt, it also writes `fiden/wire-config.patch`, which makes the agent read `agent_config.json` so an
accepted fix can reach production. Nothing in your code is changed; review the patch and `git apply`
it. A template does the same with TODOs for you to fill in.

What you need:

- **An agent callable from Python.** `build(config)` returns a function that runs one request.
  The settings fiden may change (prompt text, few-shot count, retries, model per component) go in
  `config`; everything else stays your code. An agent in TypeScript or another language is served
  over HTTP and `fd.http_agent(url)` is the build ([HTTP agents](../integrations/http-agents.md);
  TypeScript's `fiden/server` serves it).
- **Cases with a way to score them.** Existing eval cases work; with no checkable answer, use
  [`fd.llm_judge`](llm-judge.md). With no cases at all, record traces from production or staging
  (`with fd.trace(...)` per run and `@fd.tool` on tools, or `FidenTracer` for LangChain/LangGraph)
  and turn them into reviewed tests with `fiden tests draft` and `fiden review`.
- **Recorded tool calls, or tools safe to run.** Replays use recorded tool results. Tools that
  change real systems need a state adapter (`fd.track_state`) or a sandboxed copy; see
  [Environment state](../concepts/replay-fidelity.md#environment-state).
- **An LLM for drafting, proposing and judging** (`--llm anthropic:<model>`,
  `claude-code:<model>` or `openai:<model>[@url]`). Scoring and the gate need none.
  Or fiden's hosted models, `fiden:judge`, `fiden:proposer` and `fiden:setup`, with `FIDEN_API_KEY`
  from fiden cloud. They are tuned on outcomes across teams (which verdicts reviewers overturned,
  which fixes were merged) and keep improving; the open prompts in this package stay the default.

Start with `fiden eval --repeat-failures 2`. If no failure repeats, there is nothing for an
optimizer to fix yet, and the useful output is the test set and the gate. A worked project is in
`examples/tiny_sql_agent/project.py`.
