# The full workflow

```bash
pip install git+https://github.com/sonnysideupp/fiden     # not on PyPI yet
fiden init                                                 # writes fiden.toml: set `project` and `traces` in it
fiden import export.jsonl                                  # or from Phoenix, LangSmith, Langfuse or OpenTelemetry

fiden eval --repeat-failures 2 --traces traces.jsonl       # score; which failures repeat, which were chance
fiden clusters traces.jsonl --min-fail-rate 0.5            # the failure types that repeat
fiden rescore traces.jsonl                                 # after fixing the scorer: re-judge recorded runs
fiden tests draft --failed                                 # draft expected outcomes from failing traces
fiden tests generate -n 20 --aim                           # or invent scenarios aimed at those failure types
fiden review                                               # confirm tests, label outputs, see the dashboard
fiden optimize --out out                                   # search for a better config, gated on test cases
fiden gate --candidate out/config.json --comment gate.md   # the verdict, as a pull-request comment
fiden graph traces.jsonl                                   # the system graph: components, calls, data flow
fiden improve --traces runs.jsonl --llm SPEC --plan        # optimize one component at a time, in blame order
fiden gate --base main --head my-branch                    # or certify any change between two commits
fiden mcp                                                  # or let a coding agent do it (guides/mcp.md)
```

Every command reads `fiden.toml` from the nearest parent directory. The example in
`examples/tiny_sql_agent` runs all of this without keys except drafting and generating, which need
an LLM. Every model is an adapter (anything with `complete(messages) -> str`; no LiteLLM, no
provider SDKs): `anthropic:<model>`, `openai:<model>[@url]` for any OpenAI-compatible server,
`claude-code:<model>`, `local:<name>[@digest]` for an open model (fine-tuned or not) served on this
machine ([post-training](post-training.md)), or your own as `module:Class` / `file.py:factory`. Register a provider with
`fiden.llm.register(name, factory)` or a `fiden.llm` entry point in an installable package ([writing a plugin](../integrations/plugins.md)).
Built-in adapters also take `stop=[...]` and `max_tokens=N` per call (`ClaudeCodeChat` streams and
ends the CLI process at the first stop sequence, so a ReAct model can't play out an imagined run);
`fiden.llm.complete(chat, messages, stop=..., max_tokens=...)` works with any adapter, cutting the
reply afterwards for those that don't take them. All `claude-code` models in a process share one
limit on concurrent CLI calls, `$FIDEN_CLAUDE_CODE_WORKERS` (default 4); see
[Fast gates](fast-gates.md) for the other providers.
