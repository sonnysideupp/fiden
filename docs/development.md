# Example and development

`examples/tiny_sql_agent` is a text-to-SQL agent over SQLite with a deterministic stand-in LLM. It
needs no keys and no GPU:

```bash
uv run fiden optimize examples/tiny_sql_agent/project.py:project --rounds 3
```

The TypeScript examples (`examples/typescript-ai-sdk`, `examples/typescript-openai-agents`,
`examples/http-agent`) need no keys either: see the [TypeScript quickstart](quickstart/typescript.md).

## Development

```bash
uv sync && uv run pytest && uv run ruff check .
(cd sdks/typescript && npm ci && npm run check && npm run test:e2e)   # the TypeScript SDK
```
