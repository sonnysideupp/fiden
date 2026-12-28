# Example and development

`examples/tiny_sql_agent` is a text-to-SQL agent over SQLite with a deterministic stand-in LLM. It
needs no keys and no GPU:

```bash
uv run fiden optimize examples/tiny_sql_agent/project.py:project --rounds 3
```

## Development

```bash
uv sync && uv run pytest && uv run ruff check .
```
