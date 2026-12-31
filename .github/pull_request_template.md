## What this changes

<!-- One change per pull request. What it fixes or adds, and why. Link the issue: Fixes #123 -->

## How it was checked

<!-- The command you ran as a user would, and what it printed before and after. -->

- [ ] A test that fails without this change
- [ ] `uv run ruff check . && uv run ruff format --check .`
- [ ] `uv run pytest -q`
- [ ] `uv run python scripts/check_types.py`
- [ ] `uv run python scripts/gen_cli_reference.py`, if a command or its help changed
- [ ] A `CHANGELOG.md` line, if users will notice
