# Contributing to fiden

Thank you for helping. Bug reports, fixes, docs and integrations are all welcome. For a large change
(a new command, a change to the gate's statistics), open an issue first so we can agree on the shape
before you write it.

## Set up

fiden uses [uv](https://docs.astral.sh/uv/). Python 3.12 or newer.

```bash
git clone https://github.com/sonnysideupp/fiden && cd fiden
uv sync                      # the package, editable, with the dev tools (pytest, ruff, mypy)
uv run fiden start --demo    # check it works: a first verdict on bundled traces
```

The core is standard-library only; integrations import their framework lazily, inside the function
that needs it. Please keep it that way: `dependencies = []` in pyproject.toml is on purpose.

## Before you open a pull request

```bash
uv run ruff check . && uv run ruff format --check .   # lint and format (ruff format . fixes)
uv run pytest -q                                        # the whole suite; it needs no keys or network
uv run python scripts/check_types.py                    # mypy, against scripts/mypy-baseline.txt
uv run python scripts/gen_cli_reference.py              # if you changed a command, flag or help text
```

The TypeScript SDK (`sdks/typescript`, Node 22 or newer for its tools) has its own checks; its
end-to-end tests run against this checkout's fiden, and the TypeScript examples run on the SDK built
here:

```bash
cd sdks/typescript && npm ci
npm run check      # types, lint, unit tests, both builds, the package as a user loads it
npm run test:e2e   # against this checkout's fiden collect, fiden ui and HTTP clients (needs uv)
```

Coverage, child processes included (the CLI, a code gate's sides): `uv run coverage run -m pytest &&
uv run coverage combine && uv run coverage report`. The framework integrations' tests skip unless
the framework is installed; CI's `integrations` job installs them (see `.github/workflows/ci.yml`).

- **Tests.** A bug fix comes with a test that fails without the fix. Tests run offline: use the
  scripted models (`fiden.llm.ScriptedChat`, `FunctionChat`) and local fake servers, never a real
  provider. Use fake values for anything secret-shaped.
- **Types.** fiden ships `py.typed`. `scripts/check_types.py` fails on any mypy error that is not in
  the baseline, and on a baseline error you fixed, until `--update` writes the smaller baseline:
  the baseline only shrinks.
- **CLI reference.** `docs/reference/cli.md` is generated from the parser; a test fails when it is
  out of date. Give every argument real help text.
- **Docs.** A user-visible change gets a line in `CHANGELOG.md` under the unreleased version, and
  the docs page it affects. Every page is in `mkdocs.yml`'s nav (a test checks).
- **Exit codes.** A verdict exits 0 to 3; a usage or setup error 64; a crash or a network failure
  70; Ctrl-C 130 (`fiden.exit_codes`). A new error path must not exit with a verdict's code.

## Commit messages and review

Write the commit message as what changed and why, in plain sentences. Keep a pull request to one
change; the template asks what it fixes and how you checked it. CI runs ruff, the tests on Python
3.12 to 3.14, the suite under coverage, the integrations with their frameworks installed, mypy
against the baseline, a fresh install of the wheel, and the TypeScript SDK's checks with its
examples.

By contributing you agree that your contribution is licensed under the
[Apache License 2.0](LICENSE), like the rest of fiden, and you follow the
[code of conduct](CODE_OF_CONDUCT.md). Security issues go through [SECURITY.md](SECURITY.md), not
public issues.
