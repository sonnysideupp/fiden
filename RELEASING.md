# Releasing fiden

Releases go to PyPI from CI, by trusted publishing (`.github/workflows/release.yml`): no API token is
stored anywhere. A release is a version tag; everything below up to the tag can be run and re-run
locally without publishing anything.

## One-time setup

1. On pypi.org, under the `fiden` project (or "pending publishers" before the first upload), add a
   trusted publisher: owner `sonnysideupp`, repository `fiden`, workflow `release.yml`, environment
   `pypi`.
2. In the GitHub repository settings, create the environment `pypi`. Add required reviewers to it, so
   a pushed tag waits for a person to approve the upload.

## Each release

The version lives in one place, `src/fiden/__init__.py` (`pyproject.toml` reads it from there).

```bash
# 1. bump the version, date its CHANGELOG.md section, then check everything the release job checks
$EDITOR src/fiden/__init__.py                       # __version__ = "0.2.0"
$EDITOR CHANGELOG.md                                # "## [0.2.0] - unreleased" -> "## [0.2.0] - YYYY-MM-DD"
uv sync && uv run ruff check . && uv run ruff format --check . && uv run pytest -q
uv run python scripts/gen_cli_reference.py          # if a command changed (tests fail otherwise)

# 2. build, and check what would be uploaded
rm -rf dist && uv build                             # dist/fiden-0.2.0.tar.gz and the wheel
uvx twine check --strict dist/*                     # metadata and the README render on PyPI
uv run --no-project python scripts/check_wheel.py dist/*.whl   # data files, extras, entry points, links

# 3. install the wheel alone in a fresh environment, and run the first-run path from it
uv venv /tmp/fiden-release && VIRTUAL_ENV=/tmp/fiden-release uv pip install dist/*.whl
(cd "$(mktemp -d)" && /tmp/fiden-release/bin/fiden --version \
  && /tmp/fiden-release/bin/fiden start --demo \
  && { /tmp/fiden-release/bin/fiden verify --demo; test $? -eq 2; } \
  && /tmp/fiden-release/bin/fiden doctor)

# 4. commit, tag and push: this is the step that publishes
git commit -am "Release 0.2.0"
git tag -a v0.2.0 -m "fiden 0.2.0"
git push origin main v0.2.0
```

The release workflow then checks that the tag matches `__version__`, runs ruff and the tests, builds,
runs `twine check`, `scripts/check_wheel.py` and the fresh-install smoke test, and uploads (after the
`pypi` environment's approval).
Then:

- Create the GitHub release for the tag, with the version's `CHANGELOG.md` section as its notes
  (`gh release create v0.2.0 --title "fiden 0.2.0" --notes-file notes.md`, notes.md holding that
  section). The `Changelog` URL in the package metadata points at `CHANGELOG.md`.
- Replace `pip install git+https://github.com/sonnysideupp/fiden` with `pip install fiden` in
  `README.md`, `docs/`, the messages fiden prints and the CI templates after the first release
  (`grep -rn "git+https" README.md llms.txt docs src templates skills`).

## Uploading by hand (only if CI cannot)

Trusted publishing is preferred. If the workflow is unavailable, from a clean checkout of the tag,
with a PyPI API token scoped to the `fiden` project:

```bash
rm -rf dist && uv build && uvx twine check --strict dist/*
uv publish --publish-url https://test.pypi.org/legacy/ --token "$TEST_PYPI_TOKEN"   # rehearse on TestPyPI
uv publish --token "$PYPI_TOKEN"                                                     # the real upload
```

A version number can be uploaded to PyPI once: a broken release is fixed by the next version (and
`pypi.org` "yank" for the broken one), never by re-uploading.
