# Releasing fiden

Releases go to PyPI from CI, by trusted publishing (`.github/workflows/release.yml`): no API token is
stored anywhere. A release is a version tag; everything below up to the tag can be run and re-run
locally without publishing anything.

## One-time setup

1. On pypi.org, under the `fiden` project (or "pending publishers" before the first upload), add a
   trusted publisher: owner `sonnysideupp`, repository `fiden`, workflow `release.yml`, environment
   `pypi`. Do the same on test.pypi.org with environment `testpypi`, for rehearsals.
2. In the GitHub repository settings, create the environments `pypi` and `testpypi`. Add required
   reviewers to `pypi`, so a pushed tag waits for a person to approve the upload.
3. Turn on private vulnerability reporting (Settings > Code security), which SECURITY.md points
   reporters to.

## Rehearse on TestPyPI

Actions > release > Run workflow (on main, or on the release branch) runs everything a release
does, the tag checks aside, and uploads to TestPyPI instead of PyPI. A version already on TestPyPI
is skipped, not an error. Then, in a fresh environment:

```bash
uv venv /tmp/fiden-test && VIRTUAL_ENV=/tmp/fiden-test uv pip install \
  --index-url https://test.pypi.org/simple/ --extra-index-url https://pypi.org/simple/ fiden
/tmp/fiden-test/bin/fiden --version
```

## Each release

The version lives in one place, `src/fiden/__init__.py` (`pyproject.toml` reads it from there).

```bash
# 1. bump the version, date its CHANGELOG.md section, then check everything the release job checks
$EDITOR src/fiden/__init__.py                       # __version__ = "0.2.0"
$EDITOR CHANGELOG.md                                # "## [0.2.0] - unreleased" -> "## [0.2.0] - YYYY-MM-DD",
                                                    # and its link at the bottom: ...compare/<0.1.0>...v0.2.0
uv sync && uv run ruff check . && uv run ruff format --check . && uv run pytest -q
uv run python scripts/check_types.py                # mypy, against the baseline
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

The release workflow then checks that the tag matches `__version__`, that the tagged commit is on
main and that its CHANGELOG section is dated; runs ruff, mypy and the tests on Python 3.12, 3.13 and
3.14; builds, runs `twine check`, `scripts/check_wheel.py` and the fresh-install smoke test; uploads
(after the `pypi` environment's approval); and creates the GitHub release for the tag, its notes the
version's CHANGELOG section (`scripts/changelog_section.py`), the wheel and sdist attached.
Then:

- Replace `pip install git+https://github.com/sonnysideupp/fiden` with `pip install fiden` in
  `README.md`, `docs/`, the messages fiden prints and the CI templates after the first release
  (`grep -rn "git+https" README.md llms.txt docs src templates skills`).
- In the release commit, set `ON_PYPI=1` in `install.sh`. Until then it installs from git, whatever PyPI
  says: before the first upload the name could be anyone's, and PyPI metadata is whatever its uploader
  wrote, so the script never trusts it. Check it after the release:
  `curl -fsSL https://raw.githubusercontent.com/sonnysideupp/fiden/main/install.sh | sh` in a fresh
  account or container should print `installing fiden[mcp]` (the PyPI name, not a `git+` URL). The `uvx --from 'fiden @ git+...'`
  line in `README.md` becomes `uvx --from fiden fiden`.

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
