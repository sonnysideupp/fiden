# Releasing fiden

A release is the Python package on PyPI and the TypeScript SDK (`sdks/typescript`) on npm, both
named `fiden`, at one version. The Python package goes to PyPI from CI, by trusted publishing
(`.github/workflows/release.yml`): no API token is stored anywhere. A release is a version tag;
everything below up to the tag can be run and re-run locally without publishing anything. The npm
package is published as [the TypeScript SDK on npm](#the-typescript-sdk-on-npm) says.

Neither name is published yet. Until each is, nothing tells users to install it by name: the docs
install from this repository (`git+https://github.com/sonnysideupp/fiden` for Python, a packed
`sdks/typescript` for TypeScript), and say that `pip install fiden` / `npm install fiden` work from
the first release.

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

The version lives in `src/fiden/__init__.py` (`pyproject.toml` reads it from there), and the
TypeScript SDK ships at the same version: `sdks/typescript/package.json`, its `package-lock.json` and
`src/version.ts` (a test fails when they differ: `cd sdks/typescript && npm version --no-git-tag-version
0.2.0`, then `src/version.ts`).

```bash
# 1. bump the version, date its CHANGELOG.md section, then check everything the release job checks
$EDITOR src/fiden/__init__.py                       # __version__ = "0.2.0"
$EDITOR CHANGELOG.md                                # "## [0.2.0] - unreleased" -> "## [0.2.0] - YYYY-MM-DD",
                                                    # and its link at the bottom: ...compare/<0.1.0>...v0.2.0
uv sync && uv run ruff check . && uv run ruff format --check . && uv run pytest -q
uv run python scripts/check_types.py                # mypy, against the baseline
uv run python scripts/gen_cli_reference.py          # if a command changed (tests fail otherwise)
(cd sdks/typescript && npm ci && npm run check && npm run test:e2e)   # the TypeScript SDK, against this fiden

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

## The TypeScript SDK on npm

The same idea as PyPI: published from GitHub Actions by trusted publishing (OIDC, no npm token
stored), with provenance, after a person approves it in a protected environment. No workflow here
publishes to npm yet; add the job below only after the one-time setup.

One-time setup:

1. In the GitHub repository settings, create an environment `npm` with required reviewers. Do this
   before any workflow names it: a job that names an environment that does not exist creates it,
   unprotected, and would publish without an approval.
2. npm configures a trusted publisher in a package's settings, so the first upload, which also
   claims the name, is by hand, by a maintainer with two-factor authentication, from a clean
   checkout of the release tag (check npm's trusted-publishing docs first; if it can now be set up
   before the first upload, skip this):

   ```bash
   cd sdks/typescript && npm ci && npm run check   # check builds dist/ and loads it as a user would
   npm pack --dry-run                              # exactly dist/, README.md, LICENSE, package.json
   npm publish --access public                     # prepack builds again; asks for the 2FA code
   ```

3. On npmjs.com, in the `fiden` package's settings, add a trusted publisher: GitHub Actions, owner
   `sonnysideupp`, repository `fiden`, workflow `release.yml`, environment `npm`. Then set
   "Require two-factor authentication and disallow tokens", and revoke any token used for step 2.

Then add a job to `.github/workflows/release.yml`, after `publish` (so npm never gets a version
PyPI refused), with the actions pinned by commit SHA like the others:

```yaml
  publish-npm:
    if: github.event_name == 'push'
    needs: publish
    runs-on: ubuntu-latest
    environment: npm          # protected: a person approves each upload
    permissions:
      contents: read
      id-token: write         # trusted publishing; npm adds provenance on its own
    defaults:
      run: { working-directory: sdks/typescript }
    steps:
      - uses: actions/checkout@<sha>  # with: { persist-credentials: false }
      - uses: actions/setup-node@<sha>  # with: { node-version: "24", registry-url: "https://registry.npmjs.org" }
      - run: npm install -g npm@latest   # trusted publishing needs npm 11.5.1 or later
      - run: test "v$(node -p 'require("./package.json").version')" = "$GITHUB_REF_NAME"
      - run: npm ci && npm run check
      - run: npm publish --access public
```

After the first npm release:

- Replace the packed-tarball instructions with `npm install fiden` in `README.md`, `docs/`,
  `llms.txt`, `skills/` and `sdks/typescript/README.md`
  (`grep -rn "npm pack\|first npm release" README.md llms.txt docs skills sdks/typescript/README.md`).
  The examples keep `"fiden": "file:../../sdks/typescript"`: they test the SDK in the checkout.
- `install.sh` installs only the Python CLI; its `ON_PYPI` flag (above) is about PyPI and nothing in
  it reads npm, so it needs no change for npm.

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
