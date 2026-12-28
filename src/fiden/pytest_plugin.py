"""fiden's pytest plugin, registered through the `pytest11` entry point: installed with fiden, it loads
itself and stays out of the way of tests that do not use it.

The held-out gate, the statistically meaningful assertion:

    @pytest.mark.fiden_gate(project="fiden_project.py:project")
    def test_prompt_fix(fiden_gate):
        fiden_gate("candidates/prompt_fix.json")      # fails with the gate's reasons unless ACCEPTED

Per-case checks while working, like DeepEval's `assert_test` (one test per case; not a gate):

    @pytest.mark.fiden_case(project="fiden_project.py:project", split="train", scorer=my_metric)
    def test_case(fiden_case):
        assert_case(fiden_case)

Fixtures:
- `fiden_project`: the project, from the test's mark (`project=`), else `--fiden-project`, else the
  `fiden_project` ini option, else `project` in fiden.toml;
- `fiden_gate`: `fiden_gate(config, **options)` runs `fiden.testing.assert_gate` on that project, with
  the mark's options (`allow_inconclusive`, `allow_insufficient`, `expected_fingerprint`, ...) as
  defaults; every test using it is marked `fiden_gate`, so `-m "not fiden_gate"` skips the gates;
- `fiden_case`: with `@pytest.mark.fiden_case(...)`, the test runs once per case of the split
  (default "train": the test split is the gate's, and looking at it case by case leaks it), and gets
  the case already run and scored (`fiden.testing.CaseRun`).

Options: `--fiden-max-runs N` caps the agent runs each gate may make (cached results are free; a gate
that needs more is INCONCLUSIVE and runs nothing); `--fiden-no-wait` leaves runs a usage limit stopped
unscored instead of waiting for its reset.

The terminal summary prints each gate's verdict line, with the test improvement and its confidence
interval, and a count of the per-case checks, which are not a verdict on anything."""

from __future__ import annotations

import pytest

from fiden import testing

_STASH = pytest.StashKey[testing.Session]()


def pytest_addoption(parser: pytest.Parser) -> None:
    group = parser.getgroup("fiden", "fiden: the held-out gate and per-case checks")
    group.addoption("--fiden-project", metavar="SPEC",
                    help="the fiden project for fiden_project / fiden_gate / fiden_case (module:attr or file.py:attr)")  # fmt: skip
    group.addoption("--fiden-max-runs", type=int, metavar="N",
                    help="agent runs each fiden gate may make; one that needs more runs nothing and is INCONCLUSIVE")  # fmt: skip
    group.addoption("--fiden-no-wait", action="store_true",
                    help="when a usage limit is reached, leave the rest unscored instead of waiting for its reset")  # fmt: skip
    parser.addini("fiden_project", "the fiden project (module:attr or file.py:attr) the fiden fixtures use")


def pytest_configure(config: pytest.Config) -> None:
    config.addinivalue_line(
        "markers",
        "fiden_gate(project=None, **options): a held-out fiden gate test; options are fiden_gate's "
        "defaults (allow_inconclusive, allow_insufficient, expected_fingerprint, trials, max_runs)",
    )
    config.addinivalue_line(
        "markers",
        "fiden_case(project=None, split='train', scorer=None, config=None): run the test once per case "
        "of the split, with the `fiden_case` fixture holding the case run and scored (not a gate)",
    )
    s = testing.Session(
        max_runs=config.getoption("fiden_max_runs"), wait=not config.getoption("fiden_no_wait")
    )
    config.stash[_STASH] = s
    testing._sessions.append(s)


def pytest_unconfigure(config: pytest.Config) -> None:
    s = config.stash.get(_STASH, None)
    if s is not None and s in testing._sessions:
        testing._sessions.remove(s)


def _spec(config: pytest.Config, mark: pytest.Mark | None) -> str | None:
    """The project spec: the mark's, else --fiden-project, else the ini option (None: fiden.toml's)."""
    if mark is not None and mark.kwargs.get("project"):
        return mark.kwargs["project"]
    return config.getoption("fiden_project") or config.getini("fiden_project") or None


def _project(config: pytest.Config, mark: pytest.Mark | None):
    spec = _spec(config, mark)
    if spec is not None and not isinstance(spec, str):
        return spec  # a Project object in the mark
    if spec is not None and ":" in spec and spec.split(":", 1)[0].endswith(".py"):
        from pathlib import Path

        path, _, attr = spec.partition(":")
        if not Path(path).is_absolute():  # relative to the rootdir, wherever pytest is run from
            spec = f"{config.rootpath / path}:{attr}"
    return testing.load(spec)


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_protocol(item: pytest.Item, nextitem):
    """Gates and case checks are filed under the test that ran them (fixtures included)."""
    s = item.config.stash.get(_STASH, None)
    if s is not None:
        s.current = item.nodeid
    yield
    if s is not None:
        s.current = None


def pytest_collection_modifyitems(items: list[pytest.Item]) -> None:
    for item in items:
        if (
            "fiden_gate" in getattr(item, "fixturenames", ())
            and item.get_closest_marker("fiden_gate") is None
        ):
            item.add_marker(pytest.mark.fiden_gate)  # `-m "not fiden_gate"` deselects every gate


def pytest_generate_tests(metafunc: pytest.Metafunc) -> None:
    mark = metafunc.definition.get_closest_marker("fiden_case")
    if mark is None:
        return
    if "fiden_case" not in metafunc.fixturenames:
        raise pytest.UsageError(
            f"{metafunc.definition.nodeid}: @pytest.mark.fiden_case needs a `fiden_case` argument"
        )
    project = _project(metafunc.config, mark)
    cases = testing.cases_of(project, mark.kwargs.get("split", "train"))
    metafunc.parametrize("fiden_case", cases, ids=[c.id for c in cases], indirect=True)


@pytest.fixture
def fiden_project(request: pytest.FixtureRequest):
    """The fiden project (see the module doc for where it comes from)."""
    mark = request.node.get_closest_marker("fiden_gate") or request.node.get_closest_marker("fiden_case")
    return _project(request.config, mark)


@pytest.fixture
def fiden_gate(request: pytest.FixtureRequest, fiden_project):
    """`fiden_gate(config, **options)`: the held-out gate on the project; fails unless ACCEPTED."""
    mark = request.node.get_closest_marker("fiden_gate")
    defaults = {k: v for k, v in (mark.kwargs if mark is not None else {}).items() if k != "project"}
    return _Gate(fiden_project, defaults)


class _Gate:
    """The `fiden_gate` fixture: `fiden_gate(config, **options)` runs `fiden.testing.assert_gate`."""

    def __init__(self, project, defaults: dict):
        self.project, self.defaults = project, defaults

    def __call__(self, config, **options):
        __tracebackhide__ = True
        return testing.assert_gate(self.project, config, **{**self.defaults, **options})

    def __repr__(self) -> str:
        return f"fiden_gate({self.project.name})"


@pytest.fixture
def fiden_case(request: pytest.FixtureRequest, fiden_project):
    """The case of this test, run and scored (`fiden.testing.CaseRun`); needs @pytest.mark.fiden_case."""
    mark = request.node.get_closest_marker("fiden_case")
    if mark is None or not hasattr(request, "param"):
        raise pytest.UsageError("the fiden_case fixture needs @pytest.mark.fiden_case(...) on the test")
    return testing.check_case(
        fiden_project, request.param, scorer=mark.kwargs.get("scorer"), config=mark.kwargs.get("config")
    )


def pytest_terminal_summary(terminalreporter, exitstatus, config: pytest.Config) -> None:
    s = config.stash.get(_STASH, None)
    if s is None or not (s.gates or s.cases):
        return
    tr = terminalreporter
    if s.gates:
        tr.write_sep("=", "fiden gate")
        unchecked: dict[str, int] = {}  # fingerprint -> gates that did not check it
        for test, report in s.gates:
            ok = report.accepted
            tr.write_line(f"{test or '(outside a test)'}", bold=True)
            tr.write_line(f"  {report.line}", green=ok, red=not ok)
            if report.expected_fingerprint is None and report.result is not None:
                unchecked[report.fingerprint] = unchecked.get(report.fingerprint, 0) + 1
        for fp, n in unchecked.items():
            gates = "this gate" if len(s.gates) == 1 else f"{n} of these gates"
            tr.write_line(f"tests untouched: not checked by {gates} (fingerprint {fp}); pass "
                          "expected_fingerprint= from `fiden fingerprint` on the base branch")  # fmt: skip
    if s.cases:
        passed = sum(ok for _, ok in s.cases)
        tr.write_sep("=", "fiden cases")
        tr.write_line(
            f"{passed} of {len(s.cases)} case checks passed: each is one output against one scorer, not a "
            "verdict on a change (assert_gate is that)"
        )
