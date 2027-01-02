import faulthandler
import os
import signal
import threading

import pytest

pytest_plugins = ["pytester"]  # the pytest plugin's tests run pytest on generated test files

# -- a per-test timeout (pytest-timeout is not a dependency) ---------------------------------------
# A test that hangs fails with its stack instead of stalling the suite: SIGALRM raises in the test
# after TEST_TIMEOUT seconds (FIDEN_TEST_TIMEOUT, or @pytest.mark.timeout(n)); if that cannot land
# (the main thread blocked in C), faulthandler dumps every thread's stack and exits a minute later.
TEST_TIMEOUT = float(os.environ.get("FIDEN_TEST_TIMEOUT", "300"))


# -- test order: to show no test depends on another having run first ------------------------------
# `--order reverse` runs the tests last to first; `--order random:SEED` shuffles them with SEED (the
# same seed, the same order). pytest-randomly and pytest-reverse are not dependencies.
def pytest_addoption(parser):
    try:
        import pytest_asyncio  # noqa: F401  (it declares asyncio_default_fixture_loop_scope itself)
    except ImportError:  # only the deepeval extra brings it; without it pyproject's setting would warn
        parser.addini("asyncio_default_fixture_loop_scope", "pytest-asyncio's setting, when it is installed")
    parser.addoption("--order", default="forward", metavar="forward|reverse|random:SEED",
                     help="the order tests run in (default: forward, as collected)")  # fmt: skip


def pytest_collection_modifyitems(config, items):
    order = config.getoption("order")
    if order == "forward":
        return
    if order == "reverse":
        items.reverse()
        return
    kind, _, seed = order.partition(":")
    if kind != "random" or not seed:
        raise pytest.UsageError(f"--order {order}: forward, reverse or random:SEED")
    import random

    random.Random(seed).shuffle(items)


def pytest_report_header(config):
    order = config.getoption("order")
    return None if order == "forward" else f"test order: {order}"


def pytest_configure(config):
    config.addinivalue_line("markers", "timeout(seconds): fail the test if it runs longer (default 300 s)")


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_protocol(item, nextitem):
    marker = item.get_closest_marker("timeout")
    limit = float(marker.args[0]) if marker and marker.args else TEST_TIMEOUT
    usable = (
        limit > 0 and hasattr(signal, "SIGALRM") and threading.current_thread() is threading.main_thread()
    )
    if not usable:
        yield
        return

    def expired(signum, frame):
        pytest.fail(
            f"timed out after {limit:.0f} s (FIDEN_TEST_TIMEOUT, or @pytest.mark.timeout)", pytrace=True
        )

    previous = signal.signal(signal.SIGALRM, expired)
    outer = signal.getitimer(signal.ITIMER_REAL)[0]  # a pytester run inside a test: give its timer back
    signal.setitimer(signal.ITIMER_REAL, limit)
    faulthandler.dump_traceback_later(limit + 60, exit=True)
    try:
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        faulthandler.cancel_dump_traceback_later()
        signal.signal(signal.SIGALRM, previous)
        if outer:
            signal.setitimer(signal.ITIMER_REAL, outer)


# -- the same terminal for every test --------------------------------------------------------------
# Output that is laid out for the terminal (fiden.compare.text) reads COLUMNS, NO_COLOR and
# FORCE_COLOR: pinned here, so what a test sees does not depend on the shell that runs pytest.
@pytest.fixture(autouse=True)
def _terminal(monkeypatch):
    monkeypatch.setenv("COLUMNS", "110")
    monkeypatch.setenv("LINES", "24")
    for name in ("FORCE_COLOR", "CLICOLOR_FORCE", "NO_COLOR"):
        monkeypatch.delenv(name, raising=False)


# -- no test seals into the user's data dir -------------------------------------------------------
# `fiden seal` keeps its stores under the platform's user data dir unless FIDEN_SEALED_HOME says
# otherwise: every test gets a home of its own, and no key from the shell.
@pytest.fixture(autouse=True)
def _sealed_home(tmp_path_factory, monkeypatch):
    monkeypatch.setenv("FIDEN_SEALED_HOME", str(tmp_path_factory.mktemp("sealed-home")))
    monkeypatch.delenv("FIDEN_SEALED_KEY", raising=False)


@pytest.fixture
def example(tmp_path_factory):
    """A fresh copy of examples/tiny_sql_agent, loaded under a module name of its own
    (`example_support`): nothing a test does to it reaches another test. Its folder is outside
    `tmp_path`, so a test that makes `tmp_path` a git repository does not see it as untracked."""
    from example_support import fresh_copy

    with fresh_copy(tmp_path_factory.mktemp("example")) as ex:
        yield ex


@pytest.fixture
def tiny(example, tmp_path):
    """The example project with an isolated work dir (result cache)."""
    import dataclasses

    p = example.project
    return dataclasses.replace(
        p, base_config=dict(p.base_config), guards=[], workdir=str(tmp_path / ".fiden")
    )


@pytest.fixture
def app(tmp_path, monkeypatch, example):
    """The example agent as a git repo with agent_config.json, and settings for fiden loop."""
    from loop_support import make_app

    return make_app(tmp_path, monkeypatch, example)


@pytest.fixture
def proj(tmp_path, monkeypatch):
    """A project whose candidate prompt fixes half its test cases (writeback_support), in tmp_path."""
    from writeback_support import write_project

    return write_project(tmp_path, monkeypatch)
