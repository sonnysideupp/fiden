import faulthandler
import os
import signal
import sys
import threading
from pathlib import Path

import pytest

pytest_plugins = ["pytester"]  # the pytest plugin's tests run pytest on generated test files

# -- a per-test timeout (pytest-timeout is not a dependency) ---------------------------------------
# A test that hangs fails with its stack instead of stalling the suite: SIGALRM raises in the test
# after TEST_TIMEOUT seconds (FIDEN_TEST_TIMEOUT, or @pytest.mark.timeout(n)); if that cannot land
# (the main thread blocked in C), faulthandler dumps every thread's stack and exits a minute later.
TEST_TIMEOUT = float(os.environ.get("FIDEN_TEST_TIMEOUT", "300"))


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


EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "tiny_sql_agent"
sys.path.insert(0, str(EXAMPLE))


@pytest.fixture
def tiny(tmp_path):
    """The example project with an isolated work dir (result cache)."""
    import dataclasses

    import project as tiny_project

    p = tiny_project.project
    return dataclasses.replace(
        p, base_config=dict(p.base_config), guards=[], workdir=str(tmp_path / ".fiden")
    )


@pytest.fixture
def app(tmp_path, monkeypatch):
    """The example agent as a git repo with agent_config.json, and settings for fiden loop."""
    from loop_support import make_app

    return make_app(tmp_path, monkeypatch)


@pytest.fixture
def proj(tmp_path, monkeypatch):
    """A project whose candidate prompt fixes half its test cases (writeback_support), in tmp_path."""
    from writeback_support import write_project

    return write_project(tmp_path, monkeypatch)
