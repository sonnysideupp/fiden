"""A real browser on `fiden ui`: the page loads with no console error under its strict content
policy, lists runs, opens one, and shows a live run's spans and streamed text as they arrive.
Needs Playwright and a Chromium it can start (skipped otherwise: no download is attempted)."""

from __future__ import annotations

import glob
import os
import time

import pytest
from tests.test_ui import UI, _trace

sync_api = pytest.importorskip("playwright.sync_api")


def _browser(p):
    try:
        return p.chromium.launch()
    except Exception:  # noqa: BLE001, S110 - this Playwright's own Chromium is not installed: use any that is
        pass
    root = os.environ.get("PLAYWRIGHT_BROWSERS_PATH") or os.path.expanduser("~/Library/Caches/ms-playwright")
    for exe in sorted(
        glob.glob(f"{root}/chromium_headless_shell-*/*/chrome-headless-shell"), reverse=True
    ) + sorted(
        glob.glob(
            os.path.expanduser("~/.cache/ms-playwright/chromium_headless_shell-*/*/chrome-headless-shell")
        ),
        reverse=True,
    ):
        try:
            return p.chromium.launch(executable_path=exe)
        except Exception:  # noqa: BLE001, S112 - try the next one
            continue
    pytest.skip("no Chromium that Playwright can start")


@pytest.mark.timeout(120)
def test_the_page_shows_runs_and_a_live_run(tmp_path):
    from fiden.tracing.span import Span

    u = UI(tmp_path, [_trace("t1"), _trace("t2", passed=False, question="refund window?")])
    errors: list[str] = []
    try:
        with sync_api.sync_playwright() as p:
            b = _browser(p)
            page = b.new_page(viewport={"width": 1280, "height": 800})
            page.on("console", lambda m: errors.append(m.text) if m.type in ("error", "warning") else None)
            page.on("pageerror", lambda e: errors.append(str(e)))
            page.goto(u.url + "/")
            page.wait_for_selector(".conn[data-state='live']")
            sync_api.expect(page.locator(".run")).to_have_count(
                2
            )  # (wait_for_function would need eval: the CSP refuses it)
            page.locator(".run", has_text="refund window?").click()
            sync_api.expect(page.locator(".node")).to_have_count(3)
            page.locator(".node", has_text="plan").click()
            page.wait_for_selector(".msg.user")
            assert "refund window?" in page.locator(".detail").inner_text()

            # a run that is still going: it appears, then its span, then the text it streams
            now = time.time()
            u.request("POST", "/v1/live", {"events": [{"type": "trace", "trace": {"trace_id": "L", "name": "live", "start": now,
                                                                                  "inputs": {"question": "live one"}}}]})  # fmt: skip
            page.locator(".run", has_text="live one").click()
            sp = Span("s", None, "answer", "llm", [{"role": "user", "content": "live one"}], start=now)
            u.request("POST", "/v1/live", {"events": [{"type": "span", "trace_id": "L", "span": sp.to_dict()},
                                                       {"type": "delta", "trace_id": "L", "span_id": "s", "text": "Streaming now"}]})  # fmt: skip
            page.wait_for_selector(".node")
            page.locator(".node", has_text="answer").click()
            sync_api.expect(page.locator(".caret")).to_contain_text("Streaming now")
            for view in ("graph", "blame", "failures", "gates"):
                page.goto(f"{u.url}/#/{view}")
                page.wait_for_selector(".page h1")
            b.close()
    finally:
        u.close()
    assert errors == []
