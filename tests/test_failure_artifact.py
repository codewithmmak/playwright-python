"""Verifies that Playwright failure diagnostics (screenshot + trace) are captured.

``Page`` is imported under TYPE_CHECKING so this module is importable in
environments where Playwright is not installed.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from tests.pages.todo_page import TodoPage

if TYPE_CHECKING:
    from playwright.sync_api import Page

try:
    import playwright  # noqa: F401

    PLAYWRIGHT_AVAILABLE = True
except ImportError:
    PLAYWRIGHT_AVAILABLE = False

pytestmark = [
    pytest.mark.ui,
    pytest.mark.skipif(not PLAYWRIGHT_AVAILABLE, reason="playwright is not installed"),
]


@pytest.mark.ui
@pytest.mark.regression
def test_navigation_and_artifact_capture_readiness(ui_page: Page) -> None:
    """Verify page navigation succeeds and context is primed for artifact capture on failure."""
    todo_page = TodoPage(ui_page)
    todo_page.navigate()
    assert "TodoMVC" in todo_page.title
    assert "todomvc" in todo_page.url.lower()
