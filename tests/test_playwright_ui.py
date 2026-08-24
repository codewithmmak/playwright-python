"""Playwright UI automation tests verifying Page Object Model, fixtures, and interactions.

``Page`` and ``expect`` are imported under TYPE_CHECKING so this module is
importable in environments where Playwright is not installed (e.g. the
unit-only venv).  The fixtures that supply ``ui_page`` are already lazy in
conftest.py; the type annotation is a plain string here for the same reason.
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
@pytest.mark.smoke
@pytest.mark.critical
def test_todo_creation_and_completion(ui_page: Page) -> None:
    """Verify adding, completing, and clearing items in TodoMVC."""
    from playwright.sync_api import expect

    todo_page = TodoPage(ui_page)

    # 1. Navigate
    todo_page.navigate()
    assert "TodoMVC" in todo_page.title

    # 2. Add Todo items
    items = ["Write QA Framework", "Add Playwright Support", "Validate CI/CD"]
    todo_page.add_todos(items)
    expect(ui_page.locator(".todo-list li")).to_have_count(3)
    assert todo_page.get_todo_titles() == items

    # 3. Complete first item
    todo_page.mark_completed(0)
    expect(ui_page.locator(".todo-list li.completed")).to_have_count(1)

    # 4. Filter active items
    todo_page.filter_active()
    expect(ui_page.locator(".todo-list li:visible")).to_have_count(2)
    assert todo_page.get_todo_titles() == ["Add Playwright Support", "Validate CI/CD"]

    # 5. Filter completed items
    todo_page.filter_completed()
    expect(ui_page.locator(".todo-list li:visible")).to_have_count(1)
    assert todo_page.get_todo_titles() == ["Write QA Framework"]

    # 6. Clear completed items
    todo_page.clear_completed()
    expect(ui_page.locator(".todo-list li:visible")).to_have_count(0)

    # 7. Switch back to All filter — remaining active items still present
    todo_page.all_filter.click()
    expect(ui_page.locator(".todo-list li:visible")).to_have_count(2)
    assert todo_page.get_todo_titles() == ["Add Playwright Support", "Validate CI/CD"]


@pytest.mark.ui
@pytest.mark.regression
def test_browser_title_and_url(ui_page: Page) -> None:
    """Verify base navigation and URL assertions."""
    todo_page = TodoPage(ui_page)
    todo_page.navigate()
    assert "todomvc" in todo_page.url.lower()
