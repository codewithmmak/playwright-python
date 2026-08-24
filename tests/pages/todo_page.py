"""Page Object Model for the TodoMVC application."""

from __future__ import annotations

from typing import TYPE_CHECKING

from framework.clients.ui.page import BasePage

if TYPE_CHECKING:
    from playwright.sync_api import Locator, Page


class TodoPage(BasePage):
    """Page Object encapsulating interactions with the TodoMVC application."""

    URL: str = "https://demo.playwright.dev/todomvc"

    def __init__(self, page: Page) -> None:
        super().__init__(page)
        self.new_todo_input: Locator = page.get_by_placeholder("What needs to be done?")
        self.todo_items: Locator = page.locator(".todo-list li")
        self.todo_count: Locator = page.locator(".todo-count")
        self.clear_completed_btn: Locator = page.get_by_role("button", name="Clear completed")
        self.active_filter: Locator = page.get_by_role("link", name="Active")
        self.completed_filter: Locator = page.get_by_role("link", name="Completed")
        self.all_filter: Locator = page.get_by_role("link", name="All")

    def navigate(self) -> TodoPage:
        """Navigate to the TodoMVC application."""
        self.goto(self.URL)
        self.actions.wait_for_visible(self.new_todo_input)
        return self

    def add_todo(self, title: str) -> TodoPage:
        """Add a new todo item."""
        self.actions.fill(self.new_todo_input, title)
        self.new_todo_input.press("Enter")
        return self

    def add_todos(self, titles: list[str]) -> TodoPage:
        """Add multiple todo items."""
        for title in titles:
            self.add_todo(title)
        return self

    def get_todo_titles(self) -> list[str]:
        """Return a list of current visible todo item titles."""
        return self.page.locator(".todo-list li:visible label").all_inner_texts()

    def mark_completed(self, index: int = 0) -> TodoPage:
        """Toggle completed checkbox for item at index."""
        toggle = self.todo_items.nth(index).locator(".toggle")
        toggle.check()
        return self

    def filter_active(self) -> TodoPage:
        """Switch to active items filter."""
        self.active_filter.click()
        self.page.wait_for_url("**/#/active")
        return self

    def filter_completed(self) -> TodoPage:
        """Switch to completed items filter."""
        self.completed_filter.click()
        self.page.wait_for_url("**/#/completed")
        return self

    def clear_completed(self) -> TodoPage:
        """Click clear completed button."""
        self.clear_completed_btn.click()
        return self
