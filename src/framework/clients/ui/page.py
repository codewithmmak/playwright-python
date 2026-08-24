"""Base Page and Component abstractions for the Page Object Model.

Playwright types used only as annotations are guarded under ``TYPE_CHECKING``
so this module is importable without Playwright installed.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from framework.clients.ui.actions import UIElementActions
from framework.core.logging import get_logger

if TYPE_CHECKING:
    from playwright.sync_api import Locator, Page

logger = get_logger("framework.ui.page")


class BaseComponent:
    """Base class for reusable UI widgets: navigation bars, tables, modals, etc."""

    def __init__(self, root: Locator) -> None:
        self.root = root
        self.page = root.page

    def is_visible(self) -> bool:
        """Return True if the component's root locator is visible."""
        return self.root.is_visible()


class BasePage:
    """Base Page Object providing navigation, element interactions, and assertions."""

    def __init__(self, page: Page) -> None:
        self.page = page
        self.actions = UIElementActions(page)

    def goto(self, path: str = "/") -> None:
        """Navigate to a relative path or absolute URL."""
        logger.info("Navigating to: %s", path)
        self.page.goto(path)

    @property
    def url(self) -> str:
        """Current page URL."""
        return self.page.url

    @property
    def title(self) -> str:
        """Current page title."""
        return self.page.title()

    def locator(self, selector: str) -> Locator:
        """Return a Playwright ``Locator`` for *selector*."""
        return self.page.locator(selector)

    def wait_for_url(self, url_or_pattern: str, timeout_ms: float | None = None) -> None:
        """Wait until the current URL matches *url_or_pattern*."""
        self.page.wait_for_url(url_or_pattern, timeout=timeout_ms)
