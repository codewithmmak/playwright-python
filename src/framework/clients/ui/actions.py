"""Centralized, resilient Playwright browser actions with structured logging.

Playwright types used only as annotations are guarded under ``TYPE_CHECKING``
so this module is importable without Playwright installed.

``PlaywrightTimeoutError`` is needed at runtime for ``except`` clauses.  It is
imported lazily with a ``try/except`` fallback so unit tests that mock it
(using a local stub class) still work in environments without Playwright.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

from framework.core.exceptions import ElementNotFoundError, UIClientError
from framework.core.logging import get_logger

if TYPE_CHECKING:
    from playwright.sync_api import Locator, Page

# Runtime import of PlaywrightTimeoutError — needed in except clauses.
# Falls back to a local stub when Playwright is not installed so the module
# remains importable in unit-test environments.
try:
    from playwright.sync_api import TimeoutError as PlaywrightTimeoutError
except ModuleNotFoundError:
    class PlaywrightTimeoutError(Exception):  # type: ignore[no-redef]
        """Stand-in for playwright.sync_api.TimeoutError when playwright is absent."""

logger = get_logger("framework.ui.actions")


class UIElementActions:
    """Wrapper for resilient element interactions and validations."""

    def __init__(self, page: Page) -> None:
        self.page = page

    def click(self, locator: str | Locator, timeout_ms: float | None = None) -> None:
        """Click an element with automatic visibility wait and error translation."""
        target: Locator = self.page.locator(locator) if isinstance(locator, str) else locator
        try:
            logger.debug("Clicking element: %s", locator)
            target.click(timeout=timeout_ms)
        except PlaywrightTimeoutError as exc:
            raise ElementNotFoundError(
                f"Timed out waiting to click element '{locator}'",
                details={"locator": str(locator)},
            ) from exc
        except Exception as exc:
            raise UIClientError(f"Error clicking element '{locator}': {exc}") from exc

    def fill(self, locator: str | Locator, text: str, timeout_ms: float | None = None) -> None:
        """Fill an input field with text."""
        target: Locator = self.page.locator(locator) if isinstance(locator, str) else locator
        try:
            logger.debug("Filling text in element: %s", locator)
            target.fill(text, timeout=timeout_ms)
        except PlaywrightTimeoutError as exc:
            raise ElementNotFoundError(
                f"Timed out waiting to fill element '{locator}'",
                details={"locator": str(locator)},
            ) from exc
        except Exception as exc:
            raise UIClientError(f"Error filling element '{locator}': {exc}") from exc

    def get_text(self, locator: str | Locator, timeout_ms: float | None = None) -> str:
        """Retrieve the inner text of an element."""
        target: Locator = self.page.locator(locator) if isinstance(locator, str) else locator
        try:
            return target.inner_text(timeout=timeout_ms)
        except PlaywrightTimeoutError as exc:
            raise ElementNotFoundError(
                f"Timed out waiting for text in element '{locator}'",
                details={"locator": str(locator)},
            ) from exc

    def is_visible(self, locator: str | Locator, timeout_ms: float | None = None) -> bool:
        """Return True if the element is visible within the optional timeout."""
        target: Locator = self.page.locator(locator) if isinstance(locator, str) else locator
        try:
            return target.is_visible(timeout=timeout_ms)
        except Exception:
            return False

    def wait_for_visible(
        self, locator: str | Locator, timeout_ms: float | None = None
    ) -> Locator:
        """Wait for an element to become visible and return its locator."""
        target: Locator = self.page.locator(locator) if isinstance(locator, str) else locator
        try:
            target.wait_for(state="visible", timeout=timeout_ms)
            return target
        except PlaywrightTimeoutError as exc:
            raise ElementNotFoundError(
                f"Element '{locator}' failed to become visible within timeout",
                details={"locator": str(locator)},
            ) from exc

    def capture_screenshot(self, output_path: Path, full_page: bool = True) -> Path:
        """Capture a full-page screenshot to *output_path*."""
        output_path.parent.mkdir(parents=True, exist_ok=True)
        self.page.screenshot(path=str(output_path), full_page=full_page)
        logger.info("Captured screenshot: %s", output_path)
        return output_path
