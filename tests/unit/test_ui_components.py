"""Unit tests for UI client adapters, browser manager, and BasePage abstractions.

All Playwright interactions are exercised via ``MagicMock`` objects.
Playwright does not need to be installed for these tests to run.
"""

from __future__ import annotations

from unittest.mock import MagicMock

import pytest

from framework.clients.ui.actions import PlaywrightTimeoutError, UIElementActions
from framework.clients.ui.browser import BrowserConfig, launch_browser
from framework.clients.ui.page import BaseComponent, BasePage
from framework.core.exceptions import ElementNotFoundError, UIClientError


@pytest.mark.unit
def test_browser_config_defaults() -> None:
    """Verify default BrowserConfig settings."""
    cfg = BrowserConfig()
    assert cfg.browser_type == "chromium"
    assert cfg.headless is True
    assert cfg.timeout_ms == 30000.0
    assert cfg.viewport_width == 1280
    assert cfg.viewport_height == 720


@pytest.mark.unit
def test_launch_browser_unsupported_type() -> None:
    """Verify launch_browser raises UIClientError on invalid browser type."""
    mock_pw = MagicMock()
    invalid_cfg = BrowserConfig(browser_type="invalid")  # type: ignore[arg-type]
    with pytest.raises(UIClientError, match="Unsupported browser type"):
        launch_browser(mock_pw, invalid_cfg)


@pytest.mark.unit
def test_launch_browser_launch_failure() -> None:
    """Verify launch_browser wraps driver failures into UIClientError."""
    mock_pw = MagicMock()
    mock_pw.chromium.launch.side_effect = RuntimeError("Failed to spawn process")
    cfg = BrowserConfig(browser_type="chromium")
    with pytest.raises(UIClientError, match="Failed to launch chromium"):
        launch_browser(mock_pw, cfg)


@pytest.mark.unit
def test_base_component_is_visible() -> None:
    """Verify BaseComponent delegates visibility checks to root locator."""
    mock_root = MagicMock()
    mock_root.is_visible.return_value = True
    component = BaseComponent(mock_root)
    assert component.is_visible() is True
    mock_root.is_visible.assert_called_once()


@pytest.mark.unit
def test_base_page_properties_and_methods() -> None:
    """Verify BasePage property wrappers and navigation delegates."""
    mock_page = MagicMock()
    mock_page.url = "http://example.com/home"
    mock_page.title.return_value = "Home Page"

    page = BasePage(mock_page)
    assert page.url == "http://example.com/home"
    assert page.title == "Home Page"

    page.goto("/dashboard")
    mock_page.goto.assert_called_once_with("/dashboard")

    page.locator("#submit-btn")
    mock_page.locator.assert_called_once_with("#submit-btn")

    page.wait_for_url("**/dashboard")
    mock_page.wait_for_url.assert_called_once_with("**/dashboard", timeout=None)


@pytest.mark.unit
def test_ui_actions_click_timeout_wraps_element_not_found() -> None:
    """Verify UIElementActions.click wraps PlaywrightTimeoutError into ElementNotFoundError."""
    mock_page = MagicMock()
    mock_locator = MagicMock()
    mock_locator.click.side_effect = PlaywrightTimeoutError("Element not ready")
    mock_page.locator.return_value = mock_locator

    actions = UIElementActions(mock_page)
    with pytest.raises(ElementNotFoundError, match="Timed out waiting to click"):
        actions.click("#login-btn")


@pytest.mark.unit
def test_ui_actions_fill_timeout_wraps_element_not_found() -> None:
    """Verify UIElementActions.fill wraps PlaywrightTimeoutError into ElementNotFoundError."""
    mock_page = MagicMock()
    mock_locator = MagicMock()
    mock_locator.fill.side_effect = PlaywrightTimeoutError("Field not ready")
    mock_page.locator.return_value = mock_locator

    actions = UIElementActions(mock_page)
    with pytest.raises(ElementNotFoundError, match="Timed out waiting to fill"):
        actions.fill("#username", "admin")


@pytest.mark.unit
def test_ui_actions_get_text_success_and_timeout() -> None:
    """Verify get_text returns inner text and wraps timeouts."""
    mock_page = MagicMock()
    mock_locator = MagicMock()
    mock_locator.inner_text.return_value = "Welcome Admin"
    mock_page.locator.return_value = mock_locator

    actions = UIElementActions(mock_page)
    assert actions.get_text("#greeting") == "Welcome Admin"

    mock_locator.inner_text.side_effect = PlaywrightTimeoutError("Text not rendered")
    with pytest.raises(ElementNotFoundError, match="Timed out waiting for text"):
        actions.get_text("#greeting")


@pytest.mark.unit
def test_ui_actions_is_visible_handles_exceptions() -> None:
    """Verify is_visible returns False on error rather than raising."""
    mock_page = MagicMock()
    mock_locator = MagicMock()
    mock_locator.is_visible.side_effect = RuntimeError("DOM disconnected")
    mock_page.locator.return_value = mock_locator

    actions = UIElementActions(mock_page)
    assert actions.is_visible("#popup") is False
