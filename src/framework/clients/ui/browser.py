"""Browser and Context lifecycle manager for Playwright automation.

Playwright is imported lazily at call-time inside ``launch_browser`` and
``create_context`` so this module — and therefore ``BrowserConfig`` — can
be imported without Playwright being installed.  Type annotations are
preserved for mypy via ``TYPE_CHECKING``.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Literal

from framework.core.exceptions import UIClientError
from framework.core.logging import get_logger

if TYPE_CHECKING:
    from playwright.sync_api import Browser, BrowserContext, Playwright

logger = get_logger("framework.ui.browser")


@dataclass(frozen=True)
class BrowserConfig:
    """Configuration parameters for Playwright browser and context.

    This dataclass has zero Playwright dependencies and is safe to import
    in any environment, including ones where Playwright is not installed.
    """

    browser_type: Literal["chromium", "firefox", "webkit"] = "chromium"
    headless: bool = True
    slow_mo_ms: float = 0.0
    timeout_ms: float = 30000.0
    base_url: str | None = None
    viewport_width: int = 1280
    viewport_height: int = 720
    record_video_dir: Path | None = None
    traces_dir: Path = Path("artifacts/traces")
    screenshots_dir: Path = Path("artifacts/screenshots")


def launch_browser(pw: Playwright, config: BrowserConfig) -> Browser:
    """Launch a browser instance matching the configured browser type.

    Args:
        pw: Active ``Playwright`` instance from ``sync_playwright()``.
        config: ``BrowserConfig`` controlling browser type and launch options.

    Returns:
        A running ``Browser`` instance.

    Raises:
        UIClientError: If the browser type is unsupported or the launch fails.
    """
    logger.info(
        "Launching browser: type=%s, headless=%s, slow_mo=%sms",
        config.browser_type,
        config.headless,
        config.slow_mo_ms,
    )
    try:
        if config.browser_type == "chromium":
            return pw.chromium.launch(
                headless=config.headless,
                slow_mo=config.slow_mo_ms,
            )
        elif config.browser_type == "firefox":
            return pw.firefox.launch(
                headless=config.headless,
                slow_mo=config.slow_mo_ms,
            )
        elif config.browser_type == "webkit":
            return pw.webkit.launch(
                headless=config.headless,
                slow_mo=config.slow_mo_ms,
            )
        else:
            raise UIClientError(f"Unsupported browser type: {config.browser_type}")
    except UIClientError:
        raise
    except Exception as exc:
        raise UIClientError(
            f"Failed to launch {config.browser_type} browser: {exc}",
            details={"browser": config.browser_type, "headless": config.headless},
        ) from exc


def create_context(browser: Browser, config: BrowserConfig) -> BrowserContext:
    """Create an isolated browser context with tracing and optional video recording.

    Args:
        browser: Running ``Browser`` instance returned by ``launch_browser``.
        config: ``BrowserConfig`` controlling viewport, video, and trace settings.

    Returns:
        A new ``BrowserContext`` with tracing already started.
    """
    context_kwargs: dict[str, object] = {
        "viewport": {"width": config.viewport_width, "height": config.viewport_height},
        "base_url": config.base_url,
        "ignore_https_errors": True,
    }
    if config.record_video_dir:
        config.record_video_dir.mkdir(parents=True, exist_ok=True)
        context_kwargs["record_video_dir"] = str(config.record_video_dir)

    context = browser.new_context(**context_kwargs)  # type: ignore[arg-type]
    context.set_default_timeout(config.timeout_ms)

    # Start tracing immediately — stopped and exported on failure in conftest.
    context.tracing.start(screenshots=True, snapshots=True, sources=True)
    return context
