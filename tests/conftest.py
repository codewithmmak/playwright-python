"""Pytest configuration and shared fixtures for UI, API, and DB automation.

Playwright is imported lazily inside the UI fixtures so that test modules
that only use API or DB fixtures (e.g. unit tests) can run without
Playwright being installed at all.
"""

from __future__ import annotations

import logging
import os
from collections.abc import Generator
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pytest

from framework.clients.api.auth import BearerAuth
from framework.clients.api.client import APIClient
from framework.clients.db.client import DatabaseClient
from framework.clients.db.config import DatabaseConfig
from framework.core.config import Settings, get_settings
from framework.core.logging import get_logger
from framework.core.reporting import ArtifactPaths, LogManager

if TYPE_CHECKING:
    from framework.clients.ui.browser import BrowserConfig
    from playwright.sync_api import Browser, BrowserContext, Page, Playwright

logger = get_logger("tests.conftest")

# ---------------------------------------------------------------------------
# Module-level ArtifactPaths — shared by hooks and fixtures.
# ---------------------------------------------------------------------------
_PATHS = ArtifactPaths(run_id=os.environ.get("QA_RUN_ID", ""))
_log_handler: logging.Handler | None = None


# ===========================================================================
# Session-level hooks
# ===========================================================================


def pytest_configure(config: pytest.Config) -> None:
    """Create artifact directories and attach the log file handler.

    This hook runs before collection so every log message emitted during
    setup, collection, or test execution is captured in the log file.
    """
    global _log_handler
    _PATHS.ensure_dirs()
    _log_handler = LogManager.attach(_PATHS, level=logging.DEBUG)
    logger.info(
        "Test session starting — artifacts root: %s",
        _PATHS.reports_dir.parent,
    )


def pytest_unconfigure(config: pytest.Config) -> None:
    """Flush and detach the log file handler cleanly at session end."""
    global _log_handler
    if _log_handler is not None:
        LogManager.detach(_log_handler)
        _log_handler = None


# ===========================================================================
# CLI options
# ===========================================================================


def pytest_addoption(parser: pytest.Parser) -> None:
    """Register custom CLI options for Playwright and test configuration."""
    group = parser.getgroup("Playwright QA Framework")

    _safe_addoption(
        group,
        "--browser-name",
        action="store",
        default=None,
        choices=["chromium", "firefox", "webkit"],
        help="Browser engine (chromium | firefox | webkit)",
    )
    _safe_addoption(
        group,
        "--headed",
        action="store_true",
        default=False,
        help="Run browser in headed mode for visual debugging",
    )
    _safe_addoption(
        group,
        "--record-video",
        action="store_true",
        default=False,
        help="Record video for each test execution (saved to artifacts/videos/)",
    )
    _safe_addoption(
        group,
        "--target-base-url",
        action="store",
        default=None,
        help="Override the application base URL for this run",
    )


def _safe_addoption(group: pytest.OptionGroup, *args: str, **kwargs: object) -> None:
    """Add a CLI option, silently skipping if already registered by another plugin."""
    import argparse

    try:
        group.addoption(*args, **kwargs)
    except (ValueError, argparse.ArgumentError):
        pass


# ===========================================================================
# Settings fixture
# ===========================================================================


@pytest.fixture(scope="session")
def settings() -> Settings:
    """Session-scoped Settings instance — the only entry-point for config in tests."""
    return get_settings()


@pytest.fixture(scope="session")
def framework_version() -> str:
    """The installed framework package version string."""
    import framework
    return framework.__version__


@pytest.fixture(scope="session")
def artifact_paths() -> ArtifactPaths:
    """Session-scoped ArtifactPaths — exposes canonical output paths to tests."""
    return _PATHS


# ===========================================================================
# Database fixtures
# ===========================================================================


@pytest.fixture
def db_client(settings: Settings) -> Generator[DatabaseClient, None, None]:
    """Function-scoped DatabaseClient.

    Falls back to an isolated in-memory SQLite database when no external
    connection URL is configured, so tests run offline by default.
    """
    explicit_url = settings.db.url.get_secret_value()

    db_config = DatabaseConfig(
        engine_type=settings.db.engine_type if not explicit_url else "sqlite",
        host=settings.db.host,
        port=settings.db.port,
        database=settings.db.database if not explicit_url else ":memory:",
        username=settings.db.username,
        password=settings.db.password,
        custom_url=settings.db.url if explicit_url else None,
        pool_size=settings.db.pool_size,
        max_overflow=settings.db.max_overflow,
        pool_timeout_seconds=settings.db.pool_timeout_seconds,
    )
    client = DatabaseClient(db_config)
    yield client
    client.close()


# ===========================================================================
# API fixtures
# ===========================================================================


@pytest.fixture
def api_client(
    settings: Settings,
    request: pytest.FixtureRequest,
) -> Generator[APIClient, None, None]:
    """Function-scoped unauthenticated HTTP API client."""
    cli_base_url: str | None = request.config.getoption("--target-base-url")
    base_url = cli_base_url or settings.api.base_url

    client = APIClient(base_url=base_url, timeout_seconds=settings.api.timeout_seconds)
    yield client
    client.close()


@pytest.fixture
def authenticated_api_client(
    settings: Settings,
    request: pytest.FixtureRequest,
) -> Generator[APIClient, None, None]:
    """Function-scoped API client pre-configured with Bearer token from settings."""
    cli_base_url: str | None = request.config.getoption("--target-base-url")
    base_url = cli_base_url or settings.api.base_url

    raw_key = settings.api.api_key.get_secret_value()
    auth = BearerAuth(settings.api.api_key) if raw_key else None

    client = APIClient(base_url=base_url, auth=auth, timeout_seconds=settings.api.timeout_seconds)
    yield client
    client.close()


# ===========================================================================
# UI / Playwright fixtures
# ===========================================================================


@pytest.fixture(scope="session")
def browser_config(
    settings: Settings,
    request: pytest.FixtureRequest,
) -> BrowserConfig:
    """Session-scoped BrowserConfig — CLI flags take precedence over settings."""
    from framework.clients.ui.browser import BrowserConfig as _BrowserConfig

    cli_browser: str | None = request.config.getoption("--browser-name", default=None)
    cli_headed: bool = request.config.getoption("--headed", default=False)
    cli_record_video: bool = request.config.getoption("--record-video", default=False)
    cli_base_url: str | None = request.config.getoption("--target-base-url", default=None)

    return _BrowserConfig(
        browser_type=cli_browser or settings.browser.browser_type,
        headless=(not cli_headed) if cli_headed else settings.browser.headless,
        slow_mo_ms=settings.browser.slow_mo_ms,
        base_url=cli_base_url or settings.api.base_url,
        timeout_ms=settings.browser.timeout_ms,
        viewport_width=settings.browser.viewport_width,
        viewport_height=settings.browser.viewport_height,
        record_video_dir=_PATHS.videos_dir if cli_record_video else None,
        traces_dir=_PATHS.traces_dir,
        screenshots_dir=_PATHS.screenshots_dir,
    )


@pytest.fixture(scope="session")
def playwright_instance() -> Generator[Playwright, None, None]:
    """Session-scoped Playwright instance."""
    try:
        from playwright.sync_api import sync_playwright
    except ImportError:
        pytest.skip("Playwright package is not installed.")

    with sync_playwright() as pw:
        yield pw


@pytest.fixture(scope="session")
def browser_instance(
    playwright_instance: Playwright,
    browser_config: BrowserConfig,
) -> Generator[Browser, None, None]:
    """Session-scoped browser — one process shared across the full session."""
    from framework.clients.ui.browser import launch_browser

    browser = launch_browser(playwright_instance, browser_config)
    yield browser
    logger.info("Closing browser: %s", browser_config.browser_type)
    browser.close()


@pytest.hookimpl(tryfirst=True, hookwrapper=True)
def pytest_runtest_makereport(
    item: pytest.Item,
    call: pytest.CallInfo[Any],
) -> Generator[None, Any, None]:
    """Attach per-phase report to the item node for artifact capture."""
    outcome = yield
    report = outcome.get_result()
    setattr(item, f"rep_{report.when}", report)


@pytest.fixture
def browser_context(
    browser_instance: Browser,
    browser_config: BrowserConfig,
) -> Generator[BrowserContext, None, None]:
    """Function-scoped browser context with isolated storage and active tracing."""
    from framework.clients.ui.browser import create_context

    context = create_context(browser_instance, browser_config)
    yield context


@pytest.fixture
def ui_page(
    browser_context: BrowserContext,
    browser_config: BrowserConfig,
    request: pytest.FixtureRequest,
) -> Generator[Page, None, None]:
    """Function-scoped Page with automatic failure screenshot and trace export."""
    page = browser_context.new_page()
    yield page

    rep_call = getattr(request.node, "rep_call", None)
    rep_setup = getattr(request.node, "rep_setup", None)
    failed = (rep_call and rep_call.failed) or (rep_setup and rep_setup.failed)
    test_name = (
        request.node.name
        .replace("/", "_")
        .replace("\\", "_")
        .replace(":", "_")
    )

    if failed:
        logger.warning("Test failed: '%s' — capturing diagnostics.", test_name)

        screenshot_path = _PATHS.screenshots_dir / f"{test_name}.png"
        try:
            page.screenshot(path=str(screenshot_path), full_page=True)
            logger.info("Failure screenshot: %s", screenshot_path)
        except Exception as exc:
            logger.error("Screenshot capture failed: %s", exc)

        trace_path = _PATHS.traces_dir / f"{test_name}.zip"
        try:
            browser_context.tracing.stop(path=str(trace_path))
            logger.info("Failure trace: %s", trace_path)
        except Exception as exc:
            logger.error("Trace capture failed: %s", exc)
    else:
        try:
            browser_context.tracing.stop()
        except Exception:
            pass

    page.close()
    browser_context.close()
