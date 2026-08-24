"""Playwright UI Client package.

``BrowserConfig`` is a plain dataclass with no Playwright dependency and
is always importable.  Everything else (``BasePage``, ``BaseComponent``,
``UIElementActions``, ``launch_browser``, ``create_context``) is exported
via ``__all__`` but **not** imported at module load time, so tests that
never use the UI layer can import ``framework.clients.ui`` without
Playwright being installed.

Runtime consumers (conftest.py, page objects) import the symbols they
need directly:

    from framework.clients.ui.browser import BrowserConfig, launch_browser
    from framework.clients.ui.page import BasePage
    from framework.clients.ui.actions import UIElementActions
"""

from __future__ import annotations

from framework.clients.ui.browser import BrowserConfig

__all__ = [
    "BaseComponent",
    "BasePage",
    "BrowserConfig",
    "UIElementActions",
    "create_context",
    "launch_browser",
]
