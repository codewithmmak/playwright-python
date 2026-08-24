# Page Object Model & Action Utilities

## BasePage Architecture

All Page Objects inherit from `BasePage` (`src/framework/clients/ui/page.py`), which initializes the `Page` instance and attaches a `UIActionClient`:

```python
from __future__ import annotations
from typing import TYPE_CHECKING
from framework.clients.ui.page import BasePage

if TYPE_CHECKING:
    from playwright.sync_api import Locator, Page


class LoginPage(BasePage):
    URL_PATH: str = "/login"

    def __init__(self, page: Page) -> None:
        super().__init__(page)
        # Define Locators
        self.email_input: Locator = page.get_by_placeholder("Email address")
        self.password_input: Locator = page.get_by_placeholder("Password")
        self.login_button: Locator = page.get_by_role("button", name="Sign in")
        self.error_banner: Locator = page.get_by_role("alert")

    def navigate(self) -> LoginPage:
        """Navigate and verify page readiness."""
        self.goto(self.URL_PATH)
        self.actions.wait_for_visible(self.email_input)
        return self

    def login(self, email: str, password: str) -> None:
        """Fill credentials and submit."""
        self.actions.fill(self.email_input, email)
        self.actions.fill(self.password_input, password)
        self.actions.click(self.login_button)
```

---

## Using `UIActionClient`

The `self.actions` helper encapsulates error-handling, logging, and smart waiting:

- `self.actions.click(locator)`: Waits for element to be visible and enabled before clicking.
- `self.actions.fill(locator, text)`: Clears existing content and fills with retry protection.
- `self.actions.wait_for_visible(locator, timeout_ms=5000)`: Explicitly waits for DOM visibility.
- `self.actions.scroll_into_view(locator)`: Ensures the element is scrolled into viewport.
