---
name: playwright
description: >-
  Provides best practices, patterns, and runbooks for writing, debugging, and maintaining
  Playwright UI automation tests in Python using the framework's synchronous Page Object Model,
  resilient locators, action wrappers, trace viewers, and screenshot capture.
---

# Playwright UI Automation Skill

This skill provides patterns, guidelines, and reference runbooks for developing robust, headless-first web UI automation tests using Playwright with Python.

## Core Capabilities & Architecture

- **Sync API Architecture**: Standardized on Playwright Synchronous API (`playwright.sync_api`) for seamless integration with `pytest` fixtures.
- **Page Object Model (POM)**: Encapsulated page components inheriting from `BasePage` (`src/framework/clients/ui/page.py`).
- **Resilient Action Helpers**: `UIActionClient` (`src/framework/clients/ui/actions.py`) providing smart auto-waiting, visibility checks, retries, and scroll-into-view handling.
- **Diagnostic Capture**: Automatic failure screenshots (`artifacts/screenshots/`) and Playwright trace archives (`artifacts/traces/`).

---

## Quick Reference & Subdocs

For detailed implementations and syntax guides, consult the reference documents:

1. **Locator Strategy & Priorities**: [references/locators.md](./references/locators.md)
   - User-facing accessibility locators (`get_by_role`, `get_by_label`, `get_by_placeholder`, `get_by_text`).
   - Chaining, filtering, and avoiding brittle XPath / CSS selectors.
2. **Page Object Model & Actions**: [references/page_objects.md](./references/page_objects.md)
   - Extending `BasePage`, structuring components, and using `self.actions`.
3. **Debugging, Traces & Network**: [references/debugging.md](./references/debugging.md)
   - Inspecting trace zip files with Playwright Trace Viewer, network mocking, and routing.

---

## Standard UI Test Pattern

```python
import pytest
from playwright.sync_api import Page, expect
from tests.pages.todo_page import TodoPage


@pytest.mark.ui
@pytest.mark.smoke
def test_create_and_complete_todo(ui_page: Page) -> None:
    # 1. Initialize Page Object
    todo_page = TodoPage(ui_page).navigate()

    # 2. Perform user actions
    todo_page.add_todo("Write Playwright test")
    todo_page.add_todo("Run test suite")

    # 3. Assert state via Playwright expect / POM queries
    titles = todo_page.get_todo_titles()
    assert "Write Playwright test" in titles
    assert "Run test suite" in titles

    # 4. Mark completed and verify
    todo_page.mark_completed(index=0)
    todo_page.filter_completed()
    assert len(todo_page.get_todo_titles()) == 1
```

---

## Key CLI Commands

```bash
# Run UI smoke tests headlessly
python scripts/dev.py smoke

# Run UI tests in headed mode for visual debugging
pytest -m "ui" --headed

# Inspect a generated trace file on failure
playwright show-trace artifacts/traces/<test_name>.zip
```
