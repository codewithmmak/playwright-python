# Playwright Locator Strategy & Best Practices

## Locator Priority Hierarchy

Always prefer user-facing attributes and accessibility roles over internal implementation details (classes, DOM hierarchy, XPath):

| Priority | Locator Method | Use Case | Example |
| :--- | :--- | :--- | :--- |
| **1 (Highest)** | `page.get_by_role()` | Explicit ARIA roles, buttons, headings, links | `page.get_by_role("button", name="Submit")` |
| **2** | `page.get_by_label()` | Form controls associated with a `<label>` | `page.get_by_label("Username")` |
| **3** | `page.get_by_placeholder()` | Input fields with placeholder text | `page.get_by_placeholder("Enter email")` |
| **4** | `page.get_by_text()` | Non-interactive text content | `page.get_by_text("Welcome back")` |
| **5** | `page.get_by_test_id()` | Explicit test IDs (`data-testid`) | `page.get_by_test_id("cart-badge")` |
| **6 (Lowest)** | `page.locator()` | CSS / XPath (use only as last resort) | `page.locator(".item-row >> .price")` |

---

## Filtering and Chaining Locators

```python
# Chaining locators
row = page.locator("tr").filter(has_text="Alice").first
row.get_by_role("button", name="Edit").click()

# Filtering by child locator
card = page.locator(".card").filter(has=page.get_by_role("heading", name="Pro Plan"))
card.get_by_role("button", name="Subscribe").click()
```

---

## Auto-Waiting vs Explicit Assertions

Playwright automatically waits for elements to be actionable (visible, stable, enabled) before performing actions (`click`, `fill`, `check`).

Use Web-First assertions (`playwright.sync_api.expect`) for dynamic UI states:

```python
from playwright.sync_api import expect

# Expect element to be visible with automatic retry
expect(page.get_by_role("alert")).to_be_visible(timeout=5000)

# Expect element to contain text
expect(page.locator(".status")).to_have_text("Completed")

# Expect input to have value
expect(page.get_by_placeholder("Email")).to_have_value("user@example.com")
```
