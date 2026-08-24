# Playwright Debugging, Traces & Network Control

## Playwright Trace Viewer

The framework automatically enables Playwright tracing on test failure when using the `ui_page` and `browser_context` fixtures.

### Inspecting Traces
To open and inspect the trace locally:
```bash
playwright show-trace artifacts/traces/test_login_failure.zip
```
The Trace Viewer displays:
- Step-by-step action log with DOM snapshots before and after each action.
- Network requests, headers, response bodies, and timing waterfall.
- Browser console messages and runtime errors.

---

## Network Interception & Mocking

Use Playwright's `page.route` to mock backend API responses or intercept HTTP requests during UI tests:

```python
def test_ui_with_mocked_api(ui_page: Page) -> None:
    # Mock /api/v1/user endpoint to return specific payload
    def handle_user_route(route):
        route.fulfill(
            status=200,
            content_type="application/json",
            body='{"id": 42, "name": "Mocked User", "role": "admin"}',
        )

    ui_page.route("**/api/v1/user", handle_user_route)
    ui_page.goto("http://localhost:8000/dashboard")

    expect(ui_page.get_by_text("Mocked User")).to_be_visible()
```

---

## Slow Motion & Headed Debugging

For local visual debugging, enable slow motion and headed mode via CLI:

```bash
# Run in headed mode
python scripts/dev.py local --headed

# Record video to artifacts/videos/
python scripts/dev.py local --record-video
```
