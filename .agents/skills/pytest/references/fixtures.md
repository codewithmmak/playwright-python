# Pytest Fixture Architecture & Best Practices

## Fixture Scope Hierarchy

Choose the appropriate fixture scope based on resource initialization overhead and state isolation requirements:

| Scope | Lifetime | Standard Use Case | Example Fixtures |
| :--- | :--- | :--- | :--- |
| **`session`** | Entire test run | Immutable configuration, browser binary launch | `settings`, `playwright_instance`, `browser_instance` |
| **`module`** | Single test file | Shared static dataset or read-only test table | Module-level database seed |
| **`function`** | Single test function | Isolated state, new browser context/page, HTTP client | `ui_page`, `browser_context`, `api_client`, `db_client` |

---

## Guaranteed Teardown with `yield`

Always use generator fixtures with `yield` to ensure reliable resource cleanup, even if test assertions fail:

```python
from collections.abc import Generator
import pytest
from framework.clients.api.client import APIClient
from models.domain import UserDTO


@pytest.fixture
def ephemeral_user(api_client: APIClient) -> Generator[UserDTO, None, None]:
    # --- Setup ---
    response = api_client.post(
        "/api/v1/users", json={"name": "temporary_user"}
    )
    user = UserDTO.model_validate(response.json())

    yield user

    # --- Teardown (always executes) ---
    api_client.delete(f"/api/v1/users/{user.id}")
```

---

## Composing Fixtures

Fixtures can cleanly depend on other fixtures without inheritance:

```python
@pytest.fixture
def authenticated_api_client(
    settings: Settings, api_client: APIClient
) -> APIClient:
    api_client.set_bearer_token(settings.api.api_key.get_secret_value())
    return api_client
```
