# Workspace Rule: Testing Conventions, Markers, and Execution

## 1. Directory Organization: Domain & Feature Driven

- **Feature-Centric Structure**: Test modules MUST be organized by functional domain under `tests/`:
  ```text
  tests/
  ├── conftest.py               # Global fixtures (root level)
  ├── auth/
  │   ├── conftest.py           # Domain-specific fixtures
  │   ├── test_login.py
  │   └── test_token_refresh.py
  ├── billing/
  │   ├── test_invoices.py
  │   └── test_subscriptions.py
  └── users/
      ├── test_user_creation.py
      └── test_user_permissions.py
  ```
- **STRICT PROHIBITION**:
  - **DO NOT** create directories by test lifecycle phase (e.g., `tests/smoke/`, `tests/regression/`).
  - Lifecycle and layer classification is handled **exclusively via pytest markers**.

---

## 2. Standardized Pytest Markers

Every test function or class must be decorated with appropriate markers:

| Marker | Description | Typical Usage |
| :--- | :--- | :--- |
| `@pytest.mark.ui` | Headless Playwright UI automation test | UI browser interactions |
| `@pytest.mark.api` | REST / GraphQL HTTP API test | Endpoint status and payload checks |
| `@pytest.mark.db` | Database state validation or transaction test | Database queries and schema verification |
| `@pytest.mark.smoke` | Fast sanity check for critical paths | Build verification / PR gates |
| `@pytest.mark.regression`| Comprehensive regression test | Scheduled full regression runs |
| `@pytest.mark.integration`| End-to-end multi-layer workflow (UI $\rightarrow$ API $\rightarrow$ DB) | Cross-system workflows |
| `@pytest.mark.critical` | High-priority P0 business test case | Core checkout / authentication flows |
| `@pytest.mark.generated` | Test case generated/synthesized by AI agents | AI-generated test tracking |
| `@pytest.mark.slow` | Long-running execution (> 10s) | Excluded from rapid PR checks |
| `@pytest.mark.unit` | Isolated unit test | Framework internals and agent logic |

---

## 3. Test Isolation & Determinism

- **Zero Interdependence**: Tests must never rely on side-effects, state, or cached data from prior tests.
- **Parallel Safety**: Tests must be executable concurrently with `pytest-xdist` (`-n auto`) without collision.
- **Fixture Teardown**: Always use `yield` inside fixtures to guarantee cleanup:
  ```python
  @pytest.fixture
  def test_user(api_client: APIClient) -> Generator[UserDTO, None, None]:
      user = api_client.create_user(name="test_user")
      yield user
      api_client.delete_user(user.id)
  ```

---

## 4. Headless Execution & CLI Patterns

- **Headless by Default**: Browser tests run headless in CLI and CI/CD pipelines.
- **Common CLI Invocations**:
  ```bash
  # Fast sanity smoke suite
  python scripts/dev.py smoke

  # Full regression suite across multiple workers
  python scripts/dev.py regression --workers 4

  # Local headed execution for debugging
  python scripts/dev.py local --headed

  # Targeted marker filtering
  pytest -m "ui and smoke and not slow"
  ```

---

## 5. Artifact Diagnostics on Failure

- **Playwright Traces**: Saved to `artifacts/traces/<test_name>.zip` on failure (`retain-on-failure`).
- **Screenshots**: Full-page screenshots captured at `artifacts/screenshots/<test_name>.png` upon UI test failure.
- **JUnit XML & HTML Reports**: Standardized reporting output to `artifacts/reports/junit.xml` and `artifacts/reports/report.html`.
