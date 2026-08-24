---
name: pytest
description: >-
  Provides best practices, advanced patterns, and runbooks for writing pytest test suites,
  designing dependency-injected fixtures, applying standardized markers, orchestrating parallel
  execution with pytest-xdist, and generating JUnit XML and HTML test reports.
---

# Pytest Automation & Fixtures Skill

This skill provides comprehensive instructions for designing, organizing, and executing automated test suites with `pytest` in this framework.

## Core Capabilities & Architecture

- **Dependency Injection**: Composable, typed fixtures for UI pages (`ui_page`), HTTP clients (`api_client`), and database connections (`db_client`).
- **Standardized Marker Hierarchy**: Clean marker system replacing directory-based test classification.
- **Parallel & Resilient Execution**: Distributed execution with `pytest-xdist` and automatic retry of flaky tests with `pytest-rerunfailures`.
- **Diagnostic Logging & Reporting**: Global session hooks capturing rotating log files, JUnit XML for CI, and self-contained HTML summaries.

---

## Quick Reference & Subdocs

1. **Fixture Architecture & Lifecycles**: [references/fixtures.md](./references/fixtures.md)
   - Scope management (`session`, `function`), `yield` cleanup patterns, and fixture composition.
2. **Standardized Markers & Filtering**: [references/markers.md](./references/markers.md)
   - Marker definitions, boolean filtering expressions, and strict marker enforcement.
3. **Execution, Parallelism & Reporting**: [references/reporting.md](./references/reporting.md)
   - `pytest-xdist`, coverage gates, JUnit XML, and HTML report generation.

---

## Standard Pytest Structure

```python
import pytest
from framework.clients.api.client import APIClient
from models.domain import UserDTO


@pytest.mark.api
@pytest.mark.smoke
@pytest.mark.critical
def test_create_user_endpoint(api_client: APIClient) -> None:
    payload = {"username": "qa_tester", "email": "qa@example.com"}
    response = api_client.post("/api/v1/users", json=payload)

    assert response.status_code == 201, f"Expected 201 Created, got {response.status_code}"
    user = UserDTO.model_validate(response.json())
    assert user.username == "qa_tester"
```

---

## Common CLI Invocations

```bash
# Fast smoke suite run
python scripts/dev.py smoke

# Parallel regression execution (4 workers)
python scripts/dev.py regression --workers 4

# Run with custom marker filtering
pytest -m "ui and not slow" --tb=short

# Open generated HTML test report in browser
python scripts/dev.py report
```
