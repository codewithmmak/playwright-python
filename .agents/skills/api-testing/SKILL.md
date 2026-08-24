---
name: api-testing
description: >-
  Provides patterns, guidelines, and runbooks for writing automated REST and GraphQL API tests
  in Python using HTTPX, APIClient, authentication strategies (BearerAuth), Pydantic payload serialization,
  and robust schema/status code assertions.
---

# API Testing Automation Skill

This skill provides patterns and best practices for writing high-performance, strongly typed HTTP API automation tests using HTTPX and Pydantic.

## Core Capabilities & Architecture

- **`APIClient` Wrapper** (`src/framework/clients/api/client.py`): HTTPX-based synchronous client with automatic timeout management, connection pooling, and structured logging.
- **Authentication Schemes** (`src/framework/clients/api/auth.py`): Pluggable authentication (`BearerAuth`, `ApiKeyAuth`, `BasicAuth`).
- **Response Validation & Assertions** (`src/framework/clients/api/assertions.py`): Built-in assertions for HTTP status codes, response headers, JSON path inspection, and latency thresholds.
- **Pydantic Schema Serialization**: Strong validation of request payloads and response DTO models.

---

## Quick Reference & Subdocs

1. **Client Usage & Assertion Helpers**: [references/client_usage.md](./references/client_usage.md)
   - Using `api_client` fixture, making GET/POST/PUT/DELETE requests, and checking status codes.
2. **Authentication & Pydantic Schema Validation**: [references/auth_and_schema.md](./references/auth_and_schema.md)
   - Configuring auth tokens, deserializing response bodies into Pydantic models, and error handling.

---

## Standard API Test Pattern

```python
import pytest
from framework.clients.api.assertions import assert_status_code
from framework.clients.api.client import APIClient
from models.domain import UserDTO


@pytest.mark.api
@pytest.mark.smoke
def test_create_and_fetch_user(authenticated_api_client: APIClient) -> None:
    # 1. Prepare request payload
    payload = {"name": "Jane Doe", "email": "jane@example.com", "role": "admin"}

    # 2. Execute POST request
    response = authenticated_api_client.post("/api/v1/users", json=payload)
    assert_status_code(response, 201)

    # 3. Validate response model
    created_user = UserDTO.model_validate(response.json())
    assert created_user.name == "Jane Doe"

    # 4. Fetch and verify persistence
    get_res = authenticated_api_client.get(f"/api/v1/users/{created_user.id}")
    assert_status_code(get_res, 200)
    assert UserDTO.model_validate(get_res.json()) == created_user
```
