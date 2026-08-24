# API Authentication & Pydantic Schema Validation

## Authentication Mechanisms

Configure authentication schemes via `framework.clients.api.auth`:

```python
from framework.clients.api.auth import ApiKeyAuth, BasicAuth, BearerAuth
from framework.clients.api.client import APIClient
from pydantic import SecretStr

# 1. Bearer Token Auth (JWT / OAuth2)
auth = BearerAuth(token=SecretStr("eyJhbGciOi..."))
client = APIClient(base_url="https://api.example.com", auth=auth)

# 2. API Key Header Auth
api_key_auth = ApiKeyAuth(
    key=SecretStr("secret_key_123"), header_name="X-API-KEY"
)
client_with_key = APIClient(
    base_url="https://api.example.com", auth=api_key_auth
)

# 3. HTTP Basic Auth
basic_auth = BasicAuth(
    username="admin", password=SecretStr("supersecret")
)
```

---

## Validating Responses with Pydantic DTOs

Always deserialize API JSON responses into immutable Pydantic models to catch schema regressions immediately:

```python
from models.domain import UserDTO
from pydantic import ValidationError


def test_user_schema_validation(authenticated_api_client: APIClient) -> None:
    response = authenticated_api_client.get("/api/v1/users/123")
    assert response.status_code == 200

    try:
        user = UserDTO.model_validate(response.json())
        assert user.id == 123
        assert "@" in user.email
    except ValidationError as err:
        pytest.fail(f"API response schema mismatch: {err}")
```
