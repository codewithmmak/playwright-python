"""Unit tests for APIClient internals, authentication strategies, and error handling."""

import httpx
import pytest
from pydantic import BaseModel, SecretStr

from framework.clients.api.auth import APIKeyAuth, BearerAuth
from framework.clients.api.client import APIClient
from framework.core.exceptions import APIClientError


class SampleSchema(BaseModel):
    name: str
    age: int


@pytest.mark.unit
def test_bearer_auth_injection() -> None:
    """Verify BearerAuth applies token correctly."""
    auth = BearerAuth(SecretStr("secret_token_123"))
    headers: dict[str, str] = {}
    auth.apply(headers)
    assert headers["Authorization"] == "Bearer secret_token_123"


@pytest.mark.unit
def test_api_key_auth_injection() -> None:
    """Verify APIKeyAuth applies custom header."""
    auth = APIKeyAuth("custom_key_456", header_name="X-Custom-Key")
    headers: dict[str, str] = {}
    auth.apply(headers)
    assert headers["X-Custom-Key"] == "custom_key_456"


@pytest.mark.unit
def test_mocked_http_verbs() -> None:
    """Verify GET, POST, PUT, PATCH, DELETE via MockTransport."""

    def handler(request: httpx.Request) -> httpx.Response:
        method = request.method
        if method == "GET":
            return httpx.Response(200, json={"message": "get ok"}, request=request)
        elif method == "POST":
            return httpx.Response(201, json={"message": "created"}, request=request)
        elif method == "PUT":
            return httpx.Response(200, json={"message": "updated"}, request=request)
        elif method == "PATCH":
            return httpx.Response(200, json={"message": "patched"}, request=request)
        elif method == "DELETE":
            return httpx.Response(204, request=request)
        return httpx.Response(405, request=request)

    transport = httpx.MockTransport(handler)
    client = APIClient(base_url="http://mock.test", transport=transport)

    assert client.get("/test").status_code == 200
    assert client.post("/test", json={"data": 1}).status_code == 201
    assert client.put("/test", json={"data": 2}).status_code == 200
    assert client.patch("/test", json={"data": 3}).status_code == 200
    assert client.delete("/test").status_code == 204
    client.close()


@pytest.mark.unit
def test_api_client_timeout_handling() -> None:
    """Verify that timeout errors are translated to APIClientError."""

    def timeout_handler(request: httpx.Request) -> httpx.Response:
        raise httpx.TimeoutException("Read timed out")

    transport = httpx.MockTransport(timeout_handler)
    client = APIClient(base_url="http://mock.test", transport=transport)

    with pytest.raises(APIClientError, match="timed out"):
        client.get("/slow")
    client.close()


@pytest.mark.unit
def test_invalid_json_raises_api_client_error() -> None:
    """Verify that malformed JSON response raises APIClientError."""

    def invalid_json_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, text="NOT_A_JSON_STRING", request=request)

    transport = httpx.MockTransport(invalid_json_handler)
    client = APIClient(base_url="http://mock.test", transport=transport)

    response = client.get("/invalid-json")
    with pytest.raises(APIClientError, match="Failed to parse JSON"):
        response.json()
    client.close()


@pytest.mark.unit
def test_schema_validation_error() -> None:
    """Verify that mismatched schema raises APIClientError with details."""

    def schema_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"name": "Alice", "age": "not_an_int"}, request=request)

    transport = httpx.MockTransport(schema_handler)
    client = APIClient(base_url="http://mock.test", transport=transport)

    response = client.get("/person")
    with pytest.raises(APIClientError, match="Schema validation failed"):
        response.validate_as(SampleSchema)
    client.close()
