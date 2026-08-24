"""Representative API tests verifying HTTP client, assertions, and schema validations."""

from collections.abc import Generator

import pytest

from framework.clients.api.assertions import (
    assert_headers_contain,
    assert_json_field_equals,
    assert_response_time_under,
    assert_schema_validates,
    assert_status_code,
)
from framework.clients.api.client import APIClient
from models.sample_api import CreatePostRequest, PostItemDTO


@pytest.fixture
def jsonplaceholder_client() -> Generator[APIClient, None, None]:
    """Fixture providing an APIClient targeting JSONPlaceholder."""
    client = APIClient(
        base_url="https://jsonplaceholder.typicode.com",
        timeout_seconds=15.0,
    )
    yield client
    client.close()


@pytest.mark.api
@pytest.mark.smoke
@pytest.mark.critical
def test_get_single_post_and_validate_schema(jsonplaceholder_client: APIClient) -> None:
    """Verify fetching a single post, validating schema, headers, and latency."""
    response = jsonplaceholder_client.get("/posts/1")

    # 1. Status assertion
    assert_status_code(response, 200)
    assert response.is_success is True

    # 2. Header assertion
    assert_headers_contain(response, "content-type", "application/json")

    # 3. Latency threshold assertion
    assert_response_time_under(response, max_seconds=10.0)

    # 4. Strict Pydantic Schema Validation
    post: PostItemDTO = assert_schema_validates(response, PostItemDTO)
    assert post.id == 1
    assert post.userId == 1
    assert len(post.title) > 0
    assert len(post.body) > 0


@pytest.mark.api
@pytest.mark.smoke
def test_create_post_with_pydantic_payload(jsonplaceholder_client: APIClient) -> None:
    """Verify creating a new resource by sending a serialized Pydantic model."""
    new_post = CreatePostRequest(
        title="Automated Test Post",
        body="Testing API Client with Pydantic serialization.",
        userId=42,
    )

    response = jsonplaceholder_client.post("/posts", json=new_post)

    assert_status_code(response, 201)
    assert_json_field_equals(response, "title", "Automated Test Post")
    assert_json_field_equals(response, "userId", 42)


@pytest.mark.api
@pytest.mark.regression
def test_query_parameters_filtering(jsonplaceholder_client: APIClient) -> None:
    """Verify querying endpoints with URL parameters."""
    response = jsonplaceholder_client.get("/posts", params={"userId": 2})

    assert_status_code(response, 200)
    items = response.json()
    assert isinstance(items, list)
    assert len(items) > 0
    assert all(item["userId"] == 2 for item in items)


@pytest.mark.api
@pytest.mark.regression
def test_not_found_endpoint(jsonplaceholder_client: APIClient) -> None:
    """Verify handling of non-existent resource IDs."""
    response = jsonplaceholder_client.get("/posts/999999")
    assert_status_code(response, 404)
