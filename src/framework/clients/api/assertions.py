"""Reusable assertion utilities for API testing."""

from typing import Any, TypeVar

from pydantic import BaseModel

from framework.clients.api.response import APIResponse

T = TypeVar("T", bound=BaseModel)


def assert_status_code(response: APIResponse, expected: int | list[int]) -> None:
    """Assert response status code equals expected code or is within allowed list."""
    response.assert_status_code(expected)


def assert_response_time_under(response: APIResponse, max_seconds: float) -> None:
    """Assert response time was below the specified threshold in seconds."""
    response.assert_max_response_time(max_seconds)


def assert_json_field_equals(response: APIResponse, field_name: str, expected_value: Any) -> None:
    """Assert a top-level JSON field equals the expected value."""
    response.assert_json_field(field_name, expected_value)


def assert_schema_validates(response: APIResponse, model_cls: type[T]) -> T:
    """Assert response body validates against a Pydantic model and return instance."""
    return response.validate_as(model_cls)


def assert_headers_contain(
    response: APIResponse,
    header_name: str,
    expected_value: str | None = None,
) -> None:
    """Assert response headers contain expected header and optional matching value."""
    headers_lower = {k.lower(): v for k, v in response.headers.items()}
    key = header_name.lower()
    if key not in headers_lower:
        headers_list = list(response.headers.keys())
        raise AssertionError(
            f"Expected header '{header_name}' not found in headers: {headers_list}"
        )
    if expected_value is not None:
        actual = headers_lower[key]
        if expected_value.lower() not in actual.lower():
            raise AssertionError(
                f"Header '{header_name}' expected to contain '{expected_value}', but was '{actual}'"
            )
