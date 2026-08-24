"""Unit tests for framework exception hierarchy."""

import pytest

from framework.core.exceptions import (
    APIClientError,
    DatabaseError,
    ElementNotFoundError,
    FrameworkError,
    UIClientError,
)


@pytest.mark.unit
def test_framework_error_message_and_details() -> None:
    """Verify base FrameworkError string representation with and without details."""
    err_with_details = FrameworkError("Operation failed", details={"retry_count": 3})
    assert "Operation failed" in str(err_with_details)
    assert "retry_count" in str(err_with_details)
    assert err_with_details.details == {"retry_count": 3}

    err_simple = FrameworkError("Simple error")
    assert str(err_simple) == "Simple error"
    assert err_simple.details == {}


@pytest.mark.unit
def test_api_client_error_attributes() -> None:
    """Verify APIClientError status code and response body attributes."""
    err = APIClientError(
        "Not Found",
        status_code=404,
        response_body='{"error": "resource missing"}',
        details={"endpoint": "/api/v1/users"},
    )
    assert isinstance(err, FrameworkError)
    assert err.status_code == 404
    assert err.response_body == '{"error": "resource missing"}'
    assert err.details == {"endpoint": "/api/v1/users"}


@pytest.mark.unit
def test_element_not_found_error_inheritance() -> None:
    """Verify that ElementNotFoundError inherits from UIClientError and FrameworkError."""
    err = ElementNotFoundError("Button #submit not found")
    assert isinstance(err, UIClientError)
    assert isinstance(err, FrameworkError)


@pytest.mark.unit
def test_database_error_inheritance() -> None:
    """Verify that DatabaseError inherits from FrameworkError."""
    err = DatabaseError("Connection timeout to PostgreSQL")
    assert isinstance(err, FrameworkError)
