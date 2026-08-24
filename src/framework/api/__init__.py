"""API package alias delegating to framework.clients.api."""

from framework.clients.api import (
    APIClient,
    APIKeyAuth,
    APIResponse,
    AuthStrategy,
    BearerAuth,
    assert_headers_contain,
    assert_json_field_equals,
    assert_response_time_under,
    assert_schema_validates,
    assert_status_code,
)

__all__ = [
    "APIClient",
    "APIKeyAuth",
    "APIResponse",
    "AuthStrategy",
    "BearerAuth",
    "assert_headers_contain",
    "assert_json_field_equals",
    "assert_response_time_under",
    "assert_schema_validates",
    "assert_status_code",
]
