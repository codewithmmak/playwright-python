"""API Client and HTTP Testing Package."""

from framework.clients.api.assertions import (
    assert_headers_contain,
    assert_json_field_equals,
    assert_response_time_under,
    assert_schema_validates,
    assert_status_code,
)
from framework.clients.api.auth import APIKeyAuth, AuthStrategy, BearerAuth
from framework.clients.api.client import APIClient
from framework.clients.api.response import APIResponse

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
