"""Type-safe API response wrapper with assertion helpers."""

import json
from typing import Any

import httpx
from pydantic import BaseModel, ValidationError

from framework.core.exceptions import APIClientError


class APIResponse:
    """Wrapper around httpx.Response providing structured validations and assertions."""

    def __init__(self, raw_response: httpx.Response, elapsed_seconds: float) -> None:
        self.raw = raw_response
        self.status_code: int = raw_response.status_code
        self.headers: dict[str, str] = dict(raw_response.headers)
        self.text: str = raw_response.text
        self.elapsed_seconds: float = elapsed_seconds
        self.url: str = str(raw_response.url)
        self.method: str = raw_response.request.method

    @property
    def is_success(self) -> bool:
        """True if status code is in 2xx range."""
        return self.raw.is_success

    def json(self) -> Any:
        """Parse JSON response body."""
        try:
            return self.raw.json()
        except json.JSONDecodeError as exc:
            raise APIClientError(
                f"Failed to parse JSON response from {self.method} {self.url}: {exc}",
                status_code=self.status_code,
                response_body=self.text,
            ) from exc

    def validate_as[T: BaseModel](self, model_cls: type[T]) -> T:
        """Validate JSON response against a Pydantic model schema."""
        data = self.json()
        try:
            return model_cls.model_validate(data)
        except ValidationError as exc:
            raise APIClientError(
                f"Schema validation failed for model '{model_cls.__name__}': {exc}",
                status_code=self.status_code,
                response_body=self.text,
                details={"errors": exc.errors()},
            ) from exc

    def assert_status_code(
        self, expected_status: int | list[int] | tuple[int, ...]
    ) -> "APIResponse":
        """Assert that status code matches expected value or is contained in expected sequence."""
        expected = [expected_status] if isinstance(expected_status, int) else expected_status
        if self.status_code not in expected:
            msg = (
                f"Expected status {expected}, but received {self.status_code} "
                f"for {self.method} {self.url}.\nBody: {self.text}"
            )
            raise AssertionError(msg)
        return self

    def assert_json_field(self, field_name: str, expected_value: Any) -> "APIResponse":
        """Assert that top-level JSON field equals expected value."""
        data = self.json()
        if not isinstance(data, dict):
            raise AssertionError(f"Expected JSON object response, but got {type(data).__name__}")
        if field_name not in data:
            keys = list(data.keys())
            raise AssertionError(f"Field '{field_name}' not found in response keys: {keys}")
        actual_value = data[field_name]
        if actual_value != expected_value:
            raise AssertionError(
                f"Field '{field_name}' expected '{expected_value}', but got '{actual_value}'"
            )
        return self

    def assert_max_response_time(self, max_seconds: float) -> "APIResponse":
        """Assert that response was received within latency threshold."""
        if self.elapsed_seconds > max_seconds:
            msg = (
                f"Response time {self.elapsed_seconds:.3f}s exceeded threshold "
                f"{max_seconds:.3f}s for {self.url}"
            )
            raise AssertionError(msg)
        return self
