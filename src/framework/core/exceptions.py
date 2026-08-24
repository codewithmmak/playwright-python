"""Framework exception hierarchy."""


class FrameworkError(Exception):
    """Base exception for all framework-related errors."""

    def __init__(self, message: str, details: dict[str, object] | None = None) -> None:
        super().__init__(message)
        self.message = message
        self.details = details or {}

    def __str__(self) -> str:
        if self.details:
            return f"{self.message} | Details: {self.details}"
        return self.message


class ConfigurationError(FrameworkError):
    """Raised when configuration validation or loading fails."""


class ClientError(FrameworkError):
    """Base error for client adapters (UI, API, DB)."""


class UIClientError(ClientError):
    """Raised when a UI automation action or locator fails."""


class ElementNotFoundError(UIClientError):
    """Raised when an expected DOM element is not located."""


class APIClientError(ClientError):
    """Raised when an API request fails or returns an unexpected status."""

    def __init__(
        self,
        message: str,
        status_code: int | None = None,
        response_body: str | None = None,
        details: dict[str, object] | None = None,
    ) -> None:
        super().__init__(message, details=details)
        self.status_code = status_code
        self.response_body = response_body


class DatabaseError(ClientError):
    """Raised when a database query or connection fails."""


class AIProviderError(FrameworkError):
    """Raised when an AI provider call fails or violates schema contracts."""
