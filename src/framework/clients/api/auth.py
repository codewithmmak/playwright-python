"""Authentication strategies for API clients."""

from typing import Protocol, runtime_checkable

from pydantic import SecretStr


@runtime_checkable
class AuthStrategy(Protocol):
    """Protocol for injecting authentication into outgoing requests."""

    def apply(self, headers: dict[str, str]) -> None:
        """Mutate or attach authentication headers."""
        ...


class BearerAuth:
    """Bearer token authorization strategy."""

    def __init__(self, token: str | SecretStr) -> None:
        self._token = token.get_secret_value() if isinstance(token, SecretStr) else token

    def apply(self, headers: dict[str, str]) -> None:
        """Set Authorization header with Bearer token."""
        if self._token:
            headers["Authorization"] = f"Bearer {self._token}"


class APIKeyAuth:
    """API Key authorization strategy with configurable header name."""

    def __init__(self, api_key: str | SecretStr, header_name: str = "X-API-Key") -> None:
        self._api_key = api_key.get_secret_value() if isinstance(api_key, SecretStr) else api_key
        self._header_name = header_name

    def apply(self, headers: dict[str, str]) -> None:
        """Set custom API key header."""
        if self._api_key:
            headers[self._header_name] = self._api_key
