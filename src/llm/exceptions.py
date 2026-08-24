"""LLM provider exception hierarchy.

All exceptions inherit from ``framework.core.exceptions.AIProviderError``
so the framework's existing exception hierarchy is preserved and callers
can catch at any level of specificity.

Hierarchy
---------
::

    AIProviderError                   (framework.core.exceptions)
    └── LLMError                      base for all llm-package errors
        ├── LLMConfigurationError     missing / invalid settings at startup
        ├── LLMProviderNotAvailable   SDK not installed or provider not reachable
        ├── LLMAuthenticationError    bad or missing API key
        ├── LLMRateLimitError         429 / quota exceeded
        ├── LLMTimeoutError           request exceeded configured timeout
        ├── LLMInvalidRequestError    bad prompt, token limit exceeded, etc.
        ├── LLMResponseParseError     structured-output response did not parse
        └── LLMRetryExhaustedError    all retry attempts failed
"""

from __future__ import annotations

from framework.core.exceptions import AIProviderError


class LLMError(AIProviderError):
    """Base class for all errors raised by the ``llm`` package."""


class LLMConfigurationError(LLMError):
    """Raised when the provider cannot be initialised due to missing or
    invalid settings (e.g. empty API key, unrecognised provider name)."""


class LLMProviderNotAvailable(LLMError):
    """Raised when the provider SDK is not installed or the endpoint is
    unreachable (network-level failure before a response is received)."""


class LLMAuthenticationError(LLMError):
    """Raised when the API key is rejected by the provider (HTTP 401/403)."""


class LLMRateLimitError(LLMError):
    """Raised when the provider returns a rate-limit or quota-exceeded
    response (HTTP 429).  Callers may choose to wait and retry."""


class LLMTimeoutError(LLMError):
    """Raised when the provider call exceeds the configured timeout."""


class LLMInvalidRequestError(LLMError):
    """Raised when the request itself is malformed — bad parameters,
    context-length exceeded, unsupported media type, etc."""


class LLMResponseParseError(LLMError):
    """Raised when structured-output mode is active but the provider's
    response cannot be parsed into the requested schema."""


class LLMRetryExhaustedError(LLMError):
    """Raised after all retry attempts have failed.

    Attributes:
        attempts:   Number of attempts made before giving up.
        last_error: The exception that caused the final attempt to fail.
    """

    def __init__(
        self,
        message: str,
        attempts: int,
        last_error: Exception,
        details: dict[str, object] | None = None,
    ) -> None:
        super().__init__(message, details=details)
        self.attempts = attempts
        self.last_error = last_error
