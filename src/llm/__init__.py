"""Multi-provider LLM abstraction and provider gateway.

Public surface
--------------
All agent code should import exclusively from this package::

    from llm import (
        LLMMessage,
        LLMRequest,
        LLMResponse,
        LLMProviderProtocol,
        create_provider,
    )

Importing a concrete adapter class (``GeminiAdapter``, etc.) directly from
a sub-module is a violation of the architecture rules — agents must depend
only on the protocol interface, never on provider SDKs.

Quick start
-----------
::

    from llm import LLMMessage, LLMRequest, LLMProviderProtocol, create_provider

    # provider is resolved from QA_LLM__PROVIDER / GEMINI_API_KEY env vars
    provider: LLMProviderProtocol = create_provider()

    response = provider.generate(
        LLMRequest(messages=[LLMMessage.user("Summarise this test failure.")])
    )
    print(response.content)
"""

from llm.base import (
    LLMMessage,
    LLMProviderBase,
    LLMProviderProtocol,
    LLMRequest,
    LLMResponse,
    ProviderConfig,
    RetryPolicy,
)
from llm.exceptions import (
    LLMAuthenticationError,
    LLMConfigurationError,
    LLMError,
    LLMInvalidRequestError,
    LLMProviderNotAvailable,
    LLMRateLimitError,
    LLMResponseParseError,
    LLMRetryExhaustedError,
    LLMTimeoutError,
)
from llm.factory import create_provider

__all__ = [
    # Data models
    "LLMMessage",
    "LLMRequest",
    "LLMResponse",
    "ProviderConfig",
    "RetryPolicy",
    # Protocol & base class
    "LLMProviderBase",
    "LLMProviderProtocol",
    # Factory
    "create_provider",
    # Exceptions
    "LLMError",
    "LLMAuthenticationError",
    "LLMConfigurationError",
    "LLMInvalidRequestError",
    "LLMProviderNotAvailable",
    "LLMRateLimitError",
    "LLMResponseParseError",
    "LLMRetryExhaustedError",
    "LLMTimeoutError",
]
