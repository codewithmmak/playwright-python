"""LLM provider factory.

``create_provider()`` is the single entry-point for obtaining an
``LLMProviderProtocol`` instance.  It reads from ``LLMSettings``
(populated via ``get_settings()``) so agents never need to know which
provider is active — they receive a protocol-compliant object and call
``generate()`` / ``agenerate()`` on it.

Supported provider identifiers
-------------------------------
+-------------------+----------------------------------+------------+
| ``provider`` key  | Class                            | Status     |
+===================+==================================+============+
| ``gemini``        | ``GeminiAdapter``                | IMPLEMENTED|
| ``openai``        | ``OpenAIAdapter``                | STUB       |
| ``azure_openai``  | ``AzureOpenAIAdapter``           | STUB       |
| ``bedrock``       | ``BedrockAdapter``               | STUB       |
| ``nvidia``        | ``NvidiaAdapter``                | STUB       |
| ``ollama``        | ``OllamaAdapter``                | STUB       |
+-------------------+----------------------------------+------------+

Provider defaults
-----------------
+-------------------+------------------------------+
| Provider          | Default model                |
+===================+==============================+
| gemini            | gemini-2.0-flash             |
| openai            | gpt-4o-mini                  |
| azure_openai      | (deployment name required)   |
| bedrock           | anthropic.claude-3-5-sonnet… |
| nvidia            | meta/llama-3.1-8b-instruct   |
| ollama            | llama3.2                     |
+-------------------+------------------------------+
"""

from __future__ import annotations

from framework.core.config import LLMSettings, get_settings
from llm.azure_openai import AzureOpenAIAdapter
from llm.base import LLMProviderBase, LLMProviderProtocol, ProviderConfig, RetryPolicy
from llm.bedrock import BedrockAdapter
from llm.exceptions import LLMConfigurationError
from llm.gemini import GeminiAdapter
from llm.nvidia import NvidiaAdapter
from llm.ollama import OllamaAdapter
from llm.openai import OpenAIAdapter

# Mapping from provider identifier → (adapter class, default model).
_REGISTRY: dict[str, tuple[type[LLMProviderBase], str]] = {
    "gemini": (GeminiAdapter, "gemini-2.0-flash"),
    "openai": (OpenAIAdapter, "gpt-4o-mini"),
    "azure_openai": (AzureOpenAIAdapter, ""),
    "bedrock": (BedrockAdapter, "anthropic.claude-3-5-sonnet-20241022-v2:0"),
    "nvidia": (NvidiaAdapter, "meta/llama-3.1-8b-instruct"),
    "ollama": (OllamaAdapter, "llama3.2"),
}


def create_provider(
    settings: LLMSettings | None = None,
    *,
    retry_policy: RetryPolicy | None = None,
) -> LLMProviderProtocol:
    """Instantiate and return the configured LLM provider adapter.

    Args:
        settings:     ``LLMSettings`` instance.  When ``None`` the global
                      ``get_settings().llm`` singleton is used — the normal
                      path for production code.  Pass an explicit instance
                      in tests to avoid touching the global cache.
        retry_policy: Override the default ``RetryPolicy``.  When ``None``
                      the default policy (3 attempts, 1 s base delay,
                      ×2 backoff) is used.

    Returns:
        An ``LLMProviderProtocol``-compliant adapter instance.

    Raises:
        LLMConfigurationError: When the ``provider`` value is not
            recognised or required configuration is missing.
    """
    llm_settings = settings or get_settings().llm
    provider_id = llm_settings.provider.strip().lower()

    if provider_id not in _REGISTRY:
        raise LLMConfigurationError(
            f"Unknown LLM provider {provider_id!r}. "
            f"Valid providers: {sorted(_REGISTRY)}",
            details={"provider": provider_id},
        )

    adapter_cls, default_model = _REGISTRY[provider_id]
    model = llm_settings.model or default_model

    # Resolve the API key for this provider from the appropriate settings field.
    api_key = _resolve_api_key(provider_id, llm_settings)

    config = ProviderConfig(
        provider=provider_id,
        model=model,
        api_key=api_key,
        temperature=llm_settings.temperature,
        max_tokens=llm_settings.max_tokens,
        retry_policy=retry_policy or RetryPolicy(),
        extra=_extra_config(provider_id, llm_settings),
    )

    return adapter_cls(config)


def _resolve_api_key(provider_id: str, settings: LLMSettings) -> str:
    """Extract the plain-text API key for *provider_id* from settings."""
    mapping: dict[str, str] = {
        "gemini": settings.gemini_api_key.get_secret_value(),
        "openai": settings.openai_api_key.get_secret_value(),
        "azure_openai": settings.azure_openai_api_key.get_secret_value(),
        # Bedrock, NVIDIA, and Ollama use different credential mechanisms;
        # they read their own env vars inside the adapter once implemented.
        "bedrock": "",
        "nvidia": "",  # uses NVIDIA_API_KEY set in ProviderConfig.extra
        "ollama": "",   # no key required for local inference
    }
    return mapping.get(provider_id, "")


def _extra_config(provider_id: str, settings: LLMSettings) -> dict[str, object]:
    """Build provider-specific extras from LLMSettings."""
    if provider_id == "azure_openai":
        return {
            "endpoint": settings.azure_openai_endpoint,
            "deployment": settings.azure_openai_deployment,
        }
    return {}
