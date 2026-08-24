"""Azure OpenAI provider adapter — stub.

STATUS: NOT IMPLEMENTED
-----------------------
This adapter is a documented stub.  It raises ``NotImplementedError`` on
every call so consumers fail loudly rather than silently producing empty
results.

To implement
------------
1. Add ``openai>=1.14.0`` to ``[project.optional-dependencies] ai`` in
   ``pyproject.toml``.  The Azure OpenAI service uses the same ``openai``
   SDK with an ``AzureOpenAI`` client.
2. Install: ``pip install openai``.
3. Replace the ``_call`` / ``_acall`` bodies with ``AzureOpenAI`` client
   calls using ``ProviderConfig.extra`` for the endpoint and deployment.

Configuration variables (once implemented)
-------------------------------------------
    QA_LLM__PROVIDER=azure_openai
    AZURE_OPENAI_API_KEY=...           # or QA_LLM__AZURE_OPENAI_API_KEY
    QA_LLM__AZURE_OPENAI_ENDPOINT=https://my-resource.openai.azure.com/
    QA_LLM__AZURE_OPENAI_DEPLOYMENT=gpt-4o
    QA_LLM__MODEL=gpt-4o               # mirrors the deployment name
    QA_LLM__TEMPERATURE=0.2
    QA_LLM__MAX_TOKENS=4096

Structured output
-----------------
Azure OpenAI supports the same Structured Outputs feature as OpenAI
(``response_format`` with JSON Schema) on models that support it.
"""

from __future__ import annotations

from llm.base import LLMProviderBase, LLMRequest, LLMResponse
from llm.exceptions import LLMProviderNotAvailable


class AzureOpenAIAdapter(LLMProviderBase):
    """Azure OpenAI Chat Completions adapter (not yet implemented).

    Raises ``LLMProviderNotAvailable`` on every call.
    """

    def _call(self, request: LLMRequest) -> LLMResponse:
        raise LLMProviderNotAvailable(
            "AzureOpenAIAdapter is not yet implemented. "
            "See src/llm/azure_openai.py for implementation instructions.",
            details={"provider": "azure_openai"},
        )

    async def _acall(self, request: LLMRequest) -> LLMResponse:
        raise LLMProviderNotAvailable(
            "AzureOpenAIAdapter is not yet implemented. "
            "See src/llm/azure_openai.py for implementation instructions.",
            details={"provider": "azure_openai"},
        )
