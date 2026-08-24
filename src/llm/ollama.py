"""Ollama local-inference provider adapter — stub.

STATUS: NOT IMPLEMENTED
-----------------------
This adapter is a documented stub.  It raises ``LLMProviderNotAvailable``
on every call so consumers fail loudly rather than silently producing
empty results.

To implement
------------
Ollama exposes an OpenAI-compatible Chat Completions API on
``http://localhost:11434/v1`` by default.  No API key is required for
local use.

Option A — OpenAI SDK (recommended for compatibility):
    from openai import OpenAI
    client = OpenAI(base_url="http://localhost:11434/v1", api_key="ollama")

Option B — httpx / requests (zero extra dependency):
    POST http://localhost:11434/api/chat with the Ollama native API.

1. If using the OpenAI SDK, add ``openai>=1.14.0`` to
   ``[project.optional-dependencies] ai`` in ``pyproject.toml``.
2. Implement ``_call`` / ``_acall`` using the chosen HTTP approach.

Configuration variables (once implemented)
-------------------------------------------
    QA_LLM__PROVIDER=ollama
    QA_LLM__MODEL=llama3.2            # any model pulled with `ollama pull`
    QA_LLM__TEMPERATURE=0.2
    QA_LLM__MAX_TOKENS=4096
    # Optional — override the default local endpoint:
    QA_LLM__OLLAMA_BASE_URL=http://localhost:11434/v1

Structured output
-----------------
Ollama supports ``format: "json"`` in its native API for JSON-mode output.
Models with strong instruction-following (e.g. Mistral, Llama 3) respect
JSON schema instructions in the system prompt.
"""

from __future__ import annotations

from llm.base import LLMProviderBase, LLMRequest, LLMResponse
from llm.exceptions import LLMProviderNotAvailable


class OllamaAdapter(LLMProviderBase):
    """Ollama local-inference adapter (not yet implemented).

    Raises ``LLMProviderNotAvailable`` on every call.
    """

    def _call(self, request: LLMRequest) -> LLMResponse:
        raise LLMProviderNotAvailable(
            "OllamaAdapter is not yet implemented. "
            "See src/llm/ollama.py for implementation instructions.",
            details={"provider": "ollama"},
        )

    async def _acall(self, request: LLMRequest) -> LLMResponse:
        raise LLMProviderNotAvailable(
            "OllamaAdapter is not yet implemented. "
            "See src/llm/ollama.py for implementation instructions.",
            details={"provider": "ollama"},
        )
