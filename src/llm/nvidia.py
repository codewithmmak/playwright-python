"""NVIDIA NIM provider adapter — stub.

STATUS: NOT IMPLEMENTED
-----------------------
This adapter is a documented stub.  It raises ``LLMProviderNotAvailable``
on every call so consumers fail loudly rather than silently producing
empty results.

To implement
------------
NVIDIA NIM exposes an OpenAI-compatible Chat Completions API.  The
``openai`` SDK can be pointed at the NIM endpoint with a custom
``base_url`` and an NVIDIA API key:

    from openai import OpenAI
    client = OpenAI(
        base_url="https://integrate.api.nvidia.com/v1",
        api_key=config.api_key,
    )

1. Add ``openai>=1.14.0`` to ``[project.optional-dependencies] ai`` in
   ``pyproject.toml``.
2. Install: ``pip install openai``.
3. Set ``ProviderConfig.extra["base_url"]`` to the NIM endpoint URL and
   implement ``_call`` / ``_acall`` using the ``openai.OpenAI`` client.

Configuration variables (once implemented)
-------------------------------------------
    QA_LLM__PROVIDER=nvidia
    NVIDIA_API_KEY=nvapi-...           # from build.nvidia.com
    QA_LLM__MODEL=meta/llama-3.1-8b-instruct
    QA_LLM__TEMPERATURE=0.2
    QA_LLM__MAX_TOKENS=4096

Structured output
-----------------
NIM models that are OpenAI-compatible support ``response_format`` with
``{"type": "json_object"}`` for JSON-mode output.
"""

from __future__ import annotations

from llm.base import LLMProviderBase, LLMRequest, LLMResponse
from llm.exceptions import LLMProviderNotAvailable


class NvidiaAdapter(LLMProviderBase):
    """NVIDIA NIM adapter (not yet implemented).

    Raises ``LLMProviderNotAvailable`` on every call.
    """

    def _call(self, request: LLMRequest) -> LLMResponse:
        raise LLMProviderNotAvailable(
            "NvidiaAdapter is not yet implemented. "
            "See src/llm/nvidia.py for implementation instructions.",
            details={"provider": "nvidia"},
        )

    async def _acall(self, request: LLMRequest) -> LLMResponse:
        raise LLMProviderNotAvailable(
            "NvidiaAdapter is not yet implemented. "
            "See src/llm/nvidia.py for implementation instructions.",
            details={"provider": "nvidia"},
        )
