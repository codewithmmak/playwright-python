"""OpenAI provider adapter — stub.

STATUS: NOT IMPLEMENTED
-----------------------
This adapter is a documented stub.  It raises ``NotImplementedError`` on
every call so consumers fail loudly rather than silently producing empty
results.

To implement
------------
1. Add ``openai>=1.14.0`` to ``[project.optional-dependencies] ai`` in
   ``pyproject.toml``.
2. Install: ``pip install openai``.
3. Replace the ``_call`` / ``_acall`` bodies with the ``openai`` SDK calls.

Configuration variables (once implemented)
-------------------------------------------
    QA_LLM__PROVIDER=openai
    OPENAI_API_KEY=sk-...              # or QA_LLM__OPENAI_API_KEY
    QA_LLM__MODEL=gpt-4o-mini          # or any openai model id
    QA_LLM__TEMPERATURE=0.2
    QA_LLM__MAX_TOKENS=4096

Structured output
-----------------
OpenAI supports ``response_format={"type": "json_object"}`` (>=GPT-4-turbo)
and the newer Structured Outputs feature via ``response_format`` with a JSON
Schema.  Both paths can be wired through ``LLMRequest.output_schema``.
"""

from __future__ import annotations

from llm.base import LLMProviderBase, LLMRequest, LLMResponse
from llm.exceptions import LLMProviderNotAvailable


class OpenAIAdapter(LLMProviderBase):
    """OpenAI Chat Completions adapter (not yet implemented).

    Raises ``LLMProviderNotAvailable`` on every call.
    """

    def _call(self, request: LLMRequest) -> LLMResponse:
        raise LLMProviderNotAvailable(
            "OpenAIAdapter is not yet implemented. "
            "See src/llm/openai.py for implementation instructions.",
            details={"provider": "openai"},
        )

    async def _acall(self, request: LLMRequest) -> LLMResponse:
        raise LLMProviderNotAvailable(
            "OpenAIAdapter is not yet implemented. "
            "See src/llm/openai.py for implementation instructions.",
            details={"provider": "openai"},
        )
