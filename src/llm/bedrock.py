"""AWS Bedrock provider adapter — stub.

STATUS: NOT IMPLEMENTED
-----------------------
This adapter is a documented stub.  It raises ``LLMProviderNotAvailable``
on every call so consumers fail loudly rather than silently producing
empty results.

To implement
------------
1. Add ``boto3>=1.34.0`` to ``[project.optional-dependencies] ai`` in
   ``pyproject.toml``.
2. Install: ``pip install boto3``.
3. Use the ``bedrock-runtime`` boto3 client with ``InvokeModel`` or
   ``Converse`` API to call models such as Anthropic Claude, Meta Llama,
   Mistral, etc.

Configuration variables (once implemented)
-------------------------------------------
    QA_LLM__PROVIDER=bedrock
    AWS_ACCESS_KEY_ID=...              # or QA_AWS__ACCESS_KEY_ID
    AWS_SECRET_ACCESS_KEY=...          # or QA_AWS__SECRET_ACCESS_KEY
    AWS_SESSION_TOKEN=...              # optional, for temporary credentials
    QA_AWS__REGION=us-east-1
    QA_LLM__MODEL=anthropic.claude-3-5-sonnet-20241022-v2:0
    QA_LLM__TEMPERATURE=0.2
    QA_LLM__MAX_TOKENS=4096

Structured output
-----------------
AWS Bedrock does not have a universal structured-output API.  The approach
depends on the underlying model family:
  - Anthropic Claude via Bedrock: use tool_use with a JSON schema tool.
  - Llama 3 via Bedrock: prompt-engineer a JSON-mode instruction.
"""

from __future__ import annotations

from llm.base import LLMProviderBase, LLMRequest, LLMResponse
from llm.exceptions import LLMProviderNotAvailable


class BedrockAdapter(LLMProviderBase):
    """AWS Bedrock adapter (not yet implemented).

    Raises ``LLMProviderNotAvailable`` on every call.
    """

    def _call(self, request: LLMRequest) -> LLMResponse:
        raise LLMProviderNotAvailable(
            "BedrockAdapter is not yet implemented. "
            "See src/llm/bedrock.py for implementation instructions.",
            details={"provider": "bedrock"},
        )

    async def _acall(self, request: LLMRequest) -> LLMResponse:
        raise LLMProviderNotAvailable(
            "BedrockAdapter is not yet implemented. "
            "See src/llm/bedrock.py for implementation instructions.",
            details={"provider": "bedrock"},
        )
