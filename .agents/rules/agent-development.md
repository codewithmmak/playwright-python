# Workspace Rule: Agent Development, AI Isolation, and Guardrails

## 1. Zero AI Dependency in Core Engine

- **Standalone Execution**: The core QA framework (UI, API, DB clients, runner, fixtures, and file-based reporting) must function completely without any LLM provider packages installed or API keys present.
- **Optional Dependencies**: All generative AI packages (`google-genai`, `openai`, `anthropic`, `boto3`) belong exclusively under the `[project.optional-dependencies] ai` extra in `pyproject.toml`.
- **Decoupled Imports**: Core framework files must never import from `agents/` or `llm/` at module level.

---

## 2. Provider-Agnostic LLM Protocol

- **Protocol Contract**: All AI agents must interact exclusively with `LLMProviderProtocol` (`src/framework/ai/protocol.py` / `src/llm/protocol.py`):
  ```python
  from typing import Protocol, runtime_checkable
  from pydantic import BaseModel


  class LLMMessage(BaseModel):
      role: str  # "system", "user", "assistant"
      content: str


  class LLMResponse(BaseModel):
      content: str
      raw_usage: dict[str, int] | None = None


  @runtime_checkable
  class LLMProviderProtocol(Protocol):
      def generate(self, messages: list[LLMMessage], **kwargs: object) -> LLMResponse:
          ...

      async def agenerate(
          self, messages: list[LLMMessage], **kwargs: object
      ) -> LLMResponse:
          ...
  ```
- **Centralized Factory**: Agents must be instantiated with a provider supplied by a factory reading configuration, avoiding hardcoded vendor bindings.

---

## 3. Deterministic Pre/Post Validation & Guardrails

Agents must employ deterministic validators before and after LLM invocations to eliminate hallucinations:

- **Pre-Classification**: Run rule-based regex and stack trace parsers (`FailurePreClassifier`) before calling an LLM for triage.
- **Post-Generation Validation**:
  - `TestCaseValidator`: Verifies step order, precondition clarity, tag consistency, and schema validity.
  - `CodeValidator`: Enforces imports, marker annotations, fixture usage, and AST structure.
  - `SafetyValidator`: Guarantees that self-healing operations only update selectors/locators and never mutate test assertions or delete verification logic.
- **Collection Dry-Runs**: Generated or healed test files must pass `pytest --collect-only` before being saved to the workspace.
