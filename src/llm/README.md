# Multi-Provider LLM Gateway

This package provides the provider-agnostic LLM interface for the framework.

## Key Modules:
- **`protocol.py`**: `LLMProviderProtocol`, `LLMRequest`, `LLMResponse`.
- **`factory.py`**: Provider instantiation factory (`LLMProviderFactory`).
- **`providers/`**:
  - `gemini.py`: Google Gemini Adapter
  - `openai_adapter.py`: OpenAI Adapter
  - `azure_openai.py`: Azure OpenAI Adapter
  - `bedrock.py`: AWS Bedrock Adapter
  - `nvidia.py`: NVIDIA NIM Adapter
  - `ollama.py`: Ollama Local Adapter
