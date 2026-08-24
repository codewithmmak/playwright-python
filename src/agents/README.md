# QA Agents Subsystem

This package contains autonomous agents that assist across the QA lifecycle.

## Designed Agents:
1. **`requirement_ingestion.py`**: Parses PRD documents, OpenAPI specs, and user stories into structured requirement models.
2. **`test_planning.py`**: Formulates test matrices and coverage strategies.
3. **`test_generation.py`**: Synthesizes structured test case steps and assertions.
4. **`test_validation.py`**: Verifies coverage completeness and marker compliance.
5. **`code_synthesizer.py`**: Generates idiomatic Playwright Python test files.
6. **`failure_analysis.py`**: Triages failures from logs, DOM snapshots, and traces.
7. **`self_healing.py`**: Computes resilient replacement locators for broken UI selectors.

> **Note**: All agents interact strictly with the abstract `LLMProviderProtocol` from `src.llm`, never with vendor SDKs directly.
