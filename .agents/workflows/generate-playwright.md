# Workflow: Generate Playwright UI Test Code

## Purpose
Synthesize production-grade, typed, and maintainable Playwright pytest test modules and Page Object Models (POM) from structured test case specifications.

## Trigger
- Implementing automated UI tests for validated test cases.
- Generating new Page Object Models or extending existing page components.
- Converting manual test steps into executable Playwright automation scripts.

## Prerequisites
- Structured `TestCase` object or JSON specification (from `generate-test-cases.md`).
- Target application DOM or URL inspected.
- Framework UI client libraries (`src/framework/clients/ui/`) available.

---

## Step-by-Step Procedure

### 1. Framework & Page Object Inspection
Scan existing Page Objects to maximize component reuse:
```python
from agents.playwright_generator import FrameworkInspector

inspector = FrameworkInspector(pages_dir="tests/pages")
available_poms = inspector.scan_page_objects()
# Example output: {'TodoPage': 'tests/pages/todo_page.py', ...}
```

### 2. Invoke Playwright Code Generator Agent
Execute `PlaywrightCodeGeneratorAgent` with contextual page objects:
```python
from agents.playwright_generator import (
    CodeGenerationRequest,
    PlaywrightCodeGeneratorAgent,
)
from llm.factory import get_llm_provider
from models.domain import TestCase

# Load target test case
test_case = TestCase.model_validate_json(
    Path("artifacts/test_cases/auth/TC-001.json").read_text()
)

agent = PlaywrightCodeGeneratorAgent(provider=get_llm_provider())

request = CodeGenerationRequest(
    test_case=test_case,
    target_file="tests/auth/test_login_ui.py",
    existing_poms=available_poms,
    prefer_role_locators=True,
    dry_run=False,
)

result = agent.generate(request)
```

### 3. Code Validation Rules & Guardrails
The agent applies `CodeValidator` to ensure:
- Modern Python 3.11+ type hints on all functions and fixtures.
- Pytest marker decoration (`@pytest.mark.ui`, `@pytest.mark.smoke`, `@pytest.mark.generated`).
- Standard fixture usage (`ui_page`, `browser_context`) instead of raw driver instantiations.
- User-facing accessibility locators (`get_by_role`, `get_by_label`, `get_by_placeholder`) instead of brittle XPath or CSS selectors.

### 4. Collection Dry-Run Verification
Execute a collection dry-run to verify import validity and fixture syntax:
```bash
pytest --collect-only tests/auth/test_login_ui.py
```

### 5. Execute & Visual Verification
Run the generated test in headed mode for visual confirmation:
```bash
pytest tests/auth/test_login_ui.py --headed
```

---

## Validation & Output Artifacts

| Artifact | Location | Description |
| :--- | :--- | :--- |
| **Synthesized Test Module** | `tests/<domain>/test_<feature>.py` | Validated, runnable Playwright pytest script |
| **Page Object Model** | `tests/pages/<page_name>.py` | Encapsulated POM class inheriting from `BasePage` |
