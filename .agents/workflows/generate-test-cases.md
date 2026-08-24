# Workflow: Generate Structured Test Cases from Requirements

## Purpose
Convert software requirements, user stories, or acceptance criteria into comprehensive, structured, and validated test cases spanning positive, negative, boundary, security, and integration scenarios.

## Trigger
- New feature specification or acceptance criteria provided.
- Ingestion of a User Story or PRD into the test suite.
- Expanding coverage matrices for existing modules.

## Prerequisites
- Functional requirement or user story description with acceptance criteria.
- Configured LLM provider (e.g. Gemini, OpenAI, or Anthropic) or mocked provider for offline synthesis.

---

## Step-by-Step Procedure

### 1. Structure the Requirement Model
Prepare the requirement data using the framework's Pydantic domain models:
```python
from models.domain import Requirement

requirement = Requirement(
    id="REQ-AUTH-001",
    title="User Authentication and Session Management",
    description="Users must be able to log in with valid credentials, receive a JWT token, and handle invalid credentials with meaningful error messages.",
    acceptance_criteria=[
        "Valid email and password returns 200 OK and JWT access token.",
        "Invalid password returns 401 Unauthorized with 'Invalid credentials' message.",
        "Missing required fields returns 422 Unprocessable Entity.",
        "Account is locked after 5 consecutive failed attempts.",
    ],
    domain="auth",
    tags=["security", "authentication", "api", "ui"],
)
```

### 2. Invoke the Test Generation Agent
Run the autonomous `TestGenerationAgent` to synthesize test scenarios:
```python
from agents.test_generation import GenerationRequest, TestGenerationAgent
from llm.factory import get_llm_provider

provider = get_llm_provider()
agent = TestGenerationAgent(provider=provider)

request = GenerationRequest(
    requirement=requirement,
    scenarios=["positive", "negative", "boundary", "validation", "security"],
    target_layers=["api", "ui"],
    max_scenarios_per_type=3,
)

result = agent.generate(request)
```

### 3. Deterministic Validation & Guardrails
The agent automatically applies `TestCaseValidator` to verify:
- Complete step-by-step actions and expected outcomes.
- Well-defined setup/teardown preconditions.
- Valid pytest marker tagging (`@pytest.mark.smoke`, `@pytest.mark.critical`, etc.).
- Strict adherence to Pydantic schema validation.

### 4. Persist Test Specifications
Save the generated test cases to version-controlled artifacts:
```python
from pathlib import Path
from agents.test_generation import save_as_json, save_as_markdown

output_dir = Path("artifacts/test_cases/auth")
output_dir.mkdir(parents=True, exist_ok=True)

save_as_json(result, output_dir / "REQ-AUTH-001.json")
save_as_markdown(result, output_dir / "REQ-AUTH-001.md")
```

---

## Validation & Output Artifacts

| Artifact | Location | Description |
| :--- | :--- | :--- |
| **Test Cases (JSON)** | `artifacts/test_cases/<domain>/<req_id>.json` | Machine-readable DTO for downstream code generators |
| **Test Cases (Markdown)** | `artifacts/test_cases/<domain>/<req_id>.md` | Human-readable test specification and coverage table |
