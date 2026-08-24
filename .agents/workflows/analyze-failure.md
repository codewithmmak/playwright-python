# Workflow: Analyze Test Failures and Root Cause Triage

## Purpose
Investigate test failures by analyzing exception stack traces, logs, Playwright trace archives, and full-page screenshots to accurately classify the root cause and propose actionable fixes.

## Trigger
- Test failure reported in local development or CI/CD test runs.
- Nightly regression failure triage.
- Investigating flaky or intermittent test execution.

## Prerequisites
- Test failure output from pytest console or `artifacts/reports/junit.xml`.
- Captured failure artifacts:
  - Screenshot: `artifacts/screenshots/<test_name>.png`
  - Trace: `artifacts/traces/<test_name>.zip`
  - Logs: `artifacts/logs/qa_framework.log`

---

## Step-by-Step Procedure

### 1. Deterministic Failure Pre-Classification
Run `FailurePreClassifier` on the raw traceback before LLM invocation:
```python
from agents.failure_analyzer import FailurePreClassifier

traceback_text = """
playwright._impl._errors.TimeoutError: Page.click: Timeout 30000ms exceeded.
Call log:
  - waiting for locator("button.submit-btn-primary")
"""

pre_class = FailurePreClassifier.classify(
    traceback_text=traceback_text,
    error_message="Timeout 30000ms exceeded",
)
# Returns: PreClassification(category=FailureCategory.LOCATOR_TIMEOUT, confidence=0.95)
```

### 2. Trace & Evidence Inspection
If needed, inspect the Playwright trace archive via CLI:
```bash
playwright show-trace artifacts/traces/<test_name>.zip
```

### 3. Deep Root-Cause Analysis via Agent
Invoke `FailureAnalyzerAgent` to correlate logs, visual evidence, and code context:
```python
from pathlib import Path
from agents.failure_analyzer import AnalysisRequest, FailureAnalyzerAgent
from llm.factory import get_llm_provider

agent = FailureAnalyzerAgent(provider=get_llm_provider())

request = AnalysisRequest(
    test_name="tests/auth/test_login_ui.py::test_user_can_login",
    traceback=traceback_text,
    stdout_log=Path("artifacts/logs/qa_framework.log").read_text(),
    screenshot_path=Path("artifacts/screenshots/test_user_can_login.png"),
    test_code=Path("tests/auth/test_login_ui.py").read_text(),
)

analysis = agent.analyse(request)
```

### 4. Categorization & Action Plan
The analysis categorizes the issue into one of:
- **`LOCATOR_CHANGED`**: Element selector changed in application DOM $\rightarrow$ Route to `heal-test.md`.
- **`BACKEND_DEFECT`**: 5xx HTTP error or database constraint failure $\rightarrow$ File bug ticket.
- **`TIMING_ISSUE`**: Network latency or race condition $\rightarrow$ Adjust auto-waiting or assertions.
- **`REGRESSION`**: Business logic change detected $\rightarrow$ Escalate to engineering/product.
- **`TEST_DATA_ISSUE`**: Expired credentials or stale database records $\rightarrow$ Refresh fixtures.

---

## Validation & Output Artifacts

| Artifact | Location | Description |
| :--- | :--- | :--- |
| **Failure Analysis Report** | `artifacts/reports/triage_<test_name>.md` | Markdown summary with root cause, confidence, and recommended fix |
| **Playwright Trace Archive**| `artifacts/traces/<test_name>.zip` | DOM snapshots, network logs, and action timeline |
