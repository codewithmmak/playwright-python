# Workflow: Heal Broken Playwright Tests

## Purpose
Safely and deterministically repair broken UI locators and selectors caused by frontend application updates, ensuring test stability without compromising business logic or verification assertions.

## Trigger
- UI test failure attributed to `LOCATOR_CHANGED` or `LOCATOR_TIMEOUT`.
- Frontend refactoring causing changed DOM attributes, classes, or IDs.
- Flaky locator mitigation.

## Prerequisites
- Failing test file (`tests/.../test_*.py`) or Page Object (`tests/pages/*.py`).
- Trace/DOM snapshot or live page URL of the updated frontend.
- `PlaywrightHealerAgent` and `SafetyValidator` modules.

---

## Step-by-Step Procedure

### 1. Extract Failed Selector & Context
Identify the exact broken selector from the failure trace:
```text
Target File: tests/pages/todo_page.py
Broken Selector: page.locator(".todo-list li .destroy")
Error: Locator not found within 30000ms
```

### 2. Capture Updated DOM / Accessibility Tree
Inspect the updated element in the DOM:
```html
<!-- New DOM Structure -->
<button class="delete-item-btn" aria-label="Delete todo item">✕</button>
```

### 3. Invoke Playwright Healer Agent
Run `PlaywrightHealerAgent` to compute a resilient, accessibility-first replacement selector:
```python
from pathlib import Path
from agents.playwright_healer import HealRequest, PlaywrightHealerAgent
from llm.factory import get_llm_provider

agent = PlaywrightHealerAgent(provider=get_llm_provider())

request = HealRequest(
    file_path="tests/pages/todo_page.py",
    failed_line='self.delete_btn = page.locator(".todo-list li .destroy")',
    dom_snippet='<button class="delete-item-btn" aria-label="Delete todo item">✕</button>',
    error_message="Locator not found",
    prefer_role_locators=True,
)

result = agent.heal(request)
```

### 4. Enforce Safety Guardrails
The healing pipeline triggers `SafetyValidator` to enforce strict boundaries:
- **Zero Assertion Mutation**: The healer is forbidden from altering `assert`, `expect()`, or verification checks.
- **Zero Step Deletion**: Preconditions, navigation steps, and user actions cannot be removed.
- **AST Integrity**: Modified code must parse cleanly with `ast.parse()`.

### 5. Verification Test Run
Execute the target test to confirm the healed locator passes:
```bash
pytest tests/test_playwright_ui.py -k "test_todo_mvc" -v
```

### 6. Log Healed Changes
Review and document the patch:
```python
print(f"Old selector: {result.old_code}")
print(f"New selector: {result.new_code}")
print(f"Confidence:   {result.confidence:.2f}")
```

---

## Validation & Output Artifacts

| Artifact | Location | Description |
| :--- | :--- | :--- |
| **Healed Source File** | `tests/<domain>/...` or `tests/pages/...` | Updated test or POM file with resilient selector |
| **Healing Log** | `artifacts/reports/healing_<timestamp>.json` | Record of changed locators, diff, and safety checks |
