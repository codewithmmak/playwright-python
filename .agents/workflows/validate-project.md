# Workflow: Validate Project Quality & CI Gate

## Purpose
Execute a comprehensive, zero-tolerance quality audit across the entire codebase. This workflow ensures that all code complies with formatting rules, linting standards, strict type checking, unit test coverage thresholds, and CI/CD workflow definitions.

## Trigger
- Before submitting a pull request or committing changes.
- After creating or refactoring framework modules, page objects, or client drivers.
- In CI/CD build pipelines as the primary gating job.

## Prerequisites
- Active Python virtual environment with dev dependencies installed:
  ```bash
  pip install -e ".[dev,ai]"
  ```

---

## Step-by-Step Procedure

### 1. Code Formatting Check (Ruff)
Verify that all Python files adhere to formatting standards (100 char limit, double quotes, clean imports):
```bash
python scripts/dev.py format --check
```
*To auto-format violations, run:* `python scripts/dev.py format`

### 2. Linting & Static Analysis (Ruff)
Check for code style, unused variables, improper imports, and common bug patterns:
```bash
python scripts/dev.py lint
```
*To automatically fix safe lint issues, run:* `python scripts/dev.py lint --fix`

### 3. Strict Type Checking (Mypy)
Validate 100% type coverage across `src/` and `tests/`:
```bash
python scripts/dev.py type-check
```

### 4. Unit Test Suite & Coverage Thresholds
Run isolated unit tests with coverage reporting:
```bash
python scripts/dev.py unit
```
*Verification criteria:*
- All unit tests pass with zero errors.
- Coverage reaches the minimum threshold ($\ge 70\%$) configured in `pyproject.toml`.
- Coverage reports generated at `artifacts/reports/coverage.xml` and `artifacts/reports/coverage_html/`.

### 5. CI/CD Workflow Validation
Validate GitHub Actions (`.github/workflows/*.yml`) and GitLab CI (`.gitlab-ci.yml`) configurations:
```bash
python scripts/dev.py validate-ci
```

### 6. Consolidated One-Command Pre-Commit Gate
Alternatively, execute all quality checks in sequence:
```bash
python scripts/dev.py check-all
```

---

## Validation & Output Artifacts

| Artifact | Location | Purpose |
| :--- | :--- | :--- |
| **Coverage XML** | `artifacts/reports/coverage.xml` | CI test coverage tracking |
| **Coverage HTML** | `artifacts/reports/coverage_html/index.html` | Visual drill-down of line/branch coverage |
| **JUnit XML** | `artifacts/reports/junit.xml` | CI test result aggregation |
| **HTML Test Report** | `artifacts/reports/report.html` | Detailed test execution summary |
