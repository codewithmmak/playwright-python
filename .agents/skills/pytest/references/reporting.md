# Pytest Execution, Parallelism & Reporting

## Distributed Testing with `pytest-xdist`

Run tests concurrently across CPU cores using the `-n` flag:

```bash
# Auto-detect available CPU cores
pytest -n auto

# Specify exact worker count
pytest -n 4 -m "regression and not slow"
```

> **Isolation Rule**: Tests must never share global mutable state or fixed database IDs to prevent race conditions during parallel execution.

---

## Retrying Flaky Tests (`pytest-rerunfailures`)

To handle transient network or infrastructure blips in CI:

```bash
pytest --reruns 2 --reruns-delay 1 -m "ui"
```

---

## Artifact & Report Destinations

All reporting artifacts are written to structured paths configured in `src/framework/core/reporting.py`:

```text
artifacts/
├── logs/
│   └── qa_framework.log         # Rotating debug & execution log
├── reports/
│   ├── junit.xml                # Standardized JUnit test report for CI
│   ├── report.html              # Self-contained pytest HTML report
│   ├── coverage.xml             # Code coverage report in Cobertura XML format
│   └── coverage_html/           # HTML coverage browser
├── screenshots/
│   └── <test_name>.png          # Full-page screenshots on UI test failures
└── traces/
    └── <test_name>.zip          # Playwright trace archives on UI test failures
```
