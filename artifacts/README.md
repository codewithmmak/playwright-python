# Artifacts Directory

All test artifacts are written here.  The directory tree is created
automatically by `ArtifactPaths.ensure_dirs()` when pytest starts.

---

## Directory Layout

```
artifacts/
├── reports/
│   ├── junit.xml          JUnit XML — consumed by GitHub Actions / GitLab CI
│   ├── report.html        Self-contained pytest-html report (no CDN dependencies)
│   ├── coverage.xml       Cobertura XML coverage — CI coverage widgets
│   └── coverage_html/     HTML coverage report
│
├── screenshots/
│   └── <test_name>.png    Full-page PNG captured on UI test failure
│
├── traces/
│   └── <test_name>.zip    Playwright trace archive — open with trace viewer
│
├── videos/
│   └── *.webm             Test videos recorded when --record-video is passed
│
└── logs/
    └── test-run.log       Rotating log file (10 MB cap, 2 backups)
                           Contains DEBUG+ output from all framework loggers
```

---

## Opening Reports Locally

### HTML report
```bash
# Via dev CLI (recommended)
python scripts/dev.py report

# Or open directly
open artifacts/reports/report.html           # macOS
start artifacts/reports/report.html          # Windows
xdg-open artifacts/reports/report.html       # Linux
```

### Playwright trace viewer
```bash
# Requires Playwright to be installed
playwright show-trace artifacts/traces/<test_name>.zip
```

### Coverage HTML
```bash
open artifacts/reports/coverage_html/index.html     # macOS
start artifacts/reports/coverage_html/index.html    # Windows
```

---

## CLI Commands

| Command                             | What it runs                                        |
|-------------------------------------|-----------------------------------------------------|
| `python scripts/dev.py unit`        | Unit tests + coverage                               |
| `python scripts/dev.py smoke`       | Smoke suite (`@pytest.mark.smoke`)                  |
| `python scripts/dev.py smoke -n 4`  | Smoke suite with 4 parallel workers                 |
| `python scripts/dev.py regression`  | Full regression (`not @slow`), parallel + coverage  |
| `python scripts/dev.py local`       | All tests, single-process, verbose (local dev)      |
| `python scripts/dev.py local --headed` | All tests in headed browser mode                 |
| `python scripts/dev.py local --record-video` | All tests with video recording            |
| `python scripts/dev.py report`      | Open last HTML report in browser                    |
| `python scripts/dev.py check-all`   | format + lint + type-check + unit (CI gate)         |

### Pytest directly (equivalent commands)

```bash
# Unit tests
pytest -m "unit" -v --tb=short \
  --junitxml=artifacts/reports/junit.xml \
  --html=artifacts/reports/report.html --self-contained-html \
  --cov=src --cov-report=term-missing --cov-report=xml:artifacts/reports/coverage.xml

# Smoke suite
pytest -m "smoke" -v -n auto --tb=short \
  --junitxml=artifacts/reports/junit.xml \
  --html=artifacts/reports/report.html --self-contained-html

# Regression suite
pytest -m "not slow" -v -n auto --tb=short \
  --junitxml=artifacts/reports/junit.xml \
  --html=artifacts/reports/report.html --self-contained-html \
  --cov=src --cov-report=xml:artifacts/reports/coverage.xml

# Single test in headed mode
pytest tests/test_playwright_ui.py -v --headed --tb=long
```

---

## CI/CD Artifact Upload

### GitHub Actions

Each workflow job uploads its artifacts under a unique name so parallel
matrix jobs (Python 3.11 / 3.12) never overwrite each other.

| Job        | Artifact name (example)               | Uploaded when  |
|------------|---------------------------------------|----------------|
| unit       | `unit-reports-py3.11`                 | always         |
| unit       | `unit-logs-py3.11`                    | always         |
| smoke      | `smoke-reports-py3.11`                | always         |
| smoke      | `smoke-screenshots-py3.11`            | on failure     |
| smoke      | `smoke-traces-py3.11`                 | on failure     |
| smoke      | `smoke-logs-py3.11`                   | always         |
| regression | `regression-reports-py3.11`           | always         |
| regression | `regression-screenshots-py3.11`       | on failure     |
| regression | `regression-traces-py3.11`            | on failure     |
| regression | `regression-logs-py3.11`              | always         |

Reports are retained for 30 days; failure diagnostics (screenshots, traces)
for 14 days; logs for 7 days.

### GitLab CI

JUnit XML is declared under `artifacts:reports:junit` so GitLab renders
test results in the Merge Request widget and pipeline view without any
extra configuration.

Cobertura coverage XML is declared under
`artifacts:reports:coverage_report` for the native GitLab coverage diff
widget.

---

## Notes

- Screenshots and traces are only written on **test failure**.  Passed
  tests discard their trace to save disk space.
- Videos are only recorded when `--record-video` is passed explicitly.
  They are never recorded in CI by default.
- The log file rolls over at 10 MB and keeps two backups:
  `test-run.log`, `test-run.log.1`, `test-run.log.2`.
- In CI, `QA_RUN_ID` is set to `py<version>-<run_number>` so each matrix
  job writes to a unique log file (e.g. `test-run-py3.11-42.log`).
