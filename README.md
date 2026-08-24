# Playwright Python QA Automation & Multi-Agent Framework

A modular, production-grade QA test automation and AI agent orchestration framework built with **Python 3.11+**, **Playwright**, **pytest**, **HTTPX**, **SQLAlchemy**, and **Pydantic v2**.

---

## Architecture Overview

```
playwright-python/
├── .agents/                    # Agent rules, workflows, and skills
│   ├── rules/                  # Workspace engineering & security standards
│   ├── workflows/              # Reusable agent runbooks (plan, generate, heal)
│   └── skills/                 # Deep skill guides (Playwright, pytest, API, DB)
├── config/                     # Environment configuration (local, staging, prod)
├── scripts/                    # Developer CLI & CI validation tools
├── src/                        # Framework source code
│   ├── framework/
│   │   ├── core/               # Config, secrets, logging, exceptions, reporting
│   │   └── clients/
│   │       ├── ui/             # Playwright sync POM, action wrappers, browser manager
│   │       ├── api/            # HTTPX client, auth strategies, schema assertions
│   │       └── db/             # SQLAlchemy multi-engine client, transaction isolation
│   ├── llm/                    # Provider abstraction (Gemini, retries, schemas)
│   ├── models/                 # Strongly typed Pydantic domain models & DTOs
│   ├── agents/                 # Specialized test generation & healing agents
│   └── orchestration/          # Multi-stage QASupervisor pipeline
└── tests/                      # Unit, API, Database, and UI test suites
```

---

## Key Features

### 1. Web UI Automation (Playwright)
- **Synchronous Page Object Model (POM)**: Resilient `BasePage` and `BaseComponent` abstractions.
- **Auto-Waiting Action Client**: `UIElementActions` with retry mechanisms, state assertions, and text extraction.
- **Automated Diagnostics**: Session-scoped browser sharing, isolated contexts, full-page screenshots, video recordings, and Playwright trace bundles on test failure.

### 2. API Testing (HTTPX)
- **Connection-Pooled Client**: Synchronous `APIClient` wrapping `httpx.Client` with timeout translation.
- **Transient Error Resilience**: Exponential backoff retries via `tenacity` for HTTP 429/503 responses.
- **Strict Schema Validation**: Native Pydantic model serialization and response validation (`assert_schema_validates`).
- **Pluggable Authentication**: `BearerAuth` and `APIKeyAuth` strategies.

### 3. Database Testing (SQLAlchemy)
- **Multi-Engine Client**: Seamless support for SQLite, PostgreSQL, Oracle, DB2, and Amazon Redshift.
- **Atomic Transaction Isolation**: `DatabaseClient.transaction()` context manager with rollback-on-error guarantees.
- **Zero-Dependency SQLite Mode**: In-memory SQLite (`:memory:`) support with `StaticPool` for fast local testing.
- **Model Mapping**: Automatic mapping of query results to Pydantic domain models (`assert_db_models`).

### 4. AI-Driven QA & Multi-Agent Orchestration
- **`QASupervisor` Pipeline**: 7-stage automated quality pipeline:
  1. `PLAN`: Extracts test scenarios from free-form requirements.
  2. `GENERATE`: Generates structured, traceable `TestCase` domain objects.
  3. `VALIDATE`: Deterministic AST and rule validation (no hallucinations).
  4. `CODE_GEN`: Synthesizes runnable Playwright pytest test scripts with existing POM reuse.
  5. `EXECUTE`: Executes tests in isolated subprocess environments.
  6. `ANALYZE`: Root cause triage and failure classification.
  7. `HEAL`: Safe test self-healing with unified diff validation in temporary workspaces.
- **Provider Agnostic LLM Layer**: `LLMProviderProtocol` supporting Google Gemini (`gemini-2.0-flash`), exponential backoff retry loops, token usage tracking, and structured JSON outputs.

### 5. Enterprise Security & Configuration
- **Hierarchical Settings**: `pydantic-settings` hierarchy (CLI kwargs > Environment variables `QA_*` > `.env` > YAML > Defaults).
- **Zero Hardcoded Secrets**: Strict `SecretStr` typing across all credentials and connection strings.
- **Automatic Secret Masking**: `SecretMaskingFormatter` redacts Bearer tokens, JWTs, JSON secret keys, and database passwords from stdout and rotating file logs.

---

## Getting Started

### Prerequisites
- **Python 3.11+**
- **pip** and **virtualenv**

### Installation

1. **Clone the repository and set up a virtual environment:**
   ```bash
   python -m venv .venv
   # Windows:
   .venv\Scripts\activate
   # Linux/macOS:
   source .venv/bin/activate
   ```

2. **Install package and dependencies:**
   ```bash
   pip install --upgrade pip
   pip install -e ".[dev,test,ui,ai]"
   ```

3. **Install Playwright browser binaries:**
   ```bash
   playwright install chromium
   ```

4. **Set up Environment Variables:**
   Copy `.env.example` to `.env` and provide your API keys:
   ```bash
   cp .env.example .env
   ```

---

## Running Tests & Developer CLI

The framework includes a centralized developer script (`scripts/dev.py`):

| Task | Command | Description |
| :--- | :--- | :--- |
| **All Unit Tests** | `python scripts/dev.py unit` | Run fast unit test suite with coverage report |
| **Smoke Tests** | `python scripts/dev.py smoke` | Run high-priority smoke tests in parallel via `pytest-xdist` |
| **Regression Suite**| `python scripts/dev.py regression` | Run full regression suite |
| **CI/CD Validation**| `python scripts/dev.py validate-ci` | Statically validate GitHub Actions and GitLab CI files |
| **Lint & Style** | `python scripts/dev.py lint` | Check linting with Ruff |
| **Type Check** | `python scripts/dev.py type-check` | Static type analysis with Mypy |
| **Full Quality Gate**| `python scripts/dev.py check-all` | Run format, lint, type check, unit, and smoke tests |

### Direct Pytest Invocations

```bash
# Run tests by marker
pytest -m "smoke"
pytest -m "api"
pytest -m "db"
pytest -m "ui"

# Run in parallel across all CPU cores
pytest -n auto

# Run Playwright UI tests in headed mode
pytest -m "ui" --headed

# Record video during UI test runs
pytest -m "ui" --record-video
```

---

## Agent Framework & Workflows (`.agents/`)

The repository integrates an extensible agent workflow structure:

- **Rules (`.agents/rules/`)**: Enforces architecture (`architecture.md`), Python standards (`python.md`), test conventions (`testing.md`), secrets security (`security.md`), and agent development guardrails (`agent-development.md`).
- **Workflows (`.agents/workflows/`)**: Runbooks for project validation (`validate-project.md`), test case generation (`generate-test-cases.md`), Playwright code synthesis (`generate-playwright.md`), failure analysis (`analyze-failure.md`), and test healing (`heal-test.md`).
- **Skills (`.agents/skills/`)**: Deep domain skill packages for `playwright`, `pytest`, `api-testing`, and `database-testing`.

---

## Test Artifacts & Diagnostics

Every test execution automatically generates structured diagnostic artifacts under `artifacts/`:

- **HTML Reports**: `artifacts/reports/report.html` (interactive pytest-html report)
- **JUnit XML**: `artifacts/reports/junit.xml` (CI pipeline test integration)
- **Coverage Reports**: `artifacts/reports/coverage.xml` (code coverage metrics)
- **Failure Screenshots**: `artifacts/screenshots/*.png`
- **Playwright Traces**: `artifacts/traces/*.zip` (inspectable via `playwright show-trace <path>`)
- **Execution Logs**: `artifacts/logs/framework.log` (secret-masked rotating log file)

---

## CI/CD Pipeline

The framework is configured for dual CI platforms:
- **GitHub Actions**: `.github/workflows/main.yml` & `pr.yml` (multi-job matrix on Python 3.11 and 3.12).
- **GitLab CI**: `.gitlab-ci.yml` & `.gitlab/ci/jobs.yml` (multi-stage pipelines with JUnit and coverage artifact reporting).
