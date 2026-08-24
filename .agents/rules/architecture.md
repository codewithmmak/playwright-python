# Workspace Rule: Architecture and Design Conventions

## 1. Clean Layered Architecture

The framework is structured into distinct architectural layers with strict directional dependencies:

```text
[ Tests Layer (tests/) ]
        │ (injects fixtures)
        ▼
[ Client / Adapter Layer (src/framework/clients/) ]
  ├── ui/   (Playwright browser, page, and interaction management)
  ├── api/  (HTTPX / REST API client, auth, and schema validation)
  └── db/   (SQLAlchemy session, connection pool, and queries)
        │ (uses)
        ▼
[ Core & Domain Models Layer (src/framework/core/, src/models/) ]
  ├── core/   (Config, Logging, Exceptions, Reporting, Secrets)
  └── models/ (Pydantic schemas, DTOs, Enums)
        ▲
        │ (optional integration)
[ Pluggable AI Layer (src/agents/, src/llm/) ]
```

### Layer Boundaries and Constraints:
- **`core/`**: Infrastructure foundations (Settings, Logging, Exceptions, Reporting, Secrets). Must NOT depend on `clients/`, `agents/`, or `tests/`.
- **`models/`**: Pure Pydantic data structures representing DTOs, API payloads, and test fixtures. Must have zero external I/O dependencies.
- **`clients/`**: Protocol wrappers (Playwright, HTTPX, SQLAlchemy). Encapsulates protocol mechanics, retries, and lower-level error translation into framework-specific exceptions.
- **`tests/`**: Test modules contain business logic and verification assertions. Tests must interact with system targets exclusively via client fixtures, never instantiating raw drivers directly.
- **`agents/` & `llm/`**: Pluggable autonomous QA agents and LLM adapters. Must be completely decoupled from the core test execution engine.

---

## 2. Separation of Concerns & SOLID Principles

- **Single Responsibility Principle (SRP)**:
  - Each module, fixture, and client wrapper has one clear responsibility.
  - Page objects manage UI component interactions; API clients manage HTTP communication; DB clients manage queries and connection pooling.
- **Open/Closed Principle (OCP)**:
  - Extend client capabilities by adding composable helper functions or handlers without mutating core connection logic.
- **Liskov Substitution Principle (LSP)**:
  - Any LLM provider adapter or custom client driver must strictly satisfy its protocol contract (`typing.Protocol` or `abc.ABC`).
- **Interface Segregation Principle (ISP)**:
  - Keep client interfaces focused. Tests that only require API interactions must not depend on or initialize browser processes.
- **Dependency Inversion Principle (DIP)**:
  - Tests rely on high-level pytest fixtures rather than direct instantiation of concrete driver classes.

---

## 3. Composition Over Inheritance

- **Strict Prohibition of Deep `BaseTestCase` Hierarchies**:
  - **DO NOT** create `BaseTest`, `BaseUITest`, or `BaseAPITest` classes with inherited state.
  - Test suites must be standard Python functions (`def test_*`) or clean grouping classes without inheritance (`class Test*:`).
- **Fixture-Based Injection**:
  - Compose functionality using pytest fixtures declared in `conftest.py` (e.g., `api_client`, `ui_page`, `db_client`, `test_user`).
  - Fixtures handle setup, dependency injection, and automatic teardown using `yield`.

---

## 4. Reusability and Anti-Bloat Guidelines

- **Reuse Before Creating**:
  - Inspect existing modules in `src/framework/core/` and `src/framework/clients/` before introducing a new utility or helper.
- **Zero Frontend / Zero Web UI**:
  - Do NOT build web dashboards, frontend applications, or local reporting web servers.
  - All test reporting must be purely file-based (JUnit XML, pytest-html, Playwright traces, structured JSON logs).
- **No Unnecessary Microservices**:
  - The framework is a lightweight, headless library and test runner executed via CLI or CI/CD pipelines. Do not add background service daemons.
- **Avoid Over-Engineering**:
  - Write concise, idiomatic Python code. Do not implement complex enterprise patterns (e.g., CQRS, Event Buses) where standard functions and Pydantic models suffice.
