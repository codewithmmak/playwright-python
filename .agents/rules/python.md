# Workspace Rule: Python Standards, Code Quality, and Typing

## 1. Python Version & Modern Standards

- **Target Runtime**: Python 3.11+.
- **Built-in Generics**: Use standard collection generics directly:
  - Use `list[str]`, `dict[str, Any]`, `tuple[int, ...]`, `set[str]` instead of typing equivalents (`List`, `Dict`, etc.).
  - Use union syntax `X | None` or `X | Y` instead of `Optional[X]` or `Union[X, Y]`.
  - Use `typing.Self` for method chaining in page objects, builders, and fluent interfaces.

---

## 2. Type Hinting Requirements

- **100% Type Coverage**: All function, method, and fixture signatures across `src/` and `tests/` must declare parameter types and return types.
  ```python
  # Correct
  def get_user(user_id: str, timeout: float = 10.0) -> UserDTO:
      ...

  # Prohibited (missing type hints)
  def get_user(user_id, timeout=10.0):
      ...
  ```
- **Structural Interfaces**: Use `typing.Protocol` with `@runtime_checkable` or `abc.ABC` for defining interfaces and pluggable abstractions.

---

## 3. Pydantic v2 Standards

- **Domain Models & DTOs**: Inherit from `pydantic.BaseModel`.
  - Configure immutability and strict schema validation:
    ```python
    model_config = ConfigDict(frozen=True, extra="forbid")
    ```
  - Use `pydantic.Field` for documentation, default factories, and validation constraints.
- **Settings**: Inherit from `pydantic_settings.BaseSettings` for environment configurations.

---

## 4. Linting and Formatting (Ruff)

- **Single Source of Truth**: All linting and formatting rules are configured in `pyproject.toml`.
- **Ruff Formatter**: Strict 100-character line length, double quotes, space indentation.
- **Ruff Linter**: Active rule sets:
  - `E`, `W` (pycodestyle errors and warnings)
  - `F` (Pyflakes)
  - `I` (isort import sorting)
  - `B` (flake8-bugbear)
  - `UP` (pyupgrade)
  - `RUF` (Ruff-specific rules)
- **Local Verification**:
  ```bash
  python scripts/dev.py format --check
  python scripts/dev.py lint
  python scripts/dev.py type-check
  ```

---

## 5. Exception Hierarchy & Error Handling

- **Root Exception**: All framework and client exceptions must inherit from `FrameworkError` (`src/framework/core/exceptions.py`).
- **Hierarchy Structure**:
  ```text
  FrameworkError
  ├── ConfigurationError
  ├── ClientError
  │   ├── UIClientError
  │   │   ├── ElementNotFoundError
  │   │   └── NavigationTimeoutError
  │   ├── APIClientError
  │   │   ├── SchemaValidationError
  │   │   └── HTTPStatusError
  │   └── DatabaseError
  │       ├── QueryExecutionError
  │       └── ConnectionPoolError
  └── AIProviderError
  ```
- **Contextual Wrapping**: Always catch low-level driver exceptions (Playwright `TimeoutError`, HTTPX `HTTPStatusError`, SQLAlchemy `SQLAlchemyError`) and wrap them in framework-specific exceptions with contextual messages.
- **No Bare Except**: Never use bare `except:` or catch `Exception` without structured logging or re-raising.
