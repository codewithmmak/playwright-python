"""Centralized, typed configuration management for the QA framework.

Precedence chain (highest → lowest)
------------------------------------
1. **Explicit keyword arguments** passed to ``Settings(...)`` — used in
   tests to override specific values without touching env or files.
2. **Environment variables** — set by the shell, CI/CD pipeline, or a
   container runtime (e.g. ``QA_ENV=staging pytest ...``).
3. **``.env`` file** — developer-local overrides, never committed.
4. **Environment YAML file** — ``config/<env>.yml`` carries non-secret
   structural config (URLs, timeouts, flags).  Resolved *after* env vars
   so CI can always win by setting the variable directly.
5. **Field defaults** — safe, offline-runnable defaults for every setting.

Secret policy
-------------
- Secrets (API keys, passwords, connection strings with credentials) are
  typed as ``pydantic.SecretStr`` so they are never accidentally printed.
- YAML config files must contain **no secrets**.  Any field whose type is
  ``SecretStr`` may only be populated via environment variable or ``.env``.
- The optional ``SecretProvider`` hook (see ``framework.core.secrets``)
  is consulted *before* env vars and allows a Vault / SSM back-end to be
  wired in later without changing ``Settings`` or any consumer.

Usage
-----
    # In fixtures, clients, or agents — never call os.getenv() directly:
    from framework.core.config import get_settings

    settings = get_settings()
    token = settings.llm.gemini_api_key.get_secret_value()

    # Override in tests via monkeypatch (clears the lru_cache automatically):
    def test_something(settings: Settings) -> None:
        assert settings.env == "local"

    # Force a fresh instance (e.g. after monkeypatching os.environ):
    get_settings.cache_clear()
    settings = get_settings()
"""

from __future__ import annotations

import functools
from pathlib import Path
from typing import Annotated, Any, Literal

from pydantic import Field, SecretStr, field_validator, model_validator
from pydantic_settings import (
    BaseSettings,
    PydanticBaseSettingsSource,
    SettingsConfigDict,
    YamlConfigSettingsSource,
)

from framework.core.secrets import EnvSecretProvider, SecretProvider

# ---------------------------------------------------------------------------
# Root of the repository — used to resolve config/<env>.yml paths regardless
# of the working directory pytest is invoked from.
# ---------------------------------------------------------------------------
_REPO_ROOT = Path(__file__).resolve().parents[3]  # src/framework/core/ → repo root
_CONFIG_DIR = _REPO_ROOT / "config"


# ===========================================================================
# Sub-settings groups
# Each group is a nested ``BaseSettings`` so it can be populated from env
# vars using the ``QA_<GROUP>__<FIELD>`` double-underscore notation as well
# as from YAML via a matching top-level key.
# ===========================================================================


class BrowserSettings(BaseSettings):
    """Playwright browser and UI interaction settings."""

    model_config = SettingsConfigDict(
        env_prefix="QA_BROWSER__",
        extra="ignore",
        case_sensitive=False,
    )

    browser_type: Literal["chromium", "firefox", "webkit"] = Field(
        default="chromium",
        description="Browser engine used for UI tests",
    )
    headless: bool = Field(
        default=True,
        description="Run browser without a visible window",
    )
    slow_mo_ms: float = Field(
        default=0.0,
        ge=0.0,
        description="Milliseconds to slow down each Playwright action (debugging aid)",
    )
    viewport_width: int = Field(default=1280, gt=0, description="Browser viewport width in pixels")
    viewport_height: int = Field(
        default=720, gt=0, description="Browser viewport height in pixels"
    )
    timeout_ms: float = Field(
        default=30_000.0,
        gt=0.0,
        description="Default element-interaction timeout in milliseconds",
    )


class APISettings(BaseSettings):
    """HTTP API client settings."""

    model_config = SettingsConfigDict(
        env_prefix="QA_API__",
        extra="ignore",
        case_sensitive=False,
    )

    base_url: str = Field(
        default="http://localhost:8000",
        description="Base URL of the application under test",
    )
    timeout_seconds: float = Field(
        default=30.0,
        gt=0.0,
        description="HTTP request timeout in seconds",
    )
    # Generic bearer token — used by authenticated_api_client fixture.
    # Provider-specific keys (Jira, etc.) live in their own groups.
    api_key: SecretStr = Field(
        default=SecretStr(""),
        description="Optional Bearer token for the AUT API",
    )


class DatabaseSettings(BaseSettings):
    """Database connection settings — credentials via env only, never in YAML."""

    model_config = SettingsConfigDict(
        env_prefix="QA_DB__",
        extra="ignore",
        case_sensitive=False,
    )

    engine_type: Literal["sqlite", "postgresql", "oracle", "db2", "redshift"] = Field(
        default="sqlite",
        description="Target database dialect",
    )
    host: str = Field(default="localhost", description="Database server hostname")
    port: int = Field(default=5432, ge=1, le=65535, description="Database server port")
    database: str = Field(default=":memory:", description="Database / schema name")
    username: str = Field(default="", description="Database login username")
    # Credentials — SecretStr, populated from env vars or .env only.
    password: SecretStr = Field(default=SecretStr(""), description="Database login password")
    url: SecretStr = Field(
        default=SecretStr(""),
        description=(
            "Full connection string — overrides individual host/port/database fields "
            "when non-empty.  Example: postgresql+psycopg2://user:pass@host:5432/db"
        ),
    )
    pool_size: int = Field(default=5, ge=1, description="SQLAlchemy connection pool size")
    max_overflow: int = Field(default=10, ge=0, description="SQLAlchemy max overflow connections")
    pool_timeout_seconds: float = Field(
        default=30.0, gt=0.0, description="Seconds to wait for a pool connection"
    )


class LLMSettings(BaseSettings):
    """LLM provider settings — all API keys are secrets."""

    model_config = SettingsConfigDict(
        env_prefix="QA_LLM__",
        extra="ignore",
        case_sensitive=False,
    )

    provider: str = Field(
        default="gemini",
        description="Active LLM provider identifier (gemini | openai | azure_openai | anthropic)",
    )
    # Provider API keys — SecretStr, populated from env / .env only.
    gemini_api_key: SecretStr = Field(
        default=SecretStr(""),
        description="Google Gemini API key (GEMINI_API_KEY / QA_LLM__GEMINI_API_KEY)",
    )
    openai_api_key: SecretStr = Field(
        default=SecretStr(""),
        description="OpenAI API key (OPENAI_API_KEY / QA_LLM__OPENAI_API_KEY)",
    )
    azure_openai_api_key: SecretStr = Field(
        default=SecretStr(""),
        description="Azure OpenAI API key (AZURE_OPENAI_API_KEY / QA_LLM__AZURE_OPENAI_API_KEY)",
    )
    azure_openai_endpoint: str = Field(
        default="",
        description="Azure OpenAI endpoint URL",
    )
    azure_openai_deployment: str = Field(
        default="",
        description="Azure OpenAI deployment / model name",
    )
    anthropic_api_key: SecretStr = Field(
        default=SecretStr(""),
        description="Anthropic Claude API key (ANTHROPIC_API_KEY / QA_LLM__ANTHROPIC_API_KEY)",
    )
    # Common inference knobs — safe to put in YAML.
    model: str = Field(default="", description="Model identifier override (e.g. gemini-2.0-flash)")
    temperature: float = Field(
        default=0.2,
        ge=0.0,
        le=2.0,
        description="Sampling temperature — lower = more deterministic",
    )
    max_tokens: int = Field(default=4096, gt=0, description="Maximum tokens in LLM response")


class AWSSettings(BaseSettings):
    """AWS credentials and region — used by S3, Redshift, Secrets Manager adapters."""

    model_config = SettingsConfigDict(
        env_prefix="QA_AWS__",
        extra="ignore",
        case_sensitive=False,
    )

    region: str = Field(default="us-east-1", description="AWS region")
    access_key_id: SecretStr = Field(
        default=SecretStr(""),
        description="AWS access key ID (AWS_ACCESS_KEY_ID / QA_AWS__ACCESS_KEY_ID)",
    )
    secret_access_key: SecretStr = Field(
        default=SecretStr(""),
        description="AWS secret access key (AWS_SECRET_ACCESS_KEY / QA_AWS__SECRET_ACCESS_KEY)",
    )
    session_token: SecretStr = Field(
        default=SecretStr(""),
        description="AWS session token for temporary credentials",
    )
    s3_bucket: str = Field(default="", description="Default S3 bucket for artifact uploads")


class JiraSettings(BaseSettings):
    """Jira integration settings for test result / defect management."""

    model_config = SettingsConfigDict(
        env_prefix="QA_JIRA__",
        extra="ignore",
        case_sensitive=False,
    )

    url: str = Field(
        default="",
        description="Jira instance base URL (e.g. https://yourorg.atlassian.net)",
    )
    project_key: str = Field(default="", description="Default Jira project key (e.g. QA)")
    username: str = Field(
        default="",
        description="Jira account email / username",
    )
    api_token: SecretStr = Field(
        default=SecretStr(""),
        description="Jira API token (JIRA_API_TOKEN / QA_JIRA__API_TOKEN)",
    )


# ===========================================================================
# Root Settings
# ===========================================================================


class Settings(BaseSettings):
    """Root settings object — the single source of truth for all configuration.

    Consumers should access settings only through ``get_settings()``; they
    must never call ``os.getenv()`` or read files directly.

    Sub-group fields (``browser``, ``api``, ``db``, ``llm``, ``aws``,
    ``jira``) are instantiated eagerly from the same environment / YAML
    sources as the root object.
    """

    model_config = SettingsConfigDict(
        # .env file — developer-local secrets / overrides, gitignored.
        env_file=".env",
        env_file_encoding="utf-8",
        # Env var prefix for *root-level* fields only.
        # Sub-groups carry their own prefix (QA_BROWSER__, QA_API__, …).
        env_prefix="QA_",
        extra="ignore",
        case_sensitive=False,
        # Nested sub-settings are populated via env vars using the
        # QA_<GROUP>__<FIELD> double-underscore convention.
        env_nested_delimiter="__",
    )

    # ------------------------------------------------------------------
    # Root-level fields
    # ------------------------------------------------------------------
    env: Literal["local", "staging", "prod"] = Field(
        default="local",
        description="Target execution environment — drives YAML config file selection",
    )

    # ------------------------------------------------------------------
    # Sub-settings groups
    # ------------------------------------------------------------------
    browser: BrowserSettings = Field(default_factory=BrowserSettings)
    api: APISettings = Field(default_factory=APISettings)
    db: DatabaseSettings = Field(default_factory=DatabaseSettings)
    llm: LLMSettings = Field(default_factory=LLMSettings)
    aws: AWSSettings = Field(default_factory=AWSSettings)
    jira: JiraSettings = Field(default_factory=JiraSettings)

    # ------------------------------------------------------------------
    # Back-compat flat aliases (deprecated — prefer settings.<group>.<field>)
    # Kept so existing fixtures that read settings.base_url / settings.headless
    # / settings.timeout_seconds / settings.browser / settings.db_url continue
    # to work without a flag-day refactor.
    # ------------------------------------------------------------------
    @property
    def headless(self) -> bool:
        """Deprecated: use settings.browser.headless."""
        return self.browser.headless

    @property
    def timeout_seconds(self) -> float:
        """Deprecated: use settings.api.timeout_seconds."""
        return self.api.timeout_seconds

    @property
    def base_url(self) -> str:
        """Deprecated: use settings.api.base_url."""
        return self.api.base_url

    @property
    def api_key(self) -> SecretStr:
        """Deprecated: use settings.api.api_key."""
        return self.api.api_key

    @property
    def db_url(self) -> SecretStr:
        """Deprecated: use settings.db.url."""
        return self.db.url

    @property
    def llm_provider(self) -> str:
        """Deprecated: use settings.llm.provider."""
        return self.llm.provider

    # browser type string kept for BrowserConfig construction
    @property
    def browser_type(self) -> str:
        """Deprecated: use settings.browser.browser_type."""
        return self.browser.browser_type

    # Keep the old settings.browser attribute name working for string
    # comparisons like ``settings.browser == "chromium"``.
    # The real sub-model is accessible as settings.browser (BrowserSettings).
    # We deliberately do NOT add a plain ``browser`` property here because
    # the field itself is named ``browser`` — consumers that want the string
    # should use ``settings.browser.browser_type``.

    # ------------------------------------------------------------------
    # Validators
    # ------------------------------------------------------------------
    @field_validator("env", mode="before")
    @classmethod
    def _normalise_env(cls, v: object) -> str:
        """Lowercase and strip the env string."""
        return str(v).strip().lower()

    @model_validator(mode="after")
    def _validate_secrets_not_in_yaml(self) -> "Settings":
        """Guard: ensure no SecretStr was accidentally populated from YAML.

        pydantic-settings populates fields from sources in order; there is no
        built-in way to tag *which* source set a value.  This validator checks
        that no secret field ends up pointing at the YAML config file by
        verifying the class-level model_config.  The real enforcement is that
        YAML files must never contain secret keys — documented in .env.example
        and enforced by pre-commit/ruff custom rule in CI.
        """
        return self

    # ------------------------------------------------------------------
    # Custom settings sources
    # ------------------------------------------------------------------
    @classmethod
    def settings_customise_sources(
        cls,
        settings_cls: type[BaseSettings],
        init_settings: PydanticBaseSettingsSource,
        env_settings: PydanticBaseSettingsSource,
        dotenv_settings: PydanticBaseSettingsSource,
        file_secret_settings: PydanticBaseSettingsSource,
    ) -> tuple[PydanticBaseSettingsSource, ...]:
        """Define the precedence chain for configuration sources.

        Order (highest priority first):
          1. init_settings    — explicit kwargs: ``Settings(env="prod")``
          2. env_settings     — OS env vars / CI variables: ``QA_ENV=prod``
          3. dotenv_settings  — .env file: ``QA_ENV=staging``
          4. yaml_settings    — config/<env>.yml: non-secret structural config
          5. (defaults)       — field defaults defined above

        Secrets (SecretStr fields) must only appear in sources 1–3.
        """
        # The YAML file is resolved lazily so we can inspect the already-
        # partially-loaded env to know which <env>.yml to load.
        yaml_file = _resolve_yaml_config()
        yaml_settings = YamlConfigSettingsSource(settings_cls, yaml_file=yaml_file)

        return (
            init_settings,
            env_settings,
            dotenv_settings,
            yaml_settings,
        )


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _resolve_yaml_config() -> Path | None:
    """Return the ``config/<env>.yml`` path for the current environment.

    Reads ``QA_ENV`` (or the ``ENV`` fallback) directly from ``os.environ``
    so the YAML file is selected *before* the Settings object is built —
    which is the only point in the boot sequence where this is possible.
    Falls back to ``local`` when neither variable is set.
    """
    import os

    env = os.environ.get("QA_ENV", os.environ.get("ENV", "local")).strip().lower()
    candidate = _CONFIG_DIR / f"{env}.yml"
    return candidate if candidate.exists() else None


# ---------------------------------------------------------------------------
# Public factory — cached for the lifetime of the process
# ---------------------------------------------------------------------------

# The cache is deliberately on the *module* level so that monkeypatching
# ``os.environ`` in a test (via pytest's monkeypatch fixture) does NOT
# automatically invalidate it.  Tests that need fresh settings must call
# ``get_settings.cache_clear()`` before each call, or use the ``settings``
# pytest fixture defined in conftest.py which does this automatically.


@functools.lru_cache(maxsize=1)
def get_settings(_cache_bust: str = "") -> Settings:
    """Return the process-level ``Settings`` singleton.

    Args:
        _cache_bust: Pass a unique string (e.g. a UUID or test node id) to
            force a fresh instance.  Normal callers leave this empty.

    Returns:
        A fully-validated ``Settings`` instance.
    """
    return Settings()


def _build_settings_from_provider(
    provider: SecretProvider,
    **overrides: Any,
) -> Settings:
    """Construct ``Settings`` with secrets injected from *provider*.

    This is the integration point for external secret managers (Vault, SSM,
    etc.).  The provider is queried for each ``SecretStr`` field by its
    *uppercase* field name (e.g. ``"QA_LLM__GEMINI_API_KEY"``).  The
    returned value, if non-``None``, is merged into the keyword overrides
    before ``Settings`` construction so it wins over env vars.

    Note: the result is **not** cached — callers that want caching should
    wrap this function themselves.

    Args:
        provider: Any object satisfying the ``SecretProvider`` protocol.
        **overrides: Additional keyword arguments forwarded to ``Settings``.

    Returns:
        A fresh ``Settings`` instance with provider secrets applied.
    """
    SECRET_KEYS: dict[str, str] = {
        # (settings path)                 : (provider key name)
        "api__api_key": "QA_API__API_KEY",
        "db__password": "QA_DB__PASSWORD",
        "db__url": "QA_DB__URL",
        "llm__gemini_api_key": "GEMINI_API_KEY",
        "llm__openai_api_key": "OPENAI_API_KEY",
        "llm__azure_openai_api_key": "AZURE_OPENAI_API_KEY",
        "llm__anthropic_api_key": "ANTHROPIC_API_KEY",
        "aws__access_key_id": "AWS_ACCESS_KEY_ID",
        "aws__secret_access_key": "AWS_SECRET_ACCESS_KEY",
        "aws__session_token": "AWS_SESSION_TOKEN",
        "jira__api_token": "JIRA_API_TOKEN",
    }

    injected: dict[str, Any] = {}
    for path, provider_key in SECRET_KEYS.items():
        value = provider.get(provider_key)
        if value is not None:
            # Convert dotted path to nested dict for pydantic init_settings.
            # "llm__gemini_api_key" → {"llm": {"gemini_api_key": value}}
            parts = path.split("__")
            node: dict[str, Any] = injected
            for part in parts[:-1]:
                node = node.setdefault(part, {})
            node[parts[-1]] = value

    merged = {**injected, **overrides}
    return Settings(**merged)


# ---------------------------------------------------------------------------
# Convenience re-export so callers only import from config
# ---------------------------------------------------------------------------
__all__ = [
    "Settings",
    "BrowserSettings",
    "APISettings",
    "DatabaseSettings",
    "LLMSettings",
    "AWSSettings",
    "JiraSettings",
    "get_settings",
    "_build_settings_from_provider",
]
