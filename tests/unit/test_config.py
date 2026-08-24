"""Unit tests for centralized configuration management.

Covers:
- Default values for all sub-settings groups
- Env-var override via QA_* prefix and QA_<GROUP>__<FIELD> delimiter
- YAML config file loading per environment
- Precedence chain: init > env vars > .env > YAML > defaults
- SecretStr fields are never plain strings
- Secrets absent from YAML files
- Secret provider protocol (EnvSecretProvider, ChainedSecretProvider, custom)
- _build_settings_from_provider() injection
- Back-compat property aliases
- lru_cache behaviour and cache_clear()
- Validation errors for invalid field values
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import pytest
from pydantic import SecretStr, ValidationError

from framework.core.config import (
    APISettings,
    AWSSettings,
    BrowserSettings,
    DatabaseSettings,
    JiraSettings,
    LLMSettings,
    Settings,
    _build_settings_from_provider,
    get_settings,
)
from framework.core.secrets import (
    ChainedSecretProvider,
    EnvSecretProvider,
    SecretProvider,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _fresh(env_overrides: dict[str, str] | None = None, **kwargs: Any) -> Settings:
    """Build a Settings instance with optional env overrides, bypassing cache."""
    saved = {k: os.environ.get(k) for k in (env_overrides or {})}
    for k, v in (env_overrides or {}).items():
        os.environ[k] = v
    try:
        get_settings.cache_clear()
        return Settings(**kwargs)
    finally:
        for k, original in saved.items():
            if original is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = original
        get_settings.cache_clear()


# ===========================================================================
# Defaults
# ===========================================================================


@pytest.mark.unit
class TestDefaults:
    """All sub-groups must expose safe offline defaults."""

    def test_root_env_defaults_to_local(self) -> None:
        s = _fresh()
        assert s.env == "local"

    def test_browser_defaults(self) -> None:
        s = _fresh()
        assert s.browser.browser_type == "chromium"
        assert s.browser.headless is True
        assert s.browser.slow_mo_ms == 0.0
        assert s.browser.viewport_width == 1280
        assert s.browser.viewport_height == 720
        assert s.browser.timeout_ms == 30_000.0

    def test_api_defaults(self) -> None:
        s = _fresh()
        assert s.api.base_url == "http://localhost:8000"
        assert s.api.timeout_seconds == 30.0
        assert s.api.api_key.get_secret_value() == ""

    def test_db_defaults(self) -> None:
        s = _fresh()
        assert s.db.engine_type == "sqlite"
        assert s.db.database == ":memory:"
        assert s.db.password.get_secret_value() == ""
        assert s.db.url.get_secret_value() == ""

    def test_llm_defaults(self) -> None:
        s = _fresh()
        assert s.llm.provider == "gemini"
        assert s.llm.temperature == 0.2
        assert s.llm.max_tokens == 4096
        assert s.llm.gemini_api_key.get_secret_value() == ""
        assert s.llm.openai_api_key.get_secret_value() == ""
        assert s.llm.azure_openai_api_key.get_secret_value() == ""
        assert s.llm.anthropic_api_key.get_secret_value() == ""

    def test_aws_defaults(self) -> None:
        s = _fresh()
        assert s.aws.region == "us-east-1"
        assert s.aws.access_key_id.get_secret_value() == ""
        assert s.aws.secret_access_key.get_secret_value() == ""
        assert s.aws.session_token.get_secret_value() == ""

    def test_jira_defaults(self) -> None:
        s = _fresh()
        assert s.jira.url == ""
        assert s.jira.api_token.get_secret_value() == ""


# ===========================================================================
# Init-kwarg overrides (highest precedence)
# ===========================================================================


@pytest.mark.unit
class TestInitOverrides:
    """Explicit keyword args to Settings() must win over everything else."""

    def test_env_override(self) -> None:
        s = Settings(env="staging")
        assert s.env == "staging"

    def test_browser_sub_group_override(self) -> None:
        s = Settings(browser=BrowserSettings(browser_type="firefox", headless=False))
        assert s.browser.browser_type == "firefox"
        assert s.browser.headless is False

    def test_api_sub_group_override(self) -> None:
        s = Settings(api=APISettings(base_url="https://custom.example.com", timeout_seconds=10.0))
        assert s.api.base_url == "https://custom.example.com"
        assert s.api.timeout_seconds == 10.0

    def test_llm_sub_group_override(self) -> None:
        s = Settings(
            llm=LLMSettings(
                provider="openai",
                openai_api_key=SecretStr("sk-test-key"),
            )
        )
        assert s.llm.provider == "openai"
        assert s.llm.openai_api_key.get_secret_value() == "sk-test-key"

    def test_db_sub_group_override(self) -> None:
        s = Settings(
            db=DatabaseSettings(
                engine_type="postgresql",
                host="db.test.internal",
                port=5432,
                database="qa_test",
                username="qa_user",
                password=SecretStr("supersecret"),
            )
        )
        assert s.db.engine_type == "postgresql"
        assert s.db.host == "db.test.internal"
        assert s.db.password.get_secret_value() == "supersecret"

    def test_aws_sub_group_override(self) -> None:
        s = Settings(
            aws=AWSSettings(
                region="eu-west-1",
                access_key_id=SecretStr("AKIAIOSFODNN7EXAMPLE"),
                secret_access_key=SecretStr("wJalrXUtnFEMI"),
            )
        )
        assert s.aws.region == "eu-west-1"
        assert s.aws.access_key_id.get_secret_value() == "AKIAIOSFODNN7EXAMPLE"

    def test_jira_sub_group_override(self) -> None:
        s = Settings(
            jira=JiraSettings(
                url="https://myorg.atlassian.net",
                project_key="QA",
                api_token=SecretStr("jira-token-xyz"),
            )
        )
        assert s.jira.url == "https://myorg.atlassian.net"
        assert s.jira.api_token.get_secret_value() == "jira-token-xyz"


# ===========================================================================
# Environment variable overrides (second-highest precedence)
# ===========================================================================


@pytest.mark.unit
class TestEnvVarPrecedence:
    """QA_* environment variables must override YAML and defaults."""

    def test_qa_env_sets_root_env(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("QA_ENV", "prod")
        get_settings.cache_clear()
        s = Settings()
        assert s.env == "prod"

    def test_browser_type_via_env(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("QA_BROWSER__BROWSER_TYPE", "webkit")
        s = Settings()
        assert s.browser.browser_type == "webkit"

    def test_headless_false_via_env(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("QA_BROWSER__HEADLESS", "false")
        s = Settings()
        assert s.browser.headless is False

    def test_api_base_url_via_env(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("QA_API__BASE_URL", "https://staging.example.com")
        s = Settings()
        assert s.api.base_url == "https://staging.example.com"

    def test_api_timeout_via_env(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("QA_API__TIMEOUT_SECONDS", "60.0")
        s = Settings()
        assert s.api.timeout_seconds == 60.0

    def test_llm_provider_via_env(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("QA_LLM__PROVIDER", "anthropic")
        s = Settings()
        assert s.llm.provider == "anthropic"

    def test_gemini_api_key_via_env(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("QA_LLM__GEMINI_API_KEY", "gemini-secret-abc")
        s = Settings()
        assert s.llm.gemini_api_key.get_secret_value() == "gemini-secret-abc"

    def test_openai_api_key_via_env(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("QA_LLM__OPENAI_API_KEY", "sk-openai-secret")
        s = Settings()
        assert s.llm.openai_api_key.get_secret_value() == "sk-openai-secret"

    def test_azure_openai_api_key_via_env(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("QA_LLM__AZURE_OPENAI_API_KEY", "azure-secret-key")
        s = Settings()
        assert s.llm.azure_openai_api_key.get_secret_value() == "azure-secret-key"

    def test_anthropic_api_key_via_env(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("QA_LLM__ANTHROPIC_API_KEY", "claude-secret-key")
        s = Settings()
        assert s.llm.anthropic_api_key.get_secret_value() == "claude-secret-key"

    def test_db_password_via_env(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("QA_DB__PASSWORD", "db-secret-pw")
        s = Settings()
        assert s.db.password.get_secret_value() == "db-secret-pw"

    def test_db_url_via_env(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("QA_DB__URL", "postgresql+psycopg2://user:pw@host/db")
        s = Settings()
        assert s.db.url.get_secret_value() == "postgresql+psycopg2://user:pw@host/db"

    def test_aws_access_key_via_env(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("QA_AWS__ACCESS_KEY_ID", "AKIAIOSFODNN7EXAMPLE")
        s = Settings()
        assert s.aws.access_key_id.get_secret_value() == "AKIAIOSFODNN7EXAMPLE"

    def test_aws_secret_key_via_env(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("QA_AWS__SECRET_ACCESS_KEY", "wJalrXUtnFEMI/K7MDENG")
        s = Settings()
        assert s.aws.secret_access_key.get_secret_value() == "wJalrXUtnFEMI/K7MDENG"

    def test_jira_token_via_env(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("QA_JIRA__API_TOKEN", "jira-env-token")
        s = Settings()
        assert s.jira.api_token.get_secret_value() == "jira-env-token"

    def test_init_kwarg_beats_env_var(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Explicit init arg must override env var (highest precedence)."""
        monkeypatch.setenv("QA_ENV", "staging")
        s = Settings(env="local")
        assert s.env == "local"


# ===========================================================================
# YAML config file loading
# ===========================================================================


@pytest.mark.unit
class TestYamlConfigLoading:
    """YAML files provide non-secret structural config per environment."""

    def test_local_yml_loaded_by_default(self) -> None:
        """config/local.yml values should be visible in a default Settings()."""
        s = _fresh()
        # local.yml sets browser_type=chromium and headless=true — matches defaults,
        # but confirms the file is parsed without error.
        assert s.browser.browser_type == "chromium"
        assert s.browser.headless is True

    def test_staging_yml_loaded_when_qa_env_is_staging(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("QA_ENV", "staging")
        get_settings.cache_clear()
        s = Settings()
        # staging.yml sets api.base_url = https://staging.example.com
        assert s.api.base_url == "https://staging.example.com"
        assert s.api.timeout_seconds == 45.0

    def test_prod_yml_loaded_when_qa_env_is_prod(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("QA_ENV", "prod")
        get_settings.cache_clear()
        s = Settings()
        # prod.yml sets api.base_url = https://app.example.com
        assert s.api.base_url == "https://app.example.com"
        assert s.browser.timeout_ms == 60_000.0

    def test_env_var_overrides_yaml_value(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Env var must win over YAML (higher precedence)."""
        monkeypatch.setenv("QA_ENV", "staging")
        monkeypatch.setenv("QA_API__BASE_URL", "https://override.example.com")
        get_settings.cache_clear()
        s = Settings()
        assert s.api.base_url == "https://override.example.com"

    def test_yaml_has_no_secret_fields(self) -> None:
        """Ensure none of the YAML files contain secret key names."""
        config_dir = Path(__file__).resolve().parents[2] / "config"
        secret_field_names = {
            "password", "api_key", "token", "secret", "access_key_id",
            "secret_access_key", "session_token", "gemini_api_key",
            "openai_api_key", "azure_openai_api_key", "anthropic_api_key",
            "jira_api_token",
        }
        for yml_file in config_dir.glob("*.yml"):
            content = yml_file.read_text(encoding="utf-8").lower()
            # Allow comment lines (starting with #) — check only key lines.
            for line in content.splitlines():
                stripped = line.strip()
                if stripped.startswith("#"):
                    continue
                # A YAML key line looks like "key: value" or "key:"
                if ":" in stripped:
                    key_part = stripped.split(":")[0].strip()
                    assert key_part not in secret_field_names, (
                        f"Secret field '{key_part}' found in {yml_file.name}. "
                        "Secrets must never be stored in YAML config files."
                    )


# ===========================================================================
# Secret fields typed as SecretStr
# ===========================================================================


@pytest.mark.unit
class TestSecretStrTyping:
    """All credential fields must be SecretStr — not plain str."""

    def test_api_key_is_secret_str(self) -> None:
        s = Settings(api=APISettings(api_key=SecretStr("tok")))
        assert isinstance(s.api.api_key, SecretStr)

    def test_db_password_is_secret_str(self) -> None:
        s = Settings(db=DatabaseSettings(password=SecretStr("pw")))
        assert isinstance(s.db.password, SecretStr)

    def test_db_url_is_secret_str(self) -> None:
        s = Settings(db=DatabaseSettings(url=SecretStr("sqlite:///:memory:")))
        assert isinstance(s.db.url, SecretStr)

    def test_llm_keys_are_secret_str(self) -> None:
        s = Settings(
            llm=LLMSettings(
                gemini_api_key=SecretStr("g"),
                openai_api_key=SecretStr("o"),
                azure_openai_api_key=SecretStr("a"),
                anthropic_api_key=SecretStr("c"),
            )
        )
        assert isinstance(s.llm.gemini_api_key, SecretStr)
        assert isinstance(s.llm.openai_api_key, SecretStr)
        assert isinstance(s.llm.azure_openai_api_key, SecretStr)
        assert isinstance(s.llm.anthropic_api_key, SecretStr)

    def test_aws_credentials_are_secret_str(self) -> None:
        s = Settings(
            aws=AWSSettings(
                access_key_id=SecretStr("AKIA"),
                secret_access_key=SecretStr("secret"),
                session_token=SecretStr("token"),
            )
        )
        assert isinstance(s.aws.access_key_id, SecretStr)
        assert isinstance(s.aws.secret_access_key, SecretStr)
        assert isinstance(s.aws.session_token, SecretStr)

    def test_jira_token_is_secret_str(self) -> None:
        s = Settings(jira=JiraSettings(api_token=SecretStr("atl-token")))
        assert isinstance(s.jira.api_token, SecretStr)

    def test_secret_str_not_exposed_in_repr(self) -> None:
        """SecretStr must not leak values in repr/str of Settings."""
        s = Settings(
            llm=LLMSettings(gemini_api_key=SecretStr("super-secret-value")),
        )
        text = repr(s)
        assert "super-secret-value" not in text


# ===========================================================================
# Validation errors
# ===========================================================================


@pytest.mark.unit
class TestValidation:
    """Invalid values must raise ValidationError at construction time."""

    def test_invalid_env_raises(self) -> None:
        with pytest.raises(ValidationError):
            Settings(env="dev")  # type: ignore[arg-type]

    def test_invalid_browser_type_raises(self) -> None:
        with pytest.raises(ValidationError):
            BrowserSettings(browser_type="opera")  # type: ignore[arg-type]

    def test_negative_timeout_ms_raises(self) -> None:
        with pytest.raises(ValidationError):
            BrowserSettings(timeout_ms=-1.0)

    def test_zero_timeout_seconds_raises(self) -> None:
        with pytest.raises(ValidationError):
            APISettings(timeout_seconds=0.0)

    def test_negative_api_timeout_raises(self) -> None:
        with pytest.raises(ValidationError):
            APISettings(timeout_seconds=-5.0)

    def test_invalid_db_engine_type_raises(self) -> None:
        with pytest.raises(ValidationError):
            DatabaseSettings(engine_type="mysql")  # type: ignore[arg-type]

    def test_db_port_out_of_range_raises(self) -> None:
        with pytest.raises(ValidationError):
            DatabaseSettings(port=99999)

    def test_db_pool_size_zero_raises(self) -> None:
        with pytest.raises(ValidationError):
            DatabaseSettings(pool_size=0)

    def test_llm_temperature_out_of_range_raises(self) -> None:
        with pytest.raises(ValidationError):
            LLMSettings(temperature=3.0)

    def test_llm_max_tokens_zero_raises(self) -> None:
        with pytest.raises(ValidationError):
            LLMSettings(max_tokens=0)

    def test_browser_viewport_zero_raises(self) -> None:
        with pytest.raises(ValidationError):
            BrowserSettings(viewport_width=0)


# ===========================================================================
# Back-compat property aliases
# ===========================================================================


@pytest.mark.unit
class TestBackCompatAliases:
    """Deprecated flat aliases must still resolve to the correct sub-group value."""

    def test_headless_alias(self) -> None:
        s = Settings(browser=BrowserSettings(headless=False))
        assert s.headless is False

    def test_timeout_seconds_alias(self) -> None:
        s = Settings(api=APISettings(timeout_seconds=15.0))
        assert s.timeout_seconds == 15.0

    def test_base_url_alias(self) -> None:
        s = Settings(api=APISettings(base_url="https://alias.example.com"))
        assert s.base_url == "https://alias.example.com"

    def test_api_key_alias(self) -> None:
        s = Settings(api=APISettings(api_key=SecretStr("tok-alias")))
        assert s.api_key.get_secret_value() == "tok-alias"

    def test_db_url_alias(self) -> None:
        s = Settings(db=DatabaseSettings(url=SecretStr("sqlite:///:memory:")))
        assert s.db_url.get_secret_value() == "sqlite:///:memory:"

    def test_llm_provider_alias(self) -> None:
        s = Settings(llm=LLMSettings(provider="anthropic"))
        assert s.llm_provider == "anthropic"

    def test_browser_type_alias(self) -> None:
        s = Settings(browser=BrowserSettings(browser_type="webkit"))
        assert s.browser_type == "webkit"


# ===========================================================================
# lru_cache behaviour
# ===========================================================================


@pytest.mark.unit
class TestGetSettingsCache:
    """get_settings() must return a cached instance; cache_clear() resets it."""

    def test_same_instance_returned_on_repeated_calls(self) -> None:
        get_settings.cache_clear()
        s1 = get_settings()
        s2 = get_settings()
        assert s1 is s2

    def test_cache_clear_produces_new_instance(self) -> None:
        get_settings.cache_clear()
        s1 = get_settings()
        get_settings.cache_clear()
        s2 = get_settings()
        assert s1 is not s2

    def test_env_var_change_visible_after_cache_clear(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        get_settings.cache_clear()
        s1 = get_settings()
        assert s1.env == "local"

        monkeypatch.setenv("QA_ENV", "staging")
        get_settings.cache_clear()
        s2 = get_settings()
        assert s2.env == "staging"

        get_settings.cache_clear()  # leave cache clean


# ===========================================================================
# SecretProvider protocol and implementations
# ===========================================================================


@pytest.mark.unit
class TestSecretProviderProtocol:
    """SecretProvider protocol and concrete implementations."""

    def test_env_secret_provider_returns_env_var(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("GEMINI_API_KEY", "env-gemini-key")
        provider = EnvSecretProvider()
        assert provider.get("GEMINI_API_KEY") == "env-gemini-key"

    def test_env_secret_provider_returns_none_for_missing_key(self) -> None:
        provider = EnvSecretProvider()
        assert provider.get("DEFINITELY_NOT_SET_XYZ_12345") is None

    def test_env_secret_provider_is_always_available(self) -> None:
        assert EnvSecretProvider().available() is True

    def test_env_provider_satisfies_protocol(self) -> None:
        provider: SecretProvider = EnvSecretProvider()
        assert isinstance(provider, SecretProvider)

    def test_custom_provider_satisfies_protocol(self) -> None:
        class VaultStub:
            def get(self, key: str) -> str | None:
                return "vault-value" if key == "MY_SECRET" else None

            def available(self) -> bool:
                return True

        provider: SecretProvider = VaultStub()
        assert isinstance(provider, SecretProvider)
        assert provider.get("MY_SECRET") == "vault-value"
        assert provider.get("OTHER") is None

    def test_chained_provider_returns_first_match(self) -> None:
        class PrimaryStub:
            def get(self, key: str) -> str | None:
                return "primary-val" if key == "KEY_A" else None

            def available(self) -> bool:
                return True

        class FallbackStub:
            def get(self, key: str) -> str | None:
                return "fallback-val"

            def available(self) -> bool:
                return True

        chain = ChainedSecretProvider([PrimaryStub(), FallbackStub()])
        assert chain.get("KEY_A") == "primary-val"   # primary wins
        assert chain.get("KEY_B") == "fallback-val"  # falls through to fallback

    def test_chained_provider_returns_none_when_all_miss(self) -> None:
        class EmptyStub:
            def get(self, key: str) -> str | None:
                return None

            def available(self) -> bool:
                return True

        chain = ChainedSecretProvider([EmptyStub(), EmptyStub()])
        assert chain.get("ANYTHING") is None

    def test_chained_provider_available_requires_all(self) -> None:
        class UpStub:
            def get(self, key: str) -> str | None:
                return None

            def available(self) -> bool:
                return True

        class DownStub:
            def get(self, key: str) -> str | None:
                return None

            def available(self) -> bool:
                return False

        chain = ChainedSecretProvider([UpStub(), DownStub()])
        assert chain.available() is False

    def test_chained_provider_requires_at_least_one_provider(self) -> None:
        with pytest.raises(ValueError, match="at least one provider"):
            ChainedSecretProvider([])


# ===========================================================================
# _build_settings_from_provider
# ===========================================================================


@pytest.mark.unit
class TestBuildSettingsFromProvider:
    """_build_settings_from_provider() must inject secrets from external store."""

    def _make_stub(self, store: dict[str, str]) -> SecretProvider:
        class Stub:
            def get(self, key: str) -> str | None:
                return store.get(key)

            def available(self) -> bool:
                return True

        return Stub()  # type: ignore[return-value]

    def test_gemini_key_injected(self) -> None:
        provider = self._make_stub({"GEMINI_API_KEY": "gemini-from-vault"})
        s = _build_settings_from_provider(provider)
        assert s.llm.gemini_api_key.get_secret_value() == "gemini-from-vault"

    def test_openai_key_injected(self) -> None:
        provider = self._make_stub({"OPENAI_API_KEY": "sk-from-vault"})
        s = _build_settings_from_provider(provider)
        assert s.llm.openai_api_key.get_secret_value() == "sk-from-vault"

    def test_anthropic_key_injected(self) -> None:
        provider = self._make_stub({"ANTHROPIC_API_KEY": "claude-from-vault"})
        s = _build_settings_from_provider(provider)
        assert s.llm.anthropic_api_key.get_secret_value() == "claude-from-vault"

    def test_azure_key_injected(self) -> None:
        provider = self._make_stub({"AZURE_OPENAI_API_KEY": "azure-from-vault"})
        s = _build_settings_from_provider(provider)
        assert s.llm.azure_openai_api_key.get_secret_value() == "azure-from-vault"

    def test_jira_token_injected(self) -> None:
        provider = self._make_stub({"JIRA_API_TOKEN": "jira-from-vault"})
        s = _build_settings_from_provider(provider)
        assert s.jira.api_token.get_secret_value() == "jira-from-vault"

    def test_aws_credentials_injected(self) -> None:
        provider = self._make_stub(
            {
                "AWS_ACCESS_KEY_ID": "AKIAVAULT",
                "AWS_SECRET_ACCESS_KEY": "secretFromVault",
                "AWS_SESSION_TOKEN": "tokenFromVault",
            }
        )
        s = _build_settings_from_provider(provider)
        assert s.aws.access_key_id.get_secret_value() == "AKIAVAULT"
        assert s.aws.secret_access_key.get_secret_value() == "secretFromVault"
        assert s.aws.session_token.get_secret_value() == "tokenFromVault"

    def test_db_credentials_injected(self) -> None:
        provider = self._make_stub(
            {
                "QA_DB__PASSWORD": "db-vault-pw",
                "QA_DB__URL": "postgresql+psycopg2://u:p@host/db",
            }
        )
        s = _build_settings_from_provider(provider)
        assert s.db.password.get_secret_value() == "db-vault-pw"
        assert s.db.url.get_secret_value() == "postgresql+psycopg2://u:p@host/db"

    def test_missing_provider_key_leaves_default(self) -> None:
        """Keys absent from the provider fall through to env/default."""
        provider = self._make_stub({})
        s = _build_settings_from_provider(provider)
        assert s.llm.gemini_api_key.get_secret_value() == ""

    def test_overrides_kwarg_takes_final_precedence(self) -> None:
        """Explicit kwargs passed to _build_settings_from_provider beat provider."""
        provider = self._make_stub({"GEMINI_API_KEY": "vault-key"})
        s = _build_settings_from_provider(
            provider,
            llm={"gemini_api_key": "explicit-override"},
        )
        assert s.llm.gemini_api_key.get_secret_value() == "explicit-override"
