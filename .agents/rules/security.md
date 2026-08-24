# Workspace Rule: Security, Configuration, and Secrets Management

## 1. Zero Hardcoded Secrets

- **Strict Prohibition**: Never commit passwords, API keys, database credentials, private tokens, or AI provider keys to git.
- **Environment Exclusions**: Ensure `.env`, `*.key`, `*.pem`, and credential files are listed in `.gitignore`.
- **Reference Templates**: Maintain `.env.example` with dummy placeholders to document required environment variables.

---

## 2. Pydantic Settings Configuration

- **Centralized Configuration**: All framework settings and secret properties are declared using `pydantic_settings.BaseSettings` in `src/framework/core/config.py`.
- **SecretStr Usage**: Wrap all sensitive string properties (API tokens, database URLs, passwords) in `pydantic.SecretStr`:
  ```python
  from pydantic import Field, SecretStr
  from pydantic_settings import BaseSettings, SettingsConfigDict


  class DatabaseSettings(BaseSettings):
      url: SecretStr = Field(
          default=SecretStr("sqlite:///:memory:"),
          description="Database connection URL",
      )
      password: SecretStr = Field(
          default=SecretStr(""),
          description="Database user password",
      )
  ```
- **Extracting Secrets**: Only extract plain-text values at the exact point of establishing connections or headers via `.get_secret_value()`.

---

## 3. Secret Masking in Logs and Traces

- **Automatic Redaction**: Logging formatters and reporting managers must automatically redact sensitive fields:
  - Headers: `Authorization`, `Proxy-Authorization`, `X-Api-Key`
  - Parameters: `token`, `secret`, `key`, `password`, `api_key`
  - Request/Response JSON keys: `password`, `access_token`, `refresh_token`, `client_secret`
- **Playwright Traces**: Avoid entering raw plain passwords into inputs without masked selectors or secure credential injection fixtures.
