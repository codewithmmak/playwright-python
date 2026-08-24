"""Secret provider protocol and built-in implementations.

The ``SecretProvider`` protocol defines a one-method interface that any
secret back-end must satisfy.  The only concrete implementation shipped
here is ``EnvSecretProvider``, which reads directly from the process
environment (already populated by pydantic-settings / python-dotenv).

Adding a new back-end (e.g. AWS SSM, HashiCorp Vault, Azure Key Vault)
requires nothing more than:

    1. Creating a class that implements ``SecretProvider``.
    2. Passing an instance to ``get_settings(secret_provider=...)``.

No changes to ``Settings`` or any test fixture are needed.

Precedence when a provider *is* supplied
-----------------------------------------
  provider.get(key)  →  env var  →  .env file  →  default

The provider is consulted first; if it returns ``None`` the normal
pydantic-settings resolution chain continues unchanged.
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable


@runtime_checkable
class SecretProvider(Protocol):
    """Minimal interface every secret back-end must satisfy.

    Implementations must be stateless with respect to individual calls —
    ``get`` must not cache values internally; caching (if desirable) is
    the caller's responsibility.
    """

    def get(self, key: str) -> str | None:
        """Return the secret value for *key*, or ``None`` if not found.

        Args:
            key: The secret identifier exactly as it appears in the
                 remote store (e.g. ``"GEMINI_API_KEY"``).

        Returns:
            The plaintext secret string, or ``None`` when the key is
            absent from the store.  Callers treat ``None`` as "not
            provided by this source" and fall through to the next source
            in the precedence chain.
        """
        ...

    def available(self) -> bool:
        """Return ``True`` if the back-end can be reached right now.

        Used during startup health-checks so CI can fail fast when a
        required secret store is unreachable rather than surfacing
        cryptic ``None``-value errors later in test execution.
        """
        ...


class EnvSecretProvider:
    """Read secrets from the process environment.

    This is the default provider.  It wraps ``os.environ`` so the rest
    of the framework never calls ``os.getenv()`` directly — all secret
    access flows through the provider interface.
    """

    def get(self, key: str) -> str | None:
        """Return ``os.environ.get(key)`` — ``None`` when absent."""
        import os

        return os.environ.get(key)

    def available(self) -> bool:
        """Always ``True``; the process environment is always accessible."""
        return True


class ChainedSecretProvider:
    """Try each provider in order, returning the first non-``None`` value.

    Useful for local development where a Vault token may not be present
    but a ``.env`` fallback should still work::

        provider = ChainedSecretProvider([VaultProvider(...), EnvSecretProvider()])
        settings = get_settings(secret_provider=provider)
    """

    def __init__(self, providers: list[SecretProvider]) -> None:
        if not providers:
            raise ValueError("ChainedSecretProvider requires at least one provider.")
        self._providers = providers

    def get(self, key: str) -> str | None:
        """Return the first non-``None`` value across all providers."""
        for provider in self._providers:
            value = provider.get(key)
            if value is not None:
                return value
        return None

    def available(self) -> bool:
        """Return ``True`` only when *all* providers report available."""
        return all(p.available() for p in self._providers)
