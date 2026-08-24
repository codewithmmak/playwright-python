"""LLM provider abstraction — protocol, base class, and shared data models.

This module defines the contract every provider adapter must satisfy and
provides the shared plumbing (retry loop, secret-safe logging, timing) so
individual adapters contain only provider-specific SDK calls.

Key types
---------
``LLMMessage``
    A single turn in a conversation (role + content).

``LLMRequest``
    Everything needed to make one call: messages, optional structured-output
    schema, and per-call overrides (model, temperature, max_tokens).

``LLMResponse``
    The normalised result: text content, optional structured data, token
    usage, the model that responded, and wall-clock latency.

``RetryPolicy``
    Configuration for the exponential-backoff retry loop baked into
    ``LLMProviderBase``.

``ProviderConfig``
    Flat, provider-agnostic config derived from ``LLMSettings`` by the
    factory.  Adapters receive a ``ProviderConfig`` at construction time;
    they never read ``Settings`` directly.

``LLMProviderProtocol``
    Runtime-checkable ``Protocol`` used for type annotations.  Consumers
    (agents, tests) declare their dependency as ``LLMProviderProtocol``
    — they are never coupled to a concrete adapter class.

``LLMProviderBase``
    Abstract base class for adapters.  Provides the retry loop, timing,
    and secret-safe logging.  Concrete adapters override ``_call()`` and
    ``_acall()``.
"""

from __future__ import annotations

import asyncio
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable

from pydantic import BaseModel, ConfigDict, Field

from framework.core.logging import get_logger
from llm.exceptions import (
    LLMError,
    LLMRateLimitError,
    LLMRetryExhaustedError,
    LLMTimeoutError,
)

logger = get_logger("llm.base")


# ===========================================================================
# Data models
# ===========================================================================


class LLMMessage(BaseModel):
    """A single conversation turn.

    Attributes:
        role:    Speaker identifier — ``"system"``, ``"user"``, or
                 ``"assistant"``.
        content: The message text.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    role: str = Field(description="Speaker role: system | user | assistant")
    content: str = Field(description="Message text")

    @classmethod
    def system(cls, content: str) -> "LLMMessage":
        """Convenience constructor for a system message."""
        return cls(role="system", content=content)

    @classmethod
    def user(cls, content: str) -> "LLMMessage":
        """Convenience constructor for a user message."""
        return cls(role="user", content=content)

    @classmethod
    def assistant(cls, content: str) -> "LLMMessage":
        """Convenience constructor for an assistant message."""
        return cls(role="assistant", content=content)


class LLMRequest(BaseModel):
    """Everything needed to make a single LLM call.

    Attributes:
        messages:       Ordered list of conversation turns.
        output_schema:  Optional JSON schema dict for structured output.
                        When set, providers that support it will return a
                        parsed ``structured_output`` dict in the response.
        model:          Per-call model override (falls back to
                        ``ProviderConfig.model``).
        temperature:    Per-call temperature override.
        max_tokens:     Per-call max-token override.
        metadata:       Arbitrary key/value pairs forwarded as-is to the
                        provider SDK (e.g. Gemini safety settings).
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    messages: list[LLMMessage] = Field(
        description="Ordered conversation turns",
        min_length=1,
    )
    output_schema: dict[str, Any] | None = Field(
        default=None,
        description="JSON Schema for structured output (provider must support it)",
    )
    model: str | None = Field(
        default=None,
        description="Per-call model override; None uses ProviderConfig.model",
    )
    temperature: float | None = Field(
        default=None,
        ge=0.0,
        le=2.0,
        description="Per-call temperature override",
    )
    max_tokens: int | None = Field(
        default=None,
        gt=0,
        description="Per-call max-token override",
    )
    metadata: dict[str, Any] = Field(
        default_factory=dict,
        description="Arbitrary kwargs forwarded to the provider SDK",
    )


class LLMResponse(BaseModel):
    """Normalised result from any provider.

    Attributes:
        content:          Plain-text response from the model.
        structured_output: Parsed structured data when ``output_schema``
                           was set and the provider supports it.
        model:            Model that produced the response.
        usage:            Token counts — keys: ``prompt_tokens``,
                          ``completion_tokens``, ``total_tokens``.
        latency_seconds:  Wall-clock time from request to first byte.
        provider:         Provider identifier string (e.g. ``"gemini"``).
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    content: str = Field(description="Plain-text response")
    structured_output: dict[str, Any] | None = Field(
        default=None,
        description="Parsed structured data (set when output_schema was requested)",
    )
    model: str = Field(default="", description="Model identifier that produced this response")
    usage: dict[str, int] = Field(
        default_factory=dict,
        description="Token counts: prompt_tokens, completion_tokens, total_tokens",
    )
    latency_seconds: float = Field(
        default=0.0,
        ge=0.0,
        description="Wall-clock seconds from request to response",
    )
    provider: str = Field(default="", description="Provider identifier")


# ===========================================================================
# Configuration
# ===========================================================================


@dataclass(frozen=True)
class RetryPolicy:
    """Exponential-backoff retry configuration.

    Attributes:
        max_attempts:  Total number of attempts (1 = no retry).
        base_delay_s:  Delay before the second attempt in seconds.
        backoff_factor: Multiplier applied to the delay on each retry.
        retryable_errors: Exception types that trigger a retry.
                          Defaults to rate-limit and timeout errors.
    """

    max_attempts: int = 3
    base_delay_s: float = 1.0
    backoff_factor: float = 2.0
    retryable_errors: tuple[type[Exception], ...] = field(
        default_factory=lambda: (LLMRateLimitError, LLMTimeoutError)
    )

    @property
    def is_enabled(self) -> bool:
        return self.max_attempts > 1


@dataclass(frozen=True)
class ProviderConfig:
    """Flat, provider-agnostic configuration passed to every adapter.

    Constructed by ``factory.create_provider()`` from ``LLMSettings``.
    Adapters never read ``Settings`` directly — they receive a
    ``ProviderConfig`` at construction time.

    Attributes:
        provider:         Provider identifier (e.g. ``"gemini"``).
        model:            Default model identifier.
        api_key:          Secret API key (plain string, resolved from
                          ``SecretStr`` by the factory).
        temperature:      Default sampling temperature.
        max_tokens:       Default maximum tokens per response.
        timeout_seconds:  HTTP / SDK timeout.
        retry_policy:     Retry configuration.
        extra:            Provider-specific settings (endpoints, regions,
                          deployment names, etc.).
    """

    provider: str
    model: str
    api_key: str = ""
    temperature: float = 0.2
    max_tokens: int = 4096
    timeout_seconds: float = 60.0
    retry_policy: RetryPolicy = field(default_factory=RetryPolicy)
    extra: dict[str, Any] = field(default_factory=dict)


# ===========================================================================
# Protocol — what consumers (agents, fixtures) depend on
# ===========================================================================


@runtime_checkable
class LLMProviderProtocol(Protocol):
    """Runtime-checkable structural interface for LLM provider adapters.

    Consumers should type-annotate their dependencies as
    ``LLMProviderProtocol``, never as a concrete adapter class.  This
    decouples business logic from provider SDK changes and makes unit
    testing straightforward — any object with ``generate`` and
    ``agenerate`` methods satisfies the protocol.
    """

    @property
    def provider_name(self) -> str:
        """Human-readable provider identifier (e.g. ``"gemini"``)."""
        ...

    @property
    def model(self) -> str:
        """Active model identifier."""
        ...

    def generate(self, request: LLMRequest) -> LLMResponse:
        """Execute a synchronous LLM call.

        Args:
            request: Fully-populated ``LLMRequest``.

        Returns:
            Normalised ``LLMResponse``.

        Raises:
            LLMError: Any subclass on provider-side failure.
        """
        ...

    async def agenerate(self, request: LLMRequest) -> LLMResponse:
        """Execute an asynchronous LLM call.

        Args:
            request: Fully-populated ``LLMRequest``.

        Returns:
            Normalised ``LLMResponse``.

        Raises:
            LLMError: Any subclass on provider-side failure.
        """
        ...


# ===========================================================================
# Abstract base class — shared plumbing for concrete adapters
# ===========================================================================


class LLMProviderBase(ABC):
    """Abstract base class providing retry, timing, and secret-safe logging.

    Concrete adapters must implement ``_call()`` and ``_acall()``.
    The public ``generate()`` / ``agenerate()`` methods wrap those with
    the retry loop, duration measurement, and structured logging.

    Instantiation example (done by the factory, not by agents)::

        config = ProviderConfig(provider="gemini", model="gemini-2.0-flash",
                                api_key="…", retry_policy=RetryPolicy(max_attempts=3))
        adapter = GeminiAdapter(config)

    Usage by an agent::

        response: LLMResponse = provider.generate(
            LLMRequest(messages=[LLMMessage.user("Summarise this test case.")])
        )
    """

    def __init__(self, config: ProviderConfig) -> None:
        self.config = config
        self._log = get_logger(f"llm.{config.provider}")

    # ------------------------------------------------------------------
    # Public interface (satisfies LLMProviderProtocol)
    # ------------------------------------------------------------------

    @property
    def provider_name(self) -> str:
        """Human-readable provider identifier."""
        return self.config.provider

    @property
    def model(self) -> str:
        """Active model identifier."""
        return self.config.model

    def generate(self, request: LLMRequest) -> LLMResponse:
        """Synchronous call with retry loop and secret-safe logging."""
        self._log_request(request)
        response = self._execute_with_retry(request)
        self._log_response(response)
        return response

    async def agenerate(self, request: LLMRequest) -> LLMResponse:
        """Asynchronous call with retry loop and secret-safe logging."""
        self._log_request(request)
        response = await self._aexecute_with_retry(request)
        self._log_response(response)
        return response

    # ------------------------------------------------------------------
    # Methods concrete adapters must implement
    # ------------------------------------------------------------------

    @abstractmethod
    def _call(self, request: LLMRequest) -> LLMResponse:
        """Make one synchronous SDK call.  No retry logic here.

        Args:
            request: The ``LLMRequest`` to send.

        Returns:
            Raw ``LLMResponse`` from the SDK.

        Raises:
            LLMError subclass on any failure.
        """

    @abstractmethod
    async def _acall(self, request: LLMRequest) -> LLMResponse:
        """Make one asynchronous SDK call.  No retry logic here."""

    # ------------------------------------------------------------------
    # Retry machinery
    # ------------------------------------------------------------------

    def _execute_with_retry(self, request: LLMRequest) -> LLMResponse:
        policy = self.config.retry_policy
        last_exc: Exception = RuntimeError("No attempts made")

        for attempt in range(1, policy.max_attempts + 1):
            try:
                start = time.perf_counter()
                response = self._call(request)
                elapsed = time.perf_counter() - start
                # Stamp latency if the adapter didn't set it.
                if response.latency_seconds == 0.0:
                    response = response.model_copy(update={"latency_seconds": elapsed})
                return response
            except policy.retryable_errors as exc:
                last_exc = exc
                if attempt < policy.max_attempts:
                    delay = policy.base_delay_s * (policy.backoff_factor ** (attempt - 1))
                    self._log.warning(
                        "Retryable error on attempt %d/%d: %s — retrying in %.1fs",
                        attempt,
                        policy.max_attempts,
                        type(exc).__name__,
                        delay,
                    )
                    time.sleep(delay)
            except LLMError:
                raise  # non-retryable — propagate immediately
            except Exception as exc:
                raise LLMError(
                    f"Unexpected error from {self.config.provider}: {exc}",
                    details={"provider": self.config.provider, "model": self.config.model},
                ) from exc

        raise LLMRetryExhaustedError(
            f"{self.config.provider} failed after {policy.max_attempts} attempts",
            attempts=policy.max_attempts,
            last_error=last_exc,
            details={"provider": self.config.provider, "model": self.config.model},
        )

    async def _aexecute_with_retry(self, request: LLMRequest) -> LLMResponse:
        policy = self.config.retry_policy
        last_exc: Exception = RuntimeError("No attempts made")

        for attempt in range(1, policy.max_attempts + 1):
            try:
                start = time.perf_counter()
                response = await self._acall(request)
                elapsed = time.perf_counter() - start
                if response.latency_seconds == 0.0:
                    response = response.model_copy(update={"latency_seconds": elapsed})
                return response
            except policy.retryable_errors as exc:
                last_exc = exc
                if attempt < policy.max_attempts:
                    delay = policy.base_delay_s * (policy.backoff_factor ** (attempt - 1))
                    self._log.warning(
                        "Retryable error on attempt %d/%d: %s — retrying in %.1fs",
                        attempt,
                        policy.max_attempts,
                        type(exc).__name__,
                        delay,
                    )
                    await asyncio.sleep(delay)
            except LLMError:
                raise
            except Exception as exc:
                raise LLMError(
                    f"Unexpected error from {self.config.provider}: {exc}",
                    details={"provider": self.config.provider, "model": self.config.model},
                ) from exc

        raise LLMRetryExhaustedError(
            f"{self.config.provider} failed after {policy.max_attempts} attempts",
            attempts=policy.max_attempts,
            last_error=last_exc,
            details={"provider": self.config.provider, "model": self.config.model},
        )

    # ------------------------------------------------------------------
    # Secret-safe structured logging
    # ------------------------------------------------------------------

    def _log_request(self, request: LLMRequest) -> None:
        model = request.model or self.config.model
        n_messages = len(request.messages)
        # Last user message — truncated to 120 chars for context in logs.
        last_user = next(
            (m.content[:120] for m in reversed(request.messages) if m.role == "user"),
            "<no user message>",
        )
        self._log.info(
            "LLM request: provider=%s model=%s messages=%d structured=%s | %s…",
            self.config.provider,
            model,
            n_messages,
            request.output_schema is not None,
            last_user,
        )

    def _log_response(self, response: LLMResponse) -> None:
        self._log.info(
            "LLM response: provider=%s model=%s tokens=%s latency=%.3fs | %s…",
            response.provider,
            response.model,
            response.usage.get("total_tokens", "?"),
            response.latency_seconds,
            response.content[:120],
        )
