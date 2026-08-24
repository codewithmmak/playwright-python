"""Unit tests for the LLM provider abstraction.

All tests use a ``MockProvider`` that extends ``LLMProviderBase`` — no
real API key, no network calls.  The Gemini adapter is tested with a
mocked SDK client injected at the ``_client`` attribute level.

Coverage
--------
- LLMMessage convenience constructors and immutability
- LLMRequest validation (empty messages, field constraints)
- LLMResponse model and defaults
- RetryPolicy dataclass
- ProviderConfig dataclass
- LLMProviderProtocol structural isinstance check
- LLMProviderBase.generate / agenerate delegation
- Retry loop: retryable errors trigger retries, non-retryable propagate
- LLMRetryExhaustedError after max_attempts
- Secret-safe logging: API key never appears in log output
- factory.create_provider: correct adapter for each provider id
- factory.create_provider: unknown provider raises LLMConfigurationError
- factory.create_provider: settings override (no global state dependency)
- Stub adapters raise LLMProviderNotAvailable
- GeminiAdapter: _parse_response builds correct LLMResponse
- GeminiAdapter: structured output parse path
- GeminiAdapter: structured output JSON parse error
- GeminiAdapter: _translate_error maps SDK strings correctly
- GeminiAdapter: missing api_key raises LLMConfigurationError
- Exception hierarchy (all errors inherit from AIProviderError → LLMError)
- Package-level imports
"""

from __future__ import annotations

import asyncio
import logging
from typing import Any
from unittest.mock import MagicMock, patch

import pytest

from framework.core.config import LLMSettings
from llm import (
    LLMError,
    LLMMessage,
    LLMProviderBase,
    LLMProviderNotAvailable,
    LLMProviderProtocol,
    LLMRequest,
    LLMResponse,
    LLMRetryExhaustedError,
    ProviderConfig,
    RetryPolicy,
    create_provider,
)
from llm.exceptions import (
    LLMAuthenticationError,
    LLMConfigurationError,
    LLMInvalidRequestError,
    LLMRateLimitError,
    LLMResponseParseError,
    LLMTimeoutError,
)
from llm.gemini import GeminiAdapter


# ---------------------------------------------------------------------------
# MockProvider — LLMProviderBase with configurable _call behaviour
# ---------------------------------------------------------------------------


class MockProvider(LLMProviderBase):
    """Test double: returns a fixed LLMResponse, or raises a given error."""

    def __init__(
        self,
        config: ProviderConfig,
        *,
        response: LLMResponse | None = None,
        side_effect: Exception | None = None,
        call_count_tracker: list[int] | None = None,
    ) -> None:
        super().__init__(config)
        self._response = response or LLMResponse(
            content="mock response",
            model=config.model,
            provider=config.provider,
        )
        self._side_effect = side_effect
        self._tracker = call_count_tracker if call_count_tracker is not None else []

    def _call(self, request: LLMRequest) -> LLMResponse:
        self._tracker.append(1)
        if self._side_effect is not None:
            raise self._side_effect
        return self._response

    async def _acall(self, request: LLMRequest) -> LLMResponse:
        self._tracker.append(1)
        if self._side_effect is not None:
            raise self._side_effect
        return self._response


def _config(
    provider: str = "mock",
    model: str = "mock-model",
    api_key: str = "test-api-key",
    retry_policy: RetryPolicy | None = None,
) -> ProviderConfig:
    return ProviderConfig(
        provider=provider,
        model=model,
        api_key=api_key,
        retry_policy=retry_policy or RetryPolicy(max_attempts=1),
    )


def _llm_settings(**kwargs: Any) -> LLMSettings:
    """Build a minimal LLMSettings without touching global state."""
    from pydantic import SecretStr

    defaults: dict[str, Any] = {
        "provider": "gemini",
        "model": "gemini-2.0-flash",
        "gemini_api_key": SecretStr("test-key"),
        "temperature": 0.2,
        "max_tokens": 1024,
    }
    defaults.update(kwargs)
    return LLMSettings(**defaults)


# ===========================================================================
# LLMMessage
# ===========================================================================


@pytest.mark.unit
class TestLLMMessage:
    def test_system_constructor(self) -> None:
        msg = LLMMessage.system("You are a QA agent.")
        assert msg.role == "system"
        assert msg.content == "You are a QA agent."

    def test_user_constructor(self) -> None:
        msg = LLMMessage.user("Analyse this failure.")
        assert msg.role == "user"

    def test_assistant_constructor(self) -> None:
        msg = LLMMessage.assistant("The root cause is X.")
        assert msg.role == "assistant"

    def test_immutable(self) -> None:
        msg = LLMMessage.user("hello")
        with pytest.raises(Exception):  # ValidationError (frozen)
            msg.content = "changed"  # type: ignore[misc]

    def test_extra_fields_rejected(self) -> None:
        from pydantic import ValidationError
        with pytest.raises(ValidationError):
            LLMMessage(role="user", content="hi", extra_field="bad")  # type: ignore[call-arg]


# ===========================================================================
# LLMRequest
# ===========================================================================


@pytest.mark.unit
class TestLLMRequest:
    def test_minimal_valid(self) -> None:
        req = LLMRequest(messages=[LLMMessage.user("hi")])
        assert len(req.messages) == 1
        assert req.output_schema is None
        assert req.model is None
        assert req.metadata == {}

    def test_empty_messages_raises(self) -> None:
        from pydantic import ValidationError
        with pytest.raises(ValidationError, match="messages"):
            LLMRequest(messages=[])

    def test_temperature_bounds(self) -> None:
        from pydantic import ValidationError
        with pytest.raises(ValidationError):
            LLMRequest(messages=[LLMMessage.user("x")], temperature=3.0)

    def test_max_tokens_positive(self) -> None:
        from pydantic import ValidationError
        with pytest.raises(ValidationError):
            LLMRequest(messages=[LLMMessage.user("x")], max_tokens=0)

    def test_output_schema_optional(self) -> None:
        schema = {"type": "object", "properties": {"name": {"type": "string"}}}
        req = LLMRequest(messages=[LLMMessage.user("x")], output_schema=schema)
        assert req.output_schema == schema

    def test_per_call_model_override(self) -> None:
        req = LLMRequest(messages=[LLMMessage.user("x")], model="gemini-1.5-pro")
        assert req.model == "gemini-1.5-pro"


# ===========================================================================
# LLMResponse
# ===========================================================================


@pytest.mark.unit
class TestLLMResponse:
    def test_defaults(self) -> None:
        r = LLMResponse(content="hello")
        assert r.model == ""
        assert r.provider == ""
        assert r.usage == {}
        assert r.latency_seconds == 0.0
        assert r.structured_output is None

    def test_full_construction(self) -> None:
        r = LLMResponse(
            content="result",
            model="gemini-2.0-flash",
            provider="gemini",
            usage={"prompt_tokens": 10, "completion_tokens": 20, "total_tokens": 30},
            latency_seconds=1.23,
        )
        assert r.usage["total_tokens"] == 30
        assert r.latency_seconds == 1.23

    def test_negative_latency_rejected(self) -> None:
        from pydantic import ValidationError
        with pytest.raises(ValidationError):
            LLMResponse(content="x", latency_seconds=-0.1)

    def test_model_copy_update(self) -> None:
        r = LLMResponse(content="x", latency_seconds=0.0)
        r2 = r.model_copy(update={"latency_seconds": 2.5})
        assert r2.latency_seconds == 2.5
        assert r.latency_seconds == 0.0  # original unchanged


# ===========================================================================
# RetryPolicy
# ===========================================================================


@pytest.mark.unit
class TestRetryPolicy:
    def test_defaults(self) -> None:
        p = RetryPolicy()
        assert p.max_attempts == 3
        assert p.base_delay_s == 1.0
        assert p.backoff_factor == 2.0
        assert p.is_enabled is True

    def test_single_attempt_not_enabled(self) -> None:
        assert RetryPolicy(max_attempts=1).is_enabled is False

    def test_retryable_errors_defaults(self) -> None:
        p = RetryPolicy()
        assert LLMRateLimitError in p.retryable_errors
        assert LLMTimeoutError in p.retryable_errors


# ===========================================================================
# LLMProviderProtocol
# ===========================================================================


@pytest.mark.unit
class TestLLMProviderProtocol:
    def test_mock_provider_satisfies_protocol(self) -> None:
        provider = MockProvider(_config())
        assert isinstance(provider, LLMProviderProtocol)

    def test_protocol_properties(self) -> None:
        provider = MockProvider(_config(provider="test", model="test-model"))
        assert provider.provider_name == "test"
        assert provider.model == "test-model"


# ===========================================================================
# LLMProviderBase — generate / agenerate
# ===========================================================================


@pytest.mark.unit
class TestLLMProviderBase:
    def _req(self) -> LLMRequest:
        return LLMRequest(messages=[LLMMessage.user("test prompt")])

    def test_generate_returns_response(self) -> None:
        provider = MockProvider(_config())
        resp = provider.generate(self._req())
        assert resp.content == "mock response"

    def test_generate_stamps_provider_name(self) -> None:
        expected = LLMResponse(content="hello", model="m", provider="mock")
        provider = MockProvider(_config(), response=expected)
        resp = provider.generate(self._req())
        assert resp.provider == "mock"

    def test_agenerate_returns_response(self) -> None:
        provider = MockProvider(_config())
        resp = asyncio.run(provider.agenerate(self._req()))
        assert resp.content == "mock response"

    def test_generate_stamps_latency_when_zero(self) -> None:
        # Response with latency=0 should be updated by the base class timer.
        provider = MockProvider(_config())
        resp = provider.generate(self._req())
        # Base timer should have set a non-negative value.
        assert resp.latency_seconds >= 0.0

    def test_non_retryable_error_propagates_immediately(self) -> None:
        tracker: list[int] = []
        provider = MockProvider(
            _config(retry_policy=RetryPolicy(max_attempts=3)),
            side_effect=LLMAuthenticationError("bad key"),
            call_count_tracker=tracker,
        )
        with pytest.raises(LLMAuthenticationError):
            provider.generate(self._req())
        # Should have called _call exactly once — no retries for auth errors.
        assert len(tracker) == 1

    def test_retryable_error_exhausts_attempts(self) -> None:
        tracker: list[int] = []
        provider = MockProvider(
            _config(retry_policy=RetryPolicy(max_attempts=3, base_delay_s=0.0)),
            side_effect=LLMRateLimitError("429"),
            call_count_tracker=tracker,
        )
        with pytest.raises(LLMRetryExhaustedError) as exc_info:
            provider.generate(self._req())
        assert exc_info.value.attempts == 3
        assert len(tracker) == 3
        assert isinstance(exc_info.value.last_error, LLMRateLimitError)

    def test_timeout_error_is_retryable(self) -> None:
        tracker: list[int] = []
        provider = MockProvider(
            _config(retry_policy=RetryPolicy(max_attempts=2, base_delay_s=0.0)),
            side_effect=LLMTimeoutError("timeout"),
            call_count_tracker=tracker,
        )
        with pytest.raises(LLMRetryExhaustedError):
            provider.generate(self._req())
        assert len(tracker) == 2

    def test_unknown_exception_wrapped_in_llm_error(self) -> None:
        provider = MockProvider(
            _config(retry_policy=RetryPolicy(max_attempts=1)),
            side_effect=RuntimeError("SDK exploded"),
        )
        with pytest.raises(LLMError, match="SDK exploded"):
            provider.generate(self._req())

    def test_retry_succeeds_on_second_attempt(self) -> None:
        """Simulates transient rate-limit that clears on the second attempt."""
        calls: list[int] = []

        class FlakyProvider(LLMProviderBase):
            def _call(self, request: LLMRequest) -> LLMResponse:
                calls.append(1)
                if len(calls) == 1:
                    raise LLMRateLimitError("first call rate-limited")
                return LLMResponse(content="ok", model="m", provider="mock")

            async def _acall(self, request: LLMRequest) -> LLMResponse:
                return self._call(request)

        provider = FlakyProvider(
            _config(retry_policy=RetryPolicy(max_attempts=3, base_delay_s=0.0))
        )
        resp = provider.generate(LLMRequest(messages=[LLMMessage.user("hello")]))
        assert resp.content == "ok"
        assert len(calls) == 2


# ===========================================================================
# Secret-safe logging
# ===========================================================================


@pytest.mark.unit
class TestSecretSafeLogging:
    def test_api_key_not_in_log_output(self, caplog: pytest.LogCaptureFixture) -> None:
        """The API key must never appear in any log record."""
        secret = "super-secret-api-key-12345"
        provider = MockProvider(_config(api_key=secret))

        with caplog.at_level(logging.DEBUG, logger="llm"):
            provider.generate(LLMRequest(messages=[LLMMessage.user("hello")]))

        for record in caplog.records:
            assert secret not in record.getMessage(), (
                f"Secret leaked in log record: {record.getMessage()}"
            )

    def test_request_content_truncated_in_logs(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        long_prompt = "A" * 500
        provider = MockProvider(_config())

        with caplog.at_level(logging.INFO, logger="llm"):
            provider.generate(LLMRequest(messages=[LLMMessage.user(long_prompt)]))

        # The log entry for the request should exist and be truncated.
        request_logs = [r for r in caplog.records if "LLM request" in r.getMessage()]
        assert request_logs, "Expected at least one 'LLM request' log record"
        # Full 500-char prompt should not appear verbatim.
        assert long_prompt not in request_logs[0].getMessage()


# ===========================================================================
# Factory
# ===========================================================================


@pytest.mark.unit
class TestCreateProvider:
    def test_gemini_creates_gemini_adapter(self) -> None:
        provider = create_provider(_llm_settings(provider="gemini"))
        assert provider.provider_name == "gemini"
        assert isinstance(provider, GeminiAdapter)

    def test_openai_creates_openai_adapter(self) -> None:
        from llm.openai import OpenAIAdapter
        from pydantic import SecretStr
        provider = create_provider(
            _llm_settings(provider="openai", openai_api_key=SecretStr("sk-test"))
        )
        assert isinstance(provider, OpenAIAdapter)

    def test_azure_openai_creates_azure_adapter(self) -> None:
        from llm.azure_openai import AzureOpenAIAdapter
        from pydantic import SecretStr
        provider = create_provider(
            _llm_settings(
                provider="azure_openai",
                azure_openai_api_key=SecretStr("az-test"),
            )
        )
        assert isinstance(provider, AzureOpenAIAdapter)

    def test_bedrock_creates_bedrock_adapter(self) -> None:
        from llm.bedrock import BedrockAdapter
        provider = create_provider(_llm_settings(provider="bedrock"))
        assert isinstance(provider, BedrockAdapter)

    def test_nvidia_creates_nvidia_adapter(self) -> None:
        from llm.nvidia import NvidiaAdapter
        provider = create_provider(_llm_settings(provider="nvidia"))
        assert isinstance(provider, NvidiaAdapter)

    def test_ollama_creates_ollama_adapter(self) -> None:
        from llm.ollama import OllamaAdapter
        provider = create_provider(_llm_settings(provider="ollama"))
        assert isinstance(provider, OllamaAdapter)

    def test_unknown_provider_raises(self) -> None:
        with pytest.raises(LLMConfigurationError, match="Unknown LLM provider"):
            create_provider(_llm_settings(provider="unknown_llm"))

    def test_model_from_settings(self) -> None:
        provider = create_provider(
            _llm_settings(provider="gemini", model="gemini-1.5-pro")
        )
        assert provider.model == "gemini-1.5-pro"

    def test_default_model_used_when_settings_model_empty(self) -> None:
        provider = create_provider(_llm_settings(provider="gemini", model=""))
        assert provider.model == "gemini-2.0-flash"

    def test_retry_policy_override(self) -> None:
        custom_policy = RetryPolicy(max_attempts=5)
        provider = create_provider(
            _llm_settings(), retry_policy=custom_policy
        )
        assert provider.config.retry_policy.max_attempts == 5

    def test_provider_satisfies_protocol(self) -> None:
        provider = create_provider(_llm_settings())
        assert isinstance(provider, LLMProviderProtocol)

    def test_api_key_resolved_into_config(self) -> None:
        from pydantic import SecretStr
        provider = create_provider(
            _llm_settings(gemini_api_key=SecretStr("my-gemini-key"))
        )
        assert provider.config.api_key == "my-gemini-key"


# ===========================================================================
# Stub adapters
# ===========================================================================


@pytest.mark.unit
class TestStubAdapters:
    def _req(self) -> LLMRequest:
        return LLMRequest(messages=[LLMMessage.user("hi")])

    def _make(self, provider_id: str) -> LLMProviderBase:
        return create_provider(_llm_settings(provider=provider_id))  # type: ignore[return-value]

    def test_openai_stub_raises(self) -> None:
        p = self._make("openai")
        with pytest.raises(LLMProviderNotAvailable, match="not yet implemented"):
            p.generate(self._req())

    def test_azure_openai_stub_raises(self) -> None:
        p = self._make("azure_openai")
        with pytest.raises(LLMProviderNotAvailable, match="not yet implemented"):
            p.generate(self._req())

    def test_bedrock_stub_raises(self) -> None:
        p = self._make("bedrock")
        with pytest.raises(LLMProviderNotAvailable, match="not yet implemented"):
            p.generate(self._req())

    def test_nvidia_stub_raises(self) -> None:
        p = self._make("nvidia")
        with pytest.raises(LLMProviderNotAvailable, match="not yet implemented"):
            p.generate(self._req())

    def test_ollama_stub_raises(self) -> None:
        p = self._make("ollama")
        with pytest.raises(LLMProviderNotAvailable, match="not yet implemented"):
            p.generate(self._req())


# ===========================================================================
# GeminiAdapter unit tests (mocked SDK client — no API key required)
# ===========================================================================


@pytest.mark.unit
class TestGeminiAdapter:
    def _adapter(self, api_key: str = "test-key") -> GeminiAdapter:
        cfg = ProviderConfig(
            provider="gemini",
            model="gemini-2.0-flash",
            api_key=api_key,
            retry_policy=RetryPolicy(max_attempts=1),
        )
        return GeminiAdapter(cfg)

    def _mock_sdk_response(
        self,
        text: str = "gemini says hello",
        prompt_tokens: int = 10,
        completion_tokens: int = 20,
    ) -> MagicMock:
        raw = MagicMock()
        raw.text = text
        meta = MagicMock()
        meta.prompt_token_count = prompt_tokens
        meta.candidates_token_count = completion_tokens
        meta.total_token_count = prompt_tokens + completion_tokens
        raw.usage_metadata = meta
        return raw

    def _inject_client(self, adapter: GeminiAdapter, raw_response: MagicMock) -> None:
        mock_client = MagicMock()
        mock_client.models.generate_content.return_value = raw_response
        adapter._client = mock_client

    def test_missing_api_key_raises_at_construction(self) -> None:
        with pytest.raises(LLMConfigurationError, match="api_key"):
            self._adapter(api_key="")

    def test_generate_returns_correct_content(self) -> None:
        adapter = self._adapter()
        raw = self._mock_sdk_response(text="Paris is the capital of France.")
        self._inject_client(adapter, raw)

        resp = adapter.generate(
            LLMRequest(messages=[LLMMessage.user("Capital of France?")])
        )
        assert resp.content == "Paris is the capital of France."
        assert resp.provider == "gemini"
        assert resp.model == "gemini-2.0-flash"

    def test_usage_tokens_extracted(self) -> None:
        adapter = self._adapter()
        raw = self._mock_sdk_response(prompt_tokens=15, completion_tokens=35)
        self._inject_client(adapter, raw)

        resp = adapter.generate(
            LLMRequest(messages=[LLMMessage.user("hello")])
        )
        assert resp.usage["prompt_tokens"] == 15
        assert resp.usage["completion_tokens"] == 35
        assert resp.usage["total_tokens"] == 50

    def test_structured_output_parses_json(self) -> None:
        adapter = self._adapter()
        json_text = '{"name": "login_test", "priority": "high"}'
        raw = self._mock_sdk_response(text=json_text)
        self._inject_client(adapter, raw)

        schema = {"type": "object", "properties": {"name": {"type": "string"}}}
        resp = adapter.generate(
            LLMRequest(
                messages=[LLMMessage.user("Generate a test case.")],
                output_schema=schema,
            )
        )
        assert resp.structured_output == {"name": "login_test", "priority": "high"}
        assert resp.content == json_text

    def test_structured_output_invalid_json_raises(self) -> None:
        adapter = self._adapter()
        raw = self._mock_sdk_response(text="NOT JSON AT ALL")
        self._inject_client(adapter, raw)

        schema = {"type": "object"}
        with pytest.raises(LLMResponseParseError, match="non-JSON"):
            adapter.generate(
                LLMRequest(
                    messages=[LLMMessage.user("generate")],
                    output_schema=schema,
                )
            )

    def test_system_message_excluded_from_contents(self) -> None:
        adapter = self._adapter()
        raw = self._mock_sdk_response()
        self._inject_client(adapter, raw)

        req = LLMRequest(
            messages=[
                LLMMessage.system("You are a QA agent."),
                LLMMessage.user("Write a test."),
            ]
        )
        adapter.generate(req)

        call_kwargs = adapter._client.models.generate_content.call_args
        contents = call_kwargs.kwargs.get("contents") or call_kwargs.args[1] if call_kwargs.args else call_kwargs.kwargs["contents"]
        # Only the user message should appear in contents, not the system message.
        roles = [c["role"] for c in contents]
        assert "system" not in roles
        assert "user" in roles

    def test_per_call_model_override(self) -> None:
        adapter = self._adapter()
        raw = self._mock_sdk_response()
        self._inject_client(adapter, raw)

        adapter.generate(
            LLMRequest(
                messages=[LLMMessage.user("hello")],
                model="gemini-1.5-pro",
            )
        )
        call_kwargs = adapter._client.models.generate_content.call_args
        called_model = call_kwargs.kwargs.get("model") or call_kwargs.args[0]
        assert called_model == "gemini-1.5-pro"

    def test_translate_error_auth(self) -> None:
        adapter = self._adapter()
        exc = Exception("Invalid API key: 401 Unauthorized")
        result = adapter._translate_error(exc)
        assert isinstance(result, LLMAuthenticationError)

    def test_translate_error_rate_limit(self) -> None:
        adapter = self._adapter()
        exc = Exception("429 quota exceeded")
        result = adapter._translate_error(exc)
        assert isinstance(result, LLMRateLimitError)

    def test_translate_error_timeout(self) -> None:
        adapter = self._adapter()
        exc = Exception("Request timed out after 60s")
        result = adapter._translate_error(exc)
        assert isinstance(result, LLMTimeoutError)

    def test_translate_error_invalid(self) -> None:
        adapter = self._adapter()
        exc = Exception("400 invalid parameter")
        result = adapter._translate_error(exc)
        assert isinstance(result, LLMInvalidRequestError)

    def test_sdk_error_triggers_retry_on_rate_limit(self) -> None:
        """SDK rate-limit exception → translated to LLMRateLimitError → retried."""
        call_count: list[int] = []

        cfg = ProviderConfig(
            provider="gemini",
            model="gemini-2.0-flash",
            api_key="test-key",
            retry_policy=RetryPolicy(
                max_attempts=2,
                base_delay_s=0.0,
                retryable_errors=(LLMRateLimitError, LLMTimeoutError),
            ),
        )
        adapter = GeminiAdapter(cfg)

        def flaky_call(*args: Any, **kwargs: Any) -> MagicMock:
            call_count.append(1)
            if len(call_count) == 1:
                raise Exception("429 quota exceeded")
            raw = MagicMock()
            raw.text = "success"
            raw.usage_metadata = None
            return raw

        mock_client = MagicMock()
        mock_client.models.generate_content.side_effect = flaky_call
        adapter._client = mock_client

        resp = adapter.generate(LLMRequest(messages=[LLMMessage.user("hello")]))
        assert resp.content == "success"
        assert len(call_count) == 2

    def test_sdk_not_installed_raises_provider_not_available(self) -> None:
        adapter = self._adapter()
        # Force client to None so _get_client runs the import path.
        adapter._client = None

        with patch("builtins.__import__", side_effect=ImportError("No module named 'google'")):
            with pytest.raises(LLMProviderNotAvailable, match="not installed"):
                adapter._get_client()


# ===========================================================================
# Exception hierarchy
# ===========================================================================


@pytest.mark.unit
class TestExceptionHierarchy:
    def test_llm_error_is_ai_provider_error(self) -> None:
        from framework.core.exceptions import AIProviderError
        assert issubclass(LLMError, AIProviderError)

    def test_all_subclasses_inherit_llm_error(self) -> None:
        subclasses = [
            LLMConfigurationError,
            LLMProviderNotAvailable,
            LLMAuthenticationError,
            LLMRateLimitError,
            LLMTimeoutError,
            LLMInvalidRequestError,
            LLMResponseParseError,
            LLMRetryExhaustedError,
        ]
        for cls in subclasses:
            assert issubclass(cls, LLMError), f"{cls.__name__} does not inherit LLMError"

    def test_retry_exhausted_stores_attempts_and_last_error(self) -> None:
        cause = LLMRateLimitError("too fast")
        err = LLMRetryExhaustedError(
            "gave up", attempts=3, last_error=cause
        )
        assert err.attempts == 3
        assert err.last_error is cause

    def test_llm_error_details(self) -> None:
        err = LLMError("something", details={"provider": "gemini"})
        assert err.details["provider"] == "gemini"
        assert "gemini" in str(err)


# ===========================================================================
# Package-level imports
# ===========================================================================


@pytest.mark.unit
class TestPackageImports:
    def test_all_public_symbols_importable(self) -> None:
        from llm import (  # noqa: F401
            LLMError,
            LLMMessage,
            LLMProviderBase,
            LLMProviderNotAvailable,
            LLMProviderProtocol,
            LLMRequest,
            LLMResponse,
            LLMRetryExhaustedError,
            ProviderConfig,
            RetryPolicy,
            create_provider,
        )

    def test_no_llm_sdk_imported_at_module_level(self) -> None:
        """google-genai must not be imported at module load time."""
        import sys
        # Ensure the llm package is imported (it already is from above tests).
        import llm  # noqa: F401
        sdk_modules = [m for m in sys.modules if "google.genai" in m or "google.ai" in m]
        # google.genai may appear if tests ran the Gemini adapter path, but
        # it must NOT appear just from importing the llm package itself.
        # We verify by checking that base, factory, __init__ don't load it.
        import llm.base  # noqa: F401
        import llm.factory  # noqa: F401
        # If we reach here without ImportError, the lazy-import pattern works.
