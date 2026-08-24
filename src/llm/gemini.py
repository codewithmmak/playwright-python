"""Google Gemini adapter — fully implemented.

The ``google-genai`` SDK is imported lazily inside ``_call()`` and
``_acall()`` so this module is importable even when the SDK is not
installed.  ``LLMProviderNotAvailable`` is raised at call-time when
the SDK is missing.

Configuration
-------------
Required
    ``QA_LLM__PROVIDER=gemini``
    ``GEMINI_API_KEY=<your-key>`` (or ``QA_LLM__GEMINI_API_KEY``)

Optional
    ``QA_LLM__MODEL=gemini-2.0-flash``   (default: ``gemini-2.0-flash``)
    ``QA_LLM__TEMPERATURE=0.2``
    ``QA_LLM__MAX_TOKENS=4096``

Structured output
-----------------
When ``LLMRequest.output_schema`` is set, the adapter passes
``response_mime_type="application/json"`` and the schema to the SDK.
The raw JSON text is parsed and stored in ``LLMResponse.structured_output``.
"""

from __future__ import annotations

import json
import time
from typing import TYPE_CHECKING, Any

from llm.base import LLMProviderBase, LLMRequest, LLMResponse, ProviderConfig
from llm.exceptions import (
    LLMAuthenticationError,
    LLMConfigurationError,
    LLMInvalidRequestError,
    LLMProviderNotAvailable,
    LLMRateLimitError,
    LLMResponseParseError,
    LLMTimeoutError,
)

if TYPE_CHECKING:
    # Only used for type annotations — never executed at runtime unless
    # google-genai is actually installed.
    import google.genai as genai
    from google.genai import types as genai_types

_DEFAULT_MODEL = "gemini-2.0-flash"


class GeminiAdapter(LLMProviderBase):
    """Fully-implemented Google Gemini provider adapter.

    This adapter wraps the ``google-genai`` Python SDK.  It is the only
    place in the framework that imports ``google.genai``; agents and
    business logic must never import it directly.
    """

    def __init__(self, config: ProviderConfig) -> None:
        super().__init__(config)
        if not config.api_key:
            raise LLMConfigurationError(
                "GeminiAdapter requires a non-empty api_key. "
                "Set GEMINI_API_KEY or QA_LLM__GEMINI_API_KEY.",
                details={"provider": "gemini"},
            )
        self._client: Any = None  # lazily initialised on first call

    # ------------------------------------------------------------------
    # Lazy SDK initialisation
    # ------------------------------------------------------------------

    def _get_client(self) -> Any:
        """Return (and cache) the google.genai.Client instance."""
        if self._client is not None:
            return self._client
        try:
            import google.genai as genai  # noqa: PLC0415
        except ImportError as exc:
            raise LLMProviderNotAvailable(
                "google-genai SDK is not installed. "
                "Install it with: pip install google-genai",
                details={"provider": "gemini"},
            ) from exc

        self._client = genai.Client(api_key=self.config.api_key)
        self._log.debug("Gemini client initialised (model=%s)", self.config.model)
        return self._client

    # ------------------------------------------------------------------
    # Request helpers
    # ------------------------------------------------------------------

    def _build_contents(self, request: LLMRequest) -> list[dict[str, Any]]:
        """Convert LLMMessages into the format the Gemini SDK expects."""
        # Gemini uses "user" and "model" roles; system instructions are
        # passed separately via system_instruction.
        contents: list[dict[str, Any]] = []
        for msg in request.messages:
            if msg.role == "system":
                # System messages are handled via system_instruction below.
                continue
            role = "model" if msg.role == "assistant" else "user"
            contents.append({"role": role, "parts": [{"text": msg.content}]})
        return contents

    def _extract_system(self, request: LLMRequest) -> str | None:
        """Return the first system message content, or None."""
        for msg in request.messages:
            if msg.role == "system":
                return msg.content
        return None

    def _build_generate_config(
        self, request: LLMRequest
    ) -> dict[str, Any]:
        """Build the ``config`` dict for ``generate_content``."""
        temperature = request.temperature if request.temperature is not None else self.config.temperature
        max_tokens = request.max_tokens if request.max_tokens is not None else self.config.max_tokens

        cfg: dict[str, Any] = {
            "temperature": temperature,
            "max_output_tokens": max_tokens,
        }

        if request.output_schema:
            cfg["response_mime_type"] = "application/json"
            cfg["response_schema"] = request.output_schema

        # Forward any provider-specific metadata (e.g. safety settings).
        cfg.update(request.metadata)
        return cfg

    # ------------------------------------------------------------------
    # Synchronous call
    # ------------------------------------------------------------------

    def _call(self, request: LLMRequest) -> LLMResponse:
        """Execute one synchronous Gemini API call."""
        client = self._get_client()
        model = request.model or self.config.model
        contents = self._build_contents(request)
        system_instruction = self._extract_system(request)
        gen_config = self._build_generate_config(request)

        start = time.perf_counter()
        try:
            # Import types here — SDK is confirmed available after _get_client().
            from google.genai import types  # noqa: PLC0415

            config_obj = types.GenerateContentConfig(
                system_instruction=system_instruction,
                **gen_config,
            )
            raw = client.models.generate_content(
                model=model,
                contents=contents,
                config=config_obj,
            )
        except Exception as exc:
            raise self._translate_error(exc) from exc

        elapsed = time.perf_counter() - start
        return self._parse_response(raw, model=model, elapsed=elapsed, request=request)

    # ------------------------------------------------------------------
    # Asynchronous call
    # ------------------------------------------------------------------

    async def _acall(self, request: LLMRequest) -> LLMResponse:
        """Execute one asynchronous Gemini API call."""
        client = self._get_client()
        model = request.model or self.config.model
        contents = self._build_contents(request)
        system_instruction = self._extract_system(request)
        gen_config = self._build_generate_config(request)

        start = time.perf_counter()
        try:
            from google.genai import types  # noqa: PLC0415

            config_obj = types.GenerateContentConfig(
                system_instruction=system_instruction,
                **gen_config,
            )
            raw = await client.aio.models.generate_content(
                model=model,
                contents=contents,
                config=config_obj,
            )
        except Exception as exc:
            raise self._translate_error(exc) from exc

        elapsed = time.perf_counter() - start
        return self._parse_response(raw, model=model, elapsed=elapsed, request=request)

    # ------------------------------------------------------------------
    # Response parsing
    # ------------------------------------------------------------------

    def _parse_response(
        self,
        raw: Any,
        *,
        model: str,
        elapsed: float,
        request: LLMRequest,
    ) -> LLMResponse:
        """Convert a raw SDK response into a normalised ``LLMResponse``."""
        # Extract text — Gemini puts it in candidates[0].content.parts[0].text
        try:
            text: str = raw.text or ""
        except Exception:
            text = ""

        # Token usage
        usage: dict[str, int] = {}
        try:
            meta = raw.usage_metadata
            if meta:
                usage = {
                    "prompt_tokens": getattr(meta, "prompt_token_count", 0) or 0,
                    "completion_tokens": getattr(meta, "candidates_token_count", 0) or 0,
                    "total_tokens": getattr(meta, "total_token_count", 0) or 0,
                }
        except Exception:
            pass

        # Structured output — parse the JSON text when schema was requested.
        structured: dict[str, Any] | None = None
        if request.output_schema and text:
            try:
                parsed = json.loads(text)
                structured = parsed if isinstance(parsed, dict) else None
            except json.JSONDecodeError as exc:
                raise LLMResponseParseError(
                    f"Gemini returned non-JSON text for structured-output request: {exc}",
                    details={"raw_text": text[:500]},
                ) from exc

        return LLMResponse(
            content=text,
            structured_output=structured,
            model=model,
            usage=usage,
            latency_seconds=elapsed,
            provider="gemini",
        )

    # ------------------------------------------------------------------
    # Error translation
    # ------------------------------------------------------------------

    def _translate_error(self, exc: Exception) -> Exception:
        """Map SDK exceptions to the framework's LLM exception hierarchy."""
        exc_str = str(exc).lower()
        exc_type = type(exc).__name__

        # Try to detect by exception type name (avoids importing SDK exception classes).
        if "api_key" in exc_str or "unauthorized" in exc_str or "403" in exc_str or "401" in exc_str:
            return LLMAuthenticationError(
                f"Gemini authentication failed: {exc}",
                details={"provider": "gemini"},
            )
        if "quota" in exc_str or "rate" in exc_str or "429" in exc_str:
            return LLMRateLimitError(
                f"Gemini rate limit exceeded: {exc}",
                details={"provider": "gemini"},
            )
        if "timeout" in exc_str or "deadline" in exc_str or "timed out" in exc_str:
            return LLMTimeoutError(
                f"Gemini request timed out: {exc}",
                details={"provider": "gemini"},
            )
        if "invalid" in exc_str or "400" in exc_str or "token" in exc_str and "limit" in exc_str:
            return LLMInvalidRequestError(
                f"Gemini invalid request: {exc}",
                details={"provider": "gemini"},
            )
        if "not found" in exc_str or "404" in exc_str:
            return LLMInvalidRequestError(
                f"Gemini model not found: {exc}",
                details={"provider": "gemini"},
            )
        # Generic fallback — preserves the original exception as cause.
        from llm.exceptions import LLMError  # noqa: PLC0415
        return LLMError(
            f"Gemini error ({exc_type}): {exc}",
            details={"provider": "gemini"},
        )
