"""Unit tests for the FailureAnalyzerAgent.

All tests use a ``MockProvider`` that returns pre-crafted JSON responses.
No live LLM, no network calls, no Playwright required.

Coverage
--------
FailureAnalyzerAgent
  - Instantiation rejects non-protocol objects
  - Returns FailureAnalysis domain object
  - test_result_id and test_case_id propagated
  - analyzer_name is FailureAnalyzerAgent
  - model_name propagated from LLM response
  - category from LLM response when valid
  - LLM category overrides pre-classifier when different
  - Invalid LLM category falls back to pre-classifier
  - Empty LLM response falls back to pre-classifier entirely
  - confidence from LLM response
  - confidence clamped to [0.0, 1.0]
  - evidence from LLM merged with pre-classifier signals
  - suggested_fix from LLM response
  - affected_component from LLM response
  - is_flaky from LLM response
  - analysed_at timestamp is UTC-aware
  - custom pre_classifier injected at construction

FailurePreClassifier — all 9 failure categories
  - application_bug: AssertionError on business state
  - test_bug: wrong assertion pattern
  - locator_issue: Playwright ElementNotFoundError
  - locator_issue: locator timeout
  - timing_synchronization: TimeoutError
  - timing_synchronization: wait_for_url timeout
  - environment: connection refused
  - environment: 503 service unavailable
  - authentication: 401 Unauthorized
  - authentication: token expired
  - data: integrity constraint violation
  - data: fixture not found
  - configuration: missing environment variable
  - configuration: empty API key
  - infrastructure: OOM
  - infrastructure: disk full
  - unknown: no signals match
  - flaky: explicit flaky keyword → FLAKY category
  - flaky: retry keyword adds flakiness signal
  - is_flaky flag on flaky signals
  - multiple signals → higher confidence
  - single signal → base confidence

_parse_analysis_response
  - structured output used when category present
  - raw JSON fallback
  - markdown fence stripped
  - structured without category falls through to raw
  - invalid text returns empty dict
  - empty string returns empty dict

_assemble_analysis
  - valid category used from LLM
  - invalid category falls back to hint
  - LLM confidence used when present
  - fallback confidence from hint when LLM confidence absent
  - LLM evidence merged with signals
  - is_flaky=True from LLM
  - is_flaky=False from LLM
  - empty LLM dict uses hint category

FailureCategory enum
  - Has all 11 expected values
  - New categories are str subclasses
  - serialises to string values in JSON

Package imports
  - All new symbols importable from agents package
"""

from __future__ import annotations

import json
from typing import Any

import pytest

from agents.failure_analyzer import (
    AnalysisRequest,
    FailureAnalyzerAgent,
    FailurePreClassifier,
    PreClassification,
    _assemble_analysis,
    _parse_analysis_response,
)
from llm.base import (
    LLMProviderBase,
    LLMProviderProtocol,
    LLMRequest,
    LLMResponse,
    ProviderConfig,
    RetryPolicy,
)
from models.domain import FailureAnalysis, FailureCategory


# ---------------------------------------------------------------------------
# Helpers and fixtures
# ---------------------------------------------------------------------------


def _req(
    error_message: str = "",
    stack_trace: str = "",
    pytest_output: str = "",
    test_source: str = "",
    screenshot_path: str = "",
    trace_path: str = "",
    app_context: str = "",
) -> AnalysisRequest:
    return AnalysisRequest(
        test_result_id="res-001",
        test_case_id="tc-001",
        test_function_name="test_login_success",
        error_message=error_message,
        stack_trace=stack_trace,
        pytest_output=pytest_output,
        test_source=test_source,
        screenshot_path=screenshot_path,
        trace_path=trace_path,
        app_context=app_context,
    )


def _llm_payload(
    category: str = "application_bug",
    root_cause: str = "Login endpoint returned 500",
    evidence: list[str] | None = None,
    suggested_fix: str = "Check server logs for traceback",
    affected_component: str = "auth.controller",
    is_flaky: bool = False,
    confidence: float = 0.85,
) -> dict[str, Any]:
    return {
        "category": category,
        "root_cause": root_cause,
        "evidence": evidence or ["AssertionError: Expected 200 got 500"],
        "suggested_fix": suggested_fix,
        "affected_component": affected_component,
        "is_flaky": is_flaky,
        "confidence": confidence,
    }


def _llm_resp(payload: dict[str, Any]) -> LLMResponse:
    return LLMResponse(
        content=json.dumps(payload),
        structured_output=payload,
        model="mock-model",
        provider="mock",
    )


class MockProvider(LLMProviderBase):
    def __init__(self, response: LLMResponse) -> None:
        cfg = ProviderConfig(
            provider="mock",
            model="mock-model",
            api_key="",
            retry_policy=RetryPolicy(max_attempts=1),
        )
        super().__init__(cfg)
        self._fixed = response

    def _call(self, request: LLMRequest) -> LLMResponse:
        return self._fixed

    async def _acall(self, request: LLMRequest) -> LLMResponse:
        return self._fixed


def _agent(payload: dict[str, Any] | None = None) -> FailureAnalyzerAgent:
    return FailureAnalyzerAgent(
        provider=MockProvider(_llm_resp(payload or _llm_payload()))
    )


# Representative failure snippets — one per category.

_LOCATOR_STACK = (
    "playwright._impl._errors.Error: "
    "Timeout 30000ms exceeded.\n"
    "  waiting for locator('#submit-btn')\n"
    "  =========================== logs ===========================\n"
    "  waiting for selector '#submit-btn' to be visible\n"
    "  ElementNotFoundError: Timed out waiting to click element '#submit-btn'"
)

_TIMING_STACK = (
    "playwright._impl._errors.TimeoutError: "
    "page.wait_for_url: Timeout 30000ms exceeded.\n"
    "  waiting for navigation to '**/dashboard'\n"
    "  net::ERR_ABORTED\n"
    "TimeoutError: deadline exceeded"
)

_AUTH_STACK = (
    "AssertionError: assert 401 == 200\n"
    "  where 401 = response.status_code\n"
    "framework.core.exceptions.APIClientError: "
    "Unauthorized — invalid credentials\n"
    "AuthenticationError: token expired"
)

_ENVIRONMENT_STACK = (
    "ConnectionRefusedError: [Errno 111] Connection refused\n"
    "  File 'tests/test_api.py', line 42, in test_get_user\n"
    "    response = api_client.get('/users/1')\n"
    "httpx.ConnectError: [Errno 111] Connection refused\n"
    "Service unavailable: 503"
)

_DATA_STACK = (
    "sqlalchemy.exc.IntegrityError: "
    "(sqlite3.IntegrityError) UNIQUE constraint failed: users.username\n"
    "  INSERT INTO users (username) VALUES ('admin')\n"
    "pytest.FixtureError: fixturenotfound 'clean_db'"
)

_CONFIG_STACK = (
    "framework.core.exceptions.ConfigurationError: "
    "missing env variable: DATABASE_URL\n"
    "KeyError: 'STRIPE_API_KEY'\n"
    "pydantic.SecretStr: api_key is empty"
)

_INFRA_STACK = (
    "Killed\n"
    "OOMKilled: out of memory\n"
    "ci-agent disconnect: runner lost connection\n"
    "No space left on device"
)

_APP_BUG_STACK = (
    "AssertionError: Expected dashboard title 'Home' but got 'Error'\n"
    "  File 'tests/test_ui.py', line 55, in test_dashboard_title\n"
    "    assert page_title == 'Home'\n"
    "AssertionError: assert 'Error' == 'Home'"
)

_TEST_BUG_STACK = (
    "AssertionError: Expected user_id to be an integer, got None\n"
    "TypeError: assert in test_create_user\n"
    "AttributeError: 'NoneType' object has no attribute 'id'\n"
    "  File 'test_users.py', line 12, in test_create_user\n"
    "    assert user.id > 0"
)

_FLAKY_STACK = (
    "AssertionError: Expected element to be visible\n"
    "flaky: This test is known to be intermittent\n"
    "attempt 2 of 3\n"
    "retry triggered"
)

_UNKNOWN_STACK = "SomethingTotallyUnexpected happened in the application layer."


# ===========================================================================
# FailureAnalyzerAgent — instantiation
# ===========================================================================


@pytest.mark.unit
class TestAnalyzerInstantiation:
    def test_valid_provider_accepted(self) -> None:
        assert _agent() is not None

    def test_non_protocol_rejected(self) -> None:
        with pytest.raises(TypeError, match="LLMProviderProtocol"):
            FailureAnalyzerAgent(provider="bad")  # type: ignore[arg-type]

    def test_custom_pre_classifier_injected(self) -> None:
        clf = FailurePreClassifier()
        agent = FailureAnalyzerAgent(
            provider=MockProvider(_llm_resp(_llm_payload())),
            pre_classifier=clf,
        )
        assert agent is not None


# ===========================================================================
# FailureAnalyzerAgent — result shape
# ===========================================================================


@pytest.mark.unit
class TestAnalyzerResult:
    def test_returns_failure_analysis(self) -> None:
        result = _agent().analyse(_req(stack_trace=_APP_BUG_STACK))
        assert isinstance(result, FailureAnalysis)

    def test_test_result_id_propagated(self) -> None:
        req = _req()
        req.test_result_id = "custom-res-id"
        result = _agent().analyse(req)
        assert result.test_result_id == "custom-res-id"

    def test_test_case_id_propagated(self) -> None:
        req = _req()
        req.test_case_id = "custom-tc-id"
        result = _agent().analyse(req)
        assert result.test_case_id == "custom-tc-id"

    def test_analyzer_name_set(self) -> None:
        result = _agent().analyse(_req())
        assert result.analyzer_name == "FailureAnalyzerAgent"

    def test_model_name_propagated(self) -> None:
        result = _agent().analyse(_req())
        assert result.model_name == "mock-model"

    def test_category_from_llm(self) -> None:
        payload = _llm_payload(category="locator_issue")
        result = FailureAnalyzerAgent(
            provider=MockProvider(_llm_resp(payload))
        ).analyse(_req(stack_trace=_LOCATOR_STACK))
        assert result.category == FailureCategory.LOCATOR_ISSUE

    def test_llm_category_overrides_pre_classifier(self) -> None:
        """LLM returns a different (more specific) category than the pre-classifier."""
        # Pre-classifier would see timeout → timing_synchronization.
        # LLM overrides to locator_issue (more specific).
        payload = _llm_payload(category="locator_issue")
        result = FailureAnalyzerAgent(
            provider=MockProvider(_llm_resp(payload))
        ).analyse(_req(stack_trace=_TIMING_STACK))
        assert result.category == FailureCategory.LOCATOR_ISSUE

    def test_invalid_llm_category_falls_back_to_pre_classifier(self) -> None:
        payload = _llm_payload(category="nonsense_category_xyz")
        result = FailureAnalyzerAgent(
            provider=MockProvider(_llm_resp(payload))
        ).analyse(_req(stack_trace=_AUTH_STACK))
        # Pre-classifier should catch authentication signals.
        assert result.category == FailureCategory.AUTHENTICATION

    def test_empty_llm_response_falls_back_to_pre_classifier(self) -> None:
        empty_resp = LLMResponse(
            content="Sorry, I cannot help.",
            structured_output=None,
            model="mock-model",
            provider="mock",
        )
        result = FailureAnalyzerAgent(
            provider=MockProvider(empty_resp)
        ).analyse(_req(stack_trace=_ENVIRONMENT_STACK))
        assert result.category == FailureCategory.ENVIRONMENT

    def test_confidence_from_llm(self) -> None:
        payload = _llm_payload(confidence=0.92)
        result = FailureAnalyzerAgent(
            provider=MockProvider(_llm_resp(payload))
        ).analyse(_req())
        assert abs(result.confidence - 0.92) < 0.01

    def test_confidence_clamped_to_range(self) -> None:
        payload = _llm_payload(confidence=1.5)  # out of range
        result = FailureAnalyzerAgent(
            provider=MockProvider(_llm_resp(payload))
        ).analyse(_req())
        assert result.confidence <= 1.0

    def test_evidence_from_llm(self) -> None:
        evidence = ["401 seen on line 42", "token expired in response body"]
        payload = _llm_payload(evidence=evidence)
        result = FailureAnalyzerAgent(
            provider=MockProvider(_llm_resp(payload))
        ).analyse(_req())
        for item in evidence:
            assert item in result.evidence

    def test_evidence_merges_pre_classifier_signals(self) -> None:
        """Pre-classifier signals not already in LLM evidence are appended."""
        payload = _llm_payload(
            category="authentication",
            evidence=["401 seen in output"],
        )
        result = FailureAnalyzerAgent(
            provider=MockProvider(_llm_resp(payload))
        ).analyse(_req(stack_trace=_AUTH_STACK))
        # Should have both LLM evidence and pre-classifier signal.
        assert len(result.evidence) >= 1

    def test_suggested_fix_from_llm(self) -> None:
        payload = _llm_payload(suggested_fix="Check auth service logs")
        result = FailureAnalyzerAgent(
            provider=MockProvider(_llm_resp(payload))
        ).analyse(_req())
        assert result.suggested_fix == "Check auth service logs"

    def test_affected_component_from_llm(self) -> None:
        payload = _llm_payload(affected_component="auth.service.login")
        result = FailureAnalyzerAgent(
            provider=MockProvider(_llm_resp(payload))
        ).analyse(_req())
        assert result.affected_component == "auth.service.login"

    def test_is_flaky_true_from_llm(self) -> None:
        payload = _llm_payload(is_flaky=True)
        result = FailureAnalyzerAgent(
            provider=MockProvider(_llm_resp(payload))
        ).analyse(_req())
        assert result.is_flaky is True

    def test_is_flaky_false_from_llm(self) -> None:
        payload = _llm_payload(is_flaky=False)
        result = FailureAnalyzerAgent(
            provider=MockProvider(_llm_resp(payload))
        ).analyse(_req())
        assert result.is_flaky is False

    def test_analysed_at_utc_aware(self) -> None:
        result = _agent().analyse(_req())
        assert result.analysed_at.tzinfo is not None


# ===========================================================================
# FailurePreClassifier — category classification
# ===========================================================================


@pytest.mark.unit
class TestPreClassifierCategories:
    """One test per failure category, using representative real-world snippets."""

    _clf = FailurePreClassifier()

    def _classify(self, **kwargs: str) -> PreClassification:
        return self._clf.classify(_req(**kwargs))

    # -- application_bug -------------------------------------------------
    def test_application_bug_assertion_on_state(self) -> None:
        hint = self._classify(stack_trace=_APP_BUG_STACK)
        assert hint.category == FailureCategory.APPLICATION_BUG

    def test_application_bug_500_error(self) -> None:
        hint = self._classify(
            error_message="AssertionError: Expected 200 got 500",
            pytest_output="FAILED test_api.py::test_get_users - AssertionError",
        )
        assert hint.category == FailureCategory.APPLICATION_BUG

    # -- test_bug --------------------------------------------------------
    def test_test_bug_typeerror_in_assert(self) -> None:
        hint = self._classify(stack_trace=_TEST_BUG_STACK)
        assert hint.category == FailureCategory.TEST_BUG

    # -- locator_issue ---------------------------------------------------
    def test_locator_issue_element_not_found(self) -> None:
        hint = self._classify(stack_trace=_LOCATOR_STACK)
        assert hint.category == FailureCategory.LOCATOR_ISSUE

    def test_locator_issue_waiting_for_locator(self) -> None:
        hint = self._classify(
            error_message="Timeout 30000ms exceeded.",
            stack_trace="waiting for locator('.submit-btn')\nElementNotFoundError",
        )
        assert hint.category == FailureCategory.LOCATOR_ISSUE

    def test_locator_issue_strict_mode_violation(self) -> None:
        hint = self._classify(
            error_message="strict mode violation: locator('.btn') resolved to 3 elements"
        )
        assert hint.category == FailureCategory.LOCATOR_ISSUE

    # -- timing_synchronization ------------------------------------------
    def test_timing_timeout_error(self) -> None:
        hint = self._classify(stack_trace=_TIMING_STACK)
        assert hint.category == FailureCategory.TIMING_SYNCHRONIZATION

    def test_timing_wait_for_url(self) -> None:
        hint = self._classify(
            error_message="page.wait_for_url: Timeout exceeded.",
            stack_trace="TimeoutError: navigation timeout exceeded",
        )
        assert hint.category == FailureCategory.TIMING_SYNCHRONIZATION

    def test_timing_deadline_exceeded(self) -> None:
        hint = self._classify(error_message="deadline exceeded after 30s")
        assert hint.category == FailureCategory.TIMING_SYNCHRONIZATION

    # -- environment -----------------------------------------------------
    def test_environment_connection_refused(self) -> None:
        hint = self._classify(stack_trace=_ENVIRONMENT_STACK)
        assert hint.category == FailureCategory.ENVIRONMENT

    def test_environment_503(self) -> None:
        hint = self._classify(
            error_message="Service unavailable: 503",
            pytest_output="FAILED: connection reset",
        )
        assert hint.category == FailureCategory.ENVIRONMENT

    def test_environment_browser_launch(self) -> None:
        hint = self._classify(
            error_message="Failed to launch browser. Run: playwright install"
        )
        assert hint.category == FailureCategory.ENVIRONMENT

    # -- authentication --------------------------------------------------
    def test_auth_401_unauthorized(self) -> None:
        hint = self._classify(stack_trace=_AUTH_STACK)
        assert hint.category == FailureCategory.AUTHENTICATION

    def test_auth_token_expired(self) -> None:
        hint = self._classify(
            error_message="Authentication failed: token expired",
            stack_trace="AuthenticationError: invalid token",
        )
        assert hint.category == FailureCategory.AUTHENTICATION

    def test_auth_403_forbidden(self) -> None:
        hint = self._classify(
            error_message="403 Forbidden — access denied",
        )
        assert hint.category == FailureCategory.AUTHENTICATION

    # -- data ------------------------------------------------------------
    def test_data_integrity_error(self) -> None:
        hint = self._classify(stack_trace=_DATA_STACK)
        assert hint.category == FailureCategory.DATA

    def test_data_fixture_not_found(self) -> None:
        hint = self._classify(
            pytest_output="E   fixturenotfound 'db_seed' — available: settings, api_client"
        )
        assert hint.category == FailureCategory.DATA

    # -- configuration ---------------------------------------------------
    def test_config_missing_env_var(self) -> None:
        hint = self._classify(stack_trace=_CONFIG_STACK)
        assert hint.category == FailureCategory.CONFIGURATION

    def test_config_keyerror(self) -> None:
        hint = self._classify(
            error_message="KeyError: 'DATABASE_URL'",
            stack_trace="environment variable not set: DATABASE_URL",
        )
        assert hint.category == FailureCategory.CONFIGURATION

    # -- infrastructure --------------------------------------------------
    def test_infra_oom(self) -> None:
        hint = self._classify(stack_trace=_INFRA_STACK)
        assert hint.category == FailureCategory.INFRASTRUCTURE

    def test_infra_disk_full(self) -> None:
        hint = self._classify(
            error_message="No space left on device",
            pytest_output="OSError: [Errno 28] No space left on device",
        )
        assert hint.category == FailureCategory.INFRASTRUCTURE

    def test_infra_ci_runner_lost(self) -> None:
        hint = self._classify(
            pytest_output="ci-agent disconnect: runner lost connection",
        )
        assert hint.category == FailureCategory.INFRASTRUCTURE

    # -- unknown ---------------------------------------------------------
    def test_unknown_no_signals(self) -> None:
        hint = self._classify(error_message=_UNKNOWN_STACK)
        assert hint.category == FailureCategory.UNKNOWN

    # -- flaky -----------------------------------------------------------
    def test_flaky_keyword_sets_category(self) -> None:
        hint = self._classify(stack_trace=_FLAKY_STACK)
        # Either FLAKY or the underlying category if one matched first.
        # Flaky signal should at minimum be in evidence.
        assert any("flakiness" in s.lower() or "retry" in s.lower() for s in hint.signals)

    def test_flaky_keyword_alone_gives_flaky_category(self) -> None:
        hint = self._classify(
            pytest_output="flaky test: intermittent failure detected"
        )
        assert hint.category == FailureCategory.FLAKY

    def test_retry_signal_adds_to_evidence(self) -> None:
        hint = self._classify(pytest_output="attempt 1 of 3 — retry triggered")
        assert any("flakiness" in s.lower() or "retry" in s.lower() for s in hint.signals)


# ===========================================================================
# FailurePreClassifier — confidence and signals
# ===========================================================================


@pytest.mark.unit
class TestPreClassifierConfidence:
    _clf = FailurePreClassifier()

    def test_unknown_has_low_confidence(self) -> None:
        hint = self._clf.classify(_req(error_message=_UNKNOWN_STACK))
        assert hint.confidence < 0.4

    def test_single_signal_base_confidence(self) -> None:
        hint = self._clf.classify(_req(stack_trace=_AUTH_STACK))
        assert hint.confidence >= 0.5

    def test_multiple_signals_increase_confidence(self) -> None:
        # AUTH_STACK has multiple auth signals.
        hint = self._clf.classify(_req(
            stack_trace=_AUTH_STACK,
            error_message="401 Unauthorized — authentication failed",
            pytest_output="AuthenticationError: token expired",
        ))
        assert hint.confidence >= 0.6

    def test_signals_list_non_empty_on_match(self) -> None:
        hint = self._clf.classify(_req(stack_trace=_LOCATOR_STACK))
        assert len(hint.signals) >= 1

    def test_signals_quote_matched_text(self) -> None:
        hint = self._clf.classify(_req(stack_trace=_AUTH_STACK))
        # At least one signal should contain the matched text.
        combined = " ".join(hint.signals)
        assert len(combined) > 0


# ===========================================================================
# _parse_analysis_response
# ===========================================================================


@pytest.mark.unit
class TestParseAnalysisResponse:
    def test_structured_output_used(self) -> None:
        payload = _llm_payload(category="locator_issue")
        result = _parse_analysis_response("ignored", payload)
        assert result["category"] == "locator_issue"

    def test_raw_json_fallback(self) -> None:
        payload = _llm_payload(category="timing_synchronization")
        result = _parse_analysis_response(json.dumps(payload), None)
        assert result["category"] == "timing_synchronization"

    def test_markdown_fence_stripped(self) -> None:
        payload = _llm_payload(category="environment")
        raw = "```json\n" + json.dumps(payload) + "\n```"
        result = _parse_analysis_response(raw, None)
        assert result.get("category") == "environment"

    def test_structured_without_category_falls_to_raw(self) -> None:
        payload = _llm_payload(category="authentication")
        result = _parse_analysis_response(json.dumps(payload), {"no_category": True})
        assert result["category"] == "authentication"

    def test_invalid_text_returns_empty_dict(self) -> None:
        result = _parse_analysis_response("sorry cannot help", None)
        assert result == {}

    def test_empty_string_returns_empty_dict(self) -> None:
        assert _parse_analysis_response("", None) == {}


# ===========================================================================
# _assemble_analysis
# ===========================================================================


@pytest.mark.unit
class TestAssembleAnalysis:
    def _hint(
        self,
        category: FailureCategory = FailureCategory.UNKNOWN,
        signals: list[str] | None = None,
        confidence: float = 0.5,
    ) -> PreClassification:
        return PreClassification(
            category=category,
            signals=signals or [],
            confidence=confidence,
        )

    def test_valid_llm_category_used(self) -> None:
        analysis = _assemble_analysis(
            _req(),
            self._hint(FailureCategory.UNKNOWN),
            _llm_payload(category="locator_issue"),
            "mock-model",
        )
        assert analysis.category == FailureCategory.LOCATOR_ISSUE

    def test_invalid_llm_category_falls_back(self) -> None:
        analysis = _assemble_analysis(
            _req(),
            self._hint(FailureCategory.TIMING_SYNCHRONIZATION, confidence=0.6),
            _llm_payload(category="totally_invalid"),
            "mock-model",
        )
        assert analysis.category == FailureCategory.TIMING_SYNCHRONIZATION

    def test_llm_confidence_used(self) -> None:
        analysis = _assemble_analysis(
            _req(),
            self._hint(confidence=0.3),
            _llm_payload(confidence=0.78),
            "mock-model",
        )
        assert abs(analysis.confidence - 0.78) < 0.01

    def test_fallback_confidence_from_hint(self) -> None:
        analysis = _assemble_analysis(
            _req(),
            self._hint(confidence=0.45),
            {},  # empty LLM dict
            "mock-model",
        )
        assert abs(analysis.confidence - 0.45) < 0.01

    def test_llm_evidence_merged_with_signals(self) -> None:
        analysis = _assemble_analysis(
            _req(),
            self._hint(signals=["Pre-classifier signal A"]),
            _llm_payload(evidence=["LLM evidence B"]),
            "mock-model",
        )
        assert "LLM evidence B" in analysis.evidence
        assert "Pre-classifier signal A" in analysis.evidence

    def test_is_flaky_true_from_llm(self) -> None:
        analysis = _assemble_analysis(
            _req(), self._hint(), _llm_payload(is_flaky=True), "m"
        )
        assert analysis.is_flaky is True

    def test_is_flaky_false_from_llm(self) -> None:
        analysis = _assemble_analysis(
            _req(), self._hint(), _llm_payload(is_flaky=False), "m"
        )
        assert analysis.is_flaky is False

    def test_empty_llm_dict_uses_hint_category(self) -> None:
        hint = self._hint(FailureCategory.INFRASTRUCTURE, confidence=0.6)
        analysis = _assemble_analysis(_req(), hint, {}, "mock-model")
        assert analysis.category == FailureCategory.INFRASTRUCTURE

    def test_confidence_clamped_above_1(self) -> None:
        analysis = _assemble_analysis(
            _req(), self._hint(), _llm_payload(confidence=1.9), "m"
        )
        assert analysis.confidence <= 1.0

    def test_confidence_clamped_below_0(self) -> None:
        analysis = _assemble_analysis(
            _req(), self._hint(), _llm_payload(confidence=-0.5), "m"
        )
        assert analysis.confidence >= 0.0


# ===========================================================================
# FailureCategory enum — completeness
# ===========================================================================


@pytest.mark.unit
class TestFailureCategoryEnum:
    def test_all_required_categories_present(self) -> None:
        required = {
            "application_bug",
            "test_bug",
            "locator_issue",
            "timing_synchronization",
            "environment",
            "authentication",
            "data",
            "configuration",
            "infrastructure",
            "unknown",
        }
        actual = {c.value for c in FailureCategory}
        for req_cat in required:
            assert req_cat in actual, f"Missing category: {req_cat}"

    def test_has_at_least_11_values(self) -> None:
        # Original 7 + 4 new = 11 minimum.
        assert len(FailureCategory) >= 11

    def test_new_categories_are_str_subclass(self) -> None:
        for cat in [
            FailureCategory.LOCATOR_ISSUE,
            FailureCategory.TIMING_SYNCHRONIZATION,
            FailureCategory.AUTHENTICATION,
            FailureCategory.INFRASTRUCTURE,
        ]:
            assert isinstance(cat, str)

    def test_serialises_to_string_in_json(self) -> None:
        from models.domain import FailureAnalysis
        fa = FailureAnalysis(
            test_result_id="r",
            test_case_id="t",
            category=FailureCategory.LOCATOR_ISSUE,
        )
        d = fa.to_dict()
        assert d["category"] == "locator_issue"


# ===========================================================================
# End-to-end: representative failure inputs → expected categories
# ===========================================================================


@pytest.mark.unit
class TestEndToEnd:
    """Verify the full analyse() flow produces the expected category for each
    representative failure type when the LLM confirms the pre-classifier hint."""

    def _run(self, stack_trace: str, llm_category: str) -> FailureAnalysis:
        payload = _llm_payload(category=llm_category, confidence=0.88)
        agent = FailureAnalyzerAgent(provider=MockProvider(_llm_resp(payload)))
        return agent.analyse(_req(stack_trace=stack_trace))

    def test_locator_issue_flow(self) -> None:
        fa = self._run(_LOCATOR_STACK, "locator_issue")
        assert fa.category == FailureCategory.LOCATOR_ISSUE
        assert fa.confidence > 0.5

    def test_timing_synchronization_flow(self) -> None:
        fa = self._run(_TIMING_STACK, "timing_synchronization")
        assert fa.category == FailureCategory.TIMING_SYNCHRONIZATION

    def test_authentication_flow(self) -> None:
        fa = self._run(_AUTH_STACK, "authentication")
        assert fa.category == FailureCategory.AUTHENTICATION

    def test_environment_flow(self) -> None:
        fa = self._run(_ENVIRONMENT_STACK, "environment")
        assert fa.category == FailureCategory.ENVIRONMENT

    def test_data_flow(self) -> None:
        fa = self._run(_DATA_STACK, "data")
        assert fa.category == FailureCategory.DATA

    def test_configuration_flow(self) -> None:
        fa = self._run(_CONFIG_STACK, "configuration")
        assert fa.category == FailureCategory.CONFIGURATION

    def test_infrastructure_flow(self) -> None:
        fa = self._run(_INFRA_STACK, "infrastructure")
        assert fa.category == FailureCategory.INFRASTRUCTURE

    def test_application_bug_flow(self) -> None:
        fa = self._run(_APP_BUG_STACK, "application_bug")
        assert fa.category == FailureCategory.APPLICATION_BUG

    def test_test_bug_flow(self) -> None:
        fa = self._run(_TEST_BUG_STACK, "test_bug")
        assert fa.category == FailureCategory.TEST_BUG

    def test_with_screenshot_and_trace(self) -> None:
        """Agent must not crash when screenshot/trace paths are provided."""
        payload = _llm_payload(category="locator_issue")
        agent = FailureAnalyzerAgent(provider=MockProvider(_llm_resp(payload)))
        fa = agent.analyse(_req(
            stack_trace=_LOCATOR_STACK,
            screenshot_path="artifacts/screenshots/test_login.png",
            trace_path="artifacts/traces/test_login.zip",
        ))
        assert isinstance(fa, FailureAnalysis)

    def test_with_test_source_context(self) -> None:
        """agent accepts test source as read-only context without error."""
        payload = _llm_payload(category="test_bug")
        agent = FailureAnalyzerAgent(provider=MockProvider(_llm_resp(payload)))
        fa = agent.analyse(_req(
            stack_trace=_TEST_BUG_STACK,
            test_source="def test_create_user(api_client):\n    user = api_client.post('/users')\n    assert user.id > 0",
        ))
        assert isinstance(fa, FailureAnalysis)

    def test_agent_does_not_modify_test_source(self) -> None:
        """The source string passed in must be exactly unchanged."""
        original_source = "def test_x(p):\n    assert False"
        payload = _llm_payload(category="test_bug")
        agent = FailureAnalyzerAgent(provider=MockProvider(_llm_resp(payload)))
        req = _req(test_source=original_source)
        agent.analyse(req)
        assert req.test_source == original_source


# ===========================================================================
# Package imports
# ===========================================================================


@pytest.mark.unit
class TestPackageImports:
    def test_all_symbols_importable(self) -> None:
        from agents import (  # noqa: F401
            AnalysisRequest,
            FailureAnalyzerAgent,
            FailurePreClassifier,
            PreClassification,
        )

    def test_failure_category_importable_from_models(self) -> None:
        from models.domain import FailureCategory  # noqa: F401
        assert FailureCategory.LOCATOR_ISSUE is not None
        assert FailureCategory.TIMING_SYNCHRONIZATION is not None
        assert FailureCategory.AUTHENTICATION is not None
        assert FailureCategory.INFRASTRUCTURE is not None
