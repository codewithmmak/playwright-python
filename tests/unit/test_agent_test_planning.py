"""Unit tests for the TestPlannerAgent.

All tests use a ``MockProvider`` that returns pre-crafted JSON responses.
No live LLM, no API key, no network calls.

Coverage
--------
TestPlannerAgent
  - Instantiation rejects non-protocol objects
  - Successful plan returned as PlanningResult
  - plan is a TestPlan domain object
  - TestPlan title includes requirement title
  - TestPlan requirement_ids contains the requirement ID
  - TestPlan environment matches request
  - TestPlan test_case_ids populated from inventory
  - TestPlan tags derived from coverage layers
  - TestPlan tags include "critical" for CRITICAL requirements
  - smoke_ids resolved from LLM titles
  - regression_ids resolved from LLM titles
  - integration_ids resolved from LLM titles
  - All tier IDs deduplicated in plan.test_case_ids
  - scope_summary propagated
  - coverage_gaps propagated
  - dependencies propagated
  - priority_rationale propagated
  - model_name propagated from LLM response
  - prompt_hash populated (64-char SHA-256)
  - prompt_hash stable for same input
  - raw_llm_text stored
  - test_type_breakdown computed from inventory
  - Empty inventory with LLM tiers: no IDs resolved
  - Empty LLM response falls back to deterministic tier assignment
  - Empty inventory with empty LLM response: empty plan
  - LLM returning unrecognised titles: silently dropped
  - Case-insensitive title matching
  - coverage_layers inferred from LLM response
  - coverage_layers supplemented from test tags
  - coverage_layers supplemented from app_context keywords
  - No implementation code generated (no steps in output)

_parse_plan_response
  - Structured output used when available and has scope_summary
  - Raw JSON object path
  - Markdown fences stripped
  - No scope_summary in structured → falls back to raw text
  - Completely invalid text returns empty dict

_resolve_ids_by_title
  - Exact title match returns correct ID
  - Case-insensitive strip match works
  - Title not in inventory silently dropped
  - Duplicate titles yield single ID

_default_tier_assignment
  - CRITICAL tests assigned to smoke
  - Smoke-tagged tests assigned to smoke
  - TestType.SMOKE tests assigned to smoke
  - TestType.INTEGRATION tests assigned to integration
  - Integration-tagged tests assigned to integration
  - All tests assigned to regression
  - Non-special tests only in regression

_infer_coverage_layers
  - LLM-declared layers used
  - Unknown LLM values silently dropped
  - Test tags supplement LLM layers
  - App context keywords supplement layers
  - Deduplication: same layer from multiple sources appears once

_build_test_type_breakdown
  - Counts tests by TestType
  - Empty inventory returns empty dict

Package imports
  - All public symbols importable from agents package
"""

from __future__ import annotations

import json
from typing import Any

import pytest

from agents.test_planning import (
    CoverageLayer,
    PlanningRequest,
    PlanningResult,
    TestPlannerAgent,
    _build_test_type_breakdown,
    _default_tier_assignment,
    _infer_coverage_layers,
    _parse_plan_response,
    _resolve_ids_by_title,
)
from llm.base import LLMProviderBase, LLMProviderProtocol, LLMRequest, LLMResponse, ProviderConfig, RetryPolicy
from models.domain import (
    AutomationStatus,
    Priority,
    Requirement,
    TestCase,
    TestPlan,
    TestSource,
    TestStep,
    TestType,
)


# ---------------------------------------------------------------------------
# Fixtures and helpers
# ---------------------------------------------------------------------------


def _make_req(
    title: str = "User Login",
    description: str = "Users authenticate with email + password.",
    priority: Priority = Priority.HIGH,
    acceptance_criteria: list[str] | None = None,
) -> Requirement:
    return Requirement(
        title=title,
        description=description,
        priority=priority,
        acceptance_criteria=acceptance_criteria or [
            "Valid credentials redirect to dashboard",
            "Invalid credentials show error",
        ],
    )


def _make_tc(
    title: str = "Login success",
    test_type: TestType = TestType.FUNCTIONAL,
    priority: Priority = Priority.HIGH,
    tags: list[str] | None = None,
) -> TestCase:
    return TestCase(
        title=title,
        description=f"Verifies {title}.",
        steps=[TestStep(order=1, action="Perform action", expected_result="Result")],
        expected_results=["Expected outcome"],
        test_type=test_type,
        priority=priority,
        tags=tags or [],
        automation_status=AutomationStatus.CANDIDATE,
        source=TestSource.GENERATED,
    )


def _plan_response(
    scope_summary: str = "This plan covers login functionality.",
    coverage_layers: list[str] | None = None,
    smoke_titles: list[str] | None = None,
    regression_titles: list[str] | None = None,
    integration_titles: list[str] | None = None,
    coverage_gaps: list[str] | None = None,
    dependencies: list[list[str]] | None = None,
    priority_rationale: str = "High priority due to critical auth path.",
) -> dict[str, Any]:
    return {
        "scope_summary": scope_summary,
        "coverage_layers": coverage_layers or ["ui", "api"],
        "smoke_test_titles": smoke_titles or [],
        "regression_test_titles": regression_titles or [],
        "integration_test_titles": integration_titles or [],
        "coverage_gaps": coverage_gaps or [],
        "dependencies": dependencies or [],
        "priority_rationale": priority_rationale,
    }


def _llm_response(payload: dict[str, Any]) -> LLMResponse:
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
        self._fixed_response = response

    def _call(self, request: LLMRequest) -> LLMResponse:
        return self._fixed_response

    async def _acall(self, request: LLMRequest) -> LLMResponse:
        return self._fixed_response


def _agent(payload: dict[str, Any] | None = None) -> TestPlannerAgent:
    return TestPlannerAgent(
        provider=MockProvider(_llm_response(payload or _plan_response()))
    )


# ===========================================================================
# TestPlannerAgent — instantiation
# ===========================================================================


@pytest.mark.unit
class TestPlannerInstantiation:
    def test_valid_provider_accepted(self) -> None:
        agent = TestPlannerAgent(MockProvider(_llm_response(_plan_response())))
        assert agent is not None

    def test_non_protocol_object_rejected(self) -> None:
        with pytest.raises(TypeError, match="LLMProviderProtocol"):
            TestPlannerAgent(provider="not-a-provider")  # type: ignore[arg-type]

    def test_plain_object_rejected(self) -> None:
        with pytest.raises(TypeError):
            TestPlannerAgent(provider=42)  # type: ignore[arg-type]


# ===========================================================================
# TestPlannerAgent — planning result structure
# ===========================================================================


@pytest.mark.unit
class TestPlannerResult:
    def _req(self) -> Requirement:
        return _make_req()

    def _inventory(self) -> list[TestCase]:
        return [
            _make_tc("Login success", tags=["smoke", "positive"]),
            _make_tc("Login failure", tags=["negative"]),
            _make_tc("Session expiry", test_type=TestType.INTEGRATION, tags=["integration"]),
        ]

    def _full_response(self, inventory: list[TestCase]) -> dict[str, Any]:
        return _plan_response(
            smoke_titles=["Login success"],
            regression_titles=["Login success", "Login failure", "Session expiry"],
            integration_titles=["Session expiry"],
        )

    def test_returns_planning_result(self) -> None:
        result = _agent().plan(PlanningRequest(requirement=self._req()))
        assert isinstance(result, PlanningResult)

    def test_plan_is_test_plan_domain_object(self) -> None:
        result = _agent().plan(PlanningRequest(requirement=self._req()))
        assert isinstance(result.plan, TestPlan)

    def test_plan_title_contains_requirement_title(self) -> None:
        req = _make_req(title="Password Reset Flow")
        result = _agent().plan(PlanningRequest(requirement=req))
        assert "Password Reset Flow" in result.plan.title

    def test_plan_requirement_ids_contains_req_id(self) -> None:
        req = self._req()
        result = _agent().plan(PlanningRequest(requirement=req))
        assert req.id in result.plan.requirement_ids

    def test_plan_environment_from_request(self) -> None:
        req = self._req()
        result = _agent().plan(
            PlanningRequest(requirement=req, environment="staging")
        )
        assert result.plan.environment == "staging"

    def test_result_requirement_id_matches(self) -> None:
        req = self._req()
        result = _agent().plan(PlanningRequest(requirement=req))
        assert result.requirement_id == req.id

    def test_model_name_propagated(self) -> None:
        result = _agent().plan(PlanningRequest(requirement=self._req()))
        assert result.model_name == "mock-model"

    def test_prompt_hash_populated(self) -> None:
        result = _agent().plan(PlanningRequest(requirement=self._req()))
        assert len(result.prompt_hash) == 64

    def test_prompt_hash_stable_for_same_input(self) -> None:
        req = self._req()
        gen_req = PlanningRequest(requirement=req)
        r1 = _agent().plan(gen_req)
        r2 = _agent().plan(gen_req)
        assert r1.prompt_hash == r2.prompt_hash

    def test_raw_llm_text_stored(self) -> None:
        result = _agent().plan(PlanningRequest(requirement=self._req()))
        assert result.raw_llm_text

    def test_scope_summary_propagated(self) -> None:
        payload = _plan_response(scope_summary="Covers the full auth flow.")
        result = TestPlannerAgent(MockProvider(_llm_response(payload))).plan(
            PlanningRequest(requirement=self._req())
        )
        assert result.scope_summary == "Covers the full auth flow."

    def test_coverage_gaps_propagated(self) -> None:
        payload = _plan_response(coverage_gaps=["Missing: account lock after 5 attempts"])
        result = TestPlannerAgent(MockProvider(_llm_response(payload))).plan(
            PlanningRequest(requirement=self._req())
        )
        assert "Missing: account lock after 5 attempts" in result.coverage_gaps

    def test_dependencies_propagated(self) -> None:
        deps = [["Login success", "Session expiry"]]
        payload = _plan_response(dependencies=deps)
        result = TestPlannerAgent(MockProvider(_llm_response(payload))).plan(
            PlanningRequest(requirement=self._req())
        )
        assert result.dependencies == deps

    def test_priority_rationale_propagated(self) -> None:
        payload = _plan_response(priority_rationale="Auth is critical path.")
        result = TestPlannerAgent(MockProvider(_llm_response(payload))).plan(
            PlanningRequest(requirement=self._req())
        )
        assert result.priority_rationale == "Auth is critical path."


# ===========================================================================
# Tier assignment via LLM titles
# ===========================================================================


@pytest.mark.unit
class TestTierAssignment:
    def _run(
        self,
        inventory: list[TestCase],
        smoke_titles: list[str],
        regression_titles: list[str],
        integration_titles: list[str],
    ) -> PlanningResult:
        payload = _plan_response(
            smoke_titles=smoke_titles,
            regression_titles=regression_titles,
            integration_titles=integration_titles,
        )
        agent = TestPlannerAgent(MockProvider(_llm_response(payload)))
        return agent.plan(
            PlanningRequest(requirement=_make_req(), existing_test_cases=inventory)
        )

    def test_smoke_ids_resolved_from_titles(self) -> None:
        tc = _make_tc("Login success", tags=["smoke"])
        result = self._run([tc], smoke_titles=["Login success"], regression_titles=[], integration_titles=[])
        assert tc.id in result.smoke_ids

    def test_regression_ids_resolved(self) -> None:
        tc1 = _make_tc("Login success")
        tc2 = _make_tc("Login failure")
        result = self._run(
            [tc1, tc2],
            smoke_titles=[],
            regression_titles=["Login success", "Login failure"],
            integration_titles=[],
        )
        assert tc1.id in result.regression_ids
        assert tc2.id in result.regression_ids

    def test_integration_ids_resolved(self) -> None:
        tc = _make_tc("Session sharing", test_type=TestType.INTEGRATION, tags=["integration"])
        result = self._run([tc], smoke_titles=[], regression_titles=[], integration_titles=["Session sharing"])
        assert tc.id in result.integration_ids

    def test_unrecognised_title_silently_dropped(self) -> None:
        tc = _make_tc("Login success")
        result = self._run([tc], smoke_titles=["Non Existent Test"], regression_titles=[], integration_titles=[])
        assert result.smoke_ids == []

    def test_case_insensitive_title_matching(self) -> None:
        tc = _make_tc("Login Success")
        result = self._run([tc], smoke_titles=["login success"], regression_titles=[], integration_titles=[])
        assert tc.id in result.smoke_ids

    def test_plan_test_case_ids_is_deduplicated_union(self) -> None:
        tc1 = _make_tc("Login success")
        tc2 = _make_tc("Login failure")
        result = self._run(
            [tc1, tc2],
            smoke_titles=["Login success"],
            regression_titles=["Login success", "Login failure"],
            integration_titles=[],
        )
        # tc1 appears in both smoke and regression; should appear once in plan
        plan_ids = result.plan.test_case_ids
        assert plan_ids.count(tc1.id) == 1
        assert tc2.id in plan_ids

    def test_plan_test_case_ids_preserves_smoke_first_order(self) -> None:
        tc_smoke = _make_tc("Smoke Test", tags=["smoke"])
        tc_other = _make_tc("Other Test")
        result = self._run(
            [tc_smoke, tc_other],
            smoke_titles=["Smoke Test"],
            regression_titles=["Smoke Test", "Other Test"],
            integration_titles=[],
        )
        ids = result.plan.test_case_ids
        # smoke ID must appear before other IDs
        assert ids.index(tc_smoke.id) < ids.index(tc_other.id)


# ===========================================================================
# Fallback deterministic tier assignment
# ===========================================================================


@pytest.mark.unit
class TestDefaultTierAssignment:
    def test_critical_priority_goes_to_smoke(self) -> None:
        tc = _make_tc("Critical test", priority=Priority.CRITICAL)
        smoke, reg, integ = _default_tier_assignment([tc])
        assert tc.id in smoke

    def test_smoke_tagged_goes_to_smoke(self) -> None:
        tc = _make_tc("Smoke TC", tags=["smoke"])
        smoke, reg, integ = _default_tier_assignment([tc])
        assert tc.id in smoke

    def test_smoke_test_type_goes_to_smoke(self) -> None:
        tc = _make_tc("Smoke type", test_type=TestType.SMOKE)
        smoke, reg, integ = _default_tier_assignment([tc])
        assert tc.id in smoke

    def test_integration_tagged_goes_to_integration(self) -> None:
        tc = _make_tc("Integ TC", tags=["integration"])
        smoke, reg, integ = _default_tier_assignment([tc])
        assert tc.id in integ

    def test_integration_type_goes_to_integration(self) -> None:
        tc = _make_tc("Integ type", test_type=TestType.INTEGRATION)
        smoke, reg, integ = _default_tier_assignment([tc])
        assert tc.id in integ

    def test_all_tests_in_regression(self) -> None:
        tcs = [_make_tc("A"), _make_tc("B"), _make_tc("C")]
        _, reg, _ = _default_tier_assignment(tcs)
        for tc in tcs:
            assert tc.id in reg

    def test_ordinary_test_only_in_regression(self) -> None:
        tc = _make_tc("Plain test", priority=Priority.MEDIUM, tags=[], test_type=TestType.FUNCTIONAL)
        smoke, reg, integ = _default_tier_assignment([tc])
        assert tc.id not in smoke
        assert tc.id not in integ
        assert tc.id in reg

    def test_empty_inventory_returns_empty_tiers(self) -> None:
        smoke, reg, integ = _default_tier_assignment([])
        assert smoke == [] and reg == [] and integ == []

    def test_fallback_used_when_llm_returns_no_titles(self) -> None:
        """When LLM returns empty tier lists, fallback assigns tiers."""
        tc = _make_tc("Critical login", priority=Priority.CRITICAL)
        payload = _plan_response(
            smoke_titles=[],
            regression_titles=[],
            integration_titles=[],
        )
        agent = TestPlannerAgent(MockProvider(_llm_response(payload)))
        result = agent.plan(
            PlanningRequest(requirement=_make_req(), existing_test_cases=[tc])
        )
        # Fallback should have put the critical test in smoke and regression.
        assert tc.id in result.smoke_ids
        assert tc.id in result.regression_ids


# ===========================================================================
# Coverage layer inference
# ===========================================================================


@pytest.mark.unit
class TestCoverageLayerInference:
    def test_llm_declared_layers_used(self) -> None:
        layers = _infer_coverage_layers(["ui", "api"], [], "")
        assert CoverageLayer.UI in layers
        assert CoverageLayer.API in layers

    def test_unknown_llm_values_dropped(self) -> None:
        layers = _infer_coverage_layers(["ui", "mobile", "blockchain"], [], "")
        assert CoverageLayer.UI in layers
        assert len(layers) == 1

    def test_test_tags_supplement_llm_layers(self) -> None:
        tc = _make_tc(tags=["db"])
        layers = _infer_coverage_layers([], [tc], "")
        assert CoverageLayer.DB in layers

    def test_integration_tag_adds_layer(self) -> None:
        tc = _make_tc(tags=["integration"])
        layers = _infer_coverage_layers([], [tc], "")
        assert CoverageLayer.INTEGRATION in layers

    def test_app_context_ui_keywords(self) -> None:
        layers = _infer_coverage_layers([], [], "React frontend with Playwright tests")
        assert CoverageLayer.UI in layers

    def test_app_context_api_keywords(self) -> None:
        layers = _infer_coverage_layers([], [], "REST API backed by FastAPI")
        assert CoverageLayer.API in layers

    def test_app_context_db_keywords(self) -> None:
        layers = _infer_coverage_layers([], [], "PostgreSQL database layer")
        assert CoverageLayer.DB in layers

    def test_deduplication_same_source_twice(self) -> None:
        tc1 = _make_tc(tags=["ui"])
        tc2 = _make_tc(tags=["ui"])
        layers = _infer_coverage_layers(["ui"], [tc1, tc2], "browser frontend")
        assert layers.count(CoverageLayer.UI) == 1


# ===========================================================================
# Coverage layer in TestPlan tags
# ===========================================================================


@pytest.mark.unit
class TestPlanTags:
    def test_plan_tags_include_coverage_layer_values(self) -> None:
        payload = _plan_response(coverage_layers=["ui", "api"])
        agent = TestPlannerAgent(MockProvider(_llm_response(payload)))
        result = agent.plan(PlanningRequest(requirement=_make_req()))
        assert "ui" in result.plan.tags
        assert "api" in result.plan.tags

    def test_critical_requirement_adds_critical_tag(self) -> None:
        req = _make_req(priority=Priority.CRITICAL)
        result = _agent().plan(PlanningRequest(requirement=req))
        assert "critical" in result.plan.tags

    def test_medium_requirement_no_critical_tag(self) -> None:
        req = _make_req(priority=Priority.MEDIUM)
        result = _agent().plan(PlanningRequest(requirement=req))
        assert "critical" not in result.plan.tags


# ===========================================================================
# Test type breakdown
# ===========================================================================


@pytest.mark.unit
class TestTypeBreakdown:
    def test_counts_by_test_type(self) -> None:
        inventory = [
            _make_tc("A", test_type=TestType.FUNCTIONAL),
            _make_tc("B", test_type=TestType.FUNCTIONAL),
            _make_tc("C", test_type=TestType.INTEGRATION),
        ]
        breakdown = _build_test_type_breakdown(inventory)
        assert breakdown["functional"] == 2
        assert breakdown["integration"] == 1

    def test_empty_inventory_returns_empty_dict(self) -> None:
        assert _build_test_type_breakdown([]) == {}

    def test_breakdown_included_in_result(self) -> None:
        inventory = [_make_tc("A", test_type=TestType.SMOKE)]
        result = _agent().plan(
            PlanningRequest(requirement=_make_req(), existing_test_cases=inventory)
        )
        assert result.test_type_breakdown.get("smoke", 0) == 1


# ===========================================================================
# _parse_plan_response
# ===========================================================================


@pytest.mark.unit
class TestParsePlanResponse:
    def test_structured_output_used_when_valid(self) -> None:
        payload = _plan_response(scope_summary="Scope via structured output.")
        result = _parse_plan_response("irrelevant text", payload)
        assert result["scope_summary"] == "Scope via structured output."

    def test_raw_json_fallback(self) -> None:
        payload = _plan_response(scope_summary="Scope via raw JSON.")
        raw = json.dumps(payload)
        result = _parse_plan_response(raw, None)
        assert result["scope_summary"] == "Scope via raw JSON."

    def test_markdown_fences_stripped(self) -> None:
        payload = _plan_response(scope_summary="Fenced scope.")
        raw = "```json\n" + json.dumps(payload) + "\n```"
        result = _parse_plan_response(raw, None)
        assert result["scope_summary"] == "Fenced scope."

    def test_invalid_structured_fallback_to_raw_text(self) -> None:
        """structured_output without scope_summary falls through to raw text."""
        payload = _plan_response(scope_summary="Raw text wins.")
        result = _parse_plan_response(json.dumps(payload), {"no_scope": True})
        assert result["scope_summary"] == "Raw text wins."

    def test_completely_invalid_text_returns_empty_dict(self) -> None:
        result = _parse_plan_response("Sorry, I cannot help.", None)
        assert result == {}

    def test_empty_string_returns_empty_dict(self) -> None:
        assert _parse_plan_response("", None) == {}


# ===========================================================================
# _resolve_ids_by_title
# ===========================================================================


@pytest.mark.unit
class TestResolveIdsByTitle:
    def test_exact_match_returns_id(self) -> None:
        tc = _make_tc("Login success")
        ids = _resolve_ids_by_title(["Login success"], [tc])
        assert ids == [tc.id]

    def test_case_insensitive_strip_match(self) -> None:
        tc = _make_tc("Login Success")
        ids = _resolve_ids_by_title(["  login success  "], [tc])
        assert ids == [tc.id]

    def test_missing_title_returns_empty(self) -> None:
        tc = _make_tc("Login success")
        ids = _resolve_ids_by_title(["Non existent"], [tc])
        assert ids == []

    def test_duplicate_title_returns_single_id(self) -> None:
        tc = _make_tc("Login success")
        ids = _resolve_ids_by_title(["Login success", "Login success"], [tc])
        assert ids == [tc.id]

    def test_multiple_titles_resolved_in_order(self) -> None:
        tc1 = _make_tc("Test A")
        tc2 = _make_tc("Test B")
        ids = _resolve_ids_by_title(["Test A", "Test B"], [tc1, tc2])
        assert ids == [tc1.id, tc2.id]

    def test_empty_titles_returns_empty(self) -> None:
        tc = _make_tc("Login success")
        assert _resolve_ids_by_title([], [tc]) == []

    def test_empty_inventory_returns_empty(self) -> None:
        assert _resolve_ids_by_title(["Login success"], []) == []


# ===========================================================================
# Empty inventory and edge cases
# ===========================================================================


@pytest.mark.unit
class TestEdgeCases:
    def test_empty_inventory_produces_valid_plan(self) -> None:
        result = _agent().plan(PlanningRequest(requirement=_make_req()))
        assert isinstance(result.plan, TestPlan)

    def test_empty_inventory_plan_has_no_test_case_ids(self) -> None:
        payload = _plan_response(
            smoke_titles=[],
            regression_titles=[],
            integration_titles=[],
        )
        agent = TestPlannerAgent(MockProvider(_llm_response(payload)))
        result = agent.plan(PlanningRequest(requirement=_make_req()))
        assert result.plan.test_case_ids == []

    def test_no_implementation_code_in_output(self) -> None:
        """The plan output must not contain any TestCase steps."""
        result = _agent().plan(PlanningRequest(requirement=_make_req()))
        # TestPlan has no steps field — it only holds IDs.
        assert not hasattr(result.plan, "steps")

    def test_plan_does_not_create_new_test_cases(self) -> None:
        """The planner only references existing test cases, never creates new ones."""
        tc = _make_tc("Existing TC")
        payload = _plan_response(
            smoke_titles=["Existing TC"],
            regression_titles=["Existing TC"],
        )
        agent = TestPlannerAgent(MockProvider(_llm_response(payload)))
        result = agent.plan(
            PlanningRequest(requirement=_make_req(), existing_test_cases=[tc])
        )
        # The plan's test_case_ids should only contain the existing TC's ID.
        assert result.plan.test_case_ids == [tc.id]

    def test_plan_description_includes_scope_summary(self) -> None:
        payload = _plan_response(scope_summary="Tests the full login flow end-to-end.")
        agent = TestPlannerAgent(MockProvider(_llm_response(payload)))
        result = agent.plan(PlanningRequest(requirement=_make_req()))
        assert "Tests the full login flow end-to-end." in result.plan.description

    def test_planner_does_not_import_llm_sdks(self) -> None:
        import sys
        import agents.test_planning  # noqa: F401
        sdk_modules = [
            m for m in sys.modules
            if any(p in m for p in ("openai", "anthropic", "google.genai", "boto3"))
            and not m.startswith("llm.")
        ]
        assert sdk_modules == [], f"SDK modules loaded: {sdk_modules}"

    def test_large_inventory_all_in_regression_via_fallback(self) -> None:
        inventory = [_make_tc(f"TC {i}") for i in range(10)]
        payload = _plan_response(
            smoke_titles=[],
            regression_titles=[],
            integration_titles=[],
        )
        agent = TestPlannerAgent(MockProvider(_llm_response(payload)))
        result = agent.plan(
            PlanningRequest(requirement=_make_req(), existing_test_cases=inventory)
        )
        # Fallback assigns all to regression.
        for tc in inventory:
            assert tc.id in result.regression_ids


# ===========================================================================
# Package-level imports
# ===========================================================================


@pytest.mark.unit
class TestPackageImports:
    def test_planner_symbols_importable_from_agents(self) -> None:
        from agents import (  # noqa: F401
            CoverageLayer,
            PlanningRequest,
            PlanningResult,
            TestPlannerAgent,
        )

    def test_generation_symbols_still_importable(self) -> None:
        from agents import (  # noqa: F401
            GenerationRequest,
            GenerationResult,
            ScenarioType,
            TestGenerationAgent,
        )
