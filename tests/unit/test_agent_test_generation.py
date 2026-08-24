"""Unit tests for the TestGenerationAgent.

All tests use a ``MockProvider`` that returns pre-crafted JSON responses.
No live LLM, no API key, no network calls.

Coverage
--------
TestGenerationAgent
  - Instantiation rejects non-protocol objects
  - Successful generation: correct number of tests returned
  - Result contains GeneratedTest wrapping TestCase domain objects
  - requirement_id propagated to every generated test
  - source forced to GENERATED
  - automation_status set to CANDIDATE
  - Tags include "generated"
  - Type-based tags added (smoke for critical priority)
  - Traceability always includes requirement id
  - prompt_hash set and consistent
  - model_name propagated from LLM response
  - scenario_counts populated correctly
  - LLM returning 0 tests returns empty result
  - LLM returning malformed JSON returns empty result

TestCaseValidator
  - Empty title rejected
  - Duplicate title rejected
  - Empty steps auto-fixed from description
  - Empty steps with empty description rejected
  - Playwright code in step action rejected
  - Steps re-numbered automatically
  - Empty expected_results auto-filled
  - Traceability auto-filled with requirement_id
  - Unknown tags stripped
  - Priority.CRITICAL adds smoke + critical tags
  - auto_fixed flag set correctly on auto-fix errors

_parse_llm_response
  - Structured output path used when available
  - Raw text JSON array path
  - Raw text wrapped in {"test_cases": [...]}
  - Markdown fences stripped
  - Completely invalid text returns empty list

_dict_to_test_case
  - Valid dict converts correctly
  - Unknown priority coerced to MEDIUM
  - Unknown test_type coerced to FUNCTIONAL
  - scenario_type becomes a tag

_compute_confidence
  - Base score for minimal test case
  - Higher score for richer test case

save_as_json
  - Creates file with expected structure
  - round-trips through GeneratedTest.from_dict

save_as_markdown
  - Creates non-empty Markdown file
  - Contains test case title
  - Contains steps table
"""

from __future__ import annotations

import json
import textwrap
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import pytest

from agents.test_generation import (
    GenerationRequest,
    GenerationResult,
    ScenarioType,
    TestCaseValidator,
    TestGenerationAgent,
    ValidationError,
    _compute_confidence,
    _dict_to_test_case,
    _parse_llm_response,
    save_as_json,
    save_as_markdown,
)
from llm.base import LLMProviderBase, LLMProviderProtocol, LLMRequest, LLMResponse, ProviderConfig, RetryPolicy
from models.domain import (
    AutomationStatus,
    GeneratedTest,
    Priority,
    Requirement,
    TestCase,
    TestSource,
    TestStep,
    TestType,
)


# ---------------------------------------------------------------------------
# Fixtures and helpers
# ---------------------------------------------------------------------------


def _make_requirement(
    title: str = "User Login",
    description: str = "Users authenticate with email and password.",
    priority: Priority = Priority.HIGH,
    acceptance_criteria: list[str] | None = None,
) -> Requirement:
    return Requirement(
        title=title,
        description=description,
        priority=priority,
        acceptance_criteria=acceptance_criteria or [
            "Valid credentials redirect to dashboard",
            "Invalid credentials show error message",
        ],
    )


def _make_steps(n: int = 2) -> list[dict[str, Any]]:
    return [
        {
            "order": i,
            "action": f"Step {i} action",
            "expected_result": f"Step {i} result",
            "data": f"data{i}",
        }
        for i in range(1, n + 1)
    ]


def _make_raw_test_case(
    title: str = "Login with valid credentials",
    scenario_type: str = "positive",
    priority: str = "high",
    test_type: str = "functional",
    tags: list[str] | None = None,
    steps: list[dict[str, Any]] | None = None,
    expected_results: list[str] | None = None,
    preconditions: list[str] | None = None,
) -> dict[str, Any]:
    return {
        "title": title,
        "description": f"Verifies {title}.",
        "preconditions": preconditions or ["User account exists"],
        "steps": steps if steps is not None else _make_steps(3),
        "expected_results": expected_results or ["User is redirected to dashboard"],
        "priority": priority,
        "test_type": test_type,
        "tags": tags or ["positive", "smoke"],
        "scenario_type": scenario_type,
    }


def _llm_response_from_cases(cases: list[dict[str, Any]]) -> LLMResponse:
    """Build an LLMResponse whose structured_output wraps the given cases."""
    payload = {"test_cases": cases}
    return LLMResponse(
        content=json.dumps(payload),
        structured_output=payload,
        model="mock-model",
        provider="mock",
    )


class MockProvider(LLMProviderBase):
    """Test double that returns a pre-set LLMResponse."""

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


def _agent_with(cases: list[dict[str, Any]]) -> TestGenerationAgent:
    return TestGenerationAgent(provider=MockProvider(_llm_response_from_cases(cases)))


# ===========================================================================
# TestGenerationAgent — instantiation
# ===========================================================================


@pytest.mark.unit
class TestAgentInstantiation:
    def test_valid_provider_accepted(self) -> None:
        provider = MockProvider(_llm_response_from_cases([]))
        agent = TestGenerationAgent(provider=provider)
        assert agent is not None

    def test_non_protocol_object_rejected(self) -> None:
        with pytest.raises(TypeError, match="LLMProviderProtocol"):
            TestGenerationAgent(provider="not-a-provider")  # type: ignore[arg-type]

    def test_plain_mock_rejected(self) -> None:
        """A MagicMock without the required properties/methods is not a protocol instance."""
        m = MagicMock(spec=[])  # no attributes
        # MagicMock with no spec attributes does not satisfy the protocol.
        # (This test verifies the isinstance check catches it.)
        if isinstance(m, LLMProviderProtocol):
            pytest.skip("MagicMock happens to satisfy Protocol on this Python version")
        with pytest.raises(TypeError):
            TestGenerationAgent(provider=m)  # type: ignore[arg-type]


# ===========================================================================
# TestGenerationAgent — successful generation
# ===========================================================================


@pytest.mark.unit
class TestAgentGenerate:
    def _req(self) -> Requirement:
        return _make_requirement()

    def test_returns_generation_result(self) -> None:
        agent = _agent_with([_make_raw_test_case()])
        result = agent.generate(GenerationRequest(requirement=self._req()))
        assert isinstance(result, GenerationResult)

    def test_correct_number_of_tests_returned(self) -> None:
        cases = [
            _make_raw_test_case("TC 1", scenario_type="positive"),
            _make_raw_test_case("TC 2", scenario_type="negative"),
            _make_raw_test_case("TC 3", scenario_type="boundary"),
        ]
        result = _agent_with(cases).generate(GenerationRequest(requirement=self._req()))
        assert len(result.generated_tests) == 3

    def test_result_contains_generated_test_objects(self) -> None:
        result = _agent_with([_make_raw_test_case()]).generate(
            GenerationRequest(requirement=self._req())
        )
        assert all(isinstance(gt, GeneratedTest) for gt in result.generated_tests)

    def test_inner_test_cases_are_test_case_instances(self) -> None:
        result = _agent_with([_make_raw_test_case()]).generate(
            GenerationRequest(requirement=self._req())
        )
        assert all(isinstance(gt.test_case, TestCase) for gt in result.generated_tests)

    def test_requirement_id_set_on_test_cases(self) -> None:
        req = self._req()
        result = _agent_with([_make_raw_test_case()]).generate(
            GenerationRequest(requirement=req)
        )
        for gt in result.generated_tests:
            assert gt.test_case.requirement_id == req.id

    def test_requirement_id_in_traceability(self) -> None:
        req = self._req()
        result = _agent_with([_make_raw_test_case()]).generate(
            GenerationRequest(requirement=req)
        )
        for gt in result.generated_tests:
            assert req.id in gt.test_case.traceability

    def test_source_forced_to_generated(self) -> None:
        result = _agent_with([_make_raw_test_case()]).generate(
            GenerationRequest(requirement=self._req())
        )
        for gt in result.generated_tests:
            assert gt.test_case.source == TestSource.GENERATED

    def test_automation_status_is_candidate(self) -> None:
        result = _agent_with([_make_raw_test_case()]).generate(
            GenerationRequest(requirement=self._req())
        )
        for gt in result.generated_tests:
            assert gt.test_case.automation_status == AutomationStatus.CANDIDATE

    def test_generated_tag_always_present(self) -> None:
        result = _agent_with([_make_raw_test_case()]).generate(
            GenerationRequest(requirement=self._req())
        )
        for gt in result.generated_tests:
            assert "generated" in gt.test_case.tags

    def test_generator_name_set(self) -> None:
        result = _agent_with([_make_raw_test_case()]).generate(
            GenerationRequest(requirement=self._req())
        )
        for gt in result.generated_tests:
            assert gt.generator_name == "TestGenerationAgent"

    def test_model_name_propagated(self) -> None:
        result = _agent_with([_make_raw_test_case()]).generate(
            GenerationRequest(requirement=self._req())
        )
        for gt in result.generated_tests:
            assert gt.model_name == "mock-model"

    def test_prompt_hash_populated(self) -> None:
        result = _agent_with([_make_raw_test_case()]).generate(
            GenerationRequest(requirement=self._req())
        )
        assert result.prompt_hash
        assert len(result.prompt_hash) == 64  # SHA-256 hex

    def test_prompt_hash_stable_for_same_input(self) -> None:
        req = self._req()
        gen_req = GenerationRequest(requirement=req)
        r1 = _agent_with([_make_raw_test_case()]).generate(gen_req)
        r2 = _agent_with([_make_raw_test_case()]).generate(gen_req)
        assert r1.prompt_hash == r2.prompt_hash

    def test_result_requirement_id_matches(self) -> None:
        req = self._req()
        result = _agent_with([_make_raw_test_case()]).generate(
            GenerationRequest(requirement=req)
        )
        assert result.requirement_id == req.id

    def test_scenario_counts_populated(self) -> None:
        cases = [
            _make_raw_test_case("P1", scenario_type="positive", tags=["positive"]),
            _make_raw_test_case("N1", scenario_type="negative", tags=["negative"]),
            _make_raw_test_case("N2", scenario_type="negative", tags=["negative"]),
        ]
        result = _agent_with(cases).generate(GenerationRequest(requirement=self._req()))
        assert result.scenario_counts.get("positive", 0) == 1
        assert result.scenario_counts.get("negative", 0) == 2

    def test_zero_tests_when_llm_returns_empty(self) -> None:
        result = _agent_with([]).generate(GenerationRequest(requirement=self._req()))
        assert len(result.generated_tests) == 0

    def test_raw_llm_text_stored(self) -> None:
        result = _agent_with([_make_raw_test_case()]).generate(
            GenerationRequest(requirement=self._req())
        )
        assert result.raw_llm_text

    def test_test_cases_property_returns_inner_cases(self) -> None:
        cases = [_make_raw_test_case("A"), _make_raw_test_case("B")]
        result = _agent_with(cases).generate(GenerationRequest(requirement=self._req()))
        tc_list = result.test_cases
        assert len(tc_list) == 2
        assert all(isinstance(tc, TestCase) for tc in tc_list)

    def test_critical_priority_adds_smoke_critical_tags(self) -> None:
        case = _make_raw_test_case(priority="critical", tags=[])
        result = _agent_with([case]).generate(GenerationRequest(requirement=self._req()))
        tc = result.generated_tests[0].test_case
        assert "smoke" in tc.tags
        assert "critical" in tc.tags

    def test_integration_test_type_adds_integration_tag(self) -> None:
        case = _make_raw_test_case(test_type="integration", tags=[])
        result = _agent_with([case]).generate(GenerationRequest(requirement=self._req()))
        tc = result.generated_tests[0].test_case
        assert "integration" in tc.tags

    def test_duplicate_titles_deduplicated(self) -> None:
        cases = [
            _make_raw_test_case("Login success"),
            _make_raw_test_case("Login success"),  # duplicate
            _make_raw_test_case("Login failure"),
        ]
        result = _agent_with(cases).generate(GenerationRequest(requirement=self._req()))
        assert len(result.generated_tests) == 2
        assert result.rejected_count == 1

    def test_playwright_code_in_steps_causes_rejection(self) -> None:
        bad_steps = [
            {"order": 1, "action": "page.goto('/login')", "expected_result": ""},
        ]
        case = _make_raw_test_case(steps=bad_steps)
        result = _agent_with([case]).generate(GenerationRequest(requirement=self._req()))
        assert len(result.generated_tests) == 0
        assert result.rejected_count == 1

    def test_existing_titles_included_in_prompt(self) -> None:
        """Verify the agent doesn't crash with existing_test_titles set."""
        req = self._req()
        gen_req = GenerationRequest(
            requirement=req,
            existing_test_titles=["Already existing test"],
        )
        result = _agent_with([_make_raw_test_case()]).generate(gen_req)
        assert isinstance(result, GenerationResult)

    def test_app_context_included_in_prompt(self) -> None:
        """Verify the agent doesn't crash with app_context set."""
        gen_req = GenerationRequest(
            requirement=self._req(),
            app_context="React SPA backed by FastAPI and PostgreSQL.",
        )
        result = _agent_with([_make_raw_test_case()]).generate(gen_req)
        assert isinstance(result, GenerationResult)

    def test_scenario_type_filter_respected_in_request(self) -> None:
        """Agent must not crash when only a subset of scenario types is requested."""
        gen_req = GenerationRequest(
            requirement=self._req(),
            scenario_types=[ScenarioType.POSITIVE, ScenarioType.NEGATIVE],
        )
        result = _agent_with([_make_raw_test_case()]).generate(gen_req)
        assert isinstance(result, GenerationResult)

    def test_confidence_above_zero(self) -> None:
        result = _agent_with([_make_raw_test_case()]).generate(
            GenerationRequest(requirement=self._req())
        )
        for gt in result.generated_tests:
            assert 0.0 < gt.confidence <= 1.0

    def test_review_status_pending(self) -> None:
        result = _agent_with([_make_raw_test_case()]).generate(
            GenerationRequest(requirement=self._req())
        )
        for gt in result.generated_tests:
            assert gt.review_status == "pending"


# ===========================================================================
# TestCaseValidator
# ===========================================================================


@pytest.mark.unit
class TestTestCaseValidator:
    def _validator(self, req_id: str = "REQ-001") -> TestCaseValidator:
        return TestCaseValidator(requirement_id=req_id)

    def _tc(
        self,
        title: str = "Valid TC",
        steps: list[TestStep] | None = None,
        expected_results: list[str] | None = None,
        description: str = "Some description",
        tags: list[str] | None = None,
        priority: Priority = Priority.MEDIUM,
        test_type: TestType = TestType.FUNCTIONAL,
    ) -> TestCase:
        if steps is None:
            steps = [TestStep(order=1, action="Do something", expected_result="It works")]
        # Use sentinel to distinguish "caller passed []" from "caller passed nothing"
        _er = ["Expected outcome"] if expected_results is None else expected_results
        if not _er:
            # Use model_construct to bypass the field_validator for empty list tests
            return TestCase.model_construct(
                title=title,
                description=description,
                steps=steps,
                expected_results=[],
                tags=tags or [],
                priority=priority,
                test_type=test_type,
                preconditions=[],
                traceability=[],
                requirement_id="",
                automation_status=AutomationStatus.CANDIDATE,
                source=TestSource.GENERATED,
            )
        return TestCase(
            title=title,
            description=description,
            steps=steps,
            expected_results=_er,
            tags=tags or [],
            priority=priority,
            test_type=test_type,
        )

    def test_valid_test_case_passes(self) -> None:
        v = self._validator()
        tc = self._tc()
        result = v.validate(tc)
        assert result is not None

    def test_empty_title_rejected(self) -> None:
        # TestCase.title is validated at construction time — blank is stripped
        # and rejected by the field_validator before the object is created.
        # We verify the validator's title check by bypassing model validation
        # via model_construct (skips pydantic validators).
        from pydantic import ValidationError as PydanticValidationError
        v = self._validator()
        # Build a TestCase with a blank title using model_construct to bypass
        # domain-level validation — simulates a test case that slipped through.
        tc = TestCase.model_construct(
            title="  ",
            description="desc",
            steps=[TestStep(order=1, action="Do it")],
            expected_results=["ok"],
            tags=[],
            priority=Priority.MEDIUM,
            test_type=TestType.FUNCTIONAL,
            preconditions=[],
            traceability=[],
            requirement_id="",
            automation_status=AutomationStatus.CANDIDATE,
            source=TestSource.GENERATED,
        )
        result = v.validate(tc)
        assert result is None
        assert v.rejected_count == 1

    def test_duplicate_title_rejected(self) -> None:
        v = self._validator()
        tc1 = self._tc(title="Login test")
        tc2 = self._tc(title="Login test")
        v.validate(tc1)
        result = v.validate(tc2)
        assert result is None
        assert v.rejected_count == 1

    def test_case_insensitive_duplicate_detection(self) -> None:
        v = self._validator()
        v.validate(self._tc(title="Login Test"))
        result = v.validate(self._tc(title="login test"))
        assert result is None

    def test_playwright_code_in_step_rejected(self) -> None:
        v = self._validator()
        bad_step = TestStep(order=1, action="page.goto('/login')")
        tc = self._tc(steps=[bad_step])
        result = v.validate(tc)
        assert result is None
        assert v.rejected_count == 1

    def test_expect_call_in_step_rejected(self) -> None:
        v = self._validator()
        tc = self._tc(steps=[TestStep(order=1, action="expect(page).to_have_title('App')")])
        result = v.validate(tc)
        assert result is None

    def test_async_def_in_step_rejected(self) -> None:
        v = self._validator()
        tc = self._tc(steps=[TestStep(order=1, action="async def test_login(): pass")])
        result = v.validate(tc)
        assert result is None

    def test_empty_steps_with_description_auto_fixed(self) -> None:
        v = self._validator()
        tc = self._tc(steps=[], description="Navigate to login page")
        result = v.validate(tc)
        assert result is not None
        assert len(result.steps) == 1
        assert any(e.auto_fixed for e in v.errors)

    def test_empty_steps_with_empty_description_rejected(self) -> None:
        v = self._validator()
        tc = self._tc(steps=[], description="")
        result = v.validate(tc)
        assert result is None
        assert v.rejected_count == 1

    def test_steps_renumbered_sequentially(self) -> None:
        # TestCase validates step order at construction; we use model_construct
        # to simulate a case where steps arrive with non-sequential orders.
        v = self._validator()
        s1 = TestStep(order=1, action="First step")
        s2 = TestStep(order=1, action="Second step")   # duplicate order
        # Manually set order to non-sequential after construction.
        s2.order = 7
        tc = TestCase.model_construct(
            title="Re-number TC",
            description="desc",
            steps=[s1, s2],
            expected_results=["ok"],
            tags=[],
            priority=Priority.MEDIUM,
            test_type=TestType.FUNCTIONAL,
            preconditions=[],
            traceability=[],
            requirement_id="",
            automation_status=AutomationStatus.CANDIDATE,
            source=TestSource.GENERATED,
        )
        result = v.validate(tc)
        assert result is not None
        assert result.steps[0].order == 1
        assert result.steps[1].order == 2

    def test_empty_expected_results_auto_filled(self) -> None:
        v = self._validator()
        tc = self._tc(expected_results=[])
        result = v.validate(tc)
        assert result is not None
        assert len(result.expected_results) == 1
        assert any(e.auto_fixed and e.field == "expected_results" for e in v.errors)

    def test_traceability_auto_filled_with_req_id(self) -> None:
        v = self._validator(req_id="REQ-42")
        tc = self._tc()
        tc.traceability = []
        result = v.validate(tc)
        assert result is not None
        assert "REQ-42" in result.traceability

    def test_unknown_tags_stripped(self) -> None:
        v = self._validator()
        tc = self._tc(tags=["smoke", "unknown_xyz", "regression"])
        result = v.validate(tc)
        assert result is not None
        assert "unknown_xyz" not in result.tags
        assert "smoke" in result.tags
        assert "regression" in result.tags

    def test_critical_priority_adds_smoke_critical_tags(self) -> None:
        v = self._validator()
        tc = self._tc(priority=Priority.CRITICAL, tags=[])
        result = v.validate(tc)
        assert result is not None
        assert "smoke" in result.tags
        assert "critical" in result.tags

    def test_generated_tag_always_added(self) -> None:
        v = self._validator()
        tc = self._tc(tags=[])
        result = v.validate(tc)
        assert result is not None
        assert "generated" in result.tags

    def test_source_forced_to_generated(self) -> None:
        v = self._validator()
        tc = self._tc()
        tc.source = TestSource.MANUAL
        result = v.validate(tc)
        assert result is not None
        assert result.source == TestSource.GENERATED

    def test_auto_fixed_flag_set_on_auto_corrections(self) -> None:
        v = self._validator()
        tc = self._tc(expected_results=[])
        v.validate(tc)
        auto_fix_errors = [e for e in v.errors if e.auto_fixed]
        assert auto_fix_errors, "Expected at least one auto-fixed ValidationError"

    def test_integration_type_adds_integration_tag(self) -> None:
        v = self._validator()
        tc = self._tc(test_type=TestType.INTEGRATION, tags=[])
        result = v.validate(tc)
        assert result is not None
        assert "integration" in result.tags


# ===========================================================================
# _parse_llm_response
# ===========================================================================


@pytest.mark.unit
class TestParseLLMResponse:
    def test_structured_output_used_when_available(self) -> None:
        cases = [_make_raw_test_case()]
        structured = {"test_cases": cases}
        result = _parse_llm_response("irrelevant text", structured)
        assert len(result) == 1

    def test_raw_json_object_with_test_cases_key(self) -> None:
        cases = [_make_raw_test_case()]
        raw = json.dumps({"test_cases": cases})
        result = _parse_llm_response(raw, None)
        assert len(result) == 1

    def test_raw_json_array(self) -> None:
        cases = [_make_raw_test_case(), _make_raw_test_case("TC 2")]
        raw = json.dumps(cases)
        result = _parse_llm_response(raw, None)
        assert len(result) == 2

    def test_markdown_fences_stripped(self) -> None:
        cases = [_make_raw_test_case()]
        raw = "```json\n" + json.dumps({"test_cases": cases}) + "\n```"
        result = _parse_llm_response(raw, None)
        assert len(result) == 1

    def test_invalid_text_returns_empty(self) -> None:
        result = _parse_llm_response("Sorry, I cannot help with that.", None)
        assert result == []

    def test_empty_string_returns_empty(self) -> None:
        assert _parse_llm_response("", None) == []

    def test_structured_output_list_in_test_cases(self) -> None:
        """structured_output['test_cases'] must be a list to be used."""
        structured = {"test_cases": "not a list"}
        raw = json.dumps({"test_cases": [_make_raw_test_case()]})
        result = _parse_llm_response(raw, structured)
        # Falls back to raw text since structured value is not a list.
        assert len(result) == 1

    def test_json_embedded_in_prose(self) -> None:
        cases = [_make_raw_test_case()]
        # Wrap in the expected {"test_cases": [...]} structure embedded in prose
        raw = "Here are the tests:\n" + json.dumps({"test_cases": cases}) + "\nEnd."
        result = _parse_llm_response(raw, None)
        assert len(result) == 1


# ===========================================================================
# _dict_to_test_case
# ===========================================================================


@pytest.mark.unit
class TestDictToTestCase:
    def test_valid_dict_converts_correctly(self) -> None:
        raw = _make_raw_test_case(title="TC-A", scenario_type="positive", priority="high")
        tc = _dict_to_test_case(raw, "REQ-1")
        assert tc is not None
        assert tc.title == "TC-A"
        assert tc.priority == Priority.HIGH
        assert tc.requirement_id == "REQ-1"

    def test_unknown_priority_coerced_to_medium(self) -> None:
        raw = _make_raw_test_case(priority="super_high")
        tc = _dict_to_test_case(raw, "REQ-1")
        assert tc is not None
        assert tc.priority == Priority.MEDIUM

    def test_unknown_test_type_coerced_to_functional(self) -> None:
        raw = {**_make_raw_test_case(), "test_type": "exploratory_extended"}
        tc = _dict_to_test_case(raw, "REQ-1")
        assert tc is not None
        assert tc.test_type == TestType.FUNCTIONAL

    def test_scenario_type_added_as_tag(self) -> None:
        raw = _make_raw_test_case(scenario_type="boundary", tags=[])
        tc = _dict_to_test_case(raw, "REQ-1")
        assert tc is not None
        assert "boundary" in tc.tags

    def test_empty_step_actions_skipped(self) -> None:
        raw = _make_raw_test_case()
        raw["steps"] = [
            {"order": 1, "action": "Valid action", "expected_result": ""},
            {"order": 2, "action": "", "expected_result": ""},  # empty — skipped
        ]
        tc = _dict_to_test_case(raw, "REQ-1")
        assert tc is not None
        assert len(tc.steps) == 1

    def test_steps_renumbered_after_empty_skip(self) -> None:
        raw = _make_raw_test_case()
        # Raw dict steps: order values don't matter — _dict_to_test_case
        # uses its own counter and skips empty actions.
        raw["steps"] = [
            {"order": 1, "action": "First"},
            {"order": 2, "action": ""},   # skipped — empty action
            {"order": 3, "action": "Third"},
        ]
        tc = _dict_to_test_case(raw, "REQ-1")
        assert tc is not None
        assert len(tc.steps) == 2
        assert tc.steps[0].order == 1
        assert tc.steps[0].action == "First"
        assert tc.steps[1].order == 2    # renumbered because middle was skipped
        assert tc.steps[1].action == "Third"

    def test_requirement_id_in_traceability(self) -> None:
        raw = _make_raw_test_case()
        tc = _dict_to_test_case(raw, "REQ-77")
        assert tc is not None
        assert "REQ-77" in tc.traceability

    def test_source_is_generated(self) -> None:
        raw = _make_raw_test_case()
        tc = _dict_to_test_case(raw, "REQ-1")
        assert tc is not None
        assert tc.source == TestSource.GENERATED

    def test_automation_status_is_candidate(self) -> None:
        raw = _make_raw_test_case()
        tc = _dict_to_test_case(raw, "REQ-1")
        assert tc is not None
        assert tc.automation_status == AutomationStatus.CANDIDATE


# ===========================================================================
# _compute_confidence
# ===========================================================================


@pytest.mark.unit
class TestComputeConfidence:
    def _tc(self, n_steps: int = 1, has_desc: bool = False,
            has_precond: bool = False, n_expected: int = 1,
            steps_have_result: bool = False, steps_have_data: bool = False) -> TestCase:
        steps = [
            TestStep(
                order=i,
                action=f"Action {i}",
                expected_result="ok" if steps_have_result else "",
                data="d" if steps_have_data else "",
            )
            for i in range(1, n_steps + 1)
        ]
        return TestCase(
            title="TC",
            description="desc" if has_desc else "",
            preconditions=["precond"] if has_precond else [],
            steps=steps,
            expected_results=["ok"] * n_expected,
        )

    def test_minimal_case_returns_positive_score(self) -> None:
        tc = self._tc()
        score = _compute_confidence(tc)
        assert 0.0 < score <= 1.0

    def test_richer_case_has_higher_score(self) -> None:
        minimal = self._tc(n_steps=1)
        rich = self._tc(
            n_steps=5,
            has_desc=True,
            has_precond=True,
            n_expected=2,
            steps_have_result=True,
            steps_have_data=True,
        )
        assert _compute_confidence(rich) > _compute_confidence(minimal)

    def test_score_capped_at_one(self) -> None:
        tc = self._tc(
            n_steps=10,
            has_desc=True,
            has_precond=True,
            n_expected=5,
            steps_have_result=True,
            steps_have_data=True,
        )
        assert _compute_confidence(tc) <= 1.0


# ===========================================================================
# save_as_json
# ===========================================================================


@pytest.mark.unit
class TestSaveAsJson:
    def _result(self) -> GenerationResult:
        req = _make_requirement()
        agent = _agent_with([_make_raw_test_case()])
        return agent.generate(GenerationRequest(requirement=req))

    def test_file_created(self, tmp_path: Path) -> None:
        result = self._result()
        out = save_as_json(result, tmp_path / "tests.json")
        assert out.exists()

    def test_file_is_valid_json(self, tmp_path: Path) -> None:
        result = self._result()
        out = save_as_json(result, tmp_path / "tests.json")
        doc = json.loads(out.read_text())
        assert isinstance(doc, dict)

    def test_file_contains_requirement_id(self, tmp_path: Path) -> None:
        req = _make_requirement()
        agent = _agent_with([_make_raw_test_case()])
        result = agent.generate(GenerationRequest(requirement=req))
        out = save_as_json(result, tmp_path / "tests.json")
        doc = json.loads(out.read_text())
        assert doc["requirement_id"] == req.id

    def test_generated_tests_array_present(self, tmp_path: Path) -> None:
        result = self._result()
        out = save_as_json(result, tmp_path / "tests.json")
        doc = json.loads(out.read_text())
        assert "generated_tests" in doc
        assert isinstance(doc["generated_tests"], list)
        assert len(doc["generated_tests"]) == len(result.generated_tests)

    def test_round_trip_via_from_dict(self, tmp_path: Path) -> None:
        result = self._result()
        out = save_as_json(result, tmp_path / "tests.json")
        doc = json.loads(out.read_text())
        for raw_gt in doc["generated_tests"]:
            restored = GeneratedTest.from_dict(raw_gt)
            assert isinstance(restored, GeneratedTest)
            assert isinstance(restored.test_case, TestCase)

    def test_parent_dirs_created(self, tmp_path: Path) -> None:
        result = self._result()
        deep_path = tmp_path / "nested" / "dir" / "tests.json"
        save_as_json(result, deep_path)
        assert deep_path.exists()

    def test_validation_errors_included(self, tmp_path: Path) -> None:
        req = _make_requirement()
        # Generate two identical titles — one will be auto-rejected.
        agent = _agent_with([_make_raw_test_case("Same"), _make_raw_test_case("Same")])
        result = agent.generate(GenerationRequest(requirement=req))
        out = save_as_json(result, tmp_path / "tests.json")
        doc = json.loads(out.read_text())
        assert "validation_errors" in doc


# ===========================================================================
# save_as_markdown
# ===========================================================================


@pytest.mark.unit
class TestSaveAsMarkdown:
    def _result(self, title: str = "Login with valid credentials") -> GenerationResult:
        req = _make_requirement()
        agent = _agent_with([_make_raw_test_case(title=title)])
        return agent.generate(GenerationRequest(requirement=req))

    def test_file_created(self, tmp_path: Path) -> None:
        result = self._result()
        out = save_as_markdown(result, tmp_path / "tests.md")
        assert out.exists()

    def test_file_is_non_empty(self, tmp_path: Path) -> None:
        result = self._result()
        out = save_as_markdown(result, tmp_path / "tests.md")
        assert out.stat().st_size > 0

    def test_contains_test_title(self, tmp_path: Path) -> None:
        result = self._result(title="Login with valid credentials")
        out = save_as_markdown(result, tmp_path / "tests.md")
        content = out.read_text()
        assert "Login with valid credentials" in content

    def test_contains_steps_table(self, tmp_path: Path) -> None:
        result = self._result()
        out = save_as_markdown(result, tmp_path / "tests.md")
        content = out.read_text()
        assert "| # | Action |" in content

    def test_contains_requirement_id(self, tmp_path: Path) -> None:
        req = _make_requirement()
        agent = _agent_with([_make_raw_test_case()])
        result = agent.generate(GenerationRequest(requirement=req))
        out = save_as_markdown(result, tmp_path / "tests.md")
        content = out.read_text()
        assert req.id in content

    def test_scenario_counts_section_present(self, tmp_path: Path) -> None:
        result = self._result()
        out = save_as_markdown(result, tmp_path / "tests.md")
        content = out.read_text()
        assert "Scenario Coverage" in content

    def test_parent_dirs_created(self, tmp_path: Path) -> None:
        result = self._result()
        deep = tmp_path / "a" / "b" / "report.md"
        save_as_markdown(result, deep)
        assert deep.exists()

    def test_multiple_tests_all_in_output(self, tmp_path: Path) -> None:
        cases = [
            _make_raw_test_case("Test Alpha"),
            _make_raw_test_case("Test Beta"),
        ]
        req = _make_requirement()
        result = _agent_with(cases).generate(GenerationRequest(requirement=req))
        out = save_as_markdown(result, tmp_path / "multi.md")
        content = out.read_text()
        assert "Test Alpha" in content
        assert "Test Beta" in content


# ===========================================================================
# Package-level imports
# ===========================================================================


@pytest.mark.unit
class TestPackageImports:
    def test_all_public_symbols_importable(self) -> None:
        from agents import (  # noqa: F401
            GenerationRequest,
            GenerationResult,
            ScenarioType,
            TestCaseValidator,
            TestGenerationAgent,
            ValidationError,
            save_as_json,
            save_as_markdown,
        )

    def test_agent_module_does_not_import_llm_sdks(self) -> None:
        import sys
        import agents.test_generation  # noqa: F401
        sdk_modules = [
            m for m in sys.modules
            if any(p in m for p in ("openai", "anthropic", "google.genai", "boto3"))
            and not m.startswith("llm.")
        ]
        assert sdk_modules == [], f"SDK modules loaded: {sdk_modules}"
