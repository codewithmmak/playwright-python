"""Unit tests for the QA agent system domain models.

Coverage
--------
- Default construction and field defaults for every model
- Required-field validation (missing fields raise ValidationError)
- Value constraints (empty strings, out-of-range scores, bad enum values)
- TestCase step-order validator
- Mutation via field assignment (validate_assignment=True)
- Extra-field rejection
- JSON round-trip: to_json() → from_json() → equality
- dict round-trip: to_dict() → from_dict() → equality
- to_json(exclude_none=True) omits None values
- Cross-model relationships (ids match across linked models)
- All enumerations have the expected members
- Top-level package re-exports work (from models import ...)
"""

from __future__ import annotations

import json
import uuid
from datetime import UTC, datetime

import pytest
from pydantic import ValidationError

from models.domain import (
    AutomationStatus,
    BaseAgentModel,
    Defect,
    DefectSeverity,
    DefectStatus,
    ExecutionStatus,
    FailureAnalysis,
    FailureCategory,
    GeneratedTest,
    Priority,
    Requirement,
    RequirementStatus,
    RequirementType,
    TestCase,
    TestExecution,
    TestPlan,
    TestResult,
    TestResultStatus,
    TestSource,
    TestStep,
    TestType,
)


# ---------------------------------------------------------------------------
# Fixtures — minimal valid instances reused across test classes
# ---------------------------------------------------------------------------


@pytest.fixture
def step() -> TestStep:
    return TestStep(order=1, action="Click the Login button")


@pytest.fixture
def step_with_result() -> TestStep:
    return TestStep(
        order=1,
        action="Enter username 'admin'",
        expected_result="Username field shows 'admin'",
        data="admin",
        notes="Use the default admin credential",
    )


@pytest.fixture
def requirement() -> Requirement:
    return Requirement(
        title="User can log in with valid credentials",
        description="Given valid credentials, the user reaches the dashboard.",
    )


@pytest.fixture
def test_case(step: TestStep) -> TestCase:
    return TestCase(
        title="Login with valid credentials",
        requirement_id="REQ-001",
        description="Verifies successful login flow.",
        preconditions=["User account exists", "App is running"],
        steps=[step],
        expected_results=["Dashboard is displayed"],
        priority=Priority.HIGH,
        test_type=TestType.FUNCTIONAL,
        tags=["smoke", "auth"],
        automation_status=AutomationStatus.CANDIDATE,
        source=TestSource.MANUAL,
        traceability=["REQ-001", "JIRA-42"],
    )


@pytest.fixture
def test_plan(test_case: TestCase, requirement: Requirement) -> TestPlan:
    return TestPlan(
        title="Sprint 5 Regression",
        requirement_ids=[requirement.id],
        test_case_ids=[test_case.id],
        environment="staging",
    )


@pytest.fixture
def execution(test_plan: TestPlan) -> TestExecution:
    return TestExecution(
        test_plan_id=test_plan.id,
        environment="staging",
        status=ExecutionStatus.RUNNING,
        triggered_by="ci-bot",
        branch="main",
        commit_sha="abc123def",
    )


@pytest.fixture
def result(execution: TestExecution, test_case: TestCase) -> TestResult:
    return TestResult(
        execution_id=execution.id,
        test_case_id=test_case.id,
        status=TestResultStatus.PASSED,
        duration_ms=1234.5,
    )


@pytest.fixture
def failed_result(execution: TestExecution, test_case: TestCase) -> TestResult:
    return TestResult(
        execution_id=execution.id,
        test_case_id=test_case.id,
        status=TestResultStatus.FAILED,
        duration_ms=850.0,
        error_message="AssertionError: Expected 'Dashboard' in title",
        stack_trace="tests/test_login.py:42\n  assert 'Dashboard' in page.title()",
        screenshot_path="artifacts/screenshots/test_login.png",
        trace_path="artifacts/traces/test_login.zip",
        log_output=["INFO: Navigating to /login", "ERROR: Title mismatch"],
    )


@pytest.fixture
def defect(failed_result: TestResult, test_case: TestCase) -> Defect:
    return Defect(
        test_result_id=failed_result.id,
        test_case_id=test_case.id,
        title="Login page title is wrong after redirect",
        description="After login the page title contains 'Error' not 'Dashboard'.",
        severity=DefectSeverity.CRITICAL,
        external_id="JIRA-99",
        external_url="https://jira.example.com/browse/JIRA-99",
    )


@pytest.fixture
def generated_test(test_case: TestCase, requirement: Requirement) -> GeneratedTest:
    return GeneratedTest(
        test_case=test_case,
        requirement_id=requirement.id,
        generator_name="TestGenerationAgent",
        model_name="gemini-2.0-flash",
        prompt_hash="a" * 64,
        confidence=0.92,
        review_status="pending",
    )


@pytest.fixture
def failure_analysis(failed_result: TestResult, test_case: TestCase) -> FailureAnalysis:
    return FailureAnalysis(
        test_result_id=failed_result.id,
        test_case_id=test_case.id,
        category=FailureCategory.APPLICATION_BUG,
        root_cause="Redirect URL changed from /dashboard to /home in last deploy.",
        evidence=["Title was 'Home' expected 'Dashboard'", "Status 200 returned"],
        suggested_fix="Update redirect target in auth controller to /dashboard.",
        affected_component="auth.controller",
        confidence=0.87,
        analyzer_name="FailureAnalysisAgent",
        model_name="gemini-2.0-flash",
    )


# ===========================================================================
# Enumerations
# ===========================================================================


@pytest.mark.unit
class TestEnumerations:
    """All enums expose the expected members and are str subclasses."""

    def test_priority_members(self) -> None:
        assert set(Priority) == {
            Priority.CRITICAL, Priority.HIGH, Priority.MEDIUM, Priority.LOW
        }

    def test_priority_is_str(self) -> None:
        assert isinstance(Priority.HIGH, str)
        assert Priority.HIGH == "high"

    def test_test_type_members(self) -> None:
        expected = {
            "functional", "integration", "regression", "smoke", "performance",
            "security", "accessibility", "exploratory", "unit",
        }
        assert {t.value for t in TestType} == expected

    def test_automation_status_members(self) -> None:
        expected = {
            "pending", "candidate", "in_progress", "automated",
            "blocked", "not_applicable",
        }
        assert {s.value for s in AutomationStatus} == expected

    def test_test_source_members(self) -> None:
        assert {s.value for s in TestSource} == {
            "manual", "generated", "imported", "derived"
        }

    def test_requirement_type_members(self) -> None:
        assert {t.value for t in RequirementType} == {
            "functional", "non_functional", "business",
            "technical", "security", "performance",
        }

    def test_requirement_status_members(self) -> None:
        assert {s.value for s in RequirementStatus} == {
            "draft", "approved", "implemented", "deprecated"
        }

    def test_execution_status_members(self) -> None:
        assert {s.value for s in ExecutionStatus} == {
            "pending", "running", "completed", "aborted"
        }

    def test_test_result_status_members(self) -> None:
        assert {s.value for s in TestResultStatus} == {
            "passed", "failed", "skipped", "error", "blocked"
        }

    def test_defect_severity_members(self) -> None:
        assert {s.value for s in DefectSeverity} == {
            "blocker", "critical", "major", "minor", "trivial"
        }

    def test_defect_status_members(self) -> None:
        assert {s.value for s in DefectStatus} == {
            "open", "in_progress", "resolved", "closed", "wont_fix", "duplicate"
        }

    def test_failure_category_members(self) -> None:
        assert {c.value for c in FailureCategory} == {
            "application_bug", "test_bug", "environment",
            "flaky", "data", "configuration", "unknown",
            # Extended categories added by FailureAnalyzerAgent
            "locator_issue", "timing_synchronization",
            "authentication", "infrastructure",
        }

    def test_enum_values_serialize_as_strings_in_json(
        self, test_case: TestCase
    ) -> None:
        data = test_case.to_dict()
        assert data["priority"] == "high"
        assert data["test_type"] == "functional"
        assert data["automation_status"] == "candidate"
        assert data["source"] == "manual"


# ===========================================================================
# BaseAgentModel
# ===========================================================================


@pytest.mark.unit
class TestBaseAgentModel:
    """BaseAgentModel serialisation helpers."""

    def test_to_dict_returns_json_safe_types(self, requirement: Requirement) -> None:
        d = requirement.to_dict()
        assert isinstance(d, dict)
        # datetime must be serialised to ISO string
        assert isinstance(d["created_at"], str)
        assert isinstance(d["updated_at"], str)
        # enum values must be plain strings
        assert d["priority"] == "medium"
        assert d["status"] == "draft"
        assert d["type"] == "functional"

    def test_to_json_produces_valid_json(self, requirement: Requirement) -> None:
        raw = requirement.to_json()
        parsed = json.loads(raw)
        assert parsed["title"] == requirement.title

    def test_to_json_compact(self, requirement: Requirement) -> None:
        compact = requirement.to_json(indent=None)
        assert "\n" not in compact

    def test_to_json_exclude_none_omits_none_fields(
        self, execution: TestExecution
    ) -> None:
        # finished_at defaults to None
        with_none = json.loads(execution.to_json())
        without_none = json.loads(execution.to_json(exclude_none=True))
        assert "finished_at" in with_none
        assert "finished_at" not in without_none

    def test_from_json_round_trip(self, test_case: TestCase) -> None:
        restored = TestCase.from_json(test_case.to_json())
        assert restored.id == test_case.id
        assert restored.title == test_case.title
        assert len(restored.steps) == len(test_case.steps)
        assert restored.steps[0].action == test_case.steps[0].action

    def test_from_dict_round_trip(self, defect: Defect) -> None:
        restored = Defect.from_dict(defect.to_dict())
        assert restored.id == defect.id
        assert restored.title == defect.title
        assert restored.severity == defect.severity

    def test_extra_fields_forbidden(self) -> None:
        with pytest.raises(ValidationError, match="Extra inputs are not permitted"):
            Requirement(title="T", description="D", nonexistent_field="x")  # type: ignore[call-arg]

    def test_whitespace_stripped_from_string_fields(self) -> None:
        req = Requirement(title="  Login test  ", description="  Desc  ")
        assert req.title == "Login test"
        assert req.description == "Desc"


# ===========================================================================
# Requirement
# ===========================================================================


@pytest.mark.unit
class TestRequirement:
    def test_default_fields(self, requirement: Requirement) -> None:
        assert isinstance(requirement.id, str)
        assert len(requirement.id) == 36  # UUID length
        assert requirement.type == RequirementType.FUNCTIONAL
        assert requirement.priority == Priority.MEDIUM
        assert requirement.status == RequirementStatus.DRAFT
        assert requirement.tags == []
        assert requirement.acceptance_criteria == []
        assert requirement.source == ""

    def test_id_is_unique_across_instances(self) -> None:
        r1 = Requirement(title="A", description="a")
        r2 = Requirement(title="B", description="b")
        assert r1.id != r2.id

    def test_explicit_id_preserved(self) -> None:
        custom_id = "REQ-001"
        req = Requirement(id=custom_id, title="T", description="D")
        assert req.id == custom_id

    def test_missing_title_raises(self) -> None:
        with pytest.raises(ValidationError, match="title"):
            Requirement(description="D")  # type: ignore[call-arg]

    def test_missing_description_raises(self) -> None:
        with pytest.raises(ValidationError, match="description"):
            Requirement(title="T")  # type: ignore[call-arg]

    def test_empty_title_raises(self) -> None:
        with pytest.raises(ValidationError, match="must not be empty"):
            Requirement(title="   ", description="D")

    def test_all_optional_fields(self) -> None:
        req = Requirement(
            title="Perf req",
            description="Response under 200ms",
            type=RequirementType.PERFORMANCE,
            priority=Priority.CRITICAL,
            status=RequirementStatus.APPROVED,
            source="PRD-v3 §4.2",
            tags=["perf", "sla"],
            acceptance_criteria=["p99 < 200ms", "p50 < 50ms"],
        )
        assert req.type == RequirementType.PERFORMANCE
        assert req.priority == Priority.CRITICAL
        assert req.status == RequirementStatus.APPROVED
        assert req.source == "PRD-v3 §4.2"
        assert len(req.tags) == 2
        assert len(req.acceptance_criteria) == 2

    def test_mutable_field_update(self, requirement: Requirement) -> None:
        requirement.status = RequirementStatus.APPROVED
        assert requirement.status == RequirementStatus.APPROVED

    def test_mutation_validates_enum(self, requirement: Requirement) -> None:
        with pytest.raises(ValidationError):
            requirement.status = "invalid_status"  # type: ignore[assignment]

    def test_timestamps_are_utc_aware(self, requirement: Requirement) -> None:
        assert requirement.created_at.tzinfo is not None
        assert requirement.updated_at.tzinfo is not None

    def test_json_round_trip(self, requirement: Requirement) -> None:
        restored = Requirement.from_json(requirement.to_json())
        assert restored == requirement


# ===========================================================================
# TestStep
# ===========================================================================


@pytest.mark.unit
class TestTestStep:
    def test_minimal_construction(self, step: TestStep) -> None:
        assert step.order == 1
        assert step.action == "Click the Login button"
        assert step.expected_result == ""
        assert step.data == ""
        assert step.notes == ""

    def test_full_construction(self, step_with_result: TestStep) -> None:
        assert step_with_result.expected_result == "Username field shows 'admin'"
        assert step_with_result.data == "admin"
        assert step_with_result.notes == "Use the default admin credential"

    def test_order_must_be_positive(self) -> None:
        with pytest.raises(ValidationError, match="greater than or equal to 1"):
            TestStep(order=0, action="Do something")

    def test_order_negative_raises(self) -> None:
        with pytest.raises(ValidationError):
            TestStep(order=-1, action="Do something")

    def test_missing_order_raises(self) -> None:
        with pytest.raises(ValidationError, match="order"):
            TestStep(action="Do something")  # type: ignore[call-arg]

    def test_missing_action_raises(self) -> None:
        with pytest.raises(ValidationError, match="action"):
            TestStep(order=1)  # type: ignore[call-arg]

    def test_empty_action_raises(self) -> None:
        with pytest.raises(ValidationError, match="must not be empty"):
            TestStep(order=1, action="   ")

    def test_json_round_trip(self, step_with_result: TestStep) -> None:
        restored = TestStep.from_json(step_with_result.to_json())
        assert restored == step_with_result


# ===========================================================================
# TestCase
# ===========================================================================


@pytest.mark.unit
class TestTestCase:
    def test_all_required_fields_present(self, test_case: TestCase) -> None:
        # 13 required fields from spec
        assert test_case.id
        assert test_case.title == "Login with valid credentials"
        assert test_case.requirement_id == "REQ-001"
        assert test_case.description == "Verifies successful login flow."
        assert test_case.preconditions == ["User account exists", "App is running"]
        assert len(test_case.steps) == 1
        assert test_case.expected_results == ["Dashboard is displayed"]
        assert test_case.priority == Priority.HIGH
        assert test_case.test_type == TestType.FUNCTIONAL
        assert test_case.tags == ["smoke", "auth"]
        assert test_case.automation_status == AutomationStatus.CANDIDATE
        assert test_case.source == TestSource.MANUAL
        assert test_case.traceability == ["REQ-001", "JIRA-42"]

    def test_defaults_for_optional_fields(self) -> None:
        tc = TestCase(title="Minimal")
        assert tc.requirement_id == ""
        assert tc.description == ""
        assert tc.preconditions == []
        assert tc.steps == []
        assert tc.expected_results == []
        assert tc.priority == Priority.MEDIUM
        assert tc.test_type == TestType.FUNCTIONAL
        assert tc.tags == []
        assert tc.automation_status == AutomationStatus.PENDING
        assert tc.source == TestSource.MANUAL
        assert tc.traceability == []

    def test_empty_title_raises(self) -> None:
        with pytest.raises(ValidationError, match="must not be empty"):
            TestCase(title="  ")

    def test_missing_title_raises(self) -> None:
        with pytest.raises(ValidationError, match="title"):
            TestCase()  # type: ignore[call-arg]

    def test_step_order_sequential_valid(self) -> None:
        steps = [
            TestStep(order=1, action="Step one"),
            TestStep(order=2, action="Step two"),
            TestStep(order=3, action="Step three"),
        ]
        tc = TestCase(title="Multi-step", steps=steps)
        assert len(tc.steps) == 3

    def test_step_order_gap_raises(self) -> None:
        steps = [
            TestStep(order=1, action="Step one"),
            TestStep(order=3, action="Step three"),  # gap at 2
        ]
        with pytest.raises(ValidationError, match="sequential"):
            TestCase(title="Gapped steps", steps=steps)

    def test_step_order_duplicate_raises(self) -> None:
        steps = [
            TestStep(order=1, action="Step A"),
            TestStep(order=1, action="Step B"),  # duplicate
        ]
        with pytest.raises(ValidationError, match="sequential"):
            TestCase(title="Dup steps", steps=steps)

    def test_step_order_not_starting_at_1_raises(self) -> None:
        steps = [TestStep(order=2, action="Starts at 2")]
        with pytest.raises(ValidationError, match="sequential"):
            TestCase(title="Wrong start", steps=steps)

    def test_automation_status_mutation(self, test_case: TestCase) -> None:
        test_case.automation_status = AutomationStatus.AUTOMATED
        assert test_case.automation_status == AutomationStatus.AUTOMATED

    def test_invalid_automation_status_raises(self, test_case: TestCase) -> None:
        with pytest.raises(ValidationError):
            test_case.automation_status = "INVALID"  # type: ignore[assignment]

    def test_invalid_priority_value_raises(self) -> None:
        with pytest.raises(ValidationError):
            TestCase(title="T", priority="urgent")  # type: ignore[call-arg]

    def test_json_round_trip_preserves_steps(self, test_case: TestCase) -> None:
        restored = TestCase.from_json(test_case.to_json())
        assert restored.id == test_case.id
        assert len(restored.steps) == 1
        assert restored.steps[0].action == test_case.steps[0].action
        assert restored.steps[0].order == test_case.steps[0].order

    def test_dict_round_trip(self, test_case: TestCase) -> None:
        restored = TestCase.from_dict(test_case.to_dict())
        assert restored == test_case

    def test_timestamps_present(self, test_case: TestCase) -> None:
        assert isinstance(test_case.created_at, datetime)
        assert isinstance(test_case.updated_at, datetime)
        assert test_case.created_at.tzinfo is not None


# ===========================================================================
# TestPlan
# ===========================================================================


@pytest.mark.unit
class TestTestPlan:
    def test_construction(self, test_plan: TestPlan) -> None:
        assert test_plan.title == "Sprint 5 Regression"
        assert len(test_plan.requirement_ids) == 1
        assert len(test_plan.test_case_ids) == 1
        assert test_plan.environment == "staging"

    def test_defaults(self) -> None:
        plan = TestPlan(title="Empty plan")
        assert plan.requirement_ids == []
        assert plan.test_case_ids == []
        assert plan.environment == "local"
        assert plan.tags == []

    def test_empty_title_raises(self) -> None:
        with pytest.raises(ValidationError, match="must not be empty"):
            TestPlan(title="")

    def test_json_round_trip(self, test_plan: TestPlan) -> None:
        assert TestPlan.from_json(test_plan.to_json()) == test_plan


# ===========================================================================
# TestExecution
# ===========================================================================


@pytest.mark.unit
class TestTestExecution:
    def test_construction(self, execution: TestExecution) -> None:
        assert execution.status == ExecutionStatus.RUNNING
        assert execution.environment == "staging"
        assert execution.triggered_by == "ci-bot"
        assert execution.branch == "main"
        assert execution.commit_sha == "abc123def"
        assert execution.finished_at is None

    def test_defaults(self) -> None:
        ex = TestExecution()
        assert ex.status == ExecutionStatus.PENDING
        assert ex.environment == "local"
        assert ex.finished_at is None
        assert ex.metadata == {}

    def test_status_mutation(self, execution: TestExecution) -> None:
        execution.status = ExecutionStatus.COMPLETED
        assert execution.status == ExecutionStatus.COMPLETED

    def test_finished_at_can_be_set(self, execution: TestExecution) -> None:
        now = datetime.now(UTC)
        execution.finished_at = now
        assert execution.finished_at == now

    def test_metadata_accepts_arbitrary_values(self) -> None:
        ex = TestExecution(
            metadata={"ci_url": "https://ci.example.com/42", "runner_id": "r-7"}
        )
        assert ex.metadata["ci_url"] == "https://ci.example.com/42"

    def test_json_round_trip_with_none(self, execution: TestExecution) -> None:
        restored = TestExecution.from_json(execution.to_json())
        assert restored.finished_at is None
        assert restored.status == execution.status

    def test_json_exclude_none(self, execution: TestExecution) -> None:
        d = json.loads(execution.to_json(exclude_none=True))
        assert "finished_at" not in d


# ===========================================================================
# TestResult
# ===========================================================================


@pytest.mark.unit
class TestTestResult:
    def test_passed_result(self, result: TestResult) -> None:
        assert result.status == TestResultStatus.PASSED
        assert result.duration_ms == 1234.5
        assert result.error_message == ""
        assert result.stack_trace == ""
        assert result.log_output == []

    def test_failed_result_fields(self, failed_result: TestResult) -> None:
        assert failed_result.status == TestResultStatus.FAILED
        assert "AssertionError" in failed_result.error_message
        assert "test_login.py" in failed_result.stack_trace
        assert failed_result.screenshot_path.endswith(".png")
        assert failed_result.trace_path.endswith(".zip")
        assert len(failed_result.log_output) == 2

    def test_missing_execution_id_raises(self, test_case: TestCase) -> None:
        with pytest.raises(ValidationError, match="execution_id"):
            TestResult(  # type: ignore[call-arg]
                test_case_id=test_case.id,
                status=TestResultStatus.PASSED,
            )

    def test_missing_test_case_id_raises(
        self, execution: TestExecution
    ) -> None:
        with pytest.raises(ValidationError, match="test_case_id"):
            TestResult(  # type: ignore[call-arg]
                execution_id=execution.id,
                status=TestResultStatus.PASSED,
            )

    def test_missing_status_raises(
        self, execution: TestExecution, test_case: TestCase
    ) -> None:
        with pytest.raises(ValidationError, match="status"):
            TestResult(  # type: ignore[call-arg]
                execution_id=execution.id,
                test_case_id=test_case.id,
            )

    def test_negative_duration_raises(
        self, execution: TestExecution, test_case: TestCase
    ) -> None:
        with pytest.raises(ValidationError, match="greater than or equal"):
            TestResult(
                execution_id=execution.id,
                test_case_id=test_case.id,
                status=TestResultStatus.PASSED,
                duration_ms=-1.0,
            )

    def test_json_round_trip(self, failed_result: TestResult) -> None:
        restored = TestResult.from_json(failed_result.to_json())
        assert restored.status == failed_result.status
        assert restored.error_message == failed_result.error_message
        assert restored.log_output == failed_result.log_output

    def test_cross_model_ids_consistent(
        self,
        execution: TestExecution,
        test_case: TestCase,
        result: TestResult,
    ) -> None:
        assert result.execution_id == execution.id
        assert result.test_case_id == test_case.id


# ===========================================================================
# Defect
# ===========================================================================


@pytest.mark.unit
class TestDefect:
    def test_construction(self, defect: Defect) -> None:
        assert defect.title == "Login page title is wrong after redirect"
        assert defect.severity == DefectSeverity.CRITICAL
        assert defect.status == DefectStatus.OPEN
        assert defect.external_id == "JIRA-99"
        assert defect.external_url == "https://jira.example.com/browse/JIRA-99"

    def test_defaults(
        self, failed_result: TestResult, test_case: TestCase
    ) -> None:
        d = Defect(
            test_result_id=failed_result.id,
            test_case_id=test_case.id,
            title="Bug title",
        )
        assert d.severity == DefectSeverity.MAJOR
        assert d.status == DefectStatus.OPEN
        assert d.external_id == ""
        assert d.description == ""
        assert d.tags == []

    def test_empty_title_raises(
        self, failed_result: TestResult, test_case: TestCase
    ) -> None:
        with pytest.raises(ValidationError, match="must not be empty"):
            Defect(
                test_result_id=failed_result.id,
                test_case_id=test_case.id,
                title="  ",
            )

    def test_missing_test_result_id_raises(self, test_case: TestCase) -> None:
        with pytest.raises(ValidationError, match="test_result_id"):
            Defect(test_case_id=test_case.id, title="T")  # type: ignore[call-arg]

    def test_status_mutation(self, defect: Defect) -> None:
        defect.status = DefectStatus.RESOLVED
        assert defect.status == DefectStatus.RESOLVED

    def test_cross_model_ids_consistent(
        self,
        defect: Defect,
        failed_result: TestResult,
        test_case: TestCase,
    ) -> None:
        assert defect.test_result_id == failed_result.id
        assert defect.test_case_id == test_case.id

    def test_json_round_trip(self, defect: Defect) -> None:
        assert Defect.from_json(defect.to_json()) == defect


# ===========================================================================
# GeneratedTest
# ===========================================================================


@pytest.mark.unit
class TestGeneratedTest:
    def test_construction(self, generated_test: GeneratedTest) -> None:
        assert generated_test.generator_name == "TestGenerationAgent"
        assert generated_test.model_name == "gemini-2.0-flash"
        assert generated_test.confidence == 0.92
        assert generated_test.review_status == "pending"
        assert generated_test.test_case.title == "Login with valid credentials"

    def test_defaults(self, test_case: TestCase) -> None:
        gt = GeneratedTest(test_case=test_case)
        assert gt.generator_name == ""
        assert gt.model_name == ""
        assert gt.prompt_hash == ""
        assert gt.confidence == 1.0
        assert gt.review_status == "pending"
        assert gt.review_notes == ""

    def test_missing_test_case_raises(self) -> None:
        with pytest.raises(ValidationError, match="test_case"):
            GeneratedTest()  # type: ignore[call-arg]

    def test_invalid_review_status_raises(self, test_case: TestCase) -> None:
        with pytest.raises(ValidationError, match="review_status"):
            GeneratedTest(test_case=test_case, review_status="unknown_state")

    def test_valid_review_statuses(self, test_case: TestCase) -> None:
        for status in ("pending", "approved", "rejected"):
            gt = GeneratedTest(test_case=test_case, review_status=status)
            assert gt.review_status == status

    def test_confidence_out_of_range_raises(self, test_case: TestCase) -> None:
        with pytest.raises(ValidationError, match="less than or equal to 1"):
            GeneratedTest(test_case=test_case, confidence=1.1)

    def test_confidence_negative_raises(self, test_case: TestCase) -> None:
        with pytest.raises(ValidationError, match="greater than or equal to 0"):
            GeneratedTest(test_case=test_case, confidence=-0.1)

    def test_review_status_mutation(self, generated_test: GeneratedTest) -> None:
        generated_test.review_status = "approved"
        assert generated_test.review_status == "approved"

    def test_test_case_embedded_in_json(
        self, generated_test: GeneratedTest
    ) -> None:
        d = generated_test.to_dict()
        assert "test_case" in d
        assert d["test_case"]["title"] == "Login with valid credentials"
        assert d["test_case"]["steps"][0]["action"] == "Click the Login button"

    def test_json_round_trip(self, generated_test: GeneratedTest) -> None:
        restored = GeneratedTest.from_json(generated_test.to_json())
        assert restored.id == generated_test.id
        assert restored.test_case.id == generated_test.test_case.id
        assert restored.confidence == generated_test.confidence

    def test_no_llm_provider_imports(self) -> None:
        """Verify domain models have no LLM provider SDK dependencies at import time."""
        import sys
        # Check that vendor SDK packages are not loaded — the llm.* package
        # modules themselves are allowed (they are part of this framework).
        sdk_modules = [
            m for m in sys.modules
            if any(p in m for p in (
                "openai",
                "anthropic",
                "google.genai",
                "google.ai",
                "langchain",
                "boto3",
                "botocore",
            ))
            # Exclude our own llm.* wrappers — they are the isolation layer.
            and not m.startswith("llm.")
        ]
        assert sdk_modules == [], (
            f"LLM provider SDK modules loaded by domain models: {sdk_modules}"
        )


# ===========================================================================
# FailureAnalysis
# ===========================================================================


@pytest.mark.unit
class TestFailureAnalysis:
    def test_construction(self, failure_analysis: FailureAnalysis) -> None:
        assert failure_analysis.category == FailureCategory.APPLICATION_BUG
        assert "Redirect URL" in failure_analysis.root_cause
        assert len(failure_analysis.evidence) == 2
        assert "auth.controller" in failure_analysis.affected_component
        assert failure_analysis.confidence == 0.87
        assert failure_analysis.is_flaky is False
        assert failure_analysis.analyzer_name == "FailureAnalysisAgent"

    def test_defaults(
        self, failed_result: TestResult, test_case: TestCase
    ) -> None:
        fa = FailureAnalysis(
            test_result_id=failed_result.id,
            test_case_id=test_case.id,
        )
        assert fa.category == FailureCategory.UNKNOWN
        assert fa.root_cause == ""
        assert fa.evidence == []
        assert fa.suggested_fix == ""
        assert fa.is_flaky is False
        assert fa.confidence == 1.0

    def test_missing_test_result_id_raises(self, test_case: TestCase) -> None:
        with pytest.raises(ValidationError, match="test_result_id"):
            FailureAnalysis(test_case_id=test_case.id)  # type: ignore[call-arg]

    def test_missing_test_case_id_raises(
        self, failed_result: TestResult
    ) -> None:
        with pytest.raises(ValidationError, match="test_case_id"):
            FailureAnalysis(test_result_id=failed_result.id)  # type: ignore[call-arg]

    def test_confidence_out_of_range_raises(
        self, failed_result: TestResult, test_case: TestCase
    ) -> None:
        with pytest.raises(ValidationError):
            FailureAnalysis(
                test_result_id=failed_result.id,
                test_case_id=test_case.id,
                confidence=1.5,
            )

    def test_flaky_flag_mutation(self, failure_analysis: FailureAnalysis) -> None:
        failure_analysis.is_flaky = True
        assert failure_analysis.is_flaky is True

    def test_cross_model_ids_consistent(
        self,
        failure_analysis: FailureAnalysis,
        failed_result: TestResult,
        test_case: TestCase,
    ) -> None:
        assert failure_analysis.test_result_id == failed_result.id
        assert failure_analysis.test_case_id == test_case.id

    def test_json_round_trip(self, failure_analysis: FailureAnalysis) -> None:
        restored = FailureAnalysis.from_json(failure_analysis.to_json())
        assert restored == failure_analysis


# ===========================================================================
# Cross-model pipeline scenario
# ===========================================================================


@pytest.mark.unit
class TestPipelineIntegration:
    """Verify models link correctly across a realistic agent pipeline flow."""

    def test_full_pipeline_ids_form_consistent_chain(
        self,
        requirement: Requirement,
        test_case: TestCase,
        test_plan: TestPlan,
        execution: TestExecution,
        result: TestResult,
        defect: Defect,
        failure_analysis: FailureAnalysis,
    ) -> None:
        # Requirement → TestCase
        assert test_case.requirement_id == "REQ-001"

        # TestCase → TestPlan
        assert test_case.id in test_plan.test_case_ids
        assert requirement.id in test_plan.requirement_ids

        # TestPlan → TestExecution
        assert execution.test_plan_id == test_plan.id

        # TestExecution + TestCase → TestResult
        assert result.execution_id == execution.id
        assert result.test_case_id == test_case.id

    def test_full_pipeline_json_serialises_without_error(
        self,
        requirement: Requirement,
        test_case: TestCase,
        test_plan: TestPlan,
        execution: TestExecution,
        failed_result: TestResult,
        defect: Defect,
        failure_analysis: FailureAnalysis,
        generated_test: GeneratedTest,
    ) -> None:
        models: list[BaseAgentModel] = [
            requirement,
            test_case,
            test_plan,
            execution,
            failed_result,
            defect,
            failure_analysis,
            generated_test,
        ]
        for model in models:
            raw = model.to_json()
            parsed = json.loads(raw)
            assert isinstance(parsed, dict), f"{type(model).__name__} did not serialise to dict"

    def test_package_level_imports(self) -> None:
        """All public symbols importable from the top-level models package."""
        from models import (  # noqa: F401
            AutomationStatus,
            BaseAgentModel,
            BaseDTO,
            Defect,
            DefectSeverity,
            DefectStatus,
            ExecutionMetadata,
            ExecutionStatus,
            FailureAnalysis,
            FailureCategory,
            GeneratedTest,
            Priority,
            Requirement,
            RequirementStatus,
            RequirementType,
            TestCase,
            TestExecution,
            TestPlan,
            TestResult,
            TestResultStatus,
            TestSource,
            TestStep,
            TestType,
        )
