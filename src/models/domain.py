"""Shared domain models for the QA agent system.

These models are the single source of truth for data flowing through the
agent pipeline: from requirement ingestion through test planning, generation,
execution, and failure analysis.

Design constraints
------------------
- Zero LLM-provider dependencies. Models are plain Pydantic structures that
  any agent, adapter, or test fixture can instantiate without an API key.
- Mutable by default (``frozen=False``) so agents can update fields as a
  model progresses through the pipeline (e.g. ``automation_status`` changes
  from PENDING → AUTOMATED after code synthesis).
- Extra fields are forbidden (``extra="forbid"``) to catch typos and schema
  drift early.
- All enums are ``str`` subclasses so they serialise to their string value
  directly in JSON — no ``.value`` calls needed at the call site.
- Every model provides ``to_json()`` / ``from_json()`` convenience helpers
  on top of Pydantic v2's native ``model_dump(mode="json")`` / ``model_validate``.

Model hierarchy
---------------
::

    BaseAgentModel
    ├── Requirement
    ├── TestStep
    ├── TestCase           (embeds list[TestStep])
    ├── TestPlan           (references list[Requirement] ids + list[TestCase])
    ├── TestExecution      (run context — environment, timing, metadata)
    ├── TestResult         (outcome of one TestCase inside a TestExecution)
    ├── Defect             (links a TestResult to a bug report)
    ├── GeneratedTest      (wraps TestCase + generation provenance)
    └── FailureAnalysis    (root-cause analysis tied to a TestResult)
"""

from __future__ import annotations

import json
import uuid
from datetime import UTC, datetime
from enum import Enum
from typing import Any, Self

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


# ---------------------------------------------------------------------------
# Enumerations
# ---------------------------------------------------------------------------


class Priority(str, Enum):
    """Business priority of a requirement or test case."""

    CRITICAL = "critical"
    HIGH = "high"
    MEDIUM = "medium"
    LOW = "low"


class TestType(str, Enum):
    """Functional classification of a test case."""

    FUNCTIONAL = "functional"
    INTEGRATION = "integration"
    REGRESSION = "regression"
    SMOKE = "smoke"
    PERFORMANCE = "performance"
    SECURITY = "security"
    ACCESSIBILITY = "accessibility"
    EXPLORATORY = "exploratory"
    UNIT = "unit"


class AutomationStatus(str, Enum):
    """Lifecycle state of test automation coverage for a test case."""

    PENDING = "pending"           # not yet considered for automation
    CANDIDATE = "candidate"       # identified as a good automation target
    IN_PROGRESS = "in_progress"   # automation is being written
    AUTOMATED = "automated"       # automation exists and is passing
    BLOCKED = "blocked"           # cannot automate due to external constraint
    NOT_APPLICABLE = "not_applicable"  # manual-only by design


class TestSource(str, Enum):
    """Origin of a test case."""

    MANUAL = "manual"             # written by a human tester
    GENERATED = "generated"       # produced by an AI agent
    IMPORTED = "imported"         # imported from a test management tool
    DERIVED = "derived"           # derived from another test case


class RequirementType(str, Enum):
    """Classification of a software requirement."""

    FUNCTIONAL = "functional"
    NON_FUNCTIONAL = "non_functional"
    BUSINESS = "business"
    TECHNICAL = "technical"
    SECURITY = "security"
    PERFORMANCE = "performance"


class RequirementStatus(str, Enum):
    """Lifecycle status of a requirement."""

    DRAFT = "draft"
    APPROVED = "approved"
    IMPLEMENTED = "implemented"
    DEPRECATED = "deprecated"


class ExecutionStatus(str, Enum):
    """Overall status of a test execution run."""

    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    ABORTED = "aborted"


class TestResultStatus(str, Enum):
    """Outcome of a single test case execution."""

    PASSED = "passed"
    FAILED = "failed"
    SKIPPED = "skipped"
    ERROR = "error"
    BLOCKED = "blocked"


class DefectSeverity(str, Enum):
    """Severity classification of a defect."""

    BLOCKER = "blocker"
    CRITICAL = "critical"
    MAJOR = "major"
    MINOR = "minor"
    TRIVIAL = "trivial"


class DefectStatus(str, Enum):
    """Workflow status of a defect."""

    OPEN = "open"
    IN_PROGRESS = "in_progress"
    RESOLVED = "resolved"
    CLOSED = "closed"
    WONT_FIX = "wont_fix"
    DUPLICATE = "duplicate"


class FailureCategory(str, Enum):
    """High-level category for a test failure."""

    APPLICATION_BUG = "application_bug"
    TEST_BUG = "test_bug"
    ENVIRONMENT = "environment"
    FLAKY = "flaky"
    DATA = "data"
    CONFIGURATION = "configuration"
    UNKNOWN = "unknown"
    # Extended categories for the FailureAnalyzerAgent
    LOCATOR_ISSUE = "locator_issue"
    TIMING_SYNCHRONIZATION = "timing_synchronization"
    AUTHENTICATION = "authentication"
    INFRASTRUCTURE = "infrastructure"


# ---------------------------------------------------------------------------
# Base model
# ---------------------------------------------------------------------------


class BaseAgentModel(BaseModel):
    """Base class for all QA agent domain models.

    Characteristics:
    - Mutable (``frozen=False``) — agents update fields as models progress
      through the pipeline.
    - Extra fields forbidden — catches typos and schema drift at construction.
    - Whitespace stripped from all string fields automatically.
    - ``to_json()`` / ``from_json()`` / ``to_dict()`` helpers for serialisation.
    """

    model_config = ConfigDict(
        frozen=False,
        extra="forbid",
        str_strip_whitespace=True,
        validate_assignment=True,  # re-validate on field mutation
    )

    # ------------------------------------------------------------------
    # Serialisation helpers
    # ------------------------------------------------------------------

    def to_dict(self, *, exclude_none: bool = False) -> dict[str, Any]:
        """Return a JSON-serialisable dictionary representation.

        Args:
            exclude_none: When ``True``, omit fields whose value is ``None``.

        Returns:
            A plain ``dict`` with all values coerced to JSON-safe types
            (datetimes as ISO strings, enums as their string values, etc.).
        """
        return self.model_dump(mode="json", exclude_none=exclude_none)

    def to_json(self, *, indent: int | None = 2, exclude_none: bool = False) -> str:
        """Serialise to a JSON string.

        Args:
            indent:       JSON indentation level (``None`` for compact).
            exclude_none: When ``True``, omit fields whose value is ``None``.

        Returns:
            UTF-8 JSON string.
        """
        return json.dumps(self.to_dict(exclude_none=exclude_none), indent=indent)

    @classmethod
    def from_json(cls, json_str: str) -> Self:
        """Deserialise from a JSON string.

        Args:
            json_str: UTF-8 JSON string previously produced by ``to_json()``.

        Returns:
            A fully-validated instance of this model.

        Raises:
            pydantic.ValidationError: If the JSON does not match the schema.
            json.JSONDecodeError:     If the string is not valid JSON.
        """
        return cls.model_validate(json.loads(json_str))

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Self:
        """Deserialise from a plain dictionary.

        Args:
            data: Dictionary with field values (may contain nested dicts).

        Returns:
            A fully-validated instance of this model.
        """
        return cls.model_validate(data)


# ---------------------------------------------------------------------------
# Helper: default UTC timestamp factory
# ---------------------------------------------------------------------------

def _utcnow() -> datetime:
    return datetime.now(UTC)


def _new_id() -> str:
    return str(uuid.uuid4())


# ===========================================================================
# Domain Models
# ===========================================================================


class Requirement(BaseAgentModel):
    """A single software requirement traceable to test cases.

    Attributes:
        id:           Unique requirement identifier (UUID by default).
        title:        Short human-readable title.
        description:  Full requirement statement.
        type:         Functional, non-functional, security, etc.
        priority:     Business priority.
        status:       Lifecycle status.
        source:       Origin document or system (e.g. "JIRA-123", "PRD v2").
        tags:         Arbitrary classification tags.
        acceptance_criteria: Conditions that must be met for the requirement
                      to be considered satisfied.
        created_at:   Creation timestamp (UTC).
        updated_at:   Last-modified timestamp (UTC).
    """

    id: str = Field(
        default_factory=_new_id,
        description="Unique requirement identifier",
    )
    title: str = Field(description="Short human-readable requirement title")
    description: str = Field(description="Full requirement statement")
    type: RequirementType = Field(
        default=RequirementType.FUNCTIONAL,
        description="Requirement classification",
    )
    priority: Priority = Field(
        default=Priority.MEDIUM,
        description="Business priority",
    )
    status: RequirementStatus = Field(
        default=RequirementStatus.DRAFT,
        description="Lifecycle status",
    )
    source: str = Field(
        default="",
        description="Origin document, ticket, or system reference",
    )
    tags: list[str] = Field(
        default_factory=list,
        description="Arbitrary classification tags",
    )
    acceptance_criteria: list[str] = Field(
        default_factory=list,
        description="Conditions that must be met for this requirement to be satisfied",
    )
    created_at: datetime = Field(
        default_factory=_utcnow,
        description="Creation timestamp in UTC",
    )
    updated_at: datetime = Field(
        default_factory=_utcnow,
        description="Last-modified timestamp in UTC",
    )

    @field_validator("title")
    @classmethod
    def _title_not_empty(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("Requirement title must not be empty")
        return v


class TestStep(BaseAgentModel):
    """A single atomic action within a test case.

    Attributes:
        order:           1-based position within the parent test case.
        action:          The instruction to execute (e.g. "Click Login button").
        expected_result: Observable outcome that confirms the action succeeded.
        data:            Optional input data or test values for this step.
        notes:           Clarifying notes for the tester or agent.
    """

    order: int = Field(ge=1, description="1-based position within the test case")
    action: str = Field(description="Instruction to execute")
    expected_result: str = Field(
        default="",
        description="Observable outcome that confirms the action succeeded",
    )
    data: str = Field(
        default="",
        description="Input data or parameterised test values for this step",
    )
    notes: str = Field(
        default="",
        description="Clarifying notes for the tester or agent",
    )

    @field_validator("action")
    @classmethod
    def _action_not_empty(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("TestStep action must not be empty")
        return v


class TestCase(BaseAgentModel):
    """A complete, self-contained test case traceable to a requirement.

    This is the central model of the agent system.  It travels through the
    entire pipeline: generated by ``TestGenerationAgent``, executed by the
    test runner, and referenced by ``TestResult`` and ``Defect``.

    Attributes:
        id:                  Unique test case identifier (UUID by default).
        title:               Short, descriptive test case title.
        requirement_id:      ID of the ``Requirement`` this test validates.
        description:         Full description of what the test verifies.
        preconditions:       System state required before execution begins.
        steps:               Ordered sequence of ``TestStep`` objects.
        expected_results:    Summary of expected outcomes (complements step-
                             level expected_result fields).
        priority:            Execution priority.
        test_type:           Functional classification.
        tags:                Pytest markers or classification labels.
        automation_status:   Current automation lifecycle state.
        source:              Origin of this test case.
        traceability:        Free-form traceability notes or ticket references
                             linking this test to requirements, designs, or bugs.
        created_at:          Creation timestamp (UTC).
        updated_at:          Last-modified timestamp (UTC).
    """

    id: str = Field(
        default_factory=_new_id,
        description="Unique test case identifier",
    )
    title: str = Field(description="Short, descriptive test case title")
    requirement_id: str = Field(
        default="",
        description="ID of the Requirement this test validates",
    )
    description: str = Field(
        default="",
        description="Full description of what the test verifies",
    )
    preconditions: list[str] = Field(
        default_factory=list,
        description="System state and data required before execution begins",
    )
    steps: list[TestStep] = Field(
        default_factory=list,
        description="Ordered sequence of test steps",
    )
    expected_results: list[str] = Field(
        default_factory=list,
        description="Summary of expected outcomes after all steps are complete",
    )
    priority: Priority = Field(
        default=Priority.MEDIUM,
        description="Execution priority",
    )
    test_type: TestType = Field(
        default=TestType.FUNCTIONAL,
        description="Functional classification of the test",
    )
    tags: list[str] = Field(
        default_factory=list,
        description="Pytest markers or classification labels",
    )
    automation_status: AutomationStatus = Field(
        default=AutomationStatus.PENDING,
        description="Current automation lifecycle state",
    )
    source: TestSource = Field(
        default=TestSource.MANUAL,
        description="Origin of this test case",
    )
    traceability: list[str] = Field(
        default_factory=list,
        description="Ticket references, design doc links, or requirement IDs",
    )
    created_at: datetime = Field(
        default_factory=_utcnow,
        description="Creation timestamp in UTC",
    )
    updated_at: datetime = Field(
        default_factory=_utcnow,
        description="Last-modified timestamp in UTC",
    )

    @field_validator("title")
    @classmethod
    def _title_not_empty(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("TestCase title must not be empty")
        return v

    @model_validator(mode="after")
    def _steps_order_consistent(self) -> "TestCase":
        """Verify step order values are sequential starting from 1."""
        if not self.steps:
            return self
        orders = [s.order for s in self.steps]
        expected = list(range(1, len(orders) + 1))
        if sorted(orders) != expected:
            raise ValueError(
                f"TestStep order values must be sequential from 1. "
                f"Got: {orders}"
            )
        return self


class TestPlan(BaseAgentModel):
    """A test plan grouping related test cases for a release or feature.

    Attributes:
        id:               Unique plan identifier (UUID by default).
        title:            Test plan title.
        description:      Scope and objectives of this plan.
        requirement_ids:  IDs of requirements covered by this plan.
        test_case_ids:    IDs of test cases included in this plan.
        environment:      Target execution environment.
        tags:             Classification tags.
        created_at:       Creation timestamp (UTC).
        updated_at:       Last-modified timestamp (UTC).
    """

    id: str = Field(
        default_factory=_new_id,
        description="Unique test plan identifier",
    )
    title: str = Field(description="Test plan title")
    description: str = Field(
        default="",
        description="Scope and objectives of this test plan",
    )
    requirement_ids: list[str] = Field(
        default_factory=list,
        description="IDs of requirements covered by this plan",
    )
    test_case_ids: list[str] = Field(
        default_factory=list,
        description="IDs of test cases included in this plan",
    )
    environment: str = Field(
        default="local",
        description="Target execution environment (local | staging | prod)",
    )
    tags: list[str] = Field(
        default_factory=list,
        description="Classification tags",
    )
    created_at: datetime = Field(
        default_factory=_utcnow,
        description="Creation timestamp in UTC",
    )
    updated_at: datetime = Field(
        default_factory=_utcnow,
        description="Last-modified timestamp in UTC",
    )

    @field_validator("title")
    @classmethod
    def _title_not_empty(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("TestPlan title must not be empty")
        return v


class TestExecution(BaseAgentModel):
    """A single test run context — the envelope for a set of test results.

    Attributes:
        id:            Unique execution identifier (UUID by default).
        test_plan_id:  ID of the ``TestPlan`` that was executed.
        environment:   Target environment (local | staging | prod).
        status:        Overall run status.
        started_at:    When the run started (UTC).
        finished_at:   When the run finished (UTC; ``None`` while running).
        triggered_by:  Who or what initiated the run (user name, CI job ID).
        branch:        VCS branch name.
        commit_sha:    VCS commit hash.
        tags:          Run-level classification tags.
        metadata:      Arbitrary key/value pairs (e.g. CI job URL, runner ID).
    """

    id: str = Field(
        default_factory=_new_id,
        description="Unique execution identifier",
    )
    test_plan_id: str = Field(
        default="",
        description="ID of the TestPlan that was executed",
    )
    environment: str = Field(
        default="local",
        description="Target execution environment",
    )
    status: ExecutionStatus = Field(
        default=ExecutionStatus.PENDING,
        description="Overall run status",
    )
    started_at: datetime = Field(
        default_factory=_utcnow,
        description="Run start timestamp in UTC",
    )
    finished_at: datetime | None = Field(
        default=None,
        description="Run finish timestamp in UTC (None while running)",
    )
    triggered_by: str = Field(
        default="",
        description="Who or what initiated the run",
    )
    branch: str = Field(
        default="",
        description="VCS branch name",
    )
    commit_sha: str = Field(
        default="",
        description="VCS commit hash",
    )
    tags: list[str] = Field(
        default_factory=list,
        description="Run-level classification tags",
    )
    metadata: dict[str, Any] = Field(
        default_factory=dict,
        description="Arbitrary key/value pairs (CI job URL, runner ID, etc.)",
    )


class TestResult(BaseAgentModel):
    """Outcome of executing a single test case within a test execution.

    Attributes:
        id:              Unique result identifier (UUID by default).
        execution_id:    ID of the parent ``TestExecution``.
        test_case_id:    ID of the ``TestCase`` that was executed.
        status:          Pass / fail / skip / error / blocked.
        duration_ms:     Execution duration in milliseconds.
        error_message:   Exception message or assertion failure detail.
        stack_trace:     Full stack trace (populated on ERROR or FAILED).
        screenshot_path: Path to failure screenshot (UI tests only).
        trace_path:      Path to Playwright trace ZIP (UI tests only).
        log_output:      Captured log lines from the test run.
        started_at:      Step start timestamp (UTC).
        finished_at:     Step finish timestamp (UTC).
        metadata:        Arbitrary key/value pairs.
    """

    id: str = Field(
        default_factory=_new_id,
        description="Unique result identifier",
    )
    execution_id: str = Field(
        description="ID of the parent TestExecution",
    )
    test_case_id: str = Field(
        description="ID of the TestCase that was executed",
    )
    status: TestResultStatus = Field(
        description="Pass / fail / skip / error / blocked",
    )
    duration_ms: float = Field(
        default=0.0,
        ge=0.0,
        description="Execution duration in milliseconds",
    )
    error_message: str = Field(
        default="",
        description="Exception message or assertion failure detail",
    )
    stack_trace: str = Field(
        default="",
        description="Full stack trace (populated on ERROR or FAILED)",
    )
    screenshot_path: str = Field(
        default="",
        description="Relative path to failure screenshot (UI tests only)",
    )
    trace_path: str = Field(
        default="",
        description="Relative path to Playwright trace ZIP (UI tests only)",
    )
    log_output: list[str] = Field(
        default_factory=list,
        description="Captured log lines from the test run",
    )
    started_at: datetime = Field(
        default_factory=_utcnow,
        description="Step start timestamp in UTC",
    )
    finished_at: datetime | None = Field(
        default=None,
        description="Step finish timestamp in UTC",
    )
    metadata: dict[str, Any] = Field(
        default_factory=dict,
        description="Arbitrary key/value pairs",
    )


class Defect(BaseAgentModel):
    """A defect linked to a failing test result.

    Attributes:
        id:               Unique defect identifier (UUID by default).
        test_result_id:   ID of the ``TestResult`` that surfaced this defect.
        test_case_id:     ID of the ``TestCase`` the result belongs to.
        title:            Short defect summary.
        description:      Detailed description of the defect.
        severity:         Impact classification.
        status:           Workflow status.
        external_id:      Ticket ID in the bug tracker (e.g. "JIRA-42").
        external_url:     URL to the ticket in the bug tracker.
        tags:             Classification tags.
        created_at:       Creation timestamp (UTC).
        updated_at:       Last-modified timestamp (UTC).
    """

    id: str = Field(
        default_factory=_new_id,
        description="Unique defect identifier",
    )
    test_result_id: str = Field(
        description="ID of the TestResult that surfaced this defect",
    )
    test_case_id: str = Field(
        description="ID of the TestCase the result belongs to",
    )
    title: str = Field(description="Short defect summary")
    description: str = Field(
        default="",
        description="Detailed description of the defect",
    )
    severity: DefectSeverity = Field(
        default=DefectSeverity.MAJOR,
        description="Impact classification",
    )
    status: DefectStatus = Field(
        default=DefectStatus.OPEN,
        description="Workflow status",
    )
    external_id: str = Field(
        default="",
        description="Ticket ID in the bug tracker (e.g. JIRA-42)",
    )
    external_url: str = Field(
        default="",
        description="URL to the ticket in the bug tracker",
    )
    tags: list[str] = Field(
        default_factory=list,
        description="Classification tags",
    )
    created_at: datetime = Field(
        default_factory=_utcnow,
        description="Creation timestamp in UTC",
    )
    updated_at: datetime = Field(
        default_factory=_utcnow,
        description="Last-modified timestamp in UTC",
    )

    @field_validator("title")
    @classmethod
    def _title_not_empty(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("Defect title must not be empty")
        return v


class GeneratedTest(BaseAgentModel):
    """A test case produced by an AI agent, with generation provenance.

    Wraps a ``TestCase`` and adds metadata about how and why it was generated
    so the agent pipeline can audit, filter, and review AI output before
    committing it to the test suite.

    Attributes:
        id:               Unique generated-test identifier (UUID by default).
        test_case:        The fully-populated ``TestCase`` that was generated.
        requirement_id:   ID of the requirement the agent was given.
        generator_name:   Name of the agent that produced this test
                          (e.g. ``"TestGenerationAgent"``).
        model_name:       LLM model identifier (provider-agnostic string,
                          e.g. ``"gemini-2.0-flash"``).
        prompt_hash:      SHA-256 of the prompt used for reproducibility.
        confidence:       Agent confidence score in [0.0, 1.0].
        review_status:    ``"pending"`` | ``"approved"`` | ``"rejected"``.
        review_notes:     Human reviewer comments.
        generated_at:     Generation timestamp (UTC).
    """

    id: str = Field(
        default_factory=_new_id,
        description="Unique generated-test record identifier",
    )
    test_case: TestCase = Field(
        description="The fully-populated TestCase that was generated",
    )
    requirement_id: str = Field(
        default="",
        description="ID of the requirement the agent was given",
    )
    generator_name: str = Field(
        default="",
        description="Name of the agent that produced this test",
    )
    model_name: str = Field(
        default="",
        description="LLM model identifier (provider-agnostic, e.g. gemini-2.0-flash)",
    )
    prompt_hash: str = Field(
        default="",
        description="SHA-256 hex digest of the prompt used (for reproducibility)",
    )
    confidence: float = Field(
        default=1.0,
        ge=0.0,
        le=1.0,
        description="Agent confidence score in [0.0, 1.0]",
    )
    review_status: str = Field(
        default="pending",
        description="Review workflow state: pending | approved | rejected",
    )
    review_notes: str = Field(
        default="",
        description="Human reviewer comments",
    )
    generated_at: datetime = Field(
        default_factory=_utcnow,
        description="Generation timestamp in UTC",
    )

    @field_validator("review_status")
    @classmethod
    def _valid_review_status(cls, v: str) -> str:
        allowed = {"pending", "approved", "rejected"}
        if v not in allowed:
            raise ValueError(f"review_status must be one of {allowed}, got {v!r}")
        return v

    @field_validator("confidence")
    @classmethod
    def _confidence_range(cls, v: float) -> float:
        if not 0.0 <= v <= 1.0:
            raise ValueError(f"confidence must be in [0.0, 1.0], got {v}")
        return v


class FailureAnalysis(BaseAgentModel):
    """Structured root-cause analysis for a failing test result.

    Produced by ``FailureAnalysisAgent`` after examining the test result,
    logs, screenshots, and traces.  Completely provider-agnostic — the agent
    populates these fields regardless of which LLM it uses internally.

    Attributes:
        id:               Unique analysis identifier (UUID by default).
        test_result_id:   ID of the ``TestResult`` being analysed.
        test_case_id:     ID of the ``TestCase`` that failed.
        category:         High-level failure category.
        root_cause:       Human-readable root-cause summary.
        evidence:         List of evidence items (log lines, DOM excerpts, etc.)
        suggested_fix:    Recommended remediation action.
        affected_component: Component or module most likely responsible.
        is_flaky:         Whether the failure is believed to be non-deterministic.
        confidence:       Analysis confidence score in [0.0, 1.0].
        analyzer_name:    Name of the agent that produced this analysis.
        model_name:       LLM model identifier used (provider-agnostic).
        analysed_at:      Analysis timestamp (UTC).
    """

    id: str = Field(
        default_factory=_new_id,
        description="Unique analysis identifier",
    )
    test_result_id: str = Field(
        description="ID of the TestResult being analysed",
    )
    test_case_id: str = Field(
        description="ID of the TestCase that failed",
    )
    category: FailureCategory = Field(
        default=FailureCategory.UNKNOWN,
        description="High-level failure category",
    )
    root_cause: str = Field(
        default="",
        description="Human-readable root-cause summary",
    )
    evidence: list[str] = Field(
        default_factory=list,
        description="Evidence items: log lines, DOM excerpts, error messages",
    )
    suggested_fix: str = Field(
        default="",
        description="Recommended remediation action",
    )
    affected_component: str = Field(
        default="",
        description="Component or module most likely responsible for the failure",
    )
    is_flaky: bool = Field(
        default=False,
        description="Whether the failure is believed to be non-deterministic",
    )
    confidence: float = Field(
        default=1.0,
        ge=0.0,
        le=1.0,
        description="Analysis confidence score in [0.0, 1.0]",
    )
    analyzer_name: str = Field(
        default="",
        description="Name of the agent that produced this analysis",
    )
    model_name: str = Field(
        default="",
        description="LLM model identifier used (provider-agnostic)",
    )
    analysed_at: datetime = Field(
        default_factory=_utcnow,
        description="Analysis timestamp in UTC",
    )


# ---------------------------------------------------------------------------
# Public re-exports
# ---------------------------------------------------------------------------

__all__ = [
    # Enumerations
    "AutomationStatus",
    "DefectSeverity",
    "DefectStatus",
    "ExecutionStatus",
    "FailureCategory",
    "Priority",
    "RequirementStatus",
    "RequirementType",
    "TestResultStatus",
    "TestSource",
    "TestType",
    # Base
    "BaseAgentModel",
    # Domain models
    "Defect",
    "FailureAnalysis",
    "GeneratedTest",
    "Requirement",
    "TestCase",
    "TestExecution",
    "TestPlan",
    "TestResult",
    "TestStep",
]
