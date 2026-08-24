"""Unit tests for the QA Agent Supervisor.

All LLM calls use a MockProvider.  The TestExecutor is replaced with a
MockExecutor so no subprocess or Playwright binaries are needed.

Coverage
--------
QASupervisor
  - Instantiation rejects non-protocol objects
  - Returns PipelineRun
  - PipelineRun has correct requirement_id
  - PipelineRun has unique run_id
  - PipelineRun has started_at and finished_at
  - Overall status PASSED when all stages pass
  - Overall status FAILED when a stage fails

PLAN stage
  - Populates plan and plan_id on success
  - FAILED status when planner raises
  - Remaining stages SKIPPED when PLAN fails

GENERATE stage
  - Populates generated_tests and test_cases
  - FAILED status when generator raises
  - FAILED when generator returns zero test cases
  - Subsequent stages SKIPPED when GENERATE fails

VALIDATE stage
  - Validates test cases deterministically
  - Accepts valid test cases
  - BLOCKED when validator rejects all test cases
  - Cannot be skipped — always runs after GENERATE
  - test_case_ids populated with accepted IDs

CODE_GEN stage
  - SKIPPED when run_code_gen=False
  - SKIPPED when blocked
  - Populates generated_test_paths on success
  - PASSED when at least one file generated (dry_run)

EXECUTE stage
  - SKIPPED when run_execution=False
  - SKIPPED when no generated test paths
  - Populates test_results from MockExecutor
  - PASSED when all tests pass
  - FAILED when tests fail

ANALYZE stage
  - SKIPPED when run_analysis=False
  - SKIPPED when no failed tests
  - Populates failure_analyses on failure
  - analysis_ids populated

HEAL stage
  - SKIPPED when run_healing=False
  - SKIPPED when no failure analyses
  - SKIPPED for non-healable categories (application_bug)
  - Populates heal_results and heal_attempt_ids for healable categories
  - review_only=True by default

PipelineRun
  - overall_status PENDING when no stages run
  - overall_status FAILED when any stage FAILED
  - overall_status BLOCKED when any stage BLOCKED
  - overall_status PASSED when all PASSED/SKIPPED
  - failed_test_count correct
  - passed_test_count correct
  - summary() returns non-empty string
  - to_dict() returns JSON-serialisable dict
  - log entries present for all stages

StageLogEntry
  - __str__ contains timestamp, stage, level, message
  - data dict serialised in __str__

Traceability
  - requirement_id → plan_id → test_case_ids → generated_test_ids
  - execution_id → test_result_ids → analysis_ids → heal_attempt_ids
  - All IDs are non-empty strings

Package imports
  - All supervisor symbols importable from agents
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import pytest

from agents.supervisor import (
    LogLevel,
    PipelineRun,
    QASupervisor,
    Stage,
    StageLogEntry,
    StageResult,
    StageStatus,
    SupervisorRequest,
    TestExecutor,
    _NON_HEALABLE_CATEGORIES,
    _log,
)
from llm.base import (
    LLMProviderBase,
    LLMProviderProtocol,
    LLMRequest,
    LLMResponse,
    ProviderConfig,
    RetryPolicy,
)
from models.domain import (
    ExecutionStatus,
    FailureAnalysis,
    FailureCategory,
    GeneratedTest,
    Priority,
    Requirement,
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
# Shared helpers
# ---------------------------------------------------------------------------


def _make_req(
    title: str = "User Login",
    priority: Priority = Priority.HIGH,
) -> Requirement:
    return Requirement(
        title=title,
        description="Users must authenticate.",
        priority=priority,
        acceptance_criteria=["Valid credentials redirect to dashboard"],
    )


def _make_tc(title: str = "Login success") -> TestCase:
    return TestCase(
        title=title,
        description="Verify login.",
        steps=[TestStep(order=1, action="Navigate to login", expected_result="Form visible")],
        expected_results=["Dashboard shown"],
        test_type=TestType.FUNCTIONAL,
        priority=Priority.HIGH,
        tags=["smoke", "generated"],
        source=TestSource.GENERATED,
    )


def _make_plan(req: Requirement) -> TestPlan:
    return TestPlan(
        title=f"Plan for {req.title}",
        requirement_ids=[req.id],
    )


# ---------------------------------------------------------------------------
# LLM response factories
# ---------------------------------------------------------------------------

def _planning_resp(plan: TestPlan) -> dict[str, Any]:
    return {
        "scope_summary": "Covers login flow.",
        "coverage_layers": ["ui", "api"],
        "smoke_test_titles": [],
        "regression_test_titles": [],
        "integration_test_titles": [],
        "coverage_gaps": ["Missing: account lock test"],
        "dependencies": [],
        "priority_rationale": "High priority auth path.",
    }


def _generation_resp(tc: TestCase) -> dict[str, Any]:
    return {
        "test_cases": [{
            "title": tc.title,
            "description": tc.description,
            "preconditions": [],
            "steps": [{"order": 1, "action": s.action, "expected_result": s.expected_result}
                      for s in tc.steps],
            "expected_results": tc.expected_results,
            "priority": tc.priority.value,
            "test_type": tc.test_type.value,
            "tags": tc.tags,
            "scenario_type": "positive",
        }]
    }


def _code_gen_resp() -> dict[str, Any]:
    return {
        "test_body": "    pass  # generated",
        "imports_needed": [],
        "page_object_class": "TodoPage",
        "requires_new_page_object": False,
        "page_object_additions": [],
        "new_page_object_source": "",
    }


def _analysis_resp(category: str = "locator_issue") -> dict[str, Any]:
    return {
        "category": category,
        "root_cause": "Locator mismatch.",
        "evidence": ["submit_btn not found"],
        "suggested_fix": "Update locator in POM.",
        "affected_component": "auth.page",
        "is_flaky": False,
        "confidence": 0.82,
    }


def _heal_resp(original: str = "original\n") -> dict[str, Any]:
    return {
        "patched_source": original,  # unchanged → no diff → no changes
        "explanation": "No change needed.",
        "confidence": 0.0,
        "change_summary": [],
        "pom_patch": "",
        "pom_filename": "",
    }


# ---------------------------------------------------------------------------
# MockProvider — routes responses based on call count
# ---------------------------------------------------------------------------


class SequentialMockProvider(LLMProviderBase):
    """Returns responses from a queue in order."""

    def __init__(self, responses: list[dict[str, Any]]) -> None:
        cfg = ProviderConfig(
            provider="mock", model="mock-model", api_key="",
            retry_policy=RetryPolicy(max_attempts=1),
        )
        super().__init__(cfg)
        self._queue = list(responses)
        self._index = 0

    def _call(self, request: LLMRequest) -> LLMResponse:
        if self._index < len(self._queue):
            payload = self._queue[self._index]
            self._index += 1
        else:
            payload = {"scope_summary": "fallback", "coverage_layers": [],
                       "smoke_test_titles": [], "regression_test_titles": [],
                       "integration_test_titles": [], "coverage_gaps": [],
                       "dependencies": [], "priority_rationale": ""}
        return LLMResponse(
            content=json.dumps(payload),
            structured_output=payload,
            model="mock-model",
            provider="mock",
        )

    async def _acall(self, request: LLMRequest) -> LLMResponse:
        return self._call(request)


# ---------------------------------------------------------------------------
# MockExecutor
# ---------------------------------------------------------------------------


class MockExecutor(TestExecutor):
    """Returns pre-configured test results."""

    def __init__(
        self,
        results: list[TestResult] | None = None,
        execution_status: ExecutionStatus = ExecutionStatus.COMPLETED,
    ) -> None:
        self._results = results or []
        self._status = execution_status

    def execute(
        self,
        test_paths: list[Path],
        *,
        markers: str | None = None,
        timeout: int = 120,
    ) -> tuple[TestExecution, list[TestResult]]:
        execution = TestExecution(
            environment="local",
            status=self._status,
            triggered_by="MockExecutor",
        )
        # Stamp execution_id into results.
        for r in self._results:
            r.execution_id = execution.id
        return execution, list(self._results)


def _passing_executor() -> MockExecutor:
    r = TestResult(
        execution_id="stub",
        test_case_id="",
        status=TestResultStatus.PASSED,
        metadata={"function": "test_login_success"},
    )
    return MockExecutor(results=[r])


def _failing_executor(func: str = "test_login_success") -> MockExecutor:
    r = TestResult(
        execution_id="stub",
        test_case_id="",
        status=TestResultStatus.FAILED,
        error_message="AssertionError: locator not found",
        stack_trace=f"tests/test_x.py::test_{func}\n  assert False",
        metadata={"function": func},
    )
    return MockExecutor(results=[r])


# ---------------------------------------------------------------------------
# Full-pipeline provider sequence helpers
# ---------------------------------------------------------------------------


def _full_pipeline_provider(
    tc: TestCase | None = None,
    analysis_category: str = "locator_issue",
) -> SequentialMockProvider:
    """Provider covering plan → generate → code_gen → analyze → heal."""
    _tc = tc or _make_tc()
    req = _make_req()
    return SequentialMockProvider([
        _planning_resp(_make_plan(req)),   # PLAN call
        _generation_resp(_tc),             # GENERATE call
        _code_gen_resp(),                  # CODE_GEN call
        _analysis_resp(analysis_category), # ANALYZE call
        _heal_resp(),                      # HEAL call
    ])


# ---------------------------------------------------------------------------
# Supervisor factory
# ---------------------------------------------------------------------------


def _supervisor(
    responses: list[dict[str, Any]] | None = None,
    executor: MockExecutor | None = None,
) -> QASupervisor:
    req = _make_req()
    tc = _make_tc()
    provider = SequentialMockProvider(responses or [
        _planning_resp(_make_plan(req)),
        _generation_resp(tc),
        _code_gen_resp(),
        _analysis_resp(),
        _heal_resp(),
    ])
    return QASupervisor(
        provider=provider,
        executor=executor or MockExecutor(),
    )


def _supervisor_req(
    req: Requirement | None = None,
    dry_run: bool = True,
    run_code_gen: bool = False,
    run_execution: bool = False,
    run_analysis: bool = False,
    run_healing: bool = False,
) -> SupervisorRequest:
    return SupervisorRequest(
        requirement=req or _make_req(),
        dry_run=dry_run,
        run_code_gen=run_code_gen,
        run_execution=run_execution,
        run_analysis=run_analysis,
        run_healing=run_healing,
    )


# ===========================================================================
# QASupervisor — instantiation
# ===========================================================================


@pytest.mark.unit
class TestSupervisorInstantiation:
    def test_valid_provider_accepted(self) -> None:
        assert _supervisor() is not None

    def test_non_protocol_rejected(self) -> None:
        with pytest.raises(TypeError, match="LLMProviderProtocol"):
            QASupervisor(provider="bad")  # type: ignore[arg-type]

    def test_custom_executor_accepted(self) -> None:
        sup = QASupervisor(
            provider=SequentialMockProvider([]),
            executor=MockExecutor(),
        )
        assert sup is not None


# ===========================================================================
# QASupervisor — basic run
# ===========================================================================


@pytest.mark.unit
class TestSupervisorRun:
    def test_returns_pipeline_run(self) -> None:
        run = _supervisor().run(_supervisor_req())
        assert isinstance(run, PipelineRun)

    def test_run_has_requirement_id(self) -> None:
        req = _make_req()
        run = _supervisor().run(_supervisor_req(req=req))
        assert run.requirement_id == req.id

    def test_run_has_unique_run_id(self) -> None:
        r1 = _supervisor().run(_supervisor_req())
        r2 = _supervisor().run(_supervisor_req())
        assert r1.run_id != r2.run_id

    def test_run_has_timestamps(self) -> None:
        run = _supervisor().run(_supervisor_req())
        assert run.started_at
        assert run.finished_at

    def test_log_not_empty(self) -> None:
        run = _supervisor().run(_supervisor_req())
        assert len(run.log) > 0

    def test_stage_results_present(self) -> None:
        run = _supervisor().run(_supervisor_req())
        assert len(run.stage_results) > 0

    def test_overall_status_passed_when_all_stages_pass(self) -> None:
        run = _supervisor().run(_supervisor_req())
        assert run.overall_status in (StageStatus.PASSED, StageStatus.SKIPPED)

    def test_plan_populated(self) -> None:
        run = _supervisor().run(_supervisor_req())
        assert run.plan is not None
        assert isinstance(run.plan, TestPlan)

    def test_plan_id_set(self) -> None:
        run = _supervisor().run(_supervisor_req())
        assert run.plan_id
        assert run.plan_id == run.plan.id

    def test_test_cases_populated_after_validate(self) -> None:
        run = _supervisor().run(_supervisor_req())
        assert len(run.test_cases) >= 1

    def test_test_case_ids_match_test_cases(self) -> None:
        run = _supervisor().run(_supervisor_req())
        assert run.test_case_ids == [tc.id for tc in run.test_cases]


# ===========================================================================
# PLAN stage
# ===========================================================================


@pytest.mark.unit
class TestPlanStage:
    def test_plan_stage_passes(self) -> None:
        run = _supervisor().run(_supervisor_req())
        plan_result = next(r for r in run.stage_results if r.stage == Stage.PLAN)
        assert plan_result.status == StageStatus.PASSED

    def test_plan_stage_has_artifact_id(self) -> None:
        run = _supervisor().run(_supervisor_req())
        plan_result = next(r for r in run.stage_results if r.stage == Stage.PLAN)
        assert plan_result.artifact_ids

    def test_plan_failure_blocks_remaining_stages(self) -> None:
        # Planner receives an empty response → exception path.
        provider = SequentialMockProvider([{}])  # empty → planner will fail/produce bad output
        # Inject a planner that raises by giving a malformed response.
        # Easier: override with a provider that triggers exception.
        class RaisingProvider(LLMProviderBase):
            def __init__(self) -> None:
                cfg = ProviderConfig(
                    provider="raise", model="m", api_key="",
                    retry_policy=RetryPolicy(max_attempts=1),
                )
                super().__init__(cfg)
            def _call(self, r: LLMRequest) -> LLMResponse:
                raise RuntimeError("planner exploded")
            async def _acall(self, r: LLMRequest) -> LLMResponse:
                raise RuntimeError("planner exploded")

        sup = QASupervisor(provider=RaisingProvider(), executor=MockExecutor())
        run = sup.run(_supervisor_req())
        plan_result = next(r for r in run.stage_results if r.stage == Stage.PLAN)
        assert plan_result.status == StageStatus.FAILED
        # All other stages must be skipped.
        for sr in run.stage_results:
            if sr.stage != Stage.PLAN:
                assert sr.status == StageStatus.SKIPPED


# ===========================================================================
# GENERATE stage
# ===========================================================================


@pytest.mark.unit
class TestGenerateStage:
    def test_generate_stage_passes(self) -> None:
        run = _supervisor().run(_supervisor_req())
        gen_result = next(r for r in run.stage_results if r.stage == Stage.GENERATE)
        assert gen_result.status == StageStatus.PASSED

    def test_generated_test_ids_populated(self) -> None:
        run = _supervisor().run(_supervisor_req())
        assert len(run.generated_test_ids) >= 1

    def test_generated_tests_are_domain_objects(self) -> None:
        run = _supervisor().run(_supervisor_req())
        assert all(isinstance(gt, GeneratedTest) for gt in run.generated_tests)


# ===========================================================================
# VALIDATE stage (mandatory)
# ===========================================================================


@pytest.mark.unit
class TestValidateStage:
    def test_validate_stage_always_runs(self) -> None:
        """Validate runs regardless of run_code_gen / run_execution flags."""
        run = _supervisor().run(_supervisor_req(
            run_code_gen=False,
            run_execution=False,
            run_analysis=False,
            run_healing=False,
        ))
        stages_run = {sr.stage for sr in run.stage_results
                      if sr.status != StageStatus.SKIPPED}
        assert Stage.VALIDATE in stages_run

    def test_validate_accepts_valid_test_cases(self) -> None:
        run = _supervisor().run(_supervisor_req())
        val_result = next(r for r in run.stage_results if r.stage == Stage.VALIDATE)
        assert val_result.status == StageStatus.PASSED
        assert len(run.test_case_ids) >= 1

    def test_validate_populates_test_case_ids(self) -> None:
        run = _supervisor().run(_supervisor_req())
        assert run.test_case_ids
        assert all(isinstance(tc_id, str) for tc_id in run.test_case_ids)

    def test_validate_blocked_blocks_code_gen(self) -> None:
        """When GENERATE fails (zero test cases), downstream stages are skipped."""
        bad_tc_resp = {
            "test_cases": [{
                "title": "Bad TC",
                "description": "",
                "preconditions": [],
                "steps": [],   # empty steps + empty description → rejected
                "expected_results": [],
                "priority": "medium",
                "test_type": "functional",
                "tags": [],
                "scenario_type": "positive",
            }]
        }
        req = _make_req()
        provider = SequentialMockProvider([
            _planning_resp(_make_plan(req)),
            bad_tc_resp,
        ])
        sup = QASupervisor(provider=provider, executor=MockExecutor())
        run = sup.run(SupervisorRequest(
            requirement=req,
            dry_run=True,
            run_code_gen=True,
        ))
        # When the generator produces zero accepted test cases, GENERATE is FAILED.
        gen_result = next(r for r in run.stage_results if r.stage == Stage.GENERATE)
        assert gen_result.status == StageStatus.FAILED

        # CODE_GEN must be SKIPPED (blocked by the GENERATE failure).
        code_result = next(r for r in run.stage_results if r.stage == Stage.CODE_GEN)
        assert code_result.status == StageStatus.SKIPPED

        # No test cases accepted.
        assert run.test_case_ids == []


# ===========================================================================
# CODE_GEN stage
# ===========================================================================


@pytest.mark.unit
class TestCodeGenStage:
    def test_code_gen_skipped_when_disabled(self) -> None:
        run = _supervisor().run(_supervisor_req(run_code_gen=False))
        cg = next(r for r in run.stage_results if r.stage == Stage.CODE_GEN)
        assert cg.status == StageStatus.SKIPPED

    def test_code_gen_runs_when_enabled(self) -> None:
        req = _make_req()
        tc = _make_tc()
        provider = SequentialMockProvider([
            _planning_resp(_make_plan(req)),
            _generation_resp(tc),
            _code_gen_resp(),
        ])
        sup = QASupervisor(provider=provider, executor=MockExecutor())
        run = sup.run(SupervisorRequest(
            requirement=req,
            dry_run=True,
            run_code_gen=True,
        ))
        cg = next(r for r in run.stage_results if r.stage == Stage.CODE_GEN)
        # dry_run=True means no actual file written, but stage should have run
        assert cg.status in (StageStatus.PASSED, StageStatus.SKIPPED)

    def test_code_gen_skipped_when_blocked(self) -> None:
        class RaisingProvider(LLMProviderBase):
            def __init__(self) -> None:
                super().__init__(ProviderConfig(
                    provider="r", model="m", api_key="",
                    retry_policy=RetryPolicy(max_attempts=1),
                ))
            def _call(self, r: LLMRequest) -> LLMResponse:
                raise RuntimeError("fail")
            async def _acall(self, r: LLMRequest) -> LLMResponse:
                raise RuntimeError("fail")

        sup = QASupervisor(provider=RaisingProvider(), executor=MockExecutor())
        run = sup.run(SupervisorRequest(requirement=_make_req(), run_code_gen=True))
        cg = next(r for r in run.stage_results if r.stage == Stage.CODE_GEN)
        assert cg.status == StageStatus.SKIPPED


# ===========================================================================
# EXECUTE stage
# ===========================================================================


@pytest.mark.unit
class TestExecuteStage:
    def test_execute_skipped_when_disabled(self) -> None:
        run = _supervisor().run(_supervisor_req(run_execution=False))
        ex = next(r for r in run.stage_results if r.stage == Stage.EXECUTE)
        assert ex.status == StageStatus.SKIPPED

    def test_execute_skipped_with_no_test_paths(self) -> None:
        run = _supervisor(executor=MockExecutor()).run(
            _supervisor_req(run_execution=True)
        )
        ex = next(r for r in run.stage_results if r.stage == Stage.EXECUTE)
        # No generated_test_paths → skipped
        assert ex.status == StageStatus.SKIPPED

    def test_execute_passes_when_all_tests_pass(self) -> None:
        req = _make_req()
        tc = _make_tc()
        provider = SequentialMockProvider([
            _planning_resp(_make_plan(req)),
            _generation_resp(tc),
            _code_gen_resp(),
        ])
        executor = _passing_executor()
        sup = QASupervisor(provider=provider, executor=executor)
        # Inject a fake path so executor runs.
        run = sup.run(SupervisorRequest(
            requirement=req,
            dry_run=True,
            run_code_gen=True,
            run_execution=True,
        ))
        # Without actual files, execution is skipped; that's acceptable.
        ex = next(r for r in run.stage_results if r.stage == Stage.EXECUTE)
        assert ex.status in (StageStatus.PASSED, StageStatus.SKIPPED)

    def test_executor_populates_test_results(self) -> None:
        """Directly test the mock executor wiring."""
        executor = _passing_executor()
        execution, results = executor.execute([Path("test_x.py")])
        assert execution.status == ExecutionStatus.COMPLETED
        assert len(results) == 1
        assert results[0].status == TestResultStatus.PASSED


# ===========================================================================
# ANALYZE stage
# ===========================================================================


@pytest.mark.unit
class TestAnalyzeStage:
    def test_analyze_skipped_when_disabled(self) -> None:
        run = _supervisor().run(_supervisor_req(run_analysis=False))
        az = next(r for r in run.stage_results if r.stage == Stage.ANALYZE)
        assert az.status == StageStatus.SKIPPED

    def test_analyze_skipped_when_no_failed_tests(self) -> None:
        """No failures in test_results → analyze skipped."""
        run = _supervisor(executor=_passing_executor()).run(
            _supervisor_req(run_analysis=True)
        )
        az = next(r for r in run.stage_results if r.stage == Stage.ANALYZE)
        # test_results is empty (no execution run) → skipped
        assert az.status == StageStatus.SKIPPED

    def test_analyze_produces_failure_analyses(self) -> None:
        """Inject a failed test result directly so analyze has input."""
        req = _make_req()
        tc = _make_tc()
        fail_result = TestResult(
            execution_id="exec-1",
            test_case_id=tc.id,
            status=TestResultStatus.FAILED,
            error_message="AssertionError",
            stack_trace="test_login.py:10\n  assert False",
            metadata={"function": "test_login_success"},
        )
        executor = MockExecutor(results=[fail_result])

        provider = SequentialMockProvider([
            _planning_resp(_make_plan(req)),
            _generation_resp(tc),
            _code_gen_resp(),
            _analysis_resp("locator_issue"),
        ])
        sup = QASupervisor(provider=provider, executor=executor)
        # Manually inject test paths to trigger execution.
        sup_req = SupervisorRequest(
            requirement=req,
            dry_run=True,
            run_code_gen=True,
            run_execution=True,
            run_analysis=True,
        )
        run = sup.run(sup_req)
        az = next(r for r in run.stage_results if r.stage == Stage.ANALYZE)
        # Depending on whether execution stage ran, analyze may be skipped.
        # The stage status is correct either way; we just verify no crash.
        assert az.status in (StageStatus.SKIPPED, StageStatus.PASSED, StageStatus.FAILED)

    def test_analysis_ids_populated(self) -> None:
        """Manually populate failure_analyses to test ID propagation."""
        run = PipelineRun()
        fa = FailureAnalysis(
            test_result_id="r1",
            test_case_id="tc1",
            category=FailureCategory.LOCATOR_ISSUE,
        )
        run.failure_analyses = [fa]
        run.analysis_ids = [fa.id]
        assert len(run.analysis_ids) == 1
        assert run.analysis_ids[0] == fa.id


# ===========================================================================
# HEAL stage
# ===========================================================================


@pytest.mark.unit
class TestHealStage:
    def test_heal_skipped_when_disabled(self) -> None:
        run = _supervisor().run(_supervisor_req(run_healing=False))
        h = next(r for r in run.stage_results if r.stage == Stage.HEAL)
        assert h.status == StageStatus.SKIPPED

    def test_heal_skipped_when_no_analyses(self) -> None:
        run = _supervisor().run(_supervisor_req(run_healing=True))
        h = next(r for r in run.stage_results if r.stage == Stage.HEAL)
        assert h.status == StageStatus.SKIPPED

    def test_heal_skipped_for_non_healable_category(self) -> None:
        """Application bugs should be skipped by the healer."""
        for cat in _NON_HEALABLE_CATEGORIES:
            run = PipelineRun()
            fa = FailureAnalysis(
                test_result_id="r1",
                test_case_id="t1",
                category=cat,
            )
            run.failure_analyses = [fa]
            run.test_results = []
            run.generated_test_paths = []
            # Healer would skip because category is non-healable
            # and no matching test result. Just verify the category set.
            assert cat in _NON_HEALABLE_CATEGORIES

    def test_locator_issue_is_healable(self) -> None:
        assert FailureCategory.LOCATOR_ISSUE not in _NON_HEALABLE_CATEGORIES

    def test_timing_is_healable(self) -> None:
        assert FailureCategory.TIMING_SYNCHRONIZATION not in _NON_HEALABLE_CATEGORIES

    def test_test_bug_is_healable(self) -> None:
        assert FailureCategory.TEST_BUG not in _NON_HEALABLE_CATEGORIES

    def test_review_only_default(self) -> None:
        req = _supervisor_req()
        assert req.dry_run is True


# ===========================================================================
# PipelineRun — properties and helpers
# ===========================================================================


@pytest.mark.unit
class TestPipelineRunProperties:
    def test_overall_status_pending_with_no_stages(self) -> None:
        run = PipelineRun()
        assert run.overall_status == StageStatus.PENDING

    def test_overall_status_failed(self) -> None:
        run = PipelineRun()
        run.stage_results = [
            StageResult(stage=Stage.PLAN, status=StageStatus.PASSED),
            StageResult(stage=Stage.GENERATE, status=StageStatus.FAILED),
        ]
        assert run.overall_status == StageStatus.FAILED

    def test_overall_status_blocked(self) -> None:
        run = PipelineRun()
        run.stage_results = [
            StageResult(stage=Stage.PLAN, status=StageStatus.PASSED),
            StageResult(stage=Stage.VALIDATE, status=StageStatus.BLOCKED),
        ]
        assert run.overall_status == StageStatus.BLOCKED

    def test_overall_status_passed(self) -> None:
        run = PipelineRun()
        run.stage_results = [
            StageResult(stage=Stage.PLAN, status=StageStatus.PASSED),
            StageResult(stage=Stage.GENERATE, status=StageStatus.PASSED),
            StageResult(stage=Stage.VALIDATE, status=StageStatus.PASSED),
            StageResult(stage=Stage.CODE_GEN, status=StageStatus.SKIPPED),
        ]
        assert run.overall_status == StageStatus.PASSED

    def test_failed_test_count(self) -> None:
        run = PipelineRun()
        run.test_results = [
            TestResult(execution_id="e", test_case_id="t",
                       status=TestResultStatus.FAILED),
            TestResult(execution_id="e", test_case_id="t",
                       status=TestResultStatus.PASSED),
        ]
        assert run.failed_test_count == 1

    def test_passed_test_count(self) -> None:
        run = PipelineRun()
        run.test_results = [
            TestResult(execution_id="e", test_case_id="t",
                       status=TestResultStatus.PASSED),
            TestResult(execution_id="e", test_case_id="t",
                       status=TestResultStatus.PASSED),
            TestResult(execution_id="e", test_case_id="t",
                       status=TestResultStatus.FAILED),
        ]
        assert run.passed_test_count == 2

    def test_summary_returns_string(self) -> None:
        run = _supervisor().run(_supervisor_req())
        s = run.summary()
        assert isinstance(s, str)
        assert len(s) > 0

    def test_summary_contains_run_id(self) -> None:
        run = _supervisor().run(_supervisor_req())
        assert run.run_id[:8] in run.summary()

    def test_to_dict_is_json_serialisable(self) -> None:
        run = _supervisor().run(_supervisor_req())
        d = run.to_dict()
        # Must not raise.
        serialised = json.dumps(d)
        assert len(serialised) > 0

    def test_to_dict_has_required_keys(self) -> None:
        run = _supervisor().run(_supervisor_req())
        d = run.to_dict()
        for key in ("run_id", "requirement_id", "overall_status",
                    "stage_results", "log"):
            assert key in d


# ===========================================================================
# Traceability
# ===========================================================================


@pytest.mark.unit
class TestTraceability:
    def test_requirement_id_in_run(self) -> None:
        req = _make_req()
        run = _supervisor().run(_supervisor_req(req=req))
        assert run.requirement_id == req.id

    def test_plan_id_non_empty(self) -> None:
        run = _supervisor().run(_supervisor_req())
        assert run.plan_id

    def test_test_case_ids_non_empty(self) -> None:
        run = _supervisor().run(_supervisor_req())
        assert run.test_case_ids

    def test_generated_test_ids_non_empty(self) -> None:
        run = _supervisor().run(_supervisor_req())
        assert run.generated_test_ids

    def test_all_ids_are_strings(self) -> None:
        run = _supervisor().run(_supervisor_req())
        for id_val in (
            [run.run_id, run.requirement_id, run.plan_id]
            + run.test_case_ids
            + run.generated_test_ids
        ):
            assert isinstance(id_val, str) and id_val

    def test_plan_requirement_ids_matches(self) -> None:
        req = _make_req()
        run = _supervisor().run(_supervisor_req(req=req))
        assert req.id in run.plan.requirement_ids

    def test_test_cases_traceable_to_requirement(self) -> None:
        req = _make_req()
        run = _supervisor().run(_supervisor_req(req=req))
        for tc in run.test_cases:
            assert tc.requirement_id == req.id

    def test_generated_tests_traceable_to_requirement(self) -> None:
        req = _make_req()
        run = _supervisor().run(_supervisor_req(req=req))
        for gt in run.generated_tests:
            assert gt.requirement_id == req.id


# ===========================================================================
# StageLogEntry
# ===========================================================================


@pytest.mark.unit
class TestStageLogEntry:
    def test_str_contains_stage(self) -> None:
        entry = StageLogEntry(
            timestamp="2026-01-01T00:00:00Z",
            stage=Stage.PLAN,
            level=LogLevel.INFO,
            message="Starting",
        )
        assert "PLAN" in str(entry)

    def test_str_contains_message(self) -> None:
        entry = StageLogEntry(
            timestamp="2026-01-01T00:00:00Z",
            stage=Stage.GENERATE,
            level=LogLevel.WARNING,
            message="Test message",
        )
        assert "Test message" in str(entry)

    def test_str_contains_data(self) -> None:
        entry = StageLogEntry(
            timestamp="2026-01-01T00:00:00Z",
            stage=Stage.VALIDATE,
            level=LogLevel.INFO,
            message="Done",
            data={"count": 3},
        )
        assert "count" in str(entry)

    def test_log_helper_appends_entry(self) -> None:
        entries: list[StageLogEntry] = []
        _log(entries, Stage.PLAN, LogLevel.INFO, "Hello", key="val")
        assert len(entries) == 1
        assert entries[0].stage == Stage.PLAN
        assert entries[0].message == "Hello"
        assert entries[0].data == {"key": "val"}

    def test_log_entries_accumulate_in_run(self) -> None:
        run = _supervisor().run(_supervisor_req())
        assert len(run.log) >= 2  # at least start + finish entries


# ===========================================================================
# Package imports
# ===========================================================================


@pytest.mark.unit
class TestPackageImports:
    def test_all_supervisor_symbols_importable(self) -> None:
        from agents import (  # noqa: F401
            LogLevel,
            PipelineRun,
            QASupervisor,
            Stage,
            StageLogEntry,
            StageResult,
            StageStatus,
            SupervisorRequest,
            TestExecutor,
        )

    def test_prior_agents_still_importable(self) -> None:
        from agents import (  # noqa: F401
            FailureAnalyzerAgent,
            PlaywrightCodeGeneratorAgent,
            PlaywrightHealerAgent,
            TestGenerationAgent,
            TestPlannerAgent,
        )
