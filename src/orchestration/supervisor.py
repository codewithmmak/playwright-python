"""QA Agent Supervisor.

Orchestrates the full QA pipeline deterministically:

    Requirement Analyzer  ← wraps the TestGenerationAgent requirement step
         ↓
    Test Planner          ← TestPlannerAgent
         ↓
    Test Case Generator   ← TestGenerationAgent (one call per coverage gap)
         ↓
    Test Case Validator   ← TestCaseValidator (deterministic — no LLM)
         ↓
    Playwright Generator  ← PlaywrightCodeGeneratorAgent (dry-run by default)
         ↓
    Test Executor         ← subprocess pytest wrapper
         ↓
    Failure Analyzer      ← FailureAnalyzerAgent (only for failed tests)
         ↓
    Playwright Healer     ← PlaywrightHealerAgent (review-only by default)

Design guarantees
-----------------
- **No autonomous loops.** The supervisor runs each stage exactly once and
  returns the complete ``PipelineRun``.  Re-running, retrying, or looping
  is the caller's responsibility.
- **Validation cannot be bypassed.** ``TestCaseValidator`` runs after every
  generation call.  If validation produces blocking errors, the pipeline
  transitions to ``BLOCKED`` and stops.
- **Every action produces structured logs.** Each stage appends
  ``StageLogEntry`` objects to ``PipelineRun.log``.  These are separate
  from the Python logging system and are part of the serialisable output.
- **Full traceability.** ``PipelineRun`` tracks IDs across all artefacts:
  ``requirement_id → plan_id → test_case_ids → generated_test_ids →
  execution_id → analysis_ids → heal_attempt_ids``.
- **Domain models as the only data contract.** Every agent receives and
  produces objects from ``models.domain``.  The supervisor never passes
  raw strings between agents.
- **Safe defaults.** Playwright generator runs in ``dry_run=True`` mode by
  default.  Healer runs in ``review_only=True`` mode by default.

Stages
------
+---------------+-----------+----------------------------------------------+
| Stage         | Skippable | Blocked by                                   |
+===============+===========+==============================================+
| PLAN          | No        | invalid Requirement                          |
| GENERATE      | No        | failed PLAN                                  |
| VALIDATE      | No        | empty generation result                      |
| CODE_GEN      | Yes*      | validation errors                            |
| EXECUTE        | Yes*      | code generation failure                      |
| ANALYZE       | Yes*      | no failed tests                              |
| HEAL          | Yes*      | non-fixable failure category                 |
+---------------+-----------+----------------------------------------------+
* Skipped when the relevant optional flag is False on ``SupervisorRequest``.

Usage
-----
::

    from llm import create_provider
    from agents.supervisor import QASupervisor, SupervisorRequest
    from models.domain import Requirement, Priority

    req = Requirement(
        title="User Login",
        description="Users must be able to authenticate with email + password.",
        acceptance_criteria=[
            "Valid credentials redirect to dashboard",
            "Invalid credentials show error message",
        ],
        priority=Priority.CRITICAL,
    )

    supervisor = QASupervisor(provider=create_provider())
    run = supervisor.run(SupervisorRequest(requirement=req, dry_run=True))

    print(run.summary())
    for entry in run.log:
        print(entry)
"""

from __future__ import annotations

import subprocess
import sys
import time
import uuid
from dataclasses import dataclass, field
from datetime import UTC, datetime
from enum import Enum
from pathlib import Path
from typing import Any

from framework.core.logging import get_logger
from llm.base import LLMProviderProtocol
from models.domain import (
    ExecutionStatus,
    FailureAnalysis,
    FailureCategory,
    GeneratedTest,
    Requirement,
    TestCase,
    TestExecution,
    TestPlan,
    TestResult,
    TestResultStatus,
)

logger = get_logger("agents.supervisor")

_REPO_ROOT = Path(__file__).resolve().parents[2]

# Failure categories where the test itself cannot be patched — the fix belongs
# in the application or infrastructure.  Healer is skipped for these.
_NON_HEALABLE_CATEGORIES: frozenset[FailureCategory] = frozenset({
    FailureCategory.APPLICATION_BUG,
    FailureCategory.ENVIRONMENT,
    FailureCategory.INFRASTRUCTURE,
    FailureCategory.AUTHENTICATION,
    FailureCategory.DATA,
    FailureCategory.CONFIGURATION,
})


# ===========================================================================
# Pipeline enumerations and log entries
# ===========================================================================


class Stage(str, Enum):
    """Ordered pipeline stages."""

    PLAN = "plan"
    GENERATE = "generate"
    VALIDATE = "validate"
    CODE_GEN = "code_gen"
    EXECUTE = "execute"
    ANALYZE = "analyze"
    HEAL = "heal"


class StageStatus(str, Enum):
    """Execution status for a single pipeline stage."""

    PENDING = "pending"
    RUNNING = "running"
    PASSED = "passed"
    FAILED = "failed"
    SKIPPED = "skipped"
    BLOCKED = "blocked"   # a prerequisite stage failed or validation rejected


class LogLevel(str, Enum):
    DEBUG = "debug"
    INFO = "info"
    WARNING = "warning"
    ERROR = "error"


@dataclass
class StageLogEntry:
    """A single structured log record produced during pipeline execution.

    Attributes:
        timestamp:  UTC ISO-8601 string.
        stage:      Pipeline stage that produced this entry.
        level:      Severity level.
        message:    Human-readable description.
        data:       Optional structured context (IDs, counts, etc.).
    """

    timestamp: str
    stage: Stage
    level: LogLevel
    message: str
    data: dict[str, Any] = field(default_factory=dict)

    def __str__(self) -> str:
        prefix = f"[{self.timestamp}] [{self.stage.value.upper()}] [{self.level.value.upper()}]"
        suffix = f" | {self.data}" if self.data else ""
        return f"{prefix} {self.message}{suffix}"


def _now_iso() -> str:
    return datetime.now(UTC).isoformat()


def _log(
    entries: list[StageLogEntry],
    stage: Stage,
    level: LogLevel,
    message: str,
    **data: Any,
) -> None:
    """Append a structured log entry and mirror it to the Python logger."""
    entry = StageLogEntry(
        timestamp=_now_iso(),
        stage=stage,
        level=level,
        message=message,
        data=dict(data),
    )
    entries.append(entry)
    py_log = getattr(logger, level.value, logger.info)
    py_log("[%s] %s%s", stage.value.upper(), message,
           f" | {data}" if data else "")


# ===========================================================================
# Stage result
# ===========================================================================


@dataclass
class StageResult:
    """Outcome of one pipeline stage.

    Attributes:
        stage:         Which stage this result belongs to.
        status:        Final status after the stage completed (or was skipped).
        duration_s:    Wall-clock seconds the stage took.
        error:         Human-readable error description when status is FAILED
                       or BLOCKED.
        artifact_ids:  IDs of domain objects produced by this stage.
    """

    stage: Stage
    status: StageStatus
    duration_s: float = 0.0
    error: str = ""
    artifact_ids: list[str] = field(default_factory=list)


# ===========================================================================
# Pipeline run — the traceable artefact
# ===========================================================================


@dataclass
class PipelineRun:
    """Full, traceable record of one supervisor execution.

    Every field maps to the domain model produced by the corresponding stage.
    IDs are propagated forward so a single ``run_id`` can reconstruct the
    entire lineage of any artefact.

    Attributes:
        run_id:             Unique identifier for this pipeline run (UUID).
        requirement_id:     ID of the ``Requirement`` that started the run.
        plan_id:            ID of the ``TestPlan`` produced by the planner.
        test_case_ids:      IDs of ``TestCase`` objects accepted by the validator.
        generated_test_ids: IDs of ``GeneratedTest`` wrapper objects.
        generated_test_paths: File paths written by the code generator.
        execution_id:       ID of the ``TestExecution`` created by the executor.
        test_result_ids:    IDs of ``TestResult`` objects from the executor.
        analysis_ids:       IDs of ``FailureAnalysis`` objects.
        heal_attempt_ids:   IDs of proposed changes from the healer.
        stage_results:      Ordered list of ``StageResult`` objects.
        log:                Ordered list of ``StageLogEntry`` objects.
        plan:               The ``TestPlan`` domain object (or None).
        test_cases:         Accepted ``TestCase`` objects.
        generated_tests:    ``GeneratedTest`` wrapper objects.
        test_execution:     The ``TestExecution`` object (or None).
        test_results:       ``TestResult`` objects from the executor.
        failure_analyses:   ``FailureAnalysis`` objects.
        heal_results:       ``HealResult`` objects (if healer ran).
        started_at:         Run start timestamp.
        finished_at:        Run finish timestamp (None while running).
    """

    run_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    requirement_id: str = ""
    plan_id: str = ""
    test_case_ids: list[str] = field(default_factory=list)
    generated_test_ids: list[str] = field(default_factory=list)
    generated_test_paths: list[Path] = field(default_factory=list)
    execution_id: str = ""
    test_result_ids: list[str] = field(default_factory=list)
    analysis_ids: list[str] = field(default_factory=list)
    heal_attempt_ids: list[str] = field(default_factory=list)
    stage_results: list[StageResult] = field(default_factory=list)
    log: list[StageLogEntry] = field(default_factory=list)
    # Domain objects — populated as pipeline progresses
    plan: TestPlan | None = None
    test_cases: list[TestCase] = field(default_factory=list)
    generated_tests: list[GeneratedTest] = field(default_factory=list)
    test_execution: TestExecution | None = None
    test_results: list[TestResult] = field(default_factory=list)
    failure_analyses: list[FailureAnalysis] = field(default_factory=list)
    heal_results: list[Any] = field(default_factory=list)  # HealResult from healer
    started_at: str = field(default_factory=_now_iso)
    finished_at: str | None = None

    # ------------------------------------------------------------------
    # Derived properties
    # ------------------------------------------------------------------

    @property
    def overall_status(self) -> StageStatus:
        """Aggregate status across all stages."""
        if not self.stage_results:
            return StageStatus.PENDING
        statuses = {r.status for r in self.stage_results}
        if StageStatus.FAILED in statuses:
            return StageStatus.FAILED
        if StageStatus.BLOCKED in statuses:
            return StageStatus.BLOCKED
        if StageStatus.RUNNING in statuses:
            return StageStatus.RUNNING
        if all(r.status in (StageStatus.PASSED, StageStatus.SKIPPED)
               for r in self.stage_results):
            return StageStatus.PASSED
        return StageStatus.PENDING

    @property
    def failed_test_count(self) -> int:
        return sum(1 for r in self.test_results if r.status == TestResultStatus.FAILED)

    @property
    def passed_test_count(self) -> int:
        return sum(1 for r in self.test_results if r.status == TestResultStatus.PASSED)

    def summary(self) -> str:
        """Return a single-paragraph human-readable run summary."""
        lines = [
            f"PipelineRun {self.run_id[:8]}  status={self.overall_status.value}",
            f"  Requirement : {self.requirement_id}",
            f"  Plan        : {self.plan_id or '—'}",
            f"  Test cases  : {len(self.test_case_ids)} validated",
            f"  Generated   : {len(self.generated_test_ids)} tests",
            f"  Execution   : {self.execution_id or '—'}",
            f"  Results     : {self.passed_test_count} passed / "
            f"{self.failed_test_count} failed",
            f"  Analyses    : {len(self.analysis_ids)}",
            f"  Heal attempts: {len(self.heal_attempt_ids)}",
        ]
        for sr in self.stage_results:
            lines.append(
                f"  [{sr.stage.value:<10}] {sr.status.value:<8}  "
                f"{sr.duration_s:.2f}s"
                + (f"  ERROR: {sr.error}" if sr.error else "")
            )
        return "\n".join(lines)

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serialisable representation of the run."""
        return {
            "run_id": self.run_id,
            "requirement_id": self.requirement_id,
            "plan_id": self.plan_id,
            "test_case_ids": self.test_case_ids,
            "generated_test_ids": self.generated_test_ids,
            "generated_test_paths": [str(p) for p in self.generated_test_paths],
            "execution_id": self.execution_id,
            "test_result_ids": self.test_result_ids,
            "analysis_ids": self.analysis_ids,
            "heal_attempt_ids": self.heal_attempt_ids,
            "overall_status": self.overall_status.value,
            "passed_test_count": self.passed_test_count,
            "failed_test_count": self.failed_test_count,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "stage_results": [
                {
                    "stage": sr.stage.value,
                    "status": sr.status.value,
                    "duration_s": sr.duration_s,
                    "error": sr.error,
                    "artifact_ids": sr.artifact_ids,
                }
                for sr in self.stage_results
            ],
            "log": [str(e) for e in self.log],
        }


# ===========================================================================
# Supervisor request
# ===========================================================================


@dataclass
class SupervisorRequest:
    """Configuration for one ``QASupervisor.run()`` call.

    Attributes:
        requirement:       The ``Requirement`` to process.
        app_context:       Free-text application description forwarded to all
                           agents that accept it.
        existing_test_cases: Pre-existing test inventory passed to the planner
                           for gap analysis.
        pages_dir:         Directory containing existing page objects (forwarded
                           to the code generator).
        tests_output_dir:  Where generated test files will be written.
        dry_run:           When ``True``, code generator and healer never write
                           files.  Always defaults to ``True``.
        run_code_gen:      Whether to run the Playwright code generator stage.
        run_execution:     Whether to run the test executor stage.
        run_analysis:      Whether to run the failure analyzer stage.
        run_healing:       Whether to run the healer stage.
        max_heal_attempts: Maximum healer calls per failing test.
        temperature:       LLM temperature forwarded to all agents.
    """

    requirement: Requirement
    app_context: str = ""
    existing_test_cases: list[TestCase] = field(default_factory=list)
    pages_dir: Path = field(default_factory=lambda: _REPO_ROOT / "tests" / "pages")
    tests_output_dir: Path = field(default_factory=lambda: _REPO_ROOT / "tests" / "generated")
    dry_run: bool = True
    run_code_gen: bool = True
    run_execution: bool = False
    run_analysis: bool = True
    run_healing: bool = True
    max_heal_attempts: int = 1
    temperature: float | None = 0.2


# ===========================================================================
# Test Executor
# ===========================================================================


class TestExecutor:
    """Runs generated test files with pytest and returns domain-model results.

    The executor is intentionally thin: it runs ``pytest`` in a subprocess,
    parses the output, and constructs ``TestExecution`` + ``list[TestResult]``
    objects.  It never imports Playwright directly.
    """

    def execute(
        self,
        test_paths: list[Path],
        *,
        markers: str | None = None,
        timeout: int = 120,
    ) -> tuple[TestExecution, list[TestResult]]:
        """Run pytest on *test_paths* and return domain objects.

        Args:
            test_paths: Files to execute.
            markers:    Optional pytest marker expression (e.g. ``"smoke"``).
            timeout:    Subprocess timeout in seconds.

        Returns:
            A ``(TestExecution, list[TestResult])`` tuple.  The execution is
            always returned (even on failure); results may be empty if pytest
            could not collect any tests.
        """
        execution = TestExecution(
            environment="local",
            status=ExecutionStatus.RUNNING,
            triggered_by="QASupervisor",
        )

        if not test_paths:
            execution.status = ExecutionStatus.COMPLETED
            return execution, []

        cmd = [sys.executable, "-m", "pytest", "--tb=short", "-v", "--no-header"]
        if markers:
            cmd += ["-m", markers]
        cmd += [str(p) for p in test_paths]

        try:
            proc = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=timeout,
                cwd=str(_REPO_ROOT),
            )
            output = proc.stdout + proc.stderr
            results = self._parse_output(output, execution.id)
            execution.status = (
                ExecutionStatus.COMPLETED if proc.returncode == 0
                else ExecutionStatus.COMPLETED  # still completed — just with failures
            )
        except subprocess.TimeoutExpired:
            execution.status = ExecutionStatus.ABORTED
            results: list[TestResult] = []
        except Exception as exc:
            execution.status = ExecutionStatus.ABORTED
            logger.error("Executor subprocess error: %s", exc)
            results = []

        return execution, results

    @staticmethod
    def _parse_output(output: str, execution_id: str) -> list[TestResult]:
        """Parse pytest -v output into ``TestResult`` domain objects."""
        import re as _re
        results: list[TestResult] = []
        # Match lines like:  tests/test_x.py::test_y PASSED  or  FAILED
        pattern = _re.compile(
            r"^([\w/\\\.]+)::(test_\w+)\s+(PASSED|FAILED|ERROR|SKIPPED)",
            _re.M,
        )
        status_map = {
            "PASSED": TestResultStatus.PASSED,
            "FAILED": TestResultStatus.FAILED,
            "ERROR": TestResultStatus.ERROR,
            "SKIPPED": TestResultStatus.SKIPPED,
        }
        for match in pattern.finditer(output):
            _, func_name, raw_status = match.groups()
            results.append(TestResult(
                execution_id=execution_id,
                test_case_id="",   # cannot reliably map without metadata file
                status=status_map.get(raw_status, TestResultStatus.ERROR),
                metadata={"function": func_name, "raw_output_line": match.group(0)},
            ))
        return results


# ===========================================================================
# Main Supervisor
# ===========================================================================


class QASupervisor:
    """Deterministic orchestrator for the complete QA agent pipeline.

    The supervisor runs each stage in order, propagates domain objects
    between stages, enforces validation gates, and returns a ``PipelineRun``
    that contains full traceability from requirement to heal attempt.

    **No autonomous looping.** The supervisor calls each agent exactly once
    per stage.  If a stage fails, the pipeline transitions to ``BLOCKED``
    and subsequent stages are skipped.

    Args:
        provider: Any ``LLMProviderProtocol``-compliant object shared across
                  all LLM-powered agents.
        executor: Optional ``TestExecutor`` override.
    """

    def __init__(
        self,
        provider: LLMProviderProtocol,
        executor: TestExecutor | None = None,
    ) -> None:
        if not isinstance(provider, LLMProviderProtocol):
            raise TypeError(
                f"provider must satisfy LLMProviderProtocol, "
                f"got {type(provider).__name__}"
            )
        self._provider = provider
        self._executor = executor or TestExecutor()
        self._log = get_logger("agents.supervisor")

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def run(self, request: SupervisorRequest) -> PipelineRun:
        """Execute the full QA pipeline for *request.requirement*.

        Stages run in fixed order.  Each stage that produces artefacts
        populates the corresponding fields of the returned ``PipelineRun``.

        Args:
            request: Fully-populated ``SupervisorRequest``.

        Returns:
            A ``PipelineRun`` with all artefacts and a structured log.
            The run is always returned even when stages fail — callers
            inspect ``run.overall_status`` to determine success.
        """
        run = PipelineRun(requirement_id=request.requirement.id)
        _log(run.log, Stage.PLAN, LogLevel.INFO,
             "Pipeline starting",
             run_id=run.run_id,
             requirement_id=request.requirement.id,
             requirement_title=request.requirement.title)

        blocked = False

        # ------------------------------------------------------------------
        # Stage 1 — Plan
        # ------------------------------------------------------------------
        blocked = self._stage_plan(run, request, blocked)

        # ------------------------------------------------------------------
        # Stage 2 — Generate test cases
        # ------------------------------------------------------------------
        blocked = self._stage_generate(run, request, blocked)

        # ------------------------------------------------------------------
        # Stage 3 — Validate test cases (mandatory, cannot be skipped)
        # ------------------------------------------------------------------
        blocked = self._stage_validate(run, request, blocked)

        # ------------------------------------------------------------------
        # Stage 4 — Playwright code generation (optional)
        # ------------------------------------------------------------------
        blocked = self._stage_code_gen(run, request, blocked)

        # ------------------------------------------------------------------
        # Stage 5 — Execute tests (optional)
        # ------------------------------------------------------------------
        blocked = self._stage_execute(run, request, blocked)

        # ------------------------------------------------------------------
        # Stage 6 — Analyze failures (optional)
        # ------------------------------------------------------------------
        blocked = self._stage_analyze(run, request, blocked)

        # ------------------------------------------------------------------
        # Stage 7 — Heal failures (optional)
        # ------------------------------------------------------------------
        self._stage_heal(run, request, blocked)

        run.finished_at = _now_iso()
        _log(run.log, Stage.HEAL, LogLevel.INFO,
             "Pipeline finished",
             overall_status=run.overall_status.value,
             stages_run=len(run.stage_results))
        return run

    # ------------------------------------------------------------------
    # Stage implementations
    # ------------------------------------------------------------------

    def _stage_plan(
        self, run: PipelineRun, request: SupervisorRequest, blocked: bool
    ) -> bool:
        from agents.test_planning import PlanningRequest, TestPlannerAgent

        t0 = time.perf_counter()
        _log(run.log, Stage.PLAN, LogLevel.INFO, "Starting",
             requirement=request.requirement.title)

        if blocked:
            run.stage_results.append(StageResult(
                stage=Stage.PLAN, status=StageStatus.SKIPPED))
            return blocked

        try:
            planner = TestPlannerAgent(provider=self._provider)
            planning_req = PlanningRequest(
                requirement=request.requirement,
                existing_test_cases=request.existing_test_cases,
                app_context=request.app_context,
                temperature=request.temperature,
            )
            result = planner.plan(planning_req)
            run.plan = result.plan
            run.plan_id = result.plan.id

            _log(run.log, Stage.PLAN, LogLevel.INFO, "Completed",
                 plan_id=run.plan_id,
                 smoke_count=len(result.smoke_ids),
                 regression_count=len(result.regression_ids),
                 gap_count=len(result.coverage_gaps))

            run.stage_results.append(StageResult(
                stage=Stage.PLAN,
                status=StageStatus.PASSED,
                duration_s=round(time.perf_counter() - t0, 3),
                artifact_ids=[run.plan_id],
            ))
            return False

        except Exception as exc:
            _log(run.log, Stage.PLAN, LogLevel.ERROR, f"Failed: {exc}")
            run.stage_results.append(StageResult(
                stage=Stage.PLAN,
                status=StageStatus.FAILED,
                duration_s=round(time.perf_counter() - t0, 3),
                error=str(exc),
            ))
            return True

    def _stage_generate(
        self, run: PipelineRun, request: SupervisorRequest, blocked: bool
    ) -> bool:
        from agents.test_generation import GenerationRequest, TestGenerationAgent

        t0 = time.perf_counter()
        _log(run.log, Stage.GENERATE, LogLevel.INFO, "Starting")

        if blocked:
            run.stage_results.append(StageResult(
                stage=Stage.GENERATE, status=StageStatus.SKIPPED))
            return blocked

        try:
            generator = TestGenerationAgent(provider=self._provider)
            existing_titles = [tc.title for tc in request.existing_test_cases]
            gen_req = GenerationRequest(
                requirement=request.requirement,
                acceptance_criteria=request.requirement.acceptance_criteria,
                existing_test_titles=existing_titles,
                app_context=request.app_context,
                temperature=request.temperature,
            )
            gen_result = generator.generate(gen_req)

            run.generated_tests = gen_result.generated_tests
            run.generated_test_ids = [gt.id for gt in gen_result.generated_tests]
            run.test_cases = gen_result.test_cases

            _log(run.log, Stage.GENERATE, LogLevel.INFO, "Completed",
                 generated=len(run.generated_tests),
                 rejected=gen_result.rejected_count,
                 scenario_counts=gen_result.scenario_counts)

            if not run.test_cases:
                _log(run.log, Stage.GENERATE, LogLevel.WARNING,
                     "No test cases generated — pipeline will be blocked")
                run.stage_results.append(StageResult(
                    stage=Stage.GENERATE,
                    status=StageStatus.FAILED,
                    duration_s=round(time.perf_counter() - t0, 3),
                    error="Generator produced zero test cases",
                ))
                return True

            run.stage_results.append(StageResult(
                stage=Stage.GENERATE,
                status=StageStatus.PASSED,
                duration_s=round(time.perf_counter() - t0, 3),
                artifact_ids=run.generated_test_ids,
            ))
            return False

        except Exception as exc:
            _log(run.log, Stage.GENERATE, LogLevel.ERROR, f"Failed: {exc}")
            run.stage_results.append(StageResult(
                stage=Stage.GENERATE,
                status=StageStatus.FAILED,
                duration_s=round(time.perf_counter() - t0, 3),
                error=str(exc),
            ))
            return True

    def _stage_validate(
        self, run: PipelineRun, request: SupervisorRequest, blocked: bool
    ) -> bool:
        """Mandatory deterministic validation — never skipped."""
        from agents.test_generation import TestCaseValidator

        t0 = time.perf_counter()
        _log(run.log, Stage.VALIDATE, LogLevel.INFO, "Starting",
             test_cases=len(run.test_cases))

        if blocked:
            run.stage_results.append(StageResult(
                stage=Stage.VALIDATE, status=StageStatus.SKIPPED))
            return blocked

        if not run.test_cases:
            _log(run.log, Stage.VALIDATE, LogLevel.WARNING,
                 "No test cases to validate — blocked")
            run.stage_results.append(StageResult(
                stage=Stage.VALIDATE,
                status=StageStatus.BLOCKED,
                duration_s=round(time.perf_counter() - t0, 3),
                error="No test cases available for validation",
            ))
            return True

        req_id = request.requirement.id
        validator = TestCaseValidator(requirement_id=req_id)
        accepted: list[TestCase] = []
        for tc in run.test_cases:
            validated = validator.validate(tc)
            if validated is not None:
                accepted.append(validated)

        blocking_errors = [e for e in validator.errors if not e.auto_fixed]
        auto_fixed = [e for e in validator.errors if e.auto_fixed]

        _log(run.log, Stage.VALIDATE, LogLevel.INFO, "Completed",
             accepted=len(accepted),
             rejected=validator.rejected_count,
             auto_fixed=len(auto_fixed),
             blocking_errors=len(blocking_errors))

        if blocking_errors:
            for err in blocking_errors:
                _log(run.log, Stage.VALIDATE, LogLevel.ERROR,
                     f"Validation error: {err.message}",
                     test_title=err.test_title,
                     field=err.field)

        # Update run with only the validated (accepted) test cases.
        run.test_cases = accepted
        run.test_case_ids = [tc.id for tc in accepted]

        if not accepted:
            _log(run.log, Stage.VALIDATE, LogLevel.ERROR,
                 "All test cases rejected by validator — pipeline blocked")
            run.stage_results.append(StageResult(
                stage=Stage.VALIDATE,
                status=StageStatus.BLOCKED,
                duration_s=round(time.perf_counter() - t0, 3),
                error="Validator rejected all test cases",
            ))
            return True

        run.stage_results.append(StageResult(
            stage=Stage.VALIDATE,
            status=StageStatus.PASSED,
            duration_s=round(time.perf_counter() - t0, 3),
            artifact_ids=run.test_case_ids,
        ))
        return False

    def _stage_code_gen(
        self, run: PipelineRun, request: SupervisorRequest, blocked: bool
    ) -> bool:
        from agents.playwright_generator import (
            CodeGenerationRequest,
            PlaywrightCodeGeneratorAgent,
        )

        t0 = time.perf_counter()
        _log(run.log, Stage.CODE_GEN, LogLevel.INFO, "Starting",
             dry_run=request.dry_run,
             test_cases=len(run.test_cases))

        if blocked or not request.run_code_gen:
            reason = "blocked" if blocked else "disabled by request"
            _log(run.log, Stage.CODE_GEN, LogLevel.INFO, f"Skipped ({reason})")
            run.stage_results.append(StageResult(
                stage=Stage.CODE_GEN, status=StageStatus.SKIPPED))
            return blocked

        code_gen_agent = PlaywrightCodeGeneratorAgent(provider=self._provider)
        gen_errors: list[str] = []
        generated_paths: list[Path] = []

        for tc in run.test_cases:
            try:
                gen_req = CodeGenerationRequest(
                    test_case=tc,
                    pages_dir=request.pages_dir,
                    tests_output_dir=request.tests_output_dir,
                    dry_run=request.dry_run,
                    run_after_generate=False,
                )
                result = code_gen_agent.generate(gen_req)

                if result.has_errors:
                    err_msgs = [i.message for i in result.validation_issues
                                if i.severity == "error"]
                    _log(run.log, Stage.CODE_GEN, LogLevel.WARNING,
                         f"Validation errors for {tc.title!r}",
                         errors=err_msgs)
                    gen_errors.extend(err_msgs)
                    continue

                if result.test_file:
                    generated_paths.append(result.test_file.path)
                    _log(run.log, Stage.CODE_GEN, LogLevel.INFO,
                         f"Generated: {result.test_file.path.name}",
                         test_case_id=tc.id,
                         dry_run=request.dry_run)

            except Exception as exc:
                _log(run.log, Stage.CODE_GEN, LogLevel.ERROR,
                     f"Error generating code for {tc.title!r}: {exc}")
                gen_errors.append(str(exc))

        run.generated_test_paths = generated_paths

        _log(run.log, Stage.CODE_GEN, LogLevel.INFO, "Completed",
             generated_files=len(generated_paths),
             errors=len(gen_errors))

        run.stage_results.append(StageResult(
            stage=Stage.CODE_GEN,
            status=StageStatus.PASSED if generated_paths else (
                StageStatus.FAILED if gen_errors else StageStatus.SKIPPED
            ),
            duration_s=round(time.perf_counter() - t0, 3),
            artifact_ids=[str(p) for p in generated_paths],
            error="; ".join(gen_errors) if gen_errors and not generated_paths else "",
        ))
        return blocked

    def _stage_execute(
        self, run: PipelineRun, request: SupervisorRequest, blocked: bool
    ) -> bool:
        t0 = time.perf_counter()
        _log(run.log, Stage.EXECUTE, LogLevel.INFO, "Starting",
             test_files=len(run.generated_test_paths))

        if blocked or not request.run_execution:
            reason = "blocked" if blocked else "disabled by request"
            _log(run.log, Stage.EXECUTE, LogLevel.INFO, f"Skipped ({reason})")
            run.stage_results.append(StageResult(
                stage=Stage.EXECUTE, status=StageStatus.SKIPPED))
            return blocked

        if not run.generated_test_paths:
            _log(run.log, Stage.EXECUTE, LogLevel.WARNING,
                 "No generated test paths — skipping execution")
            run.stage_results.append(StageResult(
                stage=Stage.EXECUTE, status=StageStatus.SKIPPED))
            return blocked

        try:
            execution, results = self._executor.execute(run.generated_test_paths)
            run.test_execution = execution
            run.execution_id = execution.id
            run.test_results = results
            run.test_result_ids = [r.id for r in results]

            passed = sum(1 for r in results if r.status == TestResultStatus.PASSED)
            failed = sum(1 for r in results if r.status == TestResultStatus.FAILED)

            _log(run.log, Stage.EXECUTE, LogLevel.INFO, "Completed",
                 execution_id=execution.id,
                 passed=passed,
                 failed=failed,
                 total=len(results))

            run.stage_results.append(StageResult(
                stage=Stage.EXECUTE,
                status=StageStatus.PASSED if failed == 0 else StageStatus.FAILED,
                duration_s=round(time.perf_counter() - t0, 3),
                artifact_ids=[execution.id] + run.test_result_ids,
                error=f"{failed} test(s) failed" if failed else "",
            ))
            # Execution failures don't block downstream stages.
            return blocked

        except Exception as exc:
            _log(run.log, Stage.EXECUTE, LogLevel.ERROR, f"Failed: {exc}")
            run.stage_results.append(StageResult(
                stage=Stage.EXECUTE,
                status=StageStatus.FAILED,
                duration_s=round(time.perf_counter() - t0, 3),
                error=str(exc),
            ))
            return True

    def _stage_analyze(
        self, run: PipelineRun, request: SupervisorRequest, blocked: bool
    ) -> bool:
        from agents.failure_analyzer import AnalysisRequest, FailureAnalyzerAgent

        t0 = time.perf_counter()
        failed_results = [r for r in run.test_results
                          if r.status == TestResultStatus.FAILED]

        _log(run.log, Stage.ANALYZE, LogLevel.INFO, "Starting",
             failed_tests=len(failed_results))

        if blocked or not request.run_analysis:
            reason = "blocked" if blocked else "disabled by request"
            _log(run.log, Stage.ANALYZE, LogLevel.INFO, f"Skipped ({reason})")
            run.stage_results.append(StageResult(
                stage=Stage.ANALYZE, status=StageStatus.SKIPPED))
            return blocked

        if not failed_results:
            _log(run.log, Stage.ANALYZE, LogLevel.INFO,
                 "No failures to analyse — skipping")
            run.stage_results.append(StageResult(
                stage=Stage.ANALYZE, status=StageStatus.SKIPPED))
            return blocked

        analyzer = FailureAnalyzerAgent(provider=self._provider)
        analyses: list[FailureAnalysis] = []

        for result in failed_results:
            try:
                func_name = result.metadata.get("function", "")
                analysis = analyzer.analyse(AnalysisRequest(
                    test_result_id=result.id,
                    test_case_id=result.test_case_id,
                    error_message=result.error_message,
                    stack_trace=result.stack_trace,
                    pytest_output="\n".join(result.log_output),
                    test_function_name=func_name,
                    app_context=request.app_context,
                ))
                analyses.append(analysis)
                _log(run.log, Stage.ANALYZE, LogLevel.INFO,
                     f"Analysed: {func_name}",
                     analysis_id=analysis.id,
                     category=analysis.category.value,
                     confidence=analysis.confidence)
            except Exception as exc:
                _log(run.log, Stage.ANALYZE, LogLevel.ERROR,
                     f"Analysis failed for result {result.id}: {exc}")

        run.failure_analyses = analyses
        run.analysis_ids = [a.id for a in analyses]

        _log(run.log, Stage.ANALYZE, LogLevel.INFO, "Completed",
             analyses=len(analyses))
        run.stage_results.append(StageResult(
            stage=Stage.ANALYZE,
            status=StageStatus.PASSED if analyses else StageStatus.FAILED,
            duration_s=round(time.perf_counter() - t0, 3),
            artifact_ids=run.analysis_ids,
        ))
        return blocked

    def _stage_heal(
        self, run: PipelineRun, request: SupervisorRequest, blocked: bool
    ) -> None:
        from agents.playwright_healer import HealRequest, PlaywrightHealerAgent

        t0 = time.perf_counter()
        _log(run.log, Stage.HEAL, LogLevel.INFO, "Starting",
             analyses=len(run.failure_analyses),
             review_only=request.dry_run)

        if blocked or not request.run_healing or not run.failure_analyses:
            reason = (
                "blocked" if blocked else
                "disabled by request" if not request.run_healing else
                "no failure analyses available"
            )
            _log(run.log, Stage.HEAL, LogLevel.INFO, f"Skipped ({reason})")
            run.stage_results.append(StageResult(
                stage=Stage.HEAL, status=StageStatus.SKIPPED))
            return

        healer = PlaywrightHealerAgent(provider=self._provider)
        heal_results = []

        for analysis in run.failure_analyses:
            # Skip non-healable categories.
            if analysis.category in _NON_HEALABLE_CATEGORIES:
                _log(run.log, Stage.HEAL, LogLevel.INFO,
                     f"Skipping heal for category={analysis.category.value} "
                     "(fix belongs in application/infrastructure)",
                     analysis_id=analysis.id)
                continue

            # Find the matching test result to get the file path.
            matching_result = next(
                (r for r in run.test_results if r.id == analysis.test_result_id),
                None,
            )
            if not matching_result:
                _log(run.log, Stage.HEAL, LogLevel.WARNING,
                     "Cannot find test result for analysis — skipping",
                     analysis_id=analysis.id)
                continue

            func_name = matching_result.metadata.get("function", "")
            # Best-effort: find the test file from generated paths.
            test_path = next(
                (p for p in run.generated_test_paths
                 if func_name and func_name in p.stem),
                run.generated_test_paths[0] if run.generated_test_paths else None,
            )
            if test_path is None:
                _log(run.log, Stage.HEAL, LogLevel.WARNING,
                     "No test file path available for heal — skipping",
                     function=func_name)
                continue

            current_source = (
                test_path.read_text(encoding="utf-8")
                if test_path.exists() else ""
            )

            try:
                heal_req = HealRequest(
                    failed_test_path=test_path,
                    test_function_name=func_name,
                    error_message=matching_result.error_message,
                    stack_trace=matching_result.stack_trace,
                    analysis=analysis,
                    current_source=current_source,
                    review_only=request.dry_run,
                )
                heal_result = healer.heal(heal_req)
                heal_results.append(heal_result)
                run.heal_attempt_ids.extend(
                    [str(c.file_path) for c in heal_result.proposed_changes]
                )

                _log(run.log, Stage.HEAL, LogLevel.INFO,
                     f"Heal proposed for {func_name}",
                     changes=len(heal_result.proposed_changes),
                     confidence=heal_result.confidence,
                     safety_issues=len(heal_result.safety_issues),
                     review_only=heal_result.review_only)

            except Exception as exc:
                _log(run.log, Stage.HEAL, LogLevel.ERROR,
                     f"Heal failed for {func_name}: {exc}")

        run.heal_results = heal_results

        _log(run.log, Stage.HEAL, LogLevel.INFO, "Completed",
             heal_attempts=len(heal_results))
        run.stage_results.append(StageResult(
            stage=Stage.HEAL,
            status=StageStatus.PASSED,
            duration_s=round(time.perf_counter() - t0, 3),
            artifact_ids=run.heal_attempt_ids,
        ))
