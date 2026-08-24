"""Autonomous QA Agents package (Pluggable AI layer).

All agents depend exclusively on ``LLMProviderProtocol`` — never on
concrete provider adapters.  Provider injection is the caller's
responsibility.

Available agents
----------------
``TestGenerationAgent``
    Converts a ``Requirement`` into a validated set of ``GeneratedTest``
    objects covering positive, negative, boundary, validation, and
    integration scenarios.

``TestPlannerAgent``
    Organises an existing test inventory into a strategic ``TestPlan``,
    assigning tests to smoke / regression / integration tiers, identifying
    coverage gaps, and establishing traceability.

``PlaywrightCodeGeneratorAgent``
    Takes a validated ``TestCase`` and generates a runnable Playwright
    pytest test file, respecting all existing framework conventions.
    Supports dry-run mode and post-generation syntax/collection validation.

``FailureAnalyzerAgent``
    Analyses a failed test (stack trace, pytest output, screenshot, trace)
    and produces a ``FailureAnalysis`` domain object with root-cause,
    evidence, suggested fix, and confidence.

Public types
------------
``GenerationRequest``        — input to ``TestGenerationAgent.generate()``
``GenerationResult``         — output of ``TestGenerationAgent.generate()``
``ScenarioType``             — enum of scenario families the generator covers
``ValidationError``          — a single issue found during post-LLM validation
``save_as_json``             — serialise a ``GenerationResult`` to JSON
``save_as_markdown``         — serialise a ``GenerationResult`` to Markdown
``PlanningRequest``          — input to ``TestPlannerAgent.plan()``
``PlanningResult``           — output of ``TestPlannerAgent.plan()``
``CoverageLayer``            — enum of system layers covered by a plan
``CodeGenerationRequest``    — input to ``PlaywrightCodeGeneratorAgent.generate()``
``CodeGenerationResult``     — output of ``PlaywrightCodeGeneratorAgent.generate()``
``FileAction``               — CREATE / AMEND / SKIP enum for proposed file changes
``ProposedFile``             — a single file the agent proposes to write
``FrameworkInspector``       — scans existing POMs and components
``CodeValidator``            — deterministic post-generation rule checker
``ValidationIssue``          — a single issue found during code validation
``AnalysisRequest``          — input to ``FailureAnalyzerAgent.analyse()``
``FailurePreClassifier``     — deterministic pre-classification before LLM call
``PreClassification``        — result of deterministic pre-classification
"""

from agents.test_generation import (
    GenerationRequest,
    GenerationResult,
    ScenarioType,
    TestCaseValidator,
    TestGenerationAgent,
    ValidationError,
    save_as_json,
    save_as_markdown,
)
from agents.test_planning import (
    CoverageLayer,
    PlanningRequest,
    PlanningResult,
    TestPlannerAgent,
)
from agents.playwright_generator import (
    CodeGenerationRequest,
    CodeGenerationResult,
    CodeValidator,
    FileAction,
    FrameworkInspector,
    PlaywrightCodeGeneratorAgent,
    ProposedFile,
    ValidationIssue,
)
from agents.failure_analyzer import (
    AnalysisRequest,
    FailureAnalyzerAgent,
    FailurePreClassifier,
    PreClassification,
)
from agents.playwright_healer import (
    HealRequest,
    HealResult,
    PlaywrightHealerAgent,
    ProposedChange,
    SafetyIssue,
    SafetyValidator,
    ValidationRun,
)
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
)

__all__ = [
    # Test Generation
    "GenerationRequest",
    "GenerationResult",
    "ScenarioType",
    "TestCaseValidator",
    "TestGenerationAgent",
    "ValidationError",
    "save_as_json",
    "save_as_markdown",
    # Test Planning
    "CoverageLayer",
    "PlanningRequest",
    "PlanningResult",
    "TestPlannerAgent",
    # Playwright Code Generation
    "CodeGenerationRequest",
    "CodeGenerationResult",
    "CodeValidator",
    "FileAction",
    "FrameworkInspector",
    "PlaywrightCodeGeneratorAgent",
    "ProposedFile",
    "ValidationIssue",
    # Failure Analysis
    "AnalysisRequest",
    "FailureAnalyzerAgent",
    "FailurePreClassifier",
    "PreClassification",
    # Playwright Healer
    "HealRequest",
    "HealResult",
    "PlaywrightHealerAgent",
    "ProposedChange",
    "SafetyIssue",
    "SafetyValidator",
    "ValidationRun",
    # Supervisor
    "LogLevel",
    "PipelineRun",
    "QASupervisor",
    "Stage",
    "StageLogEntry",
    "StageResult",
    "StageStatus",
    "SupervisorRequest",
    "TestExecutor",
]
