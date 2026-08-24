"""Pydantic domain models, schemas, and DTOs.

Public surface
--------------
``models.common``
    Framework-level DTOs: ``BaseDTO``, ``ExecutionMetadata``.

``models.domain``
    Agent system domain models: ``Requirement``, ``TestCase``, ``TestStep``,
    ``TestPlan``, ``TestExecution``, ``TestResult``, ``Defect``,
    ``GeneratedTest``, ``FailureAnalysis``, all supporting enumerations, and
    ``BaseAgentModel``.

``models.sample_api``
    Sample HTTP API DTOs used in representative API tests.

All symbols from ``domain`` are re-exported here so consumers can write::

    from models import TestCase, Priority, AutomationStatus
"""

from models.common import BaseDTO, ExecutionMetadata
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

__all__ = [
    # common
    "BaseDTO",
    "ExecutionMetadata",
    # domain — enumerations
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
    # domain — base
    "BaseAgentModel",
    # domain — models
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
