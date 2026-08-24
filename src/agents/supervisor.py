"""QA Agent Supervisor (re-exported from orchestration.supervisor).

Maintained for backwards compatibility with existing imports.
New code should import directly from ``orchestration``.
"""

from orchestration.supervisor import (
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

__all__ = [
    "LogLevel",
    "PipelineRun",
    "QASupervisor",
    "Stage",
    "StageLogEntry",
    "StageResult",
    "StageStatus",
    "SupervisorRequest",
    "TestExecutor",
    "_NON_HEALABLE_CATEGORIES",
    "_log",
]
