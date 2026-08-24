"""Common domain models and DTOs."""

from datetime import UTC, datetime
from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class BaseDTO(BaseModel):
    """Base immutable DTO for framework payloads."""

    model_config = ConfigDict(
        frozen=True,
        extra="forbid",
        str_strip_whitespace=True,
    )


class ExecutionMetadata(BaseDTO):
    """Metadata capturing test run parameters."""

    run_id: str = Field(description="Unique identifier for the test execution run")
    environment: str = Field(default="local", description="Target execution environment")
    timestamp: datetime = Field(
        default_factory=lambda: datetime.now(UTC),
        description="Execution timestamp in UTC",
    )
    tags: list[str] = Field(default_factory=list, description="Associated pytest markers")
    extra: dict[str, Any] = Field(default_factory=dict, description="Arbitrary execution context")
