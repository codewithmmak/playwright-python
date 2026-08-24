"""Unit tests for domain models."""

import pytest
from pydantic import ValidationError

from models.common import ExecutionMetadata


@pytest.mark.unit
def test_execution_metadata_creation() -> None:
    """Verify ExecutionMetadata initialization with default UTC timestamp."""
    meta = ExecutionMetadata(run_id="run-12345", tags=["smoke", "ui"])
    assert meta.run_id == "run-12345"
    assert meta.environment == "local"
    assert meta.tags == ["smoke", "ui"]
    assert meta.timestamp is not None


@pytest.mark.unit
def test_execution_metadata_immutability() -> None:
    """Verify that BaseDTO models are frozen/immutable."""
    meta = ExecutionMetadata(run_id="run-12345")
    field_name = "run_id"
    with pytest.raises(ValidationError):
        setattr(meta, field_name, "new-id")
