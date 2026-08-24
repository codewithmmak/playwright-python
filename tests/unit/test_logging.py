"""Unit tests for structured logging and secret masking."""

import logging

import pytest

from framework.core.logging import SecretMaskingFormatter, get_logger


@pytest.mark.unit
def test_bearer_token_redaction() -> None:
    """Verify that Bearer tokens are redacted in log messages."""
    formatter = SecretMaskingFormatter(fmt="%(message)s")
    record = logging.LogRecord(
        name="test",
        level=logging.INFO,
        pathname="",
        lineno=0,
        msg="Sent request with header Bearer eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.xyz",
        args=(),
        exc_info=None,
    )
    formatted = formatter.format(record)
    assert "[REDACTED]" in formatted
    assert "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9" not in formatted


@pytest.mark.unit
def test_password_redaction() -> None:
    """Verify that password fields in JSON/payload strings are redacted."""
    formatter = SecretMaskingFormatter(fmt="%(message)s")
    record = logging.LogRecord(
        name="test",
        level=logging.INFO,
        pathname="",
        lineno=0,
        msg='Payload: {"username": "admin", "password": "SuperSecretPassword123"}',
        args=(),
        exc_info=None,
    )
    formatted = formatter.format(record)
    assert "[REDACTED]" in formatted
    assert "SuperSecretPassword123" not in formatted


@pytest.mark.unit
def test_get_logger_creation() -> None:
    """Verify logger instantiation and handler attachment."""
    logger = get_logger("unit_test_logger")
    assert logger.name == "unit_test_logger"
    assert len(logger.handlers) > 0
