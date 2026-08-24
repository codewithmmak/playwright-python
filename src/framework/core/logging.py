"""Structured logger with automatic secret redaction."""

import logging
import re
from typing import ClassVar


class SecretMaskingFormatter(logging.Formatter):
    """Logging formatter that automatically masks sensitive tokens, passwords, and keys."""

    PATTERNS: ClassVar[list[re.Pattern[str]]] = [
        # Bearer tokens / JWTs / Base64 tokens with padding
        re.compile(r"(Bearer\s+)[A-Za-z0-9_\-\.\+\/=]{8,}", re.IGNORECASE),
        # JSON / Key-value secrets
        re.compile(
            r"(['\"]?(?:password|token|secret|api_key|apiKey|access_token|client_secret|refresh_token)['\"]?\s*[:=]\s*['\"])([^'\"]+)(['\"])",
            re.IGNORECASE,
        ),
        # Multi-dialect database connection URLs (Postgres, Oracle, DB2, Redshift, MySQL, etc.)
        re.compile(
            r"((?:https?|postgresql|postgres|mysql|oracle|db2|redshift|ibm_db_sa)(?:\+[a-zA-Z0-9_]+)?://[^:]+:)([^@]+)(@)",
            re.IGNORECASE,
        ),
    ]

    def format(self, record: logging.LogRecord) -> str:
        """Format the record and apply secret redaction patterns."""
        original_msg = super().format(record)
        redacted = original_msg

        # Redact Bearer tokens
        redacted = self.PATTERNS[0].sub(r"\1[REDACTED]", redacted)

        # Redact JSON/URL encoded secrets
        redacted = self.PATTERNS[1].sub(r"\1[REDACTED]\3", redacted)

        # Redact DB connection passwords
        redacted = self.PATTERNS[2].sub(r"\1[REDACTED]\3", redacted)

        return redacted


def get_logger(name: str = "framework", level: int = logging.INFO) -> logging.Logger:
    """Create or retrieve a configured logger with secret masking."""
    logger = logging.getLogger(name)
    logger.setLevel(level)

    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setLevel(level)
        formatter = SecretMaskingFormatter(
            fmt="%(asctime)s [%(levelname)s] [%(name)s] %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
        handler.setFormatter(formatter)
        logger.addHandler(handler)
        logger.propagate = False

        # If LogManager has attached a file handler to root, attach it to this logger as well
        for root_handler in logging.root.handlers:
            if isinstance(root_handler, logging.Handler) and not isinstance(
                root_handler, logging.StreamHandler
            ):
                if root_handler not in logger.handlers:
                    logger.addHandler(root_handler)

    return logger
