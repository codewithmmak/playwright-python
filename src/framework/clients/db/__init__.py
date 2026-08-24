"""Database client and assertion package."""

from framework.clients.db.assertions import (
    assert_column_values_equal,
    assert_db_models,
    assert_row_count_at_least,
    assert_row_count_equals,
    assert_row_exists,
    assert_scalar_equals,
)
from framework.clients.db.client import DatabaseClient
from framework.clients.db.config import DatabaseConfig
from framework.clients.db.result import QueryResult

__all__ = [
    "DatabaseClient",
    "DatabaseConfig",
    "QueryResult",
    "assert_column_values_equal",
    "assert_db_models",
    "assert_row_count_at_least",
    "assert_row_count_equals",
    "assert_row_exists",
    "assert_scalar_equals",
]
