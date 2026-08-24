"""Reusable assertion utilities for database testing."""

from collections.abc import Callable
from typing import Any, TypeVar

from pydantic import BaseModel

from framework.clients.db.result import QueryResult

T = TypeVar("T", bound=BaseModel)


def assert_row_count_equals(result: QueryResult, expected_count: int) -> None:
    """Assert query result contains the exact number of expected rows."""
    if result.row_count != expected_count:
        msg = f"Expected {expected_count} rows, got {result.row_count}. Rows: {result.rows}"
        raise AssertionError(msg)


def assert_row_count_at_least(result: QueryResult, min_count: int) -> None:
    """Assert query result contains at least min_count rows."""
    if result.row_count < min_count:
        msg = f"Expected at least {min_count} rows, got {result.row_count}. Rows: {result.rows}"
        raise AssertionError(msg)


def assert_scalar_equals(result: QueryResult, expected_value: Any) -> None:
    """Assert scalar value of query result matches expected value."""
    actual = result.scalar()
    if actual != expected_value:
        raise AssertionError(f"Expected scalar value '{expected_value}', but received '{actual}'")


def assert_row_exists(
    result: QueryResult,
    condition: Callable[[dict[str, Any]], bool] | dict[str, Any],
) -> dict[str, Any]:
    """Assert at least one row matches condition (either predicate or key-value subset)."""
    match_fn: Callable[[dict[str, Any]], bool]
    if isinstance(condition, dict):

        def _dict_match(row: dict[str, Any]) -> bool:
            return all(row.get(k) == v for k, v in condition.items())

        match_fn = _dict_match
    else:
        match_fn = condition

    for row in result.rows:
        if match_fn(row):
            return row

    raise AssertionError(f"No row matching condition found in result rows: {result.rows}")


def assert_column_values_equal(
    result: QueryResult,
    column_name: str,
    expected_values: list[Any],
) -> None:
    """Assert values in a specified column match expected list in order."""
    if column_name not in result.columns:
        raise AssertionError(f"Column '{column_name}' not in result columns: {result.columns}")
    actual_values = [row[column_name] for row in result.rows]
    if actual_values != expected_values:
        raise AssertionError(
            f"Column '{column_name}' values {actual_values} != expected {expected_values}"
        )


def assert_db_models(result: QueryResult, model_cls: type[T]) -> list[T]:
    """Assert and convert query result rows into validated Pydantic model instances."""
    return result.as_models(model_cls)
