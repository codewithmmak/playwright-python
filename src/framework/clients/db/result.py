"""Type-safe query result wrapper with Pydantic model conversion."""

from typing import Any

from pydantic import BaseModel, ValidationError

from framework.core.exceptions import DatabaseError


class QueryResult:
    """Encapsulates database execution rows, columns, and model mapping."""

    def __init__(self, rows: list[dict[str, Any]], columns: list[str]) -> None:
        self.rows: list[dict[str, Any]] = rows
        self.columns: list[str] = columns
        self.row_count: int = len(rows)

    def first(self) -> dict[str, Any] | None:
        """Return the first row dictionary or None if result is empty."""
        return self.rows[0] if self.rows else None

    def scalar(self) -> Any:
        """Return the first column value of the first row or None."""
        first_row = self.first()
        if not first_row:
            return None
        return next(iter(first_row.values()))

    def as_models[T: BaseModel](self, model_cls: type[T]) -> list[T]:
        """Convert all result rows into validated Pydantic model instances."""
        try:
            return [model_cls.model_validate(row) for row in self.rows]
        except ValidationError as exc:
            raise DatabaseError(
                f"Failed to map query result rows to model '{model_cls.__name__}': {exc}",
                details={"errors": exc.errors()},
            ) from exc

    def as_model[T: BaseModel](self, model_cls: type[T]) -> T | None:
        """Convert the first result row into a validated Pydantic model instance or None."""
        first_row = self.first()
        if not first_row:
            return None
        try:
            return model_cls.model_validate(first_row)
        except ValidationError as exc:
            raise DatabaseError(
                f"Failed to map query first row to model '{model_cls.__name__}': {exc}",
                details={"errors": exc.errors()},
            ) from exc
