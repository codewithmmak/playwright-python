"""Database client with multi-dialect connection management, pooling, and transactions."""

import time
from collections.abc import Generator
from contextlib import contextmanager
from typing import Any

from sqlalchemy import Connection, Engine, create_engine, text
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.pool import NullPool, QueuePool, StaticPool

from framework.clients.db.config import DatabaseConfig
from framework.clients.db.result import QueryResult
from framework.core.exceptions import DatabaseError
from framework.core.logging import get_logger

logger = get_logger("framework.db.client")


class DatabaseClient:
    """Multi-engine database client supporting transactions, pooling, and parameterized queries."""

    def __init__(self, config: DatabaseConfig) -> None:
        self.config = config
        self.connection_url = config.get_connection_url()

        engine_kwargs: dict[str, Any] = {}
        if "sqlite" in self.connection_url:
            if ":memory:" in self.connection_url:
                engine_kwargs["poolclass"] = StaticPool
                engine_kwargs["connect_args"] = {"check_same_thread": False}
            else:
                engine_kwargs["poolclass"] = NullPool
        else:
            engine_kwargs["poolclass"] = QueuePool
            engine_kwargs["pool_size"] = config.pool_size
            engine_kwargs["max_overflow"] = config.max_overflow
            engine_kwargs["pool_timeout"] = config.pool_timeout_seconds

        try:
            self._engine: Engine = create_engine(self.connection_url, **engine_kwargs)
            logger.info("Database engine initialized for type: %s", config.engine_type)
        except Exception as exc:
            raise DatabaseError(
                f"Failed to initialize database engine for {config.engine_type}: {exc}",
                details={"engine_type": config.engine_type},
            ) from exc

    def close(self) -> None:
        """Dispose of connection pool and release resources."""
        if hasattr(self, "_engine") and self._engine:
            self._engine.dispose()
            logger.info("Database connection pool disposed.")

    def __enter__(self) -> "DatabaseClient":
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()

    @contextmanager
    def connect(self) -> Generator[Connection, None, None]:
        """Context manager yielding a raw connection."""
        try:
            with self._engine.connect() as connection:
                yield connection
        except SQLAlchemyError as exc:
            raise DatabaseError(f"Database connection error: {exc}") from exc

    @contextmanager
    def transaction(self) -> Generator[Connection, None, None]:
        """Context manager executing block in an atomic transaction (rolls back on exception)."""
        try:
            with self._engine.begin() as connection:
                yield connection
        except SQLAlchemyError as exc:
            raise DatabaseError(f"Database transaction error: {exc}") from exc

    def execute(
        self,
        query: str,
        params: dict[str, Any] | None = None,
        connection: Connection | None = None,
    ) -> QueryResult:
        """Execute a parameterized query and return QueryResult."""
        logger.debug("Executing SQL Query: %s | Params: %s", query, params)
        start_time = time.perf_counter()

        def _run(conn: Connection) -> QueryResult:
            stmt = text(query)
            result = conn.execute(stmt, params or {})
            if result.returns_rows:
                columns = list(result.keys())
                rows = [dict(row._mapping) for row in result.fetchall()]
            else:
                columns = []
                rows = []
            return QueryResult(rows=rows, columns=columns)

        try:
            if connection:
                res = _run(connection)
            else:
                with self._engine.connect() as conn:
                    res = _run(conn)
                    conn.commit()
            elapsed_seconds = time.perf_counter() - start_time
            logger.debug(
                "SQL Query executed in %.3fs (rows returned: %d)",
                elapsed_seconds,
                res.row_count,
            )
            return res
        except SQLAlchemyError as exc:
            elapsed_seconds = time.perf_counter() - start_time
            logger.error("SQL Execution failed after %.3fs: %s", elapsed_seconds, exc)
            raise DatabaseError(
                f"SQL Execution Error: {exc}",
                details={"query": query, "params": params},
            ) from exc

    def fetch_all(self, query: str, params: dict[str, Any] | None = None) -> list[dict[str, Any]]:
        """Execute query and return all rows as dictionaries."""
        return self.execute(query, params=params).rows

    def fetch_one(self, query: str, params: dict[str, Any] | None = None) -> dict[str, Any] | None:
        """Execute query and return the first row as a dictionary or None."""
        return self.execute(query, params=params).first()

    def fetch_scalar(self, query: str, params: dict[str, Any] | None = None) -> Any:
        """Execute query and return scalar value from first column."""
        return self.execute(query, params=params).scalar()
