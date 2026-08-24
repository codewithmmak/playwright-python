"""Unit tests for multi-dialect database configuration, client helpers, and QueryResult mapping."""

import pytest
from pydantic import BaseModel, SecretStr

from framework.clients.db.assertions import (
    assert_column_values_equal,
    assert_row_count_at_least,
    assert_row_count_equals,
    assert_row_exists,
    assert_scalar_equals,
)
from framework.clients.db.client import DatabaseClient
from framework.clients.db.config import DatabaseConfig
from framework.clients.db.result import QueryResult
from framework.core.exceptions import DatabaseError


class DummyModel(BaseModel):
    id: int
    name: str


@pytest.mark.unit
def test_sqlite_memory_url() -> None:
    """Verify SQLite memory connection URL construction."""
    cfg = DatabaseConfig(engine_type="sqlite", database=":memory:")
    assert cfg.get_connection_url() == "sqlite:///:memory:"


@pytest.mark.unit
def test_postgresql_dialect_url() -> None:
    """Verify PostgreSQL dialect connection URL."""
    cfg = DatabaseConfig(
        engine_type="postgresql",
        host="db.example.internal",
        port=5432,
        database="analytics",
        username="pg_user",
        password=SecretStr("super_secret_pg_pass"),
    )
    url = cfg.get_connection_url()
    assert (
        url
        == "postgresql+psycopg2://pg_user:super_secret_pg_pass@db.example.internal:5432/analytics"
    )


@pytest.mark.unit
def test_oracle_dialect_url() -> None:
    """Verify Oracle dialect connection URL."""
    cfg = DatabaseConfig(
        engine_type="oracle",
        host="oracle.example.internal",
        port=1521,
        database="ORCLPDB1",
        username="ora_user",
        password=SecretStr("ora_pass"),
    )
    url = cfg.get_connection_url()
    assert (
        url
        == "oracle+oracledb://ora_user:ora_pass@oracle.example.internal:1521/?service_name=ORCLPDB1"
    )


@pytest.mark.unit
def test_db2_dialect_url() -> None:
    """Verify DB2 dialect connection URL."""
    cfg = DatabaseConfig(
        engine_type="db2",
        host="db2.example.internal",
        port=50000,
        database="SAMPLE",
        username="db2inst1",
        password=SecretStr("db2_pass"),
    )
    url = cfg.get_connection_url()
    assert url == "ibm_db_sa://db2inst1:db2_pass@db2.example.internal:50000/SAMPLE"


@pytest.mark.unit
def test_redshift_dialect_url() -> None:
    """Verify AWS Redshift dialect connection URL."""
    cfg = DatabaseConfig(
        engine_type="redshift",
        host="redshift.cluster.amazonaws.com",
        port=5439,
        database="dev",
        username="awsuser",
        password=SecretStr("redshift_pass"),
    )
    url = cfg.get_connection_url()
    assert (
        url == "redshift+psycopg2://awsuser:redshift_pass@redshift.cluster.amazonaws.com:5439/dev"
    )


@pytest.mark.unit
def test_custom_url_override() -> None:
    """Verify custom URL overrides parameters."""
    cfg = DatabaseConfig(
        engine_type="postgresql",
        custom_url=SecretStr("postgresql+asyncpg://override_user:pass@host:5432/db"),
    )
    assert cfg.get_connection_url() == "postgresql+asyncpg://override_user:pass@host:5432/db"


@pytest.mark.unit
def test_query_result_empty_helpers() -> None:
    """Verify first, scalar, and model mapping on empty result."""
    res = QueryResult(rows=[], columns=["id", "name"])
    assert res.first() is None
    assert res.scalar() is None
    assert res.as_model(DummyModel) is None
    assert res.as_models(DummyModel) == []


@pytest.mark.unit
def test_query_result_model_conversion_error() -> None:
    """Verify that model schema mismatch raises DatabaseError."""
    res = QueryResult(rows=[{"id": "not_an_int", "name": "Test"}], columns=["id", "name"])
    with pytest.raises(DatabaseError, match="Failed to map query"):
        res.as_models(DummyModel)


@pytest.mark.unit
def test_db_client_lifecycle_and_helpers() -> None:
    """Verify DatabaseClient lifecycle, connect, fetch_all, fetch_one, fetch_scalar."""
    cfg = DatabaseConfig(engine_type="sqlite", database=":memory:")
    with DatabaseClient(cfg) as client:
        client.execute("CREATE TABLE items (id INT, val TEXT)")
        client.execute("INSERT INTO items VALUES (1, 'one'), (2, 'two')")

        all_rows = client.fetch_all("SELECT * FROM items ORDER BY id")
        assert len(all_rows) == 2

        one_row = client.fetch_one("SELECT * FROM items WHERE id = :id", params={"id": 1})
        assert one_row == {"id": 1, "val": "one"}

        val = client.fetch_scalar("SELECT val FROM items WHERE id = :id", params={"id": 2})
        assert val == "two"

        with client.connect() as conn:
            assert conn is not None


@pytest.mark.unit
def test_assertion_helpers_edge_cases() -> None:
    """Verify assertion error branches."""
    res = QueryResult(rows=[{"id": 1, "col": "A"}, {"id": 2, "col": "B"}], columns=["id", "col"])

    assert_row_count_equals(res, 2)
    with pytest.raises(AssertionError):
        assert_row_count_equals(res, 5)

    assert_row_count_at_least(res, 1)
    with pytest.raises(AssertionError):
        assert_row_count_at_least(res, 10)

    assert_scalar_equals(res, 1)
    with pytest.raises(AssertionError):
        assert_scalar_equals(res, 999)

    assert_column_values_equal(res, "col", ["A", "B"])
    with pytest.raises(AssertionError):
        assert_column_values_equal(res, "missing_col", ["A"])
    with pytest.raises(AssertionError):
        assert_column_values_equal(res, "col", ["A", "WRONG"])

    row = assert_row_exists(res, lambda r: r["col"] == "B")
    assert row["id"] == 2
    with pytest.raises(AssertionError):
        assert_row_exists(res, lambda r: r["col"] == "NONEXISTENT")
