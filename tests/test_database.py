"""Database tests verifying multi-engine client, parameterized queries, and transactions."""

from collections.abc import Generator

import pytest
from pydantic import BaseModel

from framework.clients.db.assertions import (
    assert_column_values_equal,
    assert_db_models,
    assert_row_count_equals,
    assert_row_exists,
    assert_scalar_equals,
)
from framework.clients.db.client import DatabaseClient
from framework.core.exceptions import DatabaseError


class UserRecord(BaseModel):
    """Schema representing a database user row."""

    id: int
    username: str
    email: str
    role: str


@pytest.fixture
def populated_db(db_client: DatabaseClient) -> Generator[DatabaseClient, None, None]:
    """Fixture creating and seeding a temporary users table with clean teardown."""
    db_client.execute("DROP TABLE IF EXISTS users")
    db_client.execute(
        """
        CREATE TABLE users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            username TEXT NOT NULL UNIQUE,
            email TEXT NOT NULL,
            role TEXT NOT NULL DEFAULT 'user'
        )
        """
    )
    db_client.execute(
        """
        INSERT INTO users (username, email, role) VALUES
        ('alice', 'alice@example.com', 'admin'),
        ('bob', 'bob@example.com', 'user'),
        ('charlie', 'charlie@example.com', 'user')
        """
    )
    yield db_client
    db_client.execute("DROP TABLE IF EXISTS users")


@pytest.mark.db
@pytest.mark.smoke
@pytest.mark.critical
def test_parameterized_query_and_model_mapping(populated_db: DatabaseClient) -> None:
    """Verify executing parameterized SELECT and validating rows against Pydantic models."""
    result = populated_db.execute(
        "SELECT id, username, email, role FROM users WHERE role = :role ORDER BY id ASC",
        params={"role": "user"},
    )

    # 1. Row count assertion
    assert_row_count_equals(result, expected_count=2)

    # 2. Column values assertion
    assert_column_values_equal(result, "username", ["bob", "charlie"])

    # 3. Model mapping assertion
    users: list[UserRecord] = assert_db_models(result, UserRecord)
    assert len(users) == 2
    assert users[0].username == "bob"
    assert users[1].username == "charlie"


@pytest.mark.db
@pytest.mark.smoke
def test_fetch_scalar_and_row_exists(populated_db: DatabaseClient) -> None:
    """Verify scalar aggregation and row predicate matching."""
    count_result = populated_db.execute("SELECT COUNT(*) AS total FROM users")
    assert_scalar_equals(count_result, 3)

    # Row existence check
    all_users = populated_db.execute("SELECT * FROM users")
    admin_row = assert_row_exists(all_users, {"username": "alice", "role": "admin"})
    assert admin_row["email"] == "alice@example.com"


@pytest.mark.db
@pytest.mark.regression
def test_atomic_transaction_rollback_on_error(populated_db: DatabaseClient) -> None:
    """Verify that exceptions inside transaction block cause full atomic rollback."""
    initial_count = populated_db.fetch_scalar("SELECT COUNT(*) FROM users")

    with pytest.raises(DatabaseError):
        with populated_db.transaction() as conn:
            # First valid insert
            populated_db.execute(
                "INSERT INTO users (username, email, role) "
                "VALUES ('dave', 'dave@example.com', 'user')",
                connection=conn,
            )
            # Second insert deliberately violates UNIQUE constraint on username ('alice')
            populated_db.execute(
                "INSERT INTO users (username, email, role) "
                "VALUES ('alice', 'duplicate@example.com', 'user')",
                connection=conn,
            )

    # Count must remain unchanged after rollback
    final_count = populated_db.fetch_scalar("SELECT COUNT(*) FROM users")
    assert final_count == initial_count
    assert populated_db.fetch_one("SELECT * FROM users WHERE username = 'dave'") is None


@pytest.mark.db
@pytest.mark.regression
def test_syntax_error_handling(populated_db: DatabaseClient) -> None:
    """Verify that invalid SQL syntax is cleanly wrapped in DatabaseError."""
    with pytest.raises(DatabaseError, match="SQL Execution Error"):
        populated_db.execute("SELECT * FROM non_existent_table_12345")
