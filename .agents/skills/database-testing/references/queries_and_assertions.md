# Database Query Helpers & State Assertions

## Query Execution

Execute raw SQL or parameterized queries with `DatabaseClient.execute()`:

```python
from framework.clients.db.client import DatabaseClient


def test_insert_and_query_record(db_client: DatabaseClient) -> None:
    # 1. Create table
    db_client.execute(
        """
        CREATE TABLE IF NOT EXISTS accounts (
            id TEXT PRIMARY KEY,
            balance REAL NOT NULL,
            status TEXT NOT NULL
        )
        """
    )

    # 2. Parameterized insertion
    db_client.execute(
        "INSERT INTO accounts (id, balance, status) VALUES (:id, :bal, :st)",
        params={"id": "ACC-001", "bal": 2500.50, "st": "ACTIVE"},
    )

    # 3. Query records
    result = db_client.query("SELECT * FROM accounts WHERE id = :id", params={"id": "ACC-001"})
    assert len(result) == 1
    assert result[0]["balance"] == 2500.50
```

---

## State & Data Assertions

Use built-in assertions from `framework.clients.db.assertions`:

```python
from framework.clients.db.assertions import (
    assert_column_value,
    assert_record_does_not_exist,
    assert_record_exists,
    assert_row_count,
)


def test_db_assertions(db_client: DatabaseClient) -> None:
    # Assert row count
    assert_row_count(db_client, table="accounts", expected_count=1)

    # Assert record exists with matching conditions
    assert_record_exists(db_client, table="accounts", conditions={"id": "ACC-001", "status": "ACTIVE"})

    # Assert specific column value
    assert_column_value(db_client, table="accounts", column="status", expected_value="ACTIVE", key_column="id", key_value="ACC-001")

    # Assert deleted record does not exist
    db_client.execute("DELETE FROM accounts WHERE id = :id", params={"id": "ACC-001"})
    assert_record_does_not_exist(db_client, table="accounts", conditions={"id": "ACC-001"})
```
