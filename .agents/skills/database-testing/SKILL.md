---
name: database-testing
description: >-
  Provides patterns, guidelines, and runbooks for writing robust database validation tests
  in Python using SQLAlchemy, DatabaseClient, connection pooling, transaction rollback fixtures,
  and state assertions across SQLite, PostgreSQL, and MySQL dialects.
---

# Database Testing Automation Skill

This skill provides patterns and procedures for testing database state, transaction consistency, and data integrity using SQLAlchemy and `DatabaseClient`.

## Core Capabilities & Architecture

- **`DatabaseClient`** (`src/framework/clients/db/client.py`): SQLAlchemy-backed client supporting multiple dialects (SQLite, PostgreSQL, MySQL) with connection pooling and query execution timers.
- **Transaction Rollback Fixtures**: Automatic test isolation ensuring database mutations are rolled back cleanly after each test.
- **Schema & State Assertions** (`src/framework/clients/db/assertions.py`): Row count assertions, column equality, and existence checks.
- **Offline In-Memory Fallback**: Seamless fallback to in-memory SQLite (`:memory:`) when no remote database connection is configured.

---

## Quick Reference & Subdocs

1. **Database Fixture Architecture & Isolation**: [references/db_fixtures.md](./references/db_fixtures.md)
   - Function-scoped `db_client`, in-memory fallback, and transaction rollback mechanics.
2. **Query Helpers & Data Assertions**: [references/queries_and_assertions.md](./references/queries_and_assertions.md)
   - Executing parameterized queries, counting rows, and validating table states.

---

## Standard Database Test Pattern

```python
import pytest
from framework.clients.db.assertions import assert_row_count, assert_record_exists
from framework.clients.db.client import DatabaseClient


@pytest.mark.db
@pytest.mark.regression
def test_order_placement_db_state(db_client: DatabaseClient) -> None:
    # 1. Verify initial state
    assert_row_count(db_client, table="orders", expected_count=0)

    # 2. Insert test record via client
    db_client.execute(
        "INSERT INTO orders (id, user_id, total_amount, status) VALUES (:id, :user_id, :total, :status)",
        params={"id": "ORD-101", "user_id": 42, "total": 149.99, "status": "PENDING"},
    )

    # 3. Assert record presence and field values
    assert_record_exists(db_client, table="orders", conditions={"id": "ORD-101", "status": "PENDING"})
```
