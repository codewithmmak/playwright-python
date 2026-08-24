# Database Fixture Architecture & Test Isolation

## In-Memory Offline Isolation

The `db_client` fixture configured in `tests/conftest.py` automatically initializes an in-memory SQLite database (`sqlite:///:memory:`) when `DATABASE_URL` is empty, allowing tests to run completely offline without external database servers:

```python
@pytest.fixture
def db_client(settings: Settings) -> Generator[DatabaseClient, None, None]:
    explicit_url = settings.db.url.get_secret_value()
    db_config = DatabaseConfig(
        engine_type=settings.db.engine_type if not explicit_url else "sqlite",
        database=settings.db.database if not explicit_url else ":memory:",
        custom_url=settings.db.url if explicit_url else None,
    )
    client = DatabaseClient(db_config)
    yield client
    client.close()
```

---

## Transaction Rollback Pattern

For persistent databases (e.g. Postgres in staging/CI), wrap tests in a transaction that always rolls back upon test completion:

```python
from collections.abc import Generator
import pytest
from sqlalchemy.orm import Session


@pytest.fixture
def db_session(db_client: DatabaseClient) -> Generator[Session, None, None]:
    connection = db_client.engine.connect()
    transaction = connection.begin()
    session = Session(bind=connection)

    yield session

    session.close()
    transaction.rollback()
    connection.close()
```
