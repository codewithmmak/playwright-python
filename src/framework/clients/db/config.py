import urllib.parse
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, SecretStr


class DatabaseConfig(BaseModel):
    """Database configuration supporting PostgreSQL, Oracle, DB2, Redshift, and SQLite."""

    model_config = ConfigDict(extra="ignore")

    engine_type: Literal["sqlite", "postgresql", "oracle", "db2", "redshift"] = Field(
        default="sqlite",
        description="Target database engine type",
    )
    host: str = Field(default="localhost", description="Database server host")
    port: int = Field(default=5432, description="Database server port")
    database: str = Field(default="test_db", description="Database name")
    username: str = Field(default="test_user", description="Database username")
    password: SecretStr = Field(default=SecretStr(""), description="Database password")
    custom_url: SecretStr | None = Field(
        default=None,
        description="Explicit full connection string (overrides separate parameters)",
    )
    pool_size: int = Field(default=5, ge=1, description="Connection pool size")
    max_overflow: int = Field(default=10, ge=0, description="Max overflow connections")
    pool_timeout_seconds: float = Field(default=30.0, gt=0.0, description="Pool timeout seconds")

    def get_connection_url(self) -> str:
        """Construct the appropriate dialect connection URL."""
        if self.custom_url and self.custom_url.get_secret_value():
            return self.custom_url.get_secret_value()

        pwd = self.password.get_secret_value()
        if pwd or self.username:
            encoded_user = urllib.parse.quote_plus(self.username) if self.username else ""
            encoded_pwd = urllib.parse.quote_plus(pwd) if pwd else ""
            user_auth = f"{encoded_user}:{encoded_pwd}@" if encoded_pwd or encoded_user else ""
        else:
            user_auth = ""

        if self.engine_type == "sqlite":
            if self.database in (":memory:", "memory"):
                return "sqlite:///:memory:"
            return f"sqlite:///{self.database}"
        elif self.engine_type == "postgresql":
            port = self.port or 5432
            return f"postgresql+psycopg2://{user_auth}{self.host}:{port}/{self.database}"
        elif self.engine_type == "oracle":
            port = self.port or 1521
            return f"oracle+oracledb://{user_auth}{self.host}:{port}/?service_name={self.database}"
        elif self.engine_type == "db2":
            port = self.port or 50000
            return f"ibm_db_sa://{user_auth}{self.host}:{port}/{self.database}"
        elif self.engine_type == "redshift":
            port = self.port or 5439
            return f"redshift+psycopg2://{user_auth}{self.host}:{port}/{self.database}"
        else:
            raise ValueError(f"Unsupported database engine type: {self.engine_type}")
