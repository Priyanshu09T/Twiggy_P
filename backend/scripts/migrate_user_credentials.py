"""Idempotent, reversible migration adding optional credentials to users."""

from sqlalchemy import text
from sqlalchemy.engine import Connection

from app.core.database import engine


def upgrade(connection: Connection) -> None:
    """Add nullable email and password_hash plus a unique lower(email) index."""
    connection.execute(
        text("ALTER TABLE users ADD COLUMN IF NOT EXISTS email VARCHAR(254)")
    )
    connection.execute(
        text("ALTER TABLE users ADD COLUMN IF NOT EXISTS password_hash VARCHAR(256)")
    )
    connection.execute(
        text(
            "CREATE UNIQUE INDEX IF NOT EXISTS uq_users_email_lower "
            "ON users (lower(email)) "
            "WHERE email IS NOT NULL"
        )
    )


def downgrade(connection: Connection) -> None:
    """Remove credential columns and index without touching legacy user records."""
    connection.execute(text("DROP INDEX IF EXISTS uq_users_email_lower"))
    connection.execute(text("ALTER TABLE users DROP COLUMN IF EXISTS password_hash"))
    connection.execute(text("ALTER TABLE users DROP COLUMN IF EXISTS email"))


def main() -> None:
    """Apply the upgrade migration explicitly to the configured database."""
    with engine.begin() as connection:
        upgrade(connection)
    print("User credentials migration applied.")


if __name__ == "__main__":
    main()
