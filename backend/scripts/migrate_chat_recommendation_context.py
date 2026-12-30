"""Migrate existing chat conversations to store recommendation context."""

from sqlalchemy import text
from sqlalchemy.engine import Connection

from app.core.database import engine


def upgrade(connection: Connection) -> None:
    """Add and backfill recommendation context without replacing chat data."""
    connection.execute(
        text(
            "ALTER TABLE chat_conversations "
            "ADD COLUMN IF NOT EXISTS recommendation_context JSONB"
        )
    )
    connection.execute(
        text(
            "UPDATE chat_conversations "
            "SET recommendation_context = '{}'::jsonb "
            "WHERE recommendation_context IS NULL"
        )
    )
    connection.execute(
        text(
            "ALTER TABLE chat_conversations "
            "ALTER COLUMN recommendation_context "
            "SET DEFAULT '{}'::jsonb"
        )
    )
    connection.execute(
        text(
            "ALTER TABLE chat_conversations "
            "ALTER COLUMN recommendation_context SET NOT NULL"
        )
    )


def main() -> None:
    """Apply the migration explicitly to the configured application database."""
    with engine.begin() as connection:
        upgrade(connection)
    print("Chat recommendation-context migration applied.")


if __name__ == "__main__":
    main()
