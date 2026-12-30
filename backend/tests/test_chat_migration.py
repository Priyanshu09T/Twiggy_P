"""Regression coverage for upgrading an older chat-conversation schema."""

import json
import uuid
from datetime import datetime, timezone

from sqlalchemy import create_engine, text
from sqlalchemy.orm import Session, sessionmaker
from sqlalchemy.pool import NullPool

from app.models import ChatConversation
from scripts.migrate_chat_recommendation_context import upgrade


def test_recommendation_context_migration_preserves_and_stores_conversations(
    test_session_factory: sessionmaker[Session],
) -> None:
    """Upgrade a legacy table, preserving rows and supporting future writes."""
    with test_session_factory() as factory_session:
        engine = factory_session.get_bind()

    user_id = str(uuid.uuid4())
    old_conversation_id = str(uuid.uuid4())
    new_conversation_id = str(uuid.uuid4())
    old_history = [[{"role": "user", "text": "A saved earlier turn"}]]
    old_pending_preview = {"status": "pending"}
    old_timestamp = datetime(2026, 1, 2, tzinfo=timezone.utc)
    recommendation_context = {
        "city": "Bengaluru",
        "budget": {"amount": 500, "inclusive": True},
        "restaurant_ids": ["R001"],
    }

    migration_engine = create_engine(engine.url, poolclass=NullPool)
    try:
        with migration_engine.connect() as connection:
            try:
                connection.execute(
                    text("CREATE TEMP TABLE users (id VARCHAR(36) PRIMARY KEY)")
                )
                connection.execute(
                    text(
                        """
                        CREATE TEMP TABLE chat_conversations (
                            id VARCHAR(36) PRIMARY KEY,
                            user_id VARCHAR(36) NOT NULL
                                REFERENCES users(id) ON DELETE CASCADE,
                            history JSONB NOT NULL,
                            pending_preview JSONB,
                            version INTEGER NOT NULL,
                            created_at TIMESTAMP WITH TIME ZONE NOT NULL,
                            updated_at TIMESTAMP WITH TIME ZONE NOT NULL
                        )
                        """
                    )
                )
                connection.execute(text("SET search_path TO pg_temp"))
                connection.execute(
                    text("INSERT INTO users (id) VALUES (:user_id)"),
                    {"user_id": user_id},
                )
                connection.execute(
                    text(
                        """
                        INSERT INTO chat_conversations
                            (id, user_id, history, pending_preview, version,
                             created_at, updated_at)
                        VALUES
                            (:id, :user_id, CAST(:history AS JSONB),
                             CAST(:pending_preview AS JSONB), 3, :created_at, :updated_at)
                        """
                    ),
                    {
                        "id": old_conversation_id,
                        "user_id": user_id,
                        "history": json.dumps(old_history),
                        "pending_preview": json.dumps(old_pending_preview),
                        "created_at": old_timestamp,
                        "updated_at": old_timestamp,
                    },
                )
                connection.commit()

                with connection.begin():
                    upgrade(connection)
                    upgrade(connection)

                column = connection.execute(
                    text(
                        """
                        SELECT data_type, is_nullable, column_default
                        FROM information_schema.columns
                        WHERE table_schema = current_schema()
                          AND table_name = 'chat_conversations'
                          AND column_name = 'recommendation_context'
                        """
                    )
                ).mappings().one()
                assert column["data_type"] == "jsonb"
                assert column["is_nullable"] == "NO"
                assert column["column_default"] == "'{}'::jsonb"

                old_row = connection.execute(
                    text(
                        """
                        SELECT user_id, history, pending_preview, version, created_at,
                               updated_at, recommendation_context
                        FROM chat_conversations
                        WHERE id = :id
                        """
                    ),
                    {"id": old_conversation_id},
                ).mappings().one()
                assert old_row["user_id"] == user_id
                assert old_row["history"] == old_history
                assert old_row["pending_preview"] == old_pending_preview
                assert old_row["version"] == 3
                assert old_row["created_at"] == old_timestamp
                assert old_row["updated_at"] == old_timestamp
                assert old_row["recommendation_context"] == {}
                connection.commit()

                with connection.begin():
                    with Session(
                        bind=connection, join_transaction_mode="create_savepoint"
                    ) as session:
                        session.add(
                            ChatConversation(
                                id=new_conversation_id,
                                user_id=user_id,
                                history=[],
                                recommendation_context=recommendation_context,
                            )
                        )
                        session.commit()

                with connection.begin():
                    with Session(
                        bind=connection, join_transaction_mode="create_savepoint"
                    ) as session:
                        saved = session.get(ChatConversation, new_conversation_id)
                        assert saved is not None
                        assert saved.recommendation_context == recommendation_context
                        assert saved.history == []

                    rows = connection.execute(
                        text(
                            """
                            SELECT count(*)
                            FROM chat_conversations
                            WHERE id IN (:old_id, :new_id)
                            """
                        ),
                        {
                            "old_id": old_conversation_id,
                            "new_id": new_conversation_id,
                        },
                    ).scalar_one()
                    assert rows == 2
            finally:
                if connection.in_transaction():
                    connection.rollback()
    finally:
        migration_engine.dispose()
