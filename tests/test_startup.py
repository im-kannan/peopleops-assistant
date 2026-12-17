from loguru import logger

from app.services.startup import ensure_chat_sessions_table


def test_chat_sessions_table_creation_is_logged_and_idempotent(tmp_path):
    log_messages = []
    sink_id = logger.add(
        lambda message: log_messages.append(str(message)),
        level="INFO",
    )
    try:
        db_path = str(tmp_path / "service.db")
        ensure_chat_sessions_table(db_path)
        ensure_chat_sessions_table(db_path)
    finally:
        logger.remove(sink_id)

    assert any("Created SQLite table 'chat_sessions'." in item for item in log_messages)
    assert any(
        "SQLite table 'chat_sessions' already exists." in item
        for item in log_messages
    )
