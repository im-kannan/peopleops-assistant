import sqlite3
from collections.abc import Generator
from contextlib import contextmanager


@contextmanager
def get_connection(db_path: str) -> Generator[sqlite3.Connection, None, None]:

    conn = sqlite3.connect(
        db_path,
        timeout=10
    )

    # Return rows with column names
    conn.row_factory = sqlite3.Row

    try:
        yield conn

        # Commit if operation succeeds
        conn.commit()

    except Exception:
        # Rollback if operation fails
        conn.rollback()
        raise

    finally:
        # Always close the connection
        conn.close()