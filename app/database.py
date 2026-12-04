
import sqlite3
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DB_PATH = BASE_DIR / "conversations.db"


def get_connection():
    connection = sqlite3.connect(
        str(DB_PATH),
        timeout=30
    )

    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA foreign_keys = ON")

    return connection


def init_db():
    with get_connection() as connection:

        connection.execute("""
            CREATE TABLE IF NOT EXISTS conversations (
                id TEXT PRIMARY KEY,
                created_at DATETIME DEFAULT CURRENT_TIMESTAMP
            )
        """)

        connection.execute("""
            CREATE TABLE IF NOT EXISTS messages (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                conversation_id TEXT NOT NULL,
                role TEXT NOT NULL,
                content TEXT NOT NULL,
                created_at DATETIME DEFAULT CURRENT_TIMESTAMP,

                FOREIGN KEY (conversation_id)
                REFERENCES conversations(id)
                ON DELETE CASCADE
            )
        """)

        connection.execute("""
            CREATE INDEX IF NOT EXISTS
            idx_messages_conversation
            ON messages(conversation_id, id)
        """)


def create_conversation(conversation_id):
    with get_connection() as connection:
        connection.execute(
            "INSERT OR IGNORE INTO conversations (id) VALUES (?)",
            (conversation_id,)
        )


def add_message(conversation_id, role, content):
    with get_connection() as connection:
        connection.execute(
            """
            INSERT INTO messages
            (conversation_id, role, content)
            VALUES (?, ?, ?)
            """,
            (conversation_id, role, content)
        )


def get_history(conversation_id, limit=10):
    with get_connection() as connection:
        rows = connection.execute(
            """
            SELECT role, content
            FROM messages
            WHERE conversation_id = ?
            ORDER BY id DESC
            LIMIT ?
            """,
            (conversation_id, limit)
        ).fetchall()

    # Return messages in chronological order
    return [
        {
            "role": row["role"],
            "content": row["content"]
        }
        for row in reversed(rows)
    ]


def clear_history(conversation_id):
    with get_connection() as connection:
        connection.execute(
            "DELETE FROM conversations WHERE id = ?",
            (conversation_id,)
        )


def get_conversation(conversation_id):
    with get_connection() as connection:

        conversation = connection.execute(
            """
            SELECT id, created_at
            FROM conversations
            WHERE id = ?
            """,
            (conversation_id,)
        ).fetchone()

        if conversation is None:
            return None

        messages = connection.execute(
            """
            SELECT role, content, created_at
            FROM messages
            WHERE conversation_id = ?
            ORDER BY id ASC
            """,
            (conversation_id,)
        ).fetchall()

    return {
        "conversation_id": conversation["id"],
        "created_at": conversation["created_at"],
        "messages": [
            {
                "role": message["role"],
                "content": message["content"],
                "created_at": message["created_at"]
            }
            for message in messages
        ]
    }


def get_all_conversations():
    with get_connection() as connection:

        rows = connection.execute(
            """
            SELECT
                c.id,
                c.created_at,
                COUNT(m.id) AS total_messages
            FROM conversations c
            LEFT JOIN messages m
                ON c.id = m.conversation_id
            GROUP BY c.id, c.created_at
            ORDER BY c.created_at DESC
            """
        ).fetchall()

    return [
        {
            "conversation_id": row["id"],
            "created_at": row["created_at"],
            "total_messages": row["total_messages"]
        }
        for row in rows
    ]
