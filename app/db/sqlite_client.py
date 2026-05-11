import aiosqlite
import logging

logger = logging.getLogger(__name__)
DB_PATH = "interaction_logs.db"


async def init_db() -> None:
    async with aiosqlite.connect(DB_PATH) as db:
        await db.execute("""
            CREATE TABLE IF NOT EXISTS interaction_logs (
                id                          TEXT PRIMARY KEY,
                session_id                  TEXT NOT NULL,
                user_id                     TEXT NOT NULL,
                turn_number                 INTEGER NOT NULL,
                timestamp                   TEXT NOT NULL,

                user_message_length         INTEGER,
                user_message_question_count INTEGER,
                user_corrected_agent        INTEGER,
                user_used_filler            INTEGER,
                topic_similarity            REAL,

                strategy_used               TEXT,
                agent_response              TEXT,
                time_to_next_message_ms     INTEGER
            )
        """)
        await db.commit()
    logger.info("SQLite interaction log DB ready")


async def insert_log(record: dict) -> None:
    async with aiosqlite.connect(DB_PATH) as db:
        await db.execute("""
            INSERT INTO interaction_logs (
                id, session_id, user_id, turn_number, timestamp,
                user_message_length, user_message_question_count,
                user_corrected_agent, user_used_filler, topic_similarity,
                strategy_used, agent_response
            ) VALUES (
                :id, :session_id, :user_id, :turn_number, :timestamp,
                :user_message_length, :user_message_question_count,
                :user_corrected_agent, :user_used_filler, :topic_similarity,
                :strategy_used, :agent_response
            )
        """, record)
        await db.commit()


async def update_outcome(log_id: str, time_to_next_ms: int) -> None:
    async with aiosqlite.connect(DB_PATH) as db:
        await db.execute(
            "UPDATE interaction_logs SET time_to_next_message_ms = ? WHERE id = ?",
            (time_to_next_ms, log_id),
        )
        await db.commit()


async def get_last_log(session_id: str) -> dict | None:
    async with aiosqlite.connect(DB_PATH) as db:
        db.row_factory = aiosqlite.Row
        async with db.execute("""
            SELECT * FROM interaction_logs
            WHERE session_id = ?
            ORDER BY turn_number DESC
            LIMIT 1
        """, (session_id,)) as cursor:
            row = await cursor.fetchone()
            return dict(row) if row else None


async def get_recent_user_logs(user_id: str, limit: int = 20) -> list[dict]:
    async with aiosqlite.connect(DB_PATH) as db:
        db.row_factory = aiosqlite.Row
        async with db.execute("""
            SELECT * FROM interaction_logs
            WHERE user_id = ?
            ORDER BY timestamp DESC
            LIMIT ?
        """, (user_id, limit)) as cursor:
            rows = await cursor.fetchall()
            return [dict(r) for r in rows]


async def get_session_logs(session_id: str) -> list[dict]:
    async with aiosqlite.connect(DB_PATH) as db:
        db.row_factory = aiosqlite.Row
        async with db.execute("""
            SELECT * FROM interaction_logs
            WHERE session_id = ?
            ORDER BY turn_number ASC
        """, (session_id,)) as cursor:
            rows = await cursor.fetchall()
            return [dict(r) for r in rows]
