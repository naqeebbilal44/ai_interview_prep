"""SQLite store for attempt history and AI-generated questions."""

from __future__ import annotations

import json
import os
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional


def _db_path() -> Path:
    override = os.getenv("INTERVIEW_DB", "").strip()
    if override:
        path = Path(override).expanduser()
    else:
        path = Path(__file__).resolve().parent.parent / "data" / "attempts.db"
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def _connect() -> sqlite3.Connection:
    conn = sqlite3.connect(str(_db_path()))
    conn.row_factory = sqlite3.Row
    return conn


def init_db() -> None:
    with _connect() as conn:
        _create_attempts_table(conn)
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS generated_questions (
                id TEXT PRIMARY KEY,
                role TEXT NOT NULL,
                difficulty TEXT NOT NULL,
                payload TEXT NOT NULL,
                created_at TEXT NOT NULL
            )
            """
        )
        _migrate(conn)


def _create_attempts_table(conn: sqlite3.Connection) -> None:
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS attempts (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            created_at TEXT NOT NULL,
            question_id TEXT NOT NULL,
            title TEXT NOT NULL,
            role TEXT NOT NULL DEFAULT 'General',
            focus TEXT NOT NULL DEFAULT '',
            difficulty TEXT NOT NULL,
            answer TEXT NOT NULL,
            score REAL NOT NULL,
            verdict TEXT NOT NULL,
            feedback_json TEXT NOT NULL,
            provider TEXT NOT NULL
        )
        """
    )


def _migrate(conn: sqlite3.Connection) -> None:
    """Upgrade databases created by older versions of the app."""
    columns = {row["name"] for row in conn.execute("PRAGMA table_info(attempts)")}

    # v1 stored a generic category instead of a target role. Rebuild the table
    # so the old NOT NULL category column cannot break new inserts.
    if "category" in columns:
        conn.execute("ALTER TABLE attempts RENAME TO attempts_legacy")
        _create_attempts_table(conn)
        conn.execute(
            """
            INSERT INTO attempts
            (id, created_at, question_id, title, role, focus, difficulty, answer, score, verdict, feedback_json, provider)
            SELECT id, created_at, question_id, title, 'General', category, difficulty, answer, score, verdict, feedback_json, provider
            FROM attempts_legacy
            """
        )
        conn.execute("DROP TABLE attempts_legacy")
        return

    if "role" not in columns:
        conn.execute("ALTER TABLE attempts ADD COLUMN role TEXT NOT NULL DEFAULT 'General'")
    if "focus" not in columns:
        conn.execute("ALTER TABLE attempts ADD COLUMN focus TEXT NOT NULL DEFAULT ''")


def save_attempt(
    question: Dict[str, Any],
    answer: str,
    feedback: Dict[str, Any],
    provider: str,
) -> int:
    created = datetime.now(timezone.utc).isoformat(timespec="seconds")
    with _connect() as conn:
        cursor = conn.execute(
            """
            INSERT INTO attempts
            (created_at, question_id, title, role, focus, difficulty, answer, score, verdict, feedback_json, provider)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                created,
                question["id"],
                question["title"],
                question.get("role", "General") or "General",
                question.get("focus", ""),
                question["difficulty"],
                answer,
                float(feedback.get("overall_score", 0)),
                str(feedback.get("verdict", "")),
                json.dumps(feedback),
                provider,
            ),
        )
        return int(cursor.lastrowid)


def list_attempts(limit: int = 20) -> List[Dict[str, Any]]:
    with _connect() as conn:
        rows = conn.execute(
            """
            SELECT id, created_at, question_id, title, role, focus, difficulty, score, verdict
            FROM attempts ORDER BY id DESC LIMIT ?
            """,
            (max(1, min(100, limit)),),
        ).fetchall()
    return [dict(row) for row in rows]


def get_attempt(attempt_id: int) -> Optional[Dict[str, Any]]:
    with _connect() as conn:
        row = conn.execute("SELECT * FROM attempts WHERE id = ?", (attempt_id,)).fetchone()
    if not row:
        return None
    item = dict(row)
    try:
        item["feedback"] = json.loads(item.pop("feedback_json"))
    except ValueError:
        item["feedback"] = {}
    return item


def stats() -> Dict[str, Any]:
    with _connect() as conn:
        total_row = conn.execute("SELECT COUNT(*) AS n, AVG(score) AS avg FROM attempts").fetchone()
        by_role = conn.execute(
            """
            SELECT role, COUNT(*) AS attempts, AVG(score) AS avg
            FROM attempts GROUP BY role ORDER BY attempts DESC, role ASC
            """
        ).fetchall()
        recent = conn.execute(
            "SELECT score FROM attempts ORDER BY id DESC LIMIT 5"
        ).fetchall()

    total = int(total_row["n"] or 0)
    average = round(float(total_row["avg"]), 1) if total_row["avg"] is not None else None
    trend = [round(float(r["score"]), 1) for r in reversed(recent)]

    return {
        "total": total,
        "average": average,
        "trend": trend,
        "by_role": [
            {
                "role": row["role"],
                "attempts": int(row["attempts"]),
                "average": round(float(row["avg"]), 1),
            }
            for row in by_role
        ],
    }


def save_generated_questions(questions: List[Dict[str, Any]]) -> None:
    if not questions:
        return
    created = datetime.now(timezone.utc).isoformat(timespec="seconds")
    with _connect() as conn:
        for question in questions:
            conn.execute(
                """
                INSERT OR REPLACE INTO generated_questions (id, role, difficulty, payload, created_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (
                    question["id"],
                    question.get("role", "General"),
                    question.get("difficulty", "medium"),
                    json.dumps(question),
                    created,
                ),
            )
        # Keep each role's pool bounded so the local DB does not grow forever.
        conn.execute(
            """
            DELETE FROM generated_questions
            WHERE id NOT IN (
                SELECT id FROM generated_questions ORDER BY created_at DESC LIMIT 400
            )
            """
        )


def generated_questions(role: str, difficulty: Optional[str] = None) -> List[Dict[str, Any]]:
    query = "SELECT payload FROM generated_questions WHERE LOWER(role) = LOWER(?)"
    params: List[Any] = [role]
    if difficulty in {"easy", "medium", "hard"}:
        query += " AND difficulty = ?"
        params.append(difficulty)
    query += " ORDER BY created_at DESC"

    with _connect() as conn:
        rows = conn.execute(query, params).fetchall()
    items = []
    for row in rows:
        try:
            items.append(json.loads(row["payload"]))
        except ValueError:
            continue
    return items


def get_generated_question(question_id: str) -> Optional[Dict[str, Any]]:
    with _connect() as conn:
        row = conn.execute(
            "SELECT payload FROM generated_questions WHERE id = ?", (question_id,)
        ).fetchone()
    if not row:
        return None
    try:
        return json.loads(row["payload"])
    except ValueError:
        return None


def clear_history() -> None:
    with _connect() as conn:
        conn.execute("DELETE FROM attempts")
        conn.execute("DELETE FROM sqlite_sequence WHERE name = 'attempts'")
