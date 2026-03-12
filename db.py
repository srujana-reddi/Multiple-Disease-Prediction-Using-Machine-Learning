import json
import os
import sqlite3
from typing import Any, Dict, List, Optional

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DB_PATH = os.path.join(BASE_DIR, "predictions.db")


def get_connection() -> sqlite3.Connection:
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def column_exists(conn: sqlite3.Connection, table: str, column: str) -> bool:
    rows = conn.execute(f"PRAGMA table_info({table})").fetchall()
    return any(row["name"] == column for row in rows)


def init_db() -> None:
    conn = get_connection()
    cur = conn.cursor()

    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            username TEXT UNIQUE,
            patient_id TEXT NOT NULL UNIQUE,
            full_name TEXT NOT NULL,
            password_hash TEXT NOT NULL,
            created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
        )
        """
    )

    if not column_exists(conn, "users", "username"):
        cur.execute("ALTER TABLE users ADD COLUMN username TEXT")
        cur.execute("UPDATE users SET username = patient_id WHERE username IS NULL")
        cur.execute("CREATE UNIQUE INDEX IF NOT EXISTS idx_users_username ON users(username)")

    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS predictions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id INTEGER,
            patient_id TEXT,
            created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
            disease TEXT NOT NULL,
            input_json TEXT NOT NULL,
            predictions_json TEXT NOT NULL,
            ensemble_risk REAL NOT NULL,
            health_score REAL NOT NULL DEFAULT 0,
            risk_category TEXT NOT NULL DEFAULT 'Low',
            prevention_json TEXT NOT NULL DEFAULT '[]',
            FOREIGN KEY(user_id) REFERENCES users(id)
        )
        """
    )

    prediction_columns = {
        "user_id": "INTEGER",
        "patient_id": "TEXT",
        "health_score": "REAL NOT NULL DEFAULT 0",
        "risk_category": "TEXT NOT NULL DEFAULT 'Low'",
        "prevention_json": "TEXT NOT NULL DEFAULT '[]'",
    }
    for column, ddl in prediction_columns.items():
        if not column_exists(conn, "predictions", column):
            cur.execute(f"ALTER TABLE predictions ADD COLUMN {column} {ddl}")

    conn.commit()
    conn.close()


def create_user(username: str, patient_id: str, full_name: str, password_hash: str) -> bool:
    conn = get_connection()
    cur = conn.cursor()
    try:
        cur.execute(
            """
            INSERT INTO users (username, patient_id, full_name, password_hash)
            VALUES (?, ?, ?, ?)
            """,
            (username.strip(), patient_id.strip(), full_name.strip(), password_hash),
        )
        conn.commit()
        return True
    except sqlite3.IntegrityError:
        return False
    finally:
        conn.close()


def get_user_by_patient_id(patient_id: str) -> Optional[Dict[str, Any]]:
    conn = get_connection()
    row = conn.execute(
        """
        SELECT id, username, patient_id, full_name, password_hash, created_at
        FROM users
        WHERE patient_id = ?
        """,
        (patient_id.strip(),),
    ).fetchone()
    conn.close()
    return dict(row) if row else None


def get_user_by_username(username: str) -> Optional[Dict[str, Any]]:
    conn = get_connection()
    row = conn.execute(
        """
        SELECT id, username, patient_id, full_name, password_hash, created_at
        FROM users
        WHERE username = ?
        """,
        (username.strip(),),
    ).fetchone()
    conn.close()
    return dict(row) if row else None


def get_user_by_id(user_id: int) -> Optional[Dict[str, Any]]:
    conn = get_connection()
    row = conn.execute(
        """
        SELECT id, username, patient_id, full_name, password_hash, created_at
        FROM users
        WHERE id = ?
        """,
        (int(user_id),),
    ).fetchone()
    conn.close()
    return dict(row) if row else None


def save_prediction(
    user_id: int,
    patient_id: str,
    disease: str,
    input_data: Dict[str, Any],
    predictions: Dict[str, float],
    ensemble_risk: float,
    health_score: float,
    risk_category: str,
    prevention_tips: List[str],
) -> None:
    conn = get_connection()
    cur = conn.cursor()
    cur.execute(
        """
        INSERT INTO predictions (
            user_id,
            patient_id,
            disease,
            input_json,
            predictions_json,
            ensemble_risk,
            health_score,
            risk_category,
            prevention_json
        )
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            int(user_id),
            patient_id.strip(),
            disease,
            json.dumps(input_data),
            json.dumps(predictions),
            float(ensemble_risk),
            float(health_score),
            risk_category,
            json.dumps(prevention_tips),
        ),
    )
    conn.commit()
    conn.close()


def get_recent_predictions(user_id: int, limit: int = 20) -> List[Dict[str, Any]]:
    conn = get_connection()
    rows = conn.execute(
        """
        SELECT
            id,
            patient_id,
            created_at,
            disease,
            input_json,
            predictions_json,
            ensemble_risk,
            health_score,
            risk_category,
            prevention_json
        FROM predictions
        WHERE user_id = ?
        ORDER BY id DESC
        LIMIT ?
        """,
        (int(user_id), int(limit)),
    ).fetchall()
    conn.close()
    return [dict(row) for row in rows]
