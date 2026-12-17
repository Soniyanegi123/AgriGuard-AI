"""SQLite database management for AgriGuard AI."""

from __future__ import annotations

import sqlite3
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

DEFAULT_DB_PATH = Path(__file__).resolve().parent / "agriguard.db"
SCHEMA_PATH = Path(__file__).resolve().parent / "schema.sql"


class DatabaseError(RuntimeError):
    """Raised when a database operation fails."""


def get_connection(db_path: Path | str = DEFAULT_DB_PATH) -> sqlite3.Connection:
    """Create and return a SQLite connection with row factory enabled."""
    try:
        path = Path(db_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(path), check_same_thread=False)
        conn.row_factory = sqlite3.Row
        return conn
    except sqlite3.Error as exc:
        raise DatabaseError(f"Failed to connect to database at {db_path}: {exc}") from exc


def init_db(db_path: Path | str = DEFAULT_DB_PATH) -> None:
    """Initialize the database schema from schema.sql."""
    conn: Optional[sqlite3.Connection] = None
    try:
        conn = get_connection(db_path)
        schema_sql = SCHEMA_PATH.read_text(encoding="utf-8")
        conn.executescript(schema_sql)
        conn.commit()
    except (OSError, sqlite3.Error) as exc:
        raise DatabaseError(f"Failed to initialize database: {exc}") from exc
    finally:
        if conn:
            conn.close()


def save_prediction(
    image_filename: str,
    plant_name: str,
    predicted_disease: str,
    confidence: float,
    health_status: str,
    is_uncertain: bool = False,
    raw_class_name: Optional[str] = None,
    created_at: Optional[str] = None,
    db_path: Path | str = DEFAULT_DB_PATH,
) -> int:
    """Insert a new prediction record and return its primary key ID."""
    init_db(db_path)
    timestamp = created_at or datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    clamped_confidence = round(max(0.0, min(100.0, float(confidence))), 2)

    conn: Optional[sqlite3.Connection] = None
    try:
        conn = get_connection(db_path)
        cursor = conn.execute(
            """
            INSERT INTO predictions (
                image_filename,
                plant_name,
                predicted_disease,
                confidence,
                health_status,
                is_uncertain,
                raw_class_name,
                created_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                image_filename,
                plant_name,
                predicted_disease,
                clamped_confidence,
                health_status,
                int(bool(is_uncertain)),
                raw_class_name,
                timestamp,
            ),
        )
        conn.commit()
        return int(cursor.lastrowid)
    except sqlite3.Error as exc:
        raise DatabaseError(f"Failed to save prediction record: {exc}") from exc
    finally:
        if conn:
            conn.close()


def get_predictions(
    search: Optional[str] = None,
    health_filter: Optional[str] = None,
    limit: Optional[int] = None,
    db_path: Path | str = DEFAULT_DB_PATH,
) -> list[dict[str, Any]]:
    """Retrieve stored predictions ordered from newest to oldest."""
    init_db(db_path)
    query = """
        SELECT
            id,
            image_filename,
            plant_name,
            predicted_disease,
            confidence,
            health_status,
            is_uncertain,
            raw_class_name,
            created_at
        FROM predictions
        WHERE 1=1
    """
    params: list[Any] = []

    if search and search.strip():
        like_term = f"%{search.strip()}%"
        query += " AND (plant_name LIKE ? OR predicted_disease LIKE ? OR image_filename LIKE ?)"
        params.extend([like_term, like_term, like_term])

    if health_filter and health_filter != "All":
        query += " AND health_status = ?"
        params.append(health_filter)

    query += " ORDER BY id DESC"

    if limit is not None and limit > 0:
        query += " LIMIT ?"
        params.append(int(limit))

    conn: Optional[sqlite3.Connection] = None
    try:
        conn = get_connection(db_path)
        rows = conn.execute(query, params).fetchall()
        return [dict(row) for row in rows]
    except sqlite3.Error as exc:
        raise DatabaseError(f"Failed to fetch predictions: {exc}") from exc
    finally:
        if conn:
            conn.close()


def delete_prediction(record_id: int, db_path: Path | str = DEFAULT_DB_PATH) -> bool:
    """Delete a single prediction record by ID. Returns True if a row was deleted."""
    init_db(db_path)
    conn: Optional[sqlite3.Connection] = None
    try:
        conn = get_connection(db_path)
        cursor = conn.execute("DELETE FROM predictions WHERE id = ?", (int(record_id),))
        conn.commit()
        return cursor.rowcount > 0
    except sqlite3.Error as exc:
        raise DatabaseError(f"Failed to delete prediction {record_id}: {exc}") from exc
    finally:
        if conn:
            conn.close()


def clear_predictions(db_path: Path | str = DEFAULT_DB_PATH) -> int:
    """Delete all prediction records and return the number of rows removed."""
    init_db(db_path)
    conn: Optional[sqlite3.Connection] = None
    try:
        conn = get_connection(db_path)
        cursor = conn.execute("DELETE FROM predictions")
        conn.commit()
        return int(cursor.rowcount)
    except sqlite3.Error as exc:
        raise DatabaseError(f"Failed to clear prediction history: {exc}") from exc
    finally:
        if conn:
            conn.close()


def get_summary_stats(db_path: Path | str = DEFAULT_DB_PATH) -> dict[str, Any]:
    """Compute aggregate dashboard statistics directly from SQLite."""
    init_db(db_path)
    conn: Optional[sqlite3.Connection] = None
    try:
        conn = get_connection(db_path)
        row = conn.execute(
            """
            SELECT
                COUNT(*) AS total_predictions,
                SUM(CASE WHEN health_status = 'Healthy' THEN 1 ELSE 0 END) AS healthy_count,
                SUM(CASE WHEN health_status = 'Disease Detected' THEN 1 ELSE 0 END) AS disease_count,
                SUM(CASE WHEN health_status = 'Uncertain' THEN 1 ELSE 0 END) AS uncertain_count,
                AVG(confidence) AS avg_confidence
            FROM predictions
            """
        ).fetchone()
        return {
            "total_predictions": int(row["total_predictions"] or 0),
            "healthy_count": int(row["healthy_count"] or 0),
            "disease_count": int(row["disease_count"] or 0),
            "uncertain_count": int(row["uncertain_count"] or 0),
            "avg_confidence": round(float(row["avg_confidence"] or 0.0), 2),
        }
    except sqlite3.Error as exc:
        raise DatabaseError(f"Failed to compute summary statistics: {exc}") from exc
    finally:
        if conn:
            conn.close()
