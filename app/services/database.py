"""SQLite execution layer for validated SQL."""

from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Any

from app.config import get_settings
from app.logging_config import get_logger

logger = get_logger(__name__)


def get_connection() -> sqlite3.Connection:
    settings = get_settings()
    if not settings.sqlite_path.exists():
        raise FileNotFoundError(
            f"SQLite database not found at {settings.sqlite_path}. "
            "Run: python scripts/init_sqlite_db.py"
        )
    conn = sqlite3.connect(settings.sqlite_path)
    conn.row_factory = sqlite3.Row
    return conn


def execute_sql(sql: str, max_rows: int = 100) -> tuple[list[dict[str, Any]], int | None, str | None]:
    """
    Execute SQL on SQLite. Returns (rows, row_count, error).

    Note: Beaver gold SQL is MySQL-flavored; simple queries work on SQLite.
    Complex MySQL-specific functions may fail — we log and return the error.
    """
    try:
        with get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute(sql)
            if cursor.description is None:
                return [], 0, None
            rows = cursor.fetchmany(max_rows)
            result = [dict(row) for row in rows]
            return result, len(result), None
    except sqlite3.Error as e:
        err = str(e)
        logger.warning("sql_execution_failed", extra={"error": err})
        return [], None, err
    except Exception as e:
        err = str(e)
        logger.error("sql_execution_error", extra={"error": err})
        return [], None, err


def normalize_sql_for_compare(sql: str) -> str:
    """Lowercase, collapse whitespace for benchmark exact-match."""
    import re

    s = sql.lower().strip().rstrip(";")
    s = re.sub(r"\s+", " ", s)
    return s
