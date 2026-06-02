#!/usr/bin/env python3
"""
Create a SQLite database with Beaver table schemas (schema-only).

Real row data lives in the Beaver MySQL dump on Google Drive. For the 48h challenge
we use schema-only SQLite so SQLGlot validation and simple queries still work locally.
"""

import json
import re
import sqlite3
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
DEV_TABLES = DATA_DIR / "dev_tables.json"
SQLITE_PATH = DATA_DIR / "beaver.db"
DEFAULT_DB = "dw"


def mysql_type_to_sqlite(mysql_type: str) -> str:
    """Rough mapping from Beaver MySQL column types to SQLite."""
    t = mysql_type.upper().split()[0]
    if "INT" in t:
        return "INTEGER"
    if any(x in t for x in ("DECIMAL", "FLOAT", "DOUBLE", "NUMERIC")):
        return "REAL"
    if "BLOB" in t:
        return "BLOB"
    return "TEXT"


def sanitize_identifier(name: str) -> str:
    return re.sub(r"[^\w]", "_", name)


def main(db_id: str = DEFAULT_DB) -> None:
    if not DEV_TABLES.exists():
        raise SystemExit(f"Missing {DEV_TABLES}. Run download_beaver_data.py first.")

    with open(DEV_TABLES, encoding="utf-8") as f:
        tables_raw = json.load(f)

    if SQLITE_PATH.exists():
        SQLITE_PATH.unlink()

    conn = sqlite3.connect(SQLITE_PATH)
    cursor = conn.cursor()
    created = 0

    for key, entry in tables_raw.items():
        if "#sep#" not in key:
            continue
        key_db, table_name = key.split("#sep#", 1)
        if key_db != db_id:
            continue

        cols = entry.get("column_names_original", [])
        types = entry.get("column_types", [])
        if not cols:
            continue

        col_defs = []
        for col, typ in zip(cols, types):
            safe_col = sanitize_identifier(col)
            sqlite_typ = mysql_type_to_sqlite(typ)
            col_defs.append(f'"{safe_col}" {sqlite_typ}')

        ddl = f'CREATE TABLE IF NOT EXISTS "{table_name}" ({", ".join(col_defs)});'
        try:
            cursor.execute(ddl)
            created += 1
        except sqlite3.Error as e:
            print(f"Skip {table_name}: {e}")

    conn.commit()
    conn.close()
    print(f"Created {created} tables for db_id={db_id} in {SQLITE_PATH}")


if __name__ == "__main__":
    main()
