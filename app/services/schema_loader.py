"""Load Beaver table schemas and benchmark queries from local JSON files."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from app.config import get_settings
from app.logging_config import get_logger

logger = get_logger(__name__)


@dataclass
class TableSchema:
    """Single Beaver table with metadata for retrieval and LLM context."""

    key: str  # e.g. dw#sep#FCLT_BUILDING_ADDRESS
    db_id: str
    table_name: str
    columns: list[str]
    column_types: list[str]
    primary_key: list[str]
    foreign_keys: list[list[str]]

    def to_document(self) -> str:
        """Text blob embedded by Sentence Transformers for semantic search."""
        # Underscores → spaces helps match natural language ("building address" ↔ BUILDING_ADDRESS)
        col_text = ", ".join(
            f"{name.replace('_', ' ')} ({typ})"
            for name, typ in zip(self.columns, self.column_types)
        )
        table_words = self.table_name.replace("_", " ")
        pk = ", ".join(self.primary_key) if self.primary_key else "none"
        return (
            f"Database: {self.db_id}. Table: {table_words}. "
            f"Columns: {col_text}. Primary key: {pk}."
        )

    def to_ddl(self) -> str:
        """DDL snippet for the LLM prompt."""
        col_defs = []
        for name, typ in zip(self.columns, self.column_types):
            safe_name = name.replace(" ", "_")
            sqlite_typ = (typ.split()[0] if typ else "TEXT").upper()
            col_defs.append(f"{safe_name} {sqlite_typ}")
        return f"CREATE TABLE {self.table_name} ({', '.join(col_defs)});"


@dataclass
class BenchmarkQuery:
    question: str
    db_id: str
    gold_sql: str
    gold_tables: list[str]
    mapping: dict
    join_keys: list


def _parse_table_key(key: str) -> tuple[str, str]:
    """Split 'dw#sep#TABLE' into (db_id, table_name)."""
    if "#sep#" in key:
        db_id, table_name = key.split("#sep#", 1)
        return db_id, table_name
    return "unknown", key


class BeaverDataStore:
    """In-memory cache of Beaver schemas and dev queries."""

    def __init__(self) -> None:
        self.tables: list[TableSchema] = []
        self.queries: list[BenchmarkQuery] = []
        self._loaded = False

    def load(self, force: bool = False) -> None:
        if self._loaded and not force:
            return

        settings = get_settings()
        if not settings.dev_tables_path.exists():
            raise FileNotFoundError(
                f"Missing {settings.dev_tables_path}. Run: python scripts/download_beaver_data.py"
            )

        with open(settings.dev_tables_path, encoding="utf-8") as f:
            tables_raw = json.load(f)

        self.tables = []
        for key, entry in tables_raw.items():
            db_id, table_name = _parse_table_key(key)
            self.tables.append(
                TableSchema(
                    key=key,
                    db_id=db_id,
                    table_name=entry.get("table_name_original", table_name),
                    columns=entry.get("column_names_original", []),
                    column_types=entry.get("column_types", []),
                    primary_key=entry.get("primary_key", []),
                    foreign_keys=entry.get("foreign_key", []),
                )
            )

        self.queries = []
        if settings.dev_dw_path.exists():
            with open(settings.dev_dw_path, encoding="utf-8") as f:
                queries_raw = json.load(f)
            for item in queries_raw:
                self.queries.append(
                    BenchmarkQuery(
                        question=item["question"],
                        db_id=item.get("db_id", "dw"),
                        gold_sql=item.get("sql", ""),
                        gold_tables=item.get("gold_tables", []),
                        mapping=item.get("mapping", {}),
                        join_keys=item.get("join_keys", []),
                    )
                )

        self._loaded = True
        logger.info(
            "beaver_data_loaded",
            extra={"tables": len(self.tables), "queries": len(self.queries)},
        )

    def tables_for_db(self, db_id: str | None) -> list[TableSchema]:
        self.load()
        if not db_id:
            return self.tables
        return [t for t in self.tables if t.db_id == db_id]

    def queries_for_db(self, db_id: str | None) -> list[BenchmarkQuery]:
        self.load()
        if not db_id:
            return self.queries
        return [q for q in self.queries if q.db_id == db_id]


# Singleton used across the app lifespan
data_store = BeaverDataStore()
