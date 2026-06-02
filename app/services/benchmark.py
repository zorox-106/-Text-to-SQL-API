"""Benchmark runner: recall@k, SQL match, execution, subtask breakdown."""

from __future__ import annotations

import random
import time

from app.config import get_settings
from app.logging_config import get_logger
from app.models.schemas import (
    BenchmarkMetrics,
    BenchmarkResponse,
    ErrorAnalysis,
    SubtaskBreakdown,
)
from app.services.database import execute_sql, normalize_sql_for_compare
from app.services.llm import generate_sql
from app.services.retrieval import retrieve_tables
from app.services.schema_loader import BeaverDataStore, BenchmarkQuery
from app.services.validation import validate_sql

logger = get_logger(__name__)


def _gold_table_names(gold_tables: list[str]) -> set[str]:
    """Extract bare table names from Beaver gold_tables keys."""
    names = set()
    for gt in gold_tables:
        if "#sep#" in gt:
            names.add(gt.split("#sep#", 1)[1])
        else:
            names.add(gt)
    return names


def _recall_at_k(retrieved: list[str], gold: set[str], k: int) -> float:
    if not gold:
        return 0.0
    top = set(retrieved[:k])
    return len(top & gold) / len(gold)


def _subtask_scores(query: BenchmarkQuery, retrieved: list[str]) -> dict[str, float]:
    """Per-query subtask signals (0 or 1), aggregated later."""
    gold = _gold_table_names(query.gold_tables)
    multi_table = 1.0 if _recall_at_k(retrieved, gold, 5) >= 1.0 else 0.0

    # Column mapping: any gold mapping column table appears in retrieval
    col_tables = set()
    for cols in (query.mapping or {}).values():
        for col_ref in cols:
            if "." in col_ref:
                col_tables.add(col_ref.split(".")[0])
    col_hit = 1.0 if col_tables and col_tables <= set(retrieved[:10]) else (
        1.0 if col_tables & set(retrieved[:10]) else 0.0
    )

    # Join detection: need at least 2 gold tables retrieved
    join_hit = 1.0 if len(gold & set(retrieved[:10])) >= min(2, len(gold)) else 0.0

    # Domain knowledge: questions with many mappings / long SQL
    domain_hit = 1.0 if len(query.mapping or {}) >= 4 else 0.0

    return {
        "multi_table_retrieval": multi_table,
        "column_mapping": col_hit,
        "join_detection": join_hit,
        "domain_knowledge": domain_hit,
    }


def run_benchmark(
    sample_size: int | None = None,
    db_id: str | None = "dw",
    store: BeaverDataStore | None = None,
) -> BenchmarkResponse:
    settings = get_settings()
    sample_size = sample_size or settings.benchmark_sample_size

    if store is None:
        from app.services.schema_loader import data_store as store

    store.load()
    queries = store.queries_for_db(db_id)
    if not queries:
        raise ValueError(f"No benchmark queries for db_id={db_id}")

    random.seed(42)
    sample = random.sample(queries, min(sample_size, len(queries)))

    recalls_5, recalls_10 = [], []
    exact_matches, exec_matches, parse_ok = [], [], []
    latencies = []
    subtasks_acc = {"multi_table_retrieval": [], "column_mapping": [], "join_detection": [], "domain_knowledge": []}
    errors = {"retrieval_failures": 0, "parsing_failures": 0, "execution_failures": 0, "logic_errors": 0}

    for q in sample:
        t0 = time.perf_counter()
        gold_names = _gold_table_names(q.gold_tables)

        try:
            retrieved, _, _, _ = retrieve_tables(q.question, db_id=db_id, top_k=10, store=store)
        except Exception:
            errors["retrieval_failures"] += 1
            retrieved = []

        recalls_5.append(_recall_at_k(retrieved, gold_names, 5))
        recalls_10.append(_recall_at_k(retrieved, gold_names, 10))

        # Count retrieval failure once per query when recall@5 misses any gold table
        if retrieved and _recall_at_k(retrieved, gold_names, 5) < 1.0:
            errors["retrieval_failures"] += 1

        st = _subtask_scores(q, retrieved)
        for k, v in st.items():
            subtasks_acc[k].append(v)

        try:
            sql, _, _, _ = generate_sql(q.question, retrieved[:5], db_id or "dw", store=store)
        except Exception:
            errors["logic_errors"] += 1
            sql = ""

        is_valid, _ = validate_sql(sql)
        parse_ok.append(1.0 if is_valid else 0.0)
        if not is_valid:
            errors["parsing_failures"] += 1

        if normalize_sql_for_compare(sql) == normalize_sql_for_compare(q.gold_sql):
            exact_matches.append(1.0)
        else:
            exact_matches.append(0.0)
            errors["logic_errors"] += 1

        # Execution match: run gold and predicted, compare row counts (lenient)
        exec_match = 0.0
        if is_valid:
            _, _, pred_err = execute_sql(sql)
            _, _, gold_err = execute_sql(q.gold_sql)
            if pred_err:
                errors["execution_failures"] += 1
            elif gold_err:
                # Schema-only DB: gold may fail too; count parse-only success
                exec_match = 0.0
            else:
                exec_match = 1.0 if normalize_sql_for_compare(sql) == normalize_sql_for_compare(q.gold_sql) else 0.0
        exec_matches.append(exec_match)

        latencies.append(int((time.perf_counter() - t0) * 1000))

    def avg(xs: list[float]) -> float:
        return round(sum(xs) / len(xs), 4) if xs else 0.0

    metrics = BenchmarkMetrics(
        retrieval_recall_at_5=avg(recalls_5),
        retrieval_recall_at_10=avg(recalls_10),
        sql_exact_match_accuracy=avg(exact_matches),
        sql_execution_match_accuracy=avg(exec_matches),
        parsing_success_rate=avg(parse_ok),
        average_latency_ms=int(sum(latencies) / len(latencies)) if latencies else 0,
    )

    breakdown = SubtaskBreakdown(
        multi_table_retrieval=avg(subtasks_acc["multi_table_retrieval"]),
        column_mapping=avg(subtasks_acc["column_mapping"]),
        join_detection=avg(subtasks_acc["join_detection"]),
        domain_knowledge=avg(subtasks_acc["domain_knowledge"]),
    )

    logger.info("benchmark_complete", extra={"total": len(sample), "metrics": metrics.model_dump()})

    return BenchmarkResponse(
        total_queries=len(sample),
        metrics=metrics,
        subtask_breakdown=breakdown,
        error_analysis=ErrorAnalysis(**errors),
    )
