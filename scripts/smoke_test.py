#!/usr/bin/env python3
"""Quick local smoke test (no server required). Run from project root."""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


def main() -> int:
    from app.services.schema_loader import data_store
    from app.services.retrieval import retrieve_tables
    from app.services.llm import generate_sql
    from app.services.validation import validate_sql
    from app.services.benchmark import run_benchmark

    print("1. Loading Beaver data...")
    data_store.load()
    print(f"   tables={len(data_store.tables)} queries={len(data_store.queries)}")

    question = "What is the building address of the history department?"
    print(f"\n2. Retrieve: {question[:60]}...")
    tables, scores, conf, _ = retrieve_tables(question, db_id="dw", top_k=5)
    print(f"   top tables: {tables[:5]}")
    print(f"   confidence: {conf}")

    print("\n3. Generate SQL (mock LLM)...")
    sql, _, confidence, llm_mode = generate_sql(question, tables[:5], "dw")
    print(f"   llm_mode: {llm_mode}")
    valid, err = validate_sql(sql)
    print(f"   sql: {sql[:100]}...")
    print(f"   valid={valid} confidence={confidence}")

    print("\n4. Benchmark (5 queries)...")
    result = run_benchmark(sample_size=5, db_id="dw")
    print(json.dumps(result.metrics.model_dump(), indent=2))

    print("\nSmoke test OK.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
