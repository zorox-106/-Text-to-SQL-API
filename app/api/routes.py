"""HTTP endpoints: /retrieve, /generate-sql, /benchmark."""

from fastapi import APIRouter, HTTPException

from app.config import get_settings
from app.logging_config import get_logger
from app.models.schemas import (
    BenchmarkRequest,
    BenchmarkResponse,
    GenerateSQLRequest,
    GenerateSQLResponse,
    RetrieveRequest,
    RetrieveResponse,
    TableDetail,
)
from app.services.benchmark import run_benchmark
from app.services.database import execute_sql
from app.services.llm import generate_sql
from app.services.retrieval import retrieve_tables
from app.services.schema_loader import data_store
from app.services.validation import validate_sql

logger = get_logger(__name__)
router = APIRouter()


@router.get("/health")
def health():
    """Quick check that the service is up."""
    return {"status": "ok", "dataset": "beaver"}


@router.get("/health/llm")
def health_llm():
    """
    Shows whether OpenRouter credentials are loaded (does not expose the key).
    confidence 0.85 on /generate-sql means OpenRouter; 0.55 means mock fallback.
    """
    settings = get_settings()
    key_ok = bool(settings.openrouter_api_key) if settings.llm_provider == "openrouter" else bool(
        settings.huggingface_api_key
    )
    return {
        "llm_provider": settings.llm_provider,
        "api_key_configured": key_ok,
        "openrouter_model": settings.openrouter_model,
        "env_file": str(settings.model_config.get("env_file")),
    }


@router.post("/retrieve", response_model=RetrieveResponse)
def retrieve_endpoint(body: RetrieveRequest):
    """
    Semantic schema retrieval: which tables are relevant to the question?
    """
    settings = get_settings()
    if len(body.question) > settings.max_question_length:
        raise HTTPException(status_code=400, detail="question exceeds max length")

    try:
        data_store.load()
    except FileNotFoundError as e:
        logger.error("data_not_loaded", extra={"error": str(e)})
        raise HTTPException(status_code=500, detail=str(e)) from e

    db_id = body.db_id or settings.default_db_id
    top_k = body.top_k or settings.retrieval_top_k

    try:
        tables, scores, confidence, details_raw = retrieve_tables(
            body.question, db_id=db_id, top_k=top_k
        )
    except Exception as e:
        logger.error("retrieval_failed", extra={"error": str(e)})
        raise HTTPException(status_code=500, detail=f"Retrieval failed: {e}") from e

    details = {k: TableDetail(**v) for k, v in details_raw.items()}
    return RetrieveResponse(
        retrieved_tables=tables,
        scores=scores,
        confidence=confidence,
        details=details,
    )


@router.post("/generate-sql", response_model=GenerateSQLResponse)
def generate_sql_endpoint(body: GenerateSQLRequest):
    """
    Full pipeline: retrieve schema context -> LLM SQL -> SQLGlot validate -> optional execute.
    """
    settings = get_settings()
    db_id = body.db_id or settings.default_db_id

    try:
        data_store.load()
    except FileNotFoundError as e:
        raise HTTPException(status_code=500, detail=str(e)) from e

    retrieved_tables: list[str] = []
    if body.use_retrieved_context:
        retrieved_tables, _, _, _ = retrieve_tables(body.question, db_id=db_id, top_k=5)
    else:
        # Use top tables for the DB without re-ranking by question semantics
        retrieved_tables = [t.table_name for t in data_store.tables_for_db(db_id)[:5]]

    try:
        sql, prompt_used, confidence, llm_mode = generate_sql(
            body.question, retrieved_tables, db_id
        )
    except Exception as e:
        logger.error("sql_generation_failed", extra={"error": str(e)})
        raise HTTPException(status_code=500, detail=f"SQL generation failed: {e}") from e

    is_valid, parsing_errors = validate_sql(sql)

    execution_result = None
    execution_error = None
    row_count = None
    if body.execute and is_valid:
        execution_result, row_count, execution_error = execute_sql(sql)

    return GenerateSQLResponse(
        sql=sql,
        retrieved_tables=retrieved_tables,
        is_valid_syntax=is_valid,
        parsing_errors=parsing_errors,
        confidence=confidence,
        prompt_used=prompt_used,
        llm_mode=llm_mode,
        execution_result=execution_result,
        execution_error=execution_error,
        row_count=row_count,
    )


@router.post("/benchmark", response_model=BenchmarkResponse)
def benchmark_endpoint(body: BenchmarkRequest | None = None):
    """
    Evaluate retrieval + SQL generation on a random sample of Beaver dev queries.
    """
    body = body or BenchmarkRequest()
    try:
        data_store.load()
        return run_benchmark(sample_size=body.sample_size, db_id=body.db_id)
    except FileNotFoundError as e:
        raise HTTPException(status_code=500, detail=str(e)) from e
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    except Exception as e:
        logger.error("benchmark_failed", extra={"error": str(e)})
        raise HTTPException(status_code=500, detail=f"Benchmark failed: {e}") from e
