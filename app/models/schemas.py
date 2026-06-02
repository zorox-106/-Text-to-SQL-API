"""Pydantic request/response models matching the challenge API spec."""

from typing import Any

from pydantic import BaseModel, Field, field_validator


class RetrieveRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=2000)
    db_id: str | None = Field(
        default=None,
        description="Filter tables to a Beaver database (e.g. dw). Defaults to config.",
    )
    top_k: int | None = Field(default=None, ge=1, le=50)

    @field_validator("question")
    @classmethod
    def strip_question(cls, v: str) -> str:
        stripped = v.strip()
        if not stripped:
            raise ValueError("question cannot be empty or whitespace only")
        return stripped


class TableDetail(BaseModel):
    relevance_score: float
    reason: str


class RetrieveResponse(BaseModel):
    retrieved_tables: list[str]
    scores: list[float]
    confidence: float
    details: dict[str, TableDetail]


class GenerateSQLRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=2000)
    use_retrieved_context: bool = True
    db_id: str | None = None
    execute: bool = Field(
        default=False,
        description="If true, run validated SQL against SQLite and return rows.",
    )

    @field_validator("question")
    @classmethod
    def strip_question(cls, v: str) -> str:
        stripped = v.strip()
        if not stripped:
            raise ValueError("question cannot be empty or whitespace only")
        return stripped


class GenerateSQLResponse(BaseModel):
    sql: str
    retrieved_tables: list[str]
    is_valid_syntax: bool
    parsing_errors: str | None
    confidence: float
    prompt_used: str
    llm_mode: str = Field(
        description="Which generator ran: openrouter, huggingface, or mock",
    )
    execution_result: list[dict[str, Any]] | None = None
    execution_error: str | None = None
    row_count: int | None = None


class BenchmarkRequest(BaseModel):
    sample_size: int | None = Field(default=None, ge=5, le=121)
    db_id: str | None = Field(default="dw", description="Benchmark subset (dw has 121 queries).")


class BenchmarkMetrics(BaseModel):
    retrieval_recall_at_5: float
    retrieval_recall_at_10: float
    sql_exact_match_accuracy: float
    sql_execution_match_accuracy: float
    parsing_success_rate: float
    average_latency_ms: int


class SubtaskBreakdown(BaseModel):
    multi_table_retrieval: float
    column_mapping: float
    join_detection: float
    domain_knowledge: float


class ErrorAnalysis(BaseModel):
    retrieval_failures: int
    parsing_failures: int
    execution_failures: int
    logic_errors: int


class BenchmarkResponse(BaseModel):
    total_queries: int
    metrics: BenchmarkMetrics
    subtask_breakdown: SubtaskBreakdown
    error_analysis: ErrorAnalysis
