"""LLM-based SQL generation with few-shot examples from Beaver."""

from __future__ import annotations

import re
import time

import httpx

from app.config import get_settings
from app.logging_config import get_logger
from app.services.schema_loader import BeaverDataStore, TableSchema

logger = get_logger(__name__)

# Few-shot pairs pulled from real Beaver DW queries (high-leverage per challenge tips)
FEW_SHOT_EXAMPLES = [
    {
        "question": "What is the current building key and street address of the history department?",
        "sql": (
            "SELECT DISTINCT d.FCLT_BUILDING_KEY, e.BUILDING_STREET_ADDRESS "
            "FROM FCLT_BUILDING_ADDRESS d "
            "JOIN FCLT_ROOMS a ON a.FCLT_BUILDING_KEY = d.FCLT_BUILDING_KEY "
            "JOIN FCLT_ORG_DLC_KEY b ON a.FCLT_ORGANIZATION_KEY = b.FCLT_ORGANIZATION_KEY "
            "JOIN MASTER_DEPT_HIERARCHY c ON b.DLC_KEY = c.DLC_KEY "
            "JOIN BUILDINGS e ON e.BUILDING_KEY = d.FCLT_BUILDING_KEY "
            "WHERE lower(c.DLC_NAME) = lower('History') AND d.ADDRESS_PURPOSE = 'STREET';"
        ),
    },
    {
        "question": "List all distinct building keys in the facilities building address table.",
        "sql": "SELECT DISTINCT FCLT_BUILDING_KEY FROM FCLT_BUILDING_ADDRESS;",
    },
    {
        "question": "How many rooms are associated with each organization key?",
        "sql": (
            "SELECT FCLT_ORGANIZATION_KEY, COUNT(*) AS room_count "
            "FROM FCLT_ROOMS GROUP BY FCLT_ORGANIZATION_KEY;"
        ),
    },
]


def build_schema_context(tables: list[TableSchema], table_names: list[str]) -> str:
    """Build DDL + column list for retrieved tables only."""
    name_set = set(table_names)
    selected = [t for t in tables if t.table_name in name_set]
    if not selected:
        selected = tables[:10]
    blocks = []
    for t in selected:
        blocks.append(t.to_ddl())
        blocks.append(f"-- Columns: {', '.join(t.columns)}")
    return "\n".join(blocks)


def build_prompt(question: str, schema_context: str, db_id: str) -> str:
    """Full prompt logged for debugging (challenge requirement)."""
    examples_text = "\n\n".join(
        f"Question: {ex['question']}\nSQL: {ex['sql']}" for ex in FEW_SHOT_EXAMPLES
    )
    return f"""You are an expert text-to-SQL assistant for enterprise database '{db_id}'.
Generate a single valid MySQL query. Use only tables and columns from the schema below.
Return ONLY the SQL statement, no markdown or explanation.

## Schema (retrieved tables)
{schema_context}

## Examples
{examples_text}

## User question
{question}

## SQL
"""


def _extract_sql(raw: str) -> str:
    """Pull SQL from LLM output (strip markdown fences if present)."""
    text = raw.strip()
    fence = re.search(r"```(?:sql)?\s*(.*?)```", text, re.DOTALL | re.IGNORECASE)
    if fence:
        text = fence.group(1).strip()
    # Take first statement-looking block
    lines = [ln for ln in text.splitlines() if ln.strip() and not ln.strip().startswith("--")]
    if not lines:
        return text
    sql = " ".join(lines)
    if not sql.rstrip().endswith(";"):
        sql = sql.rstrip() + ";"
    return sql


def _call_openrouter(prompt: str) -> str:
    settings = get_settings()
    url = "https://openrouter.ai/api/v1/chat/completions"
    headers = {
        "Authorization": f"Bearer {settings.openrouter_api_key}",
        "Content-Type": "application/json",
    }
    body = {
        "model": settings.openrouter_model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.1,
        "max_tokens": 1024,
    }
    for attempt in range(3):
        try:
            with httpx.Client(timeout=60.0) as client:
                resp = client.post(url, headers=headers, json=body)
                resp.raise_for_status()
                data = resp.json()
                return data["choices"][0]["message"]["content"]
        except Exception as e:
            logger.warning("openrouter_retry", extra={"attempt": attempt + 1, "error": str(e)})
            time.sleep(2**attempt)
    raise RuntimeError("OpenRouter API failed after retries")


def _call_huggingface(prompt: str) -> str:
    settings = get_settings()
    url = f"https://api-inference.huggingface.co/models/{settings.huggingface_model}"
    headers = {"Authorization": f"Bearer {settings.huggingface_api_key}"}
    body = {"inputs": prompt, "parameters": {"max_new_tokens": 512, "temperature": 0.1}}
    for attempt in range(3):
        try:
            with httpx.Client(timeout=90.0) as client:
                resp = client.post(url, headers=headers, json=body)
                resp.raise_for_status()
                data = resp.json()
                if isinstance(data, list) and data:
                    return data[0].get("generated_text", prompt)
                if isinstance(data, dict):
                    return data.get("generated_text", str(data))
                return str(data)
        except Exception as e:
            logger.warning("huggingface_retry", extra={"attempt": attempt + 1, "error": str(e)})
            time.sleep(2**attempt)
    raise RuntimeError("HuggingFace Inference API failed after retries")


def _pick_primary_table(question: str, table_names: list[str]) -> str:
    """Prefer a retrieved table whose name appears in the question (skip snapshot _HIST tables)."""
    q = question.lower()
    prefer_non_hist = "history department" in q or ("department" in q and "historical" not in q)
    candidates = table_names
    if prefer_non_hist:
        non_hist = [n for n in table_names if not n.endswith("_HIST") and "_HIST_" not in n]
        if non_hist:
            candidates = non_hist
    for name in candidates:
        if name.lower() in q or name.lower().replace("_", " ") in q:
            return name
    return candidates[0] if candidates else "FCLT_BUILDING_ADDRESS"


def _mock_generate_sql(question: str, table_names: list[str], schema_context: str) -> str:
    """
    Fallback when no API key is set — produces a simple SELECT for local testing.

    Good enough to demo /retrieve + validation pipeline without paid LLM access.
    """
    primary = _pick_primary_table(question, table_names)
    logger.info("using_mock_llm", extra={"primary_table": primary})
    q = question.lower()
    if "count" in q or "how many" in q:
        return f"SELECT COUNT(*) AS cnt FROM {primary};"
    if "distinct" in q and "key" in q:
        # e.g. "distinct building keys in FCLT_BUILDING_ADDRESS"
        col = "FCLT_BUILDING_KEY" if "FCLT_BUILDING" in primary else "*"
        if col != "*":
            return f"SELECT DISTINCT {col} FROM {primary};"
    if "distinct" in q:
        return f"SELECT DISTINCT * FROM {primary} LIMIT 10;"
    return f"SELECT * FROM {primary} LIMIT 10;"


def generate_sql(
    question: str,
    retrieved_tables: list[str],
    db_id: str,
    store: BeaverDataStore | None = None,
) -> tuple[str, str, float, str]:
    """
    Returns (sql, prompt_used, confidence, llm_mode).

    Confidence is a heuristic: higher when we have API + multiple retrieved tables.
    """
    if store is None:
        from app.services.schema_loader import data_store as store

    store.load()
    all_tables = store.tables_for_db(db_id)
    schema_context = build_schema_context(all_tables, retrieved_tables)
    prompt = build_prompt(question, schema_context, db_id)

    settings = get_settings()
    logger.info("llm_prompt_built", extra={"provider": settings.llm_provider, "tables": retrieved_tables})

    provider = settings.llm_provider.strip().lower()
    llm_mode = "mock"
    try:
        if provider == "openrouter" and settings.openrouter_api_key:
            logger.info("llm_call_openrouter", extra={"model": settings.openrouter_model})
            raw = _call_openrouter(prompt)
            sql = _extract_sql(raw)
            confidence = 0.85
            llm_mode = "openrouter"
        elif provider == "huggingface" and settings.huggingface_api_key:
            logger.info("llm_call_huggingface", extra={"model": settings.huggingface_model})
            raw = _call_huggingface(prompt)
            sql = _extract_sql(raw.split("## SQL")[-1] if "## SQL" in raw else raw)
            confidence = 0.75
            llm_mode = "huggingface"
        else:
            logger.warning(
                "llm_using_mock",
                extra={
                    "provider": provider,
                    "openrouter_key_set": bool(settings.openrouter_api_key),
                },
            )
            sql = _mock_generate_sql(question, retrieved_tables, schema_context)
            confidence = 0.55
    except Exception as e:
        logger.error("llm_generation_failed", extra={"error": str(e), "provider": provider})
        sql = _mock_generate_sql(question, retrieved_tables, schema_context)
        confidence = 0.4
        llm_mode = "mock_fallback"

    logger.info(
        "llm_sql_generated",
        extra={"sql_preview": sql[:120], "confidence": confidence, "llm_mode": llm_mode},
    )
    return sql, prompt, confidence, llm_mode
