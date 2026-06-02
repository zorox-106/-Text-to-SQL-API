"""Semantic table retrieval using Sentence Transformers (TF-IDF fallback)."""

from __future__ import annotations

import numpy as np

from app.config import get_settings
from app.logging_config import get_logger
from app.services.schema_loader import BeaverDataStore, TableSchema

logger = get_logger(__name__)

# Lazy-loaded model and embeddings to avoid slow startup on import
_model = None
_backend: str = "sentence_transformers"  # or "tfidf"
_table_embeddings: dict[str, np.ndarray] = {}
_tfidf_vectorizer = None
_tfidf_matrix = None
_table_documents: list[str] = []
_indexed_db_id: str | None = None


def _get_model():
    global _model, _backend
    if _model is None:
        try:
            from sentence_transformers import SentenceTransformer

            settings = get_settings()
            logger.info("loading_embedding_model", extra={"model": settings.embedding_model})
            _model = SentenceTransformer(settings.embedding_model)
            _backend = "sentence_transformers"
        except Exception as e:
            # Offline / HF 403 — fall back to TF-IDF (still semantic-ish for the challenge)
            logger.warning("embedding_model_fallback", extra={"error": str(e), "fallback": "tfidf"})
            _model = "tfidf"
            _backend = "tfidf"
    return _model


def _build_index(tables: list[TableSchema], db_id: str) -> None:
    """Pre-compute table embeddings for a database slice."""
    global _table_embeddings, _indexed_db_id, _tfidf_vectorizer, _tfidf_matrix, _table_documents

    documents = [t.to_document() for t in tables]
    _table_documents = documents
    model = _get_model()

    if _backend == "tfidf":
        from sklearn.feature_extraction.text import TfidfVectorizer

        _tfidf_vectorizer = TfidfVectorizer(stop_words="english")
        matrix = _tfidf_vectorizer.fit_transform(documents)
        _tfidf_matrix = matrix
        for i, t in enumerate(tables):
            vec = matrix[i].toarray().flatten()
            norm = np.linalg.norm(vec)
            _table_embeddings[t.table_name] = vec / norm if norm > 0 else vec
    else:
        embeddings = model.encode(documents, normalize_embeddings=True, show_progress_bar=False)
        _table_embeddings = {tables[i].table_name: embeddings[i] for i in range(len(tables))}

    _indexed_db_id = db_id
    logger.info(
        "retrieval_index_built",
        extra={"tables": len(tables), "db_id": db_id, "backend": _backend},
    )


# Lightweight domain hints for the Beaver `dw` database (enterprise schema jargon)
_DW_KEYWORD_TABLES: dict[str, list[str]] = {
    "department": ["MASTER_DEPT_HIERARCHY", "FCLT_ORG_DLC_KEY", "SIS_ADMIN_DEPARTMENT"],
    "building": ["BUILDINGS", "FCLT_BUILDING_ADDRESS", "FCLT_ROOMS"],
    "room": ["FCLT_ROOMS", "FCLT_ROOMS_HIST"],
    "organization": ["FCLT_ORG_DLC_KEY", "FCLT_ORGANIZATION"],
    "address": ["FCLT_BUILDING_ADDRESS", "BUILDINGS", "FAC_BUILDING_ADDRESS"],
    "enrollment": ["ENROLLMENT", "STUDENT"],
    "student": ["STUDENT", "ENROLLMENT"],
}


def _lexical_boost(question: str, table: TableSchema) -> float:
    """
    Keyword overlap boost — helps Beaver recall when embeddings/TF-IDF miss table names.

    Challenge tip: retrieval quality matters more than LLM prompts; this is cheap recall gain.
    """
    q = question.lower()
    boost = 0.0
    tname = table.table_name.lower()
    tname_spaced = tname.replace("_", " ")

    # "history department" ≠ historical snapshot tables ending in _HIST
    if tname.endswith("_hist") or "_hist_" in tname:
        if "historical" not in q and "fiscal period" not in q and "history table" not in q:
            if "history department" in q or ("history" in q and "department" in q):
                boost -= 0.2

    if tname in q or tname_spaced in q:
        boost += 0.35
    else:
        tokens = [tok for tok in tname.split("_") if len(tok) > 2]
        hits = sum(1 for tok in tokens if tok in q)
        if hits:
            boost += min(0.25, 0.08 * hits)

    for keyword, table_hints in _DW_KEYWORD_TABLES.items():
        if keyword in q and any(hint in table.table_name for hint in table_hints):
            boost += 0.2
            break

    for col in table.columns:
        col_spaced = col.lower().replace("_", " ")
        if col_spaced in q or col.lower() in q:
            boost += 0.06
            if boost >= 0.55:
                break

    return max(-0.2, min(boost, 0.55))


def _reason_for_match(question: str, table: TableSchema, score: float) -> str:
    """Simple human-readable explanation for the API details field."""
    q_lower = question.lower()
    if table.table_name.lower() in q_lower:
        return f"Question mentions table '{table.table_name}' directly"
    matched_cols = [c for c in table.columns if c.lower().replace("_", " ") in q_lower]
    if matched_cols:
        return f"Column overlap: {', '.join(matched_cols[:3])}"
    if score >= 0.5:
        return "High semantic similarity to question wording"
    return "Related schema context for the question"


def retrieve_tables(
    question: str,
    db_id: str | None = None,
    top_k: int | None = None,
    store: BeaverDataStore | None = None,
) -> tuple[list[str], list[float], float, dict]:
    """
    Return (table_names, scores, confidence, details) for the question.

    Uses cosine similarity between question embedding and pre-computed table embeddings.
    """
    settings = get_settings()
    db_id = db_id or settings.default_db_id
    top_k = top_k or settings.retrieval_top_k

    if store is None:
        from app.services.schema_loader import data_store as store

    tables = store.tables_for_db(db_id)
    if not tables:
        logger.warning("no_tables_for_db", extra={"db_id": db_id})
        return [], [], 0.0, {}

    global _indexed_db_id
    if _indexed_db_id != db_id or not _table_embeddings:
        _build_index(tables, db_id)

    model = _get_model()
    if _backend == "tfidf":
        q_vec = _tfidf_vectorizer.transform([question]).toarray().flatten()
        norm = np.linalg.norm(q_vec)
        q_emb = q_vec / norm if norm > 0 else q_vec
    else:
        q_emb = model.encode([question], normalize_embeddings=True, show_progress_bar=False)[0]

    names = list(_table_embeddings.keys())
    matrix = np.stack([_table_embeddings[n] for n in names])
    scores = matrix @ q_emb  # cosine sim because vectors are normalized

    # Hybrid rerank: semantic score + lexical boost (key for Beaver recall@5)
    table_by_name = {t.table_name: t for t in tables}
    combined = []
    for i, name in enumerate(names):
        tbl = table_by_name.get(name)
        lex = _lexical_boost(question, tbl) if tbl else 0.0
        combined.append(float(scores[i]) + lex)
    combined = np.array(combined)

    order = np.argsort(combined)[::-1][:top_k]
    retrieved = [names[i] for i in order]
    score_list = [float(combined[i]) for i in order]

    details = {}
    for name, sc in zip(retrieved, score_list):
        tbl = table_by_name.get(name)
        if tbl:
            details[name] = {
                "relevance_score": round(sc, 4),
                "reason": _reason_for_match(question, tbl, sc),
            }

    confidence = round(float(np.mean(score_list[: min(3, len(score_list))])), 4) if score_list else 0.0

    logger.info(
        "retrieval_complete",
        extra={"question_preview": question[:80], "tables": retrieved[:5], "confidence": confidence},
    )
    return retrieved, score_list, confidence, details
