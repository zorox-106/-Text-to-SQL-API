# Enterprise Text-to-SQL API (BEAVER)

screenshot-https://drive.google.com/drive/folders/1PfE8dwqIrclFHpqX1BAjGdRZQvkPDhLE?usp=sharing
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](https://www.python.org/downloads/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.110%2B-009688.svg)](https://fastapi.tiangolo.com/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

A production-style **FastAPI** microservice that converts natural language questions into executable SQL using the [**BEAVER**](https://beaverbench.github.io/) enterprise text-to-SQL benchmark. Built for the NST 48-hour challenge: semantic schema retrieval, LLM generation, SQL validation, SQLite execution, and benchmark metrics.

**Live API docs (local):** http://localhost:8000/docs

---

## Features

| Capability | Technology |
|------------|------------|
| Semantic table retrieval | [Sentence Transformers](https://www.sbert.net/) (+ TF-IDF fallback) |
| SQL generation | [OpenRouter](https://openrouter.ai/) / HuggingFace / mock dev mode |
| Syntax validation | [SQLGlot](https://github.com/tobymao/sqlglot) (MySQL dialect) |
| Execution | SQLite (schema from Beaver `dev_tables.json`) |
| Observability | Structured JSON logging |
| Evaluation | Recall@5/10, exact match, subtask breakdown |

---

## Architecture

```
┌─────────────────┐
│  User Question  │
└────────┬────────┘
         ▼
┌─────────────────────────┐
│  Schema Retrieval       │  Sentence Transformers + lexical boost
│  POST /retrieve         │
└────────┬────────────────┘
         ▼
┌─────────────────────────┐
│  LLM SQL Generation     │  Few-shot prompt + retrieved DDL
│  (OpenRouter / mock)    │
└────────┬────────────────┘
         ▼
┌─────────────────────────┐
│  SQLGlot Validation     │
└────────┬────────────────┘
         ▼
┌─────────────────────────┐
│  SQLite Execution       │  optional (execute=true)
└────────┬────────────────┘
         ▼
┌─────────────────────────┐
│  JSON Response          │
└─────────────────────────┘
```

---

## Quick Start

### Prerequisites

- Python 3.11+
- ~2 GB disk for dependencies + embedding model (first run downloads from HuggingFace)

### 1. Clone and install

```bash
git clone https://github.com/zorox-106/-Text-to-SQL-API.git
cd -Text-to-SQL-API

python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Download Beaver dataset metadata

```bash
python scripts/download_beaver_data.py
python scripts/init_sqlite_db.py
```

Data source: [peterbaile/beaver-may-2025](https://github.com/peterbaile/beaver-may-2025) (463 tables, 121 `dw` dev queries).

### 3. Configure LLM (recommended)

```bash
cp .env.example .env
```

Edit `.env`:

```env
LLM_PROVIDER=openrouter
OPENROUTER_API_KEY=your_key_here
OPENROUTER_MODEL=openai/gpt-4o-mini
```

> **Never commit `.env`.** Use `.env.example` as a template.

### 4. Run the API

```bash
./run.sh
# or: uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

Open **http://localhost:8000/docs** for the interactive Swagger UI.

### 5. Verify OpenRouter is connected

```bash
curl http://localhost:8000/health/llm
```

Expected:

```json
{
  "llm_provider": "openrouter",
  "api_key_configured": true,
  "openrouter_model": "openai/gpt-4o-mini"
}
```

On `POST /generate-sql`, check `"llm_mode": "openrouter"` and `"confidence": 0.85` (mock mode uses `0.55`).

---

## API Reference

### Health

| Method | Path | Description |
|--------|------|-------------|
| `GET` | `/health` | Service status |
| `GET` | `/health/llm` | LLM provider + key configured (no secret exposed) |

### Core endpoints

| Method | Path | Description |
|--------|------|-------------|
| `POST` | `/retrieve` | Semantic table retrieval for a question |
| `POST` | `/generate-sql` | Full pipeline: retrieve → LLM → validate → optional execute |
| `POST` | `/benchmark` | Evaluate on a sample of Beaver dev queries |

### Example: Generate SQL

**Request**

```bash
curl -X POST http://localhost:8000/generate-sql \
  -H "Content-Type: application/json" \
  -d '{
    "question": "What is the street address of the history department?",
    "use_retrieved_context": true,
    "db_id": "dw",
    "execute": false
  }'
```

**Response (excerpt)**

```json
{
  "sql": "SELECT DISTINCT e.BUILDING_STREET_ADDRESS FROM ...",
  "retrieved_tables": ["FCLT_BUILDING_ADDRESS", "BUILDINGS", "..."],
  "is_valid_syntax": true,
  "confidence": 0.85,
  "llm_mode": "openrouter"
}
```

More examples: [`samples/api_examples.json`](samples/api_examples.json).

---

## Project Layout

```
.
├── app/
│   ├── main.py                 # FastAPI app, lifespan, error handlers
│   ├── config.py               # Pydantic settings (.env)
│   ├── logging_config.py       # JSON structured logs
│   ├── api/routes.py           # HTTP routes
│   ├── models/schemas.py       # Request/response models
│   └── services/
│       ├── schema_loader.py    # Beaver JSON loader
│       ├── retrieval.py        # Semantic + lexical retrieval
│       ├── llm.py              # Few-shot SQL generation
│       ├── validation.py       # SQLGlot parser
│       ├── database.py         # SQLite executor
│       └── benchmark.py        # Metrics runner
├── scripts/
│   ├── download_beaver_data.py
│   ├── init_sqlite_db.py
│   └── smoke_test.py
├── samples/api_examples.json
├── data/                       # gitignored — created by scripts
├── requirements.txt
├── run.sh
├── .env.example
└── README.md
```

---

## Configuration

| Variable | Default | Description |
|----------|---------|-------------|
| `LLM_PROVIDER` | `mock` | `openrouter`, `huggingface`, or `mock` |
| `OPENROUTER_API_KEY` | — | OpenRouter API key |
| `OPENROUTER_MODEL` | `openai/gpt-4o-mini` | Model slug on OpenRouter |
| `EMBEDDING_MODEL` | `all-MiniLM-L6-v2` | Sentence Transformers model |
| `RETRIEVAL_TOP_K` | `10` | Tables returned by `/retrieve` |
| `DEFAULT_DB_ID` | `dw` | Beaver database id |
| `BENCHMARK_SAMPLE_SIZE` | `25` | Queries in `/benchmark` |

---

## Design Notes

1. **Retrieval-first** — Hybrid semantic + lexical scoring; domain keyword hints for Beaver `dw` schema.
2. **MySQL dialect** — Gold SQL in BEAVER uses MySQL; SQLGlot validates accordingly.
3. **SQLite for dev** — Fast local setup from `dev_tables.json`; full row-level execution requires the [Beaver MySQL dump](https://drive.google.com/drive/folders/19bRoRxgWQLcJN3LTxwgev0xTahunjPIR).
4. **Graceful degradation** — TF-IDF if embedding model download fails; mock LLM without API keys.
5. **No secrets in repo** — `.env` is gitignored; use `/health/llm` to verify configuration.

---

## Development

```bash
# Smoke test (no HTTP server)
python scripts/smoke_test.py

# Run tests manually via Swagger
open http://localhost:8000/docs
```

---

## Screenshots (submission)

Add screenshots of `/docs` showing responses for:

1. `POST /retrieve`
2. `POST /generate-sql` (with `llm_mode: "openrouter"`)
3. `POST /benchmark`

Store under `docs/screenshots/` if desired.

---

## References

- [BEAVER Benchmark](https://beaverbench.github.io/)
- [BEAVER Paper (arXiv:2409.02038)](https://arxiv.org/abs/2409.02038)
- [Beaver dataset (GitHub)](https://github.com/peterbaile/beaver-may-2025)
- [FastAPI Documentation](https://fastapi.tiangolo.com/)

### Citation

```bibtex
@article{chen2024beaver,
  title={BEAVER: an enterprise benchmark for text-to-sql},
  author={Chen, Peter Baile and Wenz, Fabian and Zhang, Yi and Yang, Devin and Choi, Justin and Tatbul, Nesime and Cafarella, Michael and Demiralp, {\c{C}}a{\u{g}}atay and Stonebraker, Michael},
  journal={arXiv preprint arXiv:2409.02038},
  year={2024}
}
```

---

## License

MIT — see [LICENSE](LICENSE). The BEAVER dataset has separate terms on [HuggingFace](https://huggingface.co/datasets/beaverbench/beaver-table) / GitHub.
