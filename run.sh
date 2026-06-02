#!/usr/bin/env bash
# Start the Beaver Text-to-SQL API locally
set -e
cd "$(dirname "$0")"
if [ ! -d .venv ]; then
  python3 -m venv .venv
  .venv/bin/pip install -r requirements.txt
fi
source .venv/bin/activate
if [ ! -f data/dev_tables.json ]; then
  python scripts/download_beaver_data.py || curl -fsSL -o data/dev_dw.json "https://raw.githubusercontent.com/peterbaile/beaver-may-2025/main/dev_dw.json" && curl -fsSL -o data/dev_tables.json "https://raw.githubusercontent.com/peterbaile/beaver-may-2025/main/dev_tables.json"
fi
if [ ! -f data/beaver.db ]; then
  python scripts/init_sqlite_db.py
fi
exec uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
