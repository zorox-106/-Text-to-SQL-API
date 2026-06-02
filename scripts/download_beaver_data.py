#!/usr/bin/env python3
"""
Download Beaver benchmark JSON files from the official GitHub repo.

Source: https://github.com/peterbaile/beaver-may-2025
"""

import subprocess
import urllib.request
from pathlib import Path

BASE_URL = "https://raw.githubusercontent.com/peterbaile/beaver-may-2025/main"
FILES = ["dev_dw.json", "dev_tables.json", "dev_nw.json", "dw_join_keys.json"]

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"


def download_file(name: str) -> None:
    url = f"{BASE_URL}/{name}"
    dest = DATA_DIR / name
    print(f"Downloading {url} -> {dest}")
    try:
        urllib.request.urlretrieve(url, dest)
    except Exception as e:
        # macOS Python sometimes lacks SSL certs; curl is a reliable fallback
        print(f"  urllib failed ({e}), trying curl...")
        subprocess.run(["curl", "-fsSL", "-o", str(dest), url], check=True)
    print(f"  Saved {dest.stat().st_size / 1024:.1f} KB")


def main() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    for name in FILES:
        download_file(name)
    print("\nDone. Next: python scripts/init_sqlite_db.py")


if __name__ == "__main__":
    main()
