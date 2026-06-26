from __future__ import annotations

import os
from pathlib import Path
from urllib import request

import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
BOOKS_CSV = DATA_DIR / "books.csv"
COVERS_DIR = DATA_DIR / "covers"
COVERS_DIR.mkdir(parents=True, exist_ok=True)


def download_covers() -> None:
    if not BOOKS_CSV.exists():
        raise FileNotFoundError(f"Missing catalogue file: {BOOKS_CSV}")

    df = pd.read_csv(BOOKS_CSV)
    for _, row in df.iterrows():
        isbn = str(row.get("ISBN", "")).strip()
        url = str(row.get("Cover_URL", "")).strip()
        if not isbn or not url:
            continue

        target_path = COVERS_DIR / f"{isbn}.jpg"
        if target_path.exists():
            continue

        try:
            req = request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with request.urlopen(req, timeout=20) as response:
                target_path.write_bytes(response.read())
        except Exception:
            continue

    print(f"Downloaded covers into {COVERS_DIR}")


if __name__ == "__main__":
    download_covers()
