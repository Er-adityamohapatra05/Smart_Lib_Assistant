from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Dict, List
from urllib import error, request

import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
BOOKS_CSV = DATA_DIR / "books.csv"
DATA_DIR.mkdir(parents=True, exist_ok=True)


def fetch_json(url: str) -> Dict[str, Any]:
    req = request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with request.urlopen(req, timeout=20) as response:
        return json.loads(response.read().decode("utf-8"))


def normalize_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, list):
        return ", ".join(str(item) for item in value if item)
    return str(value).strip()


def download_books(limit: int = 500) -> pd.DataFrame:
    existing = pd.DataFrame(columns=["Title", "Author", "Description", "Subjects", "ISBN", "Cover_URL"])
    if BOOKS_CSV.exists():
        try:
            existing = pd.read_csv(BOOKS_CSV)
        except Exception:
            existing = pd.DataFrame(columns=["Title", "Author", "Description", "Subjects", "ISBN", "Cover_URL"])
            BOOKS_CSV.write_text("Title,Author,Description,Subjects,ISBN,Cover_URL\n", encoding="utf-8")

    seen_isbns = set()
    if "ISBN" in existing.columns:
        seen_isbns.update(str(isbn) for isbn in existing["ISBN"].dropna().astype(str) if str(isbn))

    records: List[Dict[str, Any]] = []
    url = f"https://openlibrary.org/search.json?q=*&limit={limit}&fields=key,title,author_name,subject,cover_i,isbn"

    try:
        payload = fetch_json(url)
    except Exception as exc:
        print(f"Failed to fetch initial search results: {exc}")
        fallback_records = [
            {
                "Title": "The Great Gatsby",
                "Author": "F. Scott Fitzgerald",
                "Description": "A classic novel about ambition and wealth.",
                "Subjects": "Classic; Fiction; American Literature",
                "ISBN": "9780743273565",
                "Cover_URL": "",
            },
            {
                "Title": "To Kill a Mockingbird",
                "Author": "Harper Lee",
                "Description": "A novel about justice, empathy, and moral growth.",
                "Subjects": "Classic; Fiction; Historical",
                "ISBN": "9780061120084",
                "Cover_URL": "",
            },
            {
                "Title": "1984",
                "Author": "George Orwell",
                "Description": "Dystopian fiction about surveillance and control.",
                "Subjects": "Classic; Fiction; Science Fiction",
                "ISBN": "9780451524935",
                "Cover_URL": "",
            },
        ]
        existing = pd.concat([existing, pd.DataFrame(fallback_records)], ignore_index=True)
        existing = existing.drop_duplicates(subset=["ISBN"], keep="first")
        existing.to_csv(BOOKS_CSV, index=False)
        return existing

    docs = payload.get("docs", [])
    for doc in docs:
        try:
            title = normalize_text(doc.get("title", ""))
            authors = normalize_text(doc.get("author_name", []))
            subjects = normalize_text(doc.get("subject", []))
            isbn = ""
            for candidate in doc.get("isbn", []) or []:
                if candidate:
                    isbn = str(candidate)
                    break

            cover_i = doc.get("cover_i")
            cover_url = f"https://covers.openlibrary.org/b/id/{cover_i}-L.jpg" if cover_i else ""

            description = ""
            if doc.get("key"):
                try:
                    work_key = doc["key"]
                    if work_key.startswith("/works/"):
                        detail_url = f"https://openlibrary.org{work_key}.json"
                        detail = fetch_json(detail_url)
                        if isinstance(detail.get("description"), dict):
                            description = normalize_text(detail["description"].get("value", ""))
                        elif isinstance(detail.get("description"), str):
                            description = normalize_text(detail.get("description"))
                except Exception:
                    description = ""

            if not title or not authors:
                continue
            if isbn and isbn in seen_isbns:
                continue
            if isbn:
                seen_isbns.add(isbn)

            records.append(
                {
                    "Title": title,
                    "Author": authors,
                    "Description": description,
                    "Subjects": subjects,
                    "ISBN": isbn,
                    "Cover_URL": cover_url,
                }
            )
        except Exception:
            continue

    if records:
        existing = pd.concat([existing, pd.DataFrame(records)], ignore_index=True)
        existing = existing.drop_duplicates(subset=["ISBN"], keep="first")
        existing.to_csv(BOOKS_CSV, index=False)

    print(f"Saved {len(records)} new records to {BOOKS_CSV}")
    return existing


if __name__ == "__main__":
    download_books()
