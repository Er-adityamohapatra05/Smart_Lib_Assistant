from __future__ import annotations

import importlib
import os
import re
from pathlib import Path
from typing import Any, Dict, List, Optional

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import faiss
import joblib
import numpy as np
import pandas as pd
from dotenv import load_dotenv
from PIL import Image
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.ensemble import RandomForestClassifier

try:
    sentence_transformers = importlib.import_module("sentence_transformers")
    SentenceTransformer = sentence_transformers.SentenceTransformer
except Exception:  # pragma: no cover
    SentenceTransformer = None

try:
    genai = importlib.import_module("google.generativeai")
except Exception:  # pragma: no cover
    genai = None

BASE_DIR = Path(__file__).resolve().parent

try:
    load_dotenv(BASE_DIR / ".env")
except Exception as exc:  # pragma: no cover
    print(f"Warning: unable to load .env file: {exc}")
DATA_DIR = BASE_DIR / "data"
MODELS_DIR = BASE_DIR / "models"
UPLOADS_DIR = BASE_DIR / "uploads"
BOOKS_CSV = DATA_DIR / "books.csv"
BORROW_HISTORY_CSV = DATA_DIR / "borrow_history.csv"
MODEL_PATH = MODELS_DIR / "popularity_model.pkl"

for path in [DATA_DIR, MODELS_DIR, UPLOADS_DIR, DATA_DIR / "covers"]:
    path.mkdir(parents=True, exist_ok=True)

BOOKS_DF: Optional[pd.DataFrame] = None
BORROW_HISTORY_DF: Optional[pd.DataFrame] = None
EMBEDDING_MODEL: Optional[Any] = None
TFIDF_VECTORIZER: Optional[TfidfVectorizer] = None
FAISS_INDEX: Optional[faiss.Index] = None
DOCUMENTS: List[str] = []
BOOK_DOCUMENTS: List[str] = []


def normalize_text(value: Any) -> str:
    if pd.isna(value):
        return ""
    return str(value).strip()


def build_document(row: pd.Series) -> str:
    title = normalize_text(row.get("Title", ""))
    author = normalize_text(row.get("Author", ""))
    description = normalize_text(row.get("Description", ""))
    subjects = normalize_text(row.get("Subjects", ""))
    parts = [title, author, description, subjects]
    return " | ".join(part for part in parts if part)


def load_books_df() -> pd.DataFrame:
    global BOOKS_DF
    if BOOKS_DF is not None:
        return BOOKS_DF

    if not BOOKS_CSV.exists():
        sample = pd.DataFrame(
            [
                {
                    "Title": "The Great Gatsby",
                    "Author": "F. Scott Fitzgerald",
                    "Description": "A classic novel about ambition and wealth.",
                    "Subjects": "Classic; Fiction; American Literature",
                    "ISBN": "9780743273565",
                    "Cover_URL": "",
                }
            ]
        )
        sample.to_csv(BOOKS_CSV, index=False)

    BOOKS_DF = pd.read_csv(BOOKS_CSV)
    return BOOKS_DF


def load_borrow_history_df() -> pd.DataFrame:
    global BORROW_HISTORY_DF
    if BORROW_HISTORY_DF is not None:
        return BORROW_HISTORY_DF

    if not BORROW_HISTORY_CSV.exists():
        pd.DataFrame(columns=["Student_ID", "Book_ISBN", "Borrow_Date", "Return_Date", "Department", "Semester"]).to_csv(
            BORROW_HISTORY_CSV, index=False
        )

    BORROW_HISTORY_DF = pd.read_csv(BORROW_HISTORY_CSV)
    return BORROW_HISTORY_DF


def _get_embedding_model() -> Optional[Any]:
    global EMBEDDING_MODEL
    if EMBEDDING_MODEL is None:
        if SentenceTransformer is None:
            return None
        try:
            EMBEDDING_MODEL = SentenceTransformer("all-MiniLM-L6-v2")
        except Exception:
            EMBEDDING_MODEL = None
    return EMBEDDING_MODEL


def _get_tfidf_vectorizer() -> TfidfVectorizer:
    global TFIDF_VECTORIZER
    if TFIDF_VECTORIZER is None:
        TFIDF_VECTORIZER = TfidfVectorizer(stop_words="english")
    return TFIDF_VECTORIZER


def build_vector_database() -> Dict[str, Any]:
    global FAISS_INDEX, DOCUMENTS, BOOK_DOCUMENTS
    df = load_books_df()
    if df.empty:
        FAISS_INDEX = None
        DOCUMENTS = []
        BOOK_DOCUMENTS = []
        return {"index": None, "documents": [], "books": df}

    BOOK_DOCUMENTS = [build_document(row) for _, row in df.iterrows()]
    DOCUMENTS = BOOK_DOCUMENTS

    model = _get_embedding_model()
    if model is not None:
        try:
            embeddings = model.encode(DOCUMENTS, convert_to_numpy=True, normalize_embeddings=True)
            embeddings = embeddings.astype("float32")
        except Exception:
            embeddings = None
    else:
        embeddings = None

    if embeddings is None:
        vectorizer = _get_tfidf_vectorizer()
        embeddings = vectorizer.fit_transform(DOCUMENTS).astype("float32")

    dimension = embeddings.shape[1]
    index = faiss.IndexFlatIP(dimension)
    index.add(embeddings)

    FAISS_INDEX = index
    return {"index": index, "documents": DOCUMENTS, "books": df}


def retrieve(query: str, top_k: int = 3) -> List[Dict[str, Any]]:
    if FAISS_INDEX is None:
        build_vector_database()

    df = load_books_df()
    if df.empty or FAISS_INDEX is None:
        return []

    model = _get_embedding_model()
    if model is not None:
        try:
            query_embedding = model.encode([query], convert_to_numpy=True, normalize_embeddings=True).astype("float32")
        except Exception:
            query_embedding = None
    else:
        query_embedding = None

    if query_embedding is None:
        vectorizer = _get_tfidf_vectorizer()
        if not hasattr(vectorizer, "vocabulary_"):
            vectorizer.fit(DOCUMENTS)
        query_embedding = vectorizer.transform([query]).astype("float32")

    distances, indices = FAISS_INDEX.search(query_embedding, min(top_k, len(df)))

    results: List[Dict[str, Any]] = []
    for idx, score in zip(indices[0], distances[0]):
        if idx < 0:
            continue
        row = df.iloc[int(idx)]
        results.append(
            {
                "score": float(score),
                "title": normalize_text(row.get("Title", "")),
                "author": normalize_text(row.get("Author", "")),
                "description": normalize_text(row.get("Description", "")),
                "subjects": normalize_text(row.get("Subjects", "")),
                "isbn": normalize_text(row.get("ISBN", "")),
                "text": build_document(row),
            }
        )
    return results


def answer_question(question: str) -> str:
    results = retrieve(question, top_k=3)
    if not results:
        return "I couldn't find this information in the library catalogue."

    context = "\n\n".join(
        f"Title: {item['title']}\nAuthor: {item['author']}\nDescription: {item['description']}\nSubjects: {item['subjects']}"
        for item in results
    )

    prompt = (
        "You are answering from the provided library catalogue only. "
        "Do not use outside knowledge. Use the following excerpts to answer the question. "
        "If the information is missing, say that it is not available in the catalogue.\n\n"
        f"Question: {question}\n\nCatalogue excerpts:\n{context}"
    )

    api_key = os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")
    if api_key and api_key != "your_google_api_key_here" and genai is not None:
        try:
            genai.configure(api_key=api_key)
            model = genai.GenerativeModel("gemini-1.5-flash")
            response = model.generate_content(prompt)
            return response.text.strip()
        except Exception:
            pass

    return (
        "Based on the catalogue entries, the best match is: "
        + "; ".join(item["title"] for item in results if item["title"])
    )


def extract_book_text(image_path: str) -> str:
    try:
        easyocr_module = importlib.import_module("easyocr")
        Reader = easyocr_module.Reader
    except Exception:
        return ""

    reader = Reader(["en"], gpu=False)
    results = reader.readtext(image_path, detail=1, paragraph=True)
    text_parts: List[str] = []
    for item in results:
        if len(item) < 2:
            continue
        bbox, text, confidence = item
        if not text or float(confidence) < 0.3:
            continue
        cleaned = re.sub(r"\s+", " ", str(text)).strip()
        if cleaned:
            text_parts.append(cleaned)
    return " ".join(text_parts)


def identify_book(image_path: str) -> Dict[str, Any]:
    df = load_books_df()
    if df.empty:
        return {"title": "", "author": "", "description": "", "isbn": "", "subjects": "", "ocr_text": ""}

    ocr_text = extract_book_text(image_path)
    if not ocr_text:
        return {"title": "", "author": "", "description": "", "isbn": "", "subjects": "", "ocr_text": ""}

    documents = [build_document(row) for _, row in df.iterrows()]
    vectorizer = TfidfVectorizer(stop_words="english")
    matrix = vectorizer.fit_transform([ocr_text] + documents)
    similarities = cosine_similarity(matrix[0:1], matrix[1:]).flatten()
    best_index = int(np.argmax(similarities))
    score = float(similarities[best_index])

    if score < 0.05:
        return {"title": "", "author": "", "description": "", "isbn": "", "subjects": "", "ocr_text": ocr_text}

    row = df.iloc[best_index]
    return {
        "title": normalize_text(row.get("Title", "")),
        "author": normalize_text(row.get("Author", "")),
        "description": normalize_text(row.get("Description", "")),
        "isbn": normalize_text(row.get("ISBN", "")),
        "subjects": normalize_text(row.get("Subjects", "")),
        "ocr_text": ocr_text,
        "score": score,
    }


def train_popularity_model() -> Any:
    history = load_borrow_history_df()
    if history.empty:
        return None

    history = history.copy()
    history["Borrow_Date"] = pd.to_datetime(history["Borrow_Date"], errors="coerce")
    history["Month"] = history["Borrow_Date"].dt.month.fillna(1)
    borrow_counts = history.groupby("Book_ISBN").size().reset_index(name="Borrow_Count")
    history = history.merge(borrow_counts, on="Book_ISBN", how="left")
    history["High_Demand"] = (history["Borrow_Count"] > history["Borrow_Count"].quantile(0.8)).astype(int)

    feature_frame = history[["Borrow_Count", "Month", "Department", "Semester", "High_Demand"]].copy()
    feature_frame = pd.get_dummies(feature_frame, columns=["Department", "Semester"], dummy_na=False)
    feature_frame = feature_frame.dropna()

    X = feature_frame.drop(columns=["High_Demand"])
    y = feature_frame["High_Demand"]

    model = RandomForestClassifier(n_estimators=200, random_state=42)
    model.fit(X, y)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": model, "feature_columns": X.columns.tolist()}, MODEL_PATH)
    return model


def load_popularity_model() -> Any:
    if MODEL_PATH.exists():
        payload = joblib.load(MODEL_PATH)
        if isinstance(payload, dict):
            return payload
        return {"model": payload, "feature_columns": []}
    return train_popularity_model()


def predict_popular_books(top_n: int = 5) -> List[Dict[str, Any]]:
    books = load_books_df()
    history = load_borrow_history_df()
    if books.empty or history.empty:
        return []

    payload = load_popularity_model()
    if payload is None:
        return []

    if isinstance(payload, dict):
        model = payload.get("model")
        feature_columns = payload.get("feature_columns", [])
    else:
        model = payload
        feature_columns = []
    if model is None:
        return []

    borrow_counts = history.groupby("Book_ISBN").size().reset_index(name="Borrow_Count")
    summary = books[["ISBN", "Title", "Author"]].copy()
    summary = summary.rename(columns={"ISBN": "Book_ISBN"})
    summary = summary.merge(borrow_counts, on="Book_ISBN", how="left").fillna({"Borrow_Count": 0})
    summary["Month"] = 1
    summary["Department"] = "Computer Science"
    summary["Semester"] = "Semester 1"

    feature_frame = summary[["Borrow_Count", "Month", "Department", "Semester"]].copy()
    feature_frame = pd.get_dummies(feature_frame, columns=["Department", "Semester"], dummy_na=False)
    if feature_columns:
        feature_frame = feature_frame.reindex(columns=feature_columns, fill_value=0)

    probabilities = model.predict_proba(feature_frame)
    if probabilities.ndim == 2 and probabilities.shape[1] > 1:
        probabilities = probabilities[:, 1]
    else:
        probabilities = np.zeros(len(feature_frame), dtype=float)
    summary["Probability"] = probabilities
    summary = summary.sort_values("Probability", ascending=False).head(top_n)
    return [
        {
            "title": normalize_text(row.get("Title", "")),
            "author": normalize_text(row.get("Author", "")),
            "isbn": normalize_text(row.get("Book_ISBN", "")),
            "probability": float(row.get("Probability", 0.0)),
        }
        for _, row in summary.iterrows()
    ]


def add_new_book(book_data: Dict[str, Any]) -> Dict[str, Any]:
    df = load_books_df()
    new_row = {
        "Title": book_data.get("Title", ""),
        "Author": book_data.get("Author", ""),
        "Description": book_data.get("Description", ""),
        "Subjects": book_data.get("Subjects", ""),
        "ISBN": book_data.get("ISBN", ""),
        "Cover_URL": book_data.get("Cover_URL", ""),
    }
    df = pd.concat([df, pd.DataFrame([new_row])], ignore_index=True)
    df.to_csv(BOOKS_CSV, index=False)
    BOOKS_DF = df

    if FAISS_INDEX is None:
        build_vector_database()
    else:
        model = _get_embedding_model()
        if model is not None:
            try:
                embedding = model.encode([build_document(pd.Series(new_row))], convert_to_numpy=True, normalize_embeddings=True).astype("float32")
                FAISS_INDEX.add(embedding)
            except Exception:
                build_vector_database()
        else:
            build_vector_database()
        DOCUMENTS.append(build_document(pd.Series(new_row)))

    return new_row


def main() -> None:
    from web import app as flask_app

    print("Starting Smart Library Assistant...")
    print("Open http://127.0.0.1:5000 in your browser")
    flask_app.run(host="127.0.0.1", port=5000, debug=False, use_reloader=False)


if __name__ == "__main__":
    main()
