from __future__ import annotations

import os
import uuid
from pathlib import Path
from flask import Flask, render_template, request, redirect, url_for

from app import (
    add_new_book,
    answer_question,
    identify_book,
    predict_popular_books,
)

BASE_DIR = Path(__file__).resolve().parent
UPLOADS_DIR = BASE_DIR / "uploads"
UPLOADS_DIR.mkdir(parents=True, exist_ok=True)

app = Flask(__name__)
app.config["UPLOAD_FOLDER"] = str(UPLOADS_DIR)
app.config["MAX_CONTENT_LENGTH"] = 16 * 1024 * 1024


@app.route("/", methods=["GET", "POST"])
def index():
    message = ""
    if request.method == "POST":
        action = request.form.get("action", "analyze")

        if action == "add_book":
            book_data = {
                "Title": request.form.get("title", "").strip(),
                "Author": request.form.get("author", "").strip(),
                "Description": request.form.get("description", "").strip(),
                "Subjects": request.form.get("subjects", "").strip(),
                "ISBN": request.form.get("isbn", "").strip(),
                "Cover_URL": request.form.get("cover_url", "").strip(),
            }
            if any(book_data.values()):
                add_new_book(book_data)
                message = "New book added successfully."
            else:
                message = "Please fill in at least one field to add a book."
        else:
            image_file = request.files.get("book_image")
            question = request.form.get("question", "").strip()
            uploaded_path = None

            if image_file and image_file.filename:
                extension = Path(image_file.filename).suffix or ".jpg"
                uploaded_path = UPLOADS_DIR / f"{uuid.uuid4().hex}{extension}"
                image_file.save(uploaded_path)

            identified = {}
            ocr_text = ""
            answer = ""
            predicted = []

            if uploaded_path and uploaded_path.exists():
                identified = identify_book(str(uploaded_path))
                ocr_text = identified.get("ocr_text", "")

            if question:
                answer = answer_question(question)

            predicted = predict_popular_books(top_n=5)
            return render_template(
                "index.html",
                identified=identified,
                ocr_text=ocr_text,
                answer=answer,
                predicted=predicted,
                question=question,
                message=message,
            )

    predicted = predict_popular_books(top_n=5)
    return render_template(
        "index.html",
        identified={},
        ocr_text="",
        answer="",
        predicted=predicted,
        question="",
        message=message,
    )


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False, use_reloader=False)
