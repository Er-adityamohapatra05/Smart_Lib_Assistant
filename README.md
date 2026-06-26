# Smart Library Assistant

A small Flask-based library assistant that can:

- extract text from a book cover image using EasyOCR
- identify a matching book from the catalogue
- answer library questions with a RAG-style retrieval workflow
- predict high-demand books from borrow history

## Setup

1. Create and activate a Python virtual environment.
2. Install dependencies:
   `pip install -r requirements.txt`
3. Add a Google API key to the `.env` file as `GOOGLE_API_KEY`.
4. Run the app:
   `python web.py`
