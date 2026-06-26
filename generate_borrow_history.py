from __future__ import annotations

import random
from pathlib import Path

import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
BORROW_HISTORY_CSV = DATA_DIR / "borrow_history.csv"


def generate_borrow_history(records: int = 10000) -> pd.DataFrame:
    random.seed(42)
    departments = ["Computer Science", "Mechanical", "Electrical", "Business", "Arts"]
    semesters = ["Semester 1", "Semester 2", "Semester 3", "Semester 4", "Semester 5"]
    rows = []

    start_date = pd.Timestamp("2023-01-01")
    end_date = pd.Timestamp("2025-12-31")

    for i in range(records):
        student_id = f"S{i+1001:05d}"
        book_isbn = f"978{random.randint(100000000, 999999999)}"
        borrow_date = start_date + pd.to_timedelta(random.randint(0, int((end_date - start_date).days)), unit="D")
        return_date = borrow_date + pd.to_timedelta(random.randint(3, 21), unit="D")
        department = random.choice(departments)
        semester = random.choice(semesters)
        rows.append(
            {
                "Student_ID": student_id,
                "Book_ISBN": book_isbn,
                "Borrow_Date": borrow_date.strftime("%Y-%m-%d"),
                "Return_Date": return_date.strftime("%Y-%m-%d"),
                "Department": department,
                "Semester": semester,
            }
        )

    df = pd.DataFrame(rows)
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(BORROW_HISTORY_CSV, index=False)
    return df


if __name__ == "__main__":
    generate_borrow_history()
