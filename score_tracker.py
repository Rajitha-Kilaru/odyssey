import os
import re
import pandas as pd
import sqlite3
from datetime import datetime
from pathlib import Path
import sys

# Add local library paths
modules = [
    "/efs/home/muammar.elkhatib/git/workflows/",
]
for m in modules:
    sys.path.append(m)

# Import parity function
from workflows.visualization import parity

# Base paths
RESULTS_DIR = "data/results"
SCORES_DIR = "data/score_tracking"

# Arguments from app.py
arguments = {
    "logd": "LogD",
    "logs": "THERMO_SOL_PH_74 (ug/mL)_log10",
}

# Regex for extracting date from filename (YYYYMMDD)
FILENAME_DATE_RE = re.compile(r"(\d{8})")


def extract_date(filename):
    match = FILENAME_DATE_RE.search(filename)
    if match:
        try:
            return datetime.strptime(match.group(1), "%Y%m%d").date()
        except Exception:
            return None
    return None


def process_model(model_name, model_path, actual_col):
    print(f"\n📦 Processing model: {model_name}")
    db_dir = os.path.join(SCORES_DIR, model_name)
    os.makedirs(db_dir, exist_ok=True)
    db_path = os.path.join(db_dir, "scores.db")

    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()

    cursor.execute(
        """
        CREATE TABLE IF NOT EXISTS scores (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            date TEXT,
            filename TEXT,
            rmse REAL,
            mae REAL,
            r2 REAL,
            rho REAL,
            UNIQUE(date, filename)
        )
        """
    )

    for fname in os.listdir(model_path):
        if not fname.endswith(".csv"):
            continue

        file_path = os.path.join(model_path, fname)
        date = extract_date(fname)
        if not date:
            print(f"⏭️ Skipping {fname} (no valid date)")
            continue

        # Skip if already scored
        cursor.execute(
            """
            SELECT 1 FROM scores WHERE date = ? AND filename = ?
            """,
            (str(date), fname),
        )
        if cursor.fetchone():
            print(f"🔁 Skipping {fname} (already scored on {date})")
            continue

        try:
            df = pd.read_csv(file_path)
            df.columns = [
                col.strip() for col in df.columns
            ]  # Strip whitespace from column names

            if actual_col not in df.columns:
                print(f"⚠️ Actual column '{actual_col}' not found in {fname}")
                continue

            pred_col = [col for col in df.columns if "pred" in col.lower()]
            if not pred_col:
                print(f"⚠️ Missing predicted column in {fname}")
                continue

            valid = df[[actual_col, pred_col[0]]].dropna()
            if valid.empty:
                print(f"⚠️ No valid rows in {fname} after dropping NaNs")
                continue

            _, scores_dict = parity(
                valid[actual_col],
                valid[pred_col[0]],
                return_scores=True,
                scores_only=True,
            )

            if not isinstance(scores_dict, dict):
                print(f"⚠️ Unexpected return from parity() in {fname}: {scores_dict}")
                continue

            cursor.execute(
                """
                INSERT INTO scores (date, filename, rmse, mae, r2, rho)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    str(date),
                    fname,
                    scores_dict.get("RMSE"),
                    scores_dict.get("MAE"),
                    scores_dict.get("R2"),
                    scores_dict.get("rho"),
                ),
            )

            print(f"✅ Scored {fname}: {scores_dict}")

        except Exception as e:
            print(f"❌ Error processing {fname}: {e}")

    conn.commit()
    conn.close()


def main():
    if not os.path.exists(RESULTS_DIR):
        print("❌ No results directory found.")
        return

    for model_name, actual_col in arguments.items():
        model_dir = os.path.join(RESULTS_DIR, model_name)
        if os.path.isdir(model_dir):
            process_model(model_name, model_dir, actual_col)


if __name__ == "__main__":
    main()
