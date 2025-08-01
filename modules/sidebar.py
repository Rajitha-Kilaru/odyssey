# modules/dashboard/sidebar.py

import streamlit as st
import os
import pandas as pd
from datetime import datetime

# Define model-to-column mapping here (or pass in as an argument)
arguments = {
    "logd": "LogD",
    "logs": "THERMO_SOL_PH_74 (ug/mL)_log10",
}

def ensure_unique_columns(columns):
    seen = {}
    new_cols = []
    for col in columns:
        clean = col.strip()
        if clean in seen:
            seen[clean] += 1
            new_cols.append(f"{clean}_{seen[clean]}")
        else:
            seen[clean] = 0
            new_cols.append(clean)
    return new_cols

def extract_date_from_filename(filename):
    try:
        date_str = filename.split("_")[0]
        return datetime.strptime(date_str, "%Y%m%d").strftime("%b %d, %Y")
    except Exception:
        return "Unknown Date"

def render_sidebar(base_results_dir="data/results"):
    st.sidebar.title("📂 Select Model & File")

    model_results = {}

    for model_name, actual_col in arguments.items():
        model_dir = os.path.join(base_results_dir, model_name)
        if not os.path.isdir(model_dir):
            continue

        csvs = [f for f in os.listdir(model_dir) if f.endswith(".csv")]
        model_data = {}

        for csv_file in csvs:
            file_path = os.path.join(model_dir, csv_file)
            df = pd.read_csv(file_path)
            df.columns = ensure_unique_columns(df.columns)

            if actual_col not in df.columns or "predictions" not in df.columns:
                continue

            df["__source_file__"] = csv_file
            df["__model_name__"] = model_name
            model_data[csv_file] = df

        if model_data:
            model_results[model_name] = model_data

    if not model_results:
        st.error("❌ No valid model result files found.")
        st.stop()

    selected_model = st.sidebar.selectbox("Model", list(model_results.keys()))
    model_files = list(model_results[selected_model].keys())
    selected_file = st.sidebar.selectbox("Result File", model_files)

    return selected_model, selected_file, model_results, arguments, extract_date_from_filename
