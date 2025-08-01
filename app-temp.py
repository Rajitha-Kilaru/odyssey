import streamlit as st
import pandas as pd
import os
import sys
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime
import plotly.express as px
import sqlite3
from modules.header import render_header
from modules.sidebar import render_sidebar
from modules.subheader import render_subheader
from modules.main_header import render_main_header
from utils.css import inject_local_css


# Add external libraries
modules = [
    "/efs/home/muammar.elkhatib/git/workflows/",
]
for m in modules:
    sys.path.append(m)

# Import parity plot function
from workflows.visualization import parity

# Set global seaborn style
font_scale = 0.6
sns.set(
    rc={"figure.figsize": (5, 5)},
    palette="Set2_r",
    context="talk",
    style="white",
    font_scale=font_scale,
)

st.markdown("""
<style>
    .stMainBlockContainer {
        max-width: none;
        padding: 1.7rem 4rem 10rem;
        width: 100%;
    }
</style>
""", unsafe_allow_html=True)
selected_model, selected_file, model_results, arguments, extract_date_from_filename = render_sidebar()
# Pull data for selection
df = model_results[selected_model][selected_file]
actual_col = arguments[selected_model]
pred_col = "predictions"
split_col = next(
    (col for col in df.columns if col.lower() in ["split", "set", "split_type"]), None
)
registration_date = extract_date_from_filename(selected_file)

# Main content
render_header(selected_model, selected_file, registration_date)

render_subheader(selected_file, registration_date, df)

# render_main_header(selected_model,selected_file,registration_date,df)

# -------------------------------
# 📉 Model Score Tracker (Compact)
# -------------------------------
st.markdown("---")
st.markdown('<h4 style="font-size:28px;"> 📉 Model Score Tracker</h4>', unsafe_allow_html=True )

score_db_path = os.path.join("data", "score_tracking", selected_model, "scores.db")
if os.path.exists(score_db_path):
    conn = sqlite3.connect(score_db_path)
    df_scores = pd.read_sql_query(
        "SELECT date, filename, rmse, mae, r2, rho FROM scores ORDER BY date", conn
    )
    conn.close()

    if not df_scores.empty:
        df_scores["date"] = pd.to_datetime(df_scores["date"])
        st.markdown('<h3 style="font-size:22px;"> 📊 Score Trends</h3>', unsafe_allow_html=True )

        col1, col2 = st.columns(2)

        with col1:
            fig_rmse_mae = px.line(
                df_scores,
                x="date",
                y=["rmse", "mae"],
                markers=True,
                height=200,
                title="RMSE & MAE Over Time",
                labels={"value": "Score", "date": "Date", "variable": "Metric"},
            )
            fig_rmse_mae.update_layout(margin=dict(t=40, b=10))
            st.plotly_chart(fig_rmse_mae, use_container_width=True)

        with col2:
            fig_r2 = px.line(
                df_scores,
                x="date",
                y="r2",
                markers=True,
                height=200,
                title="R² Over Time",
                labels={"r2": "R²", "date": "Date"},
            )
            fig_r2.update_layout(margin=dict(t=40, b=10))
            st.plotly_chart(fig_r2, use_container_width=True)

        # Compact Table View
        with st.expander("📋 Show Score Table"):
            st.dataframe(df_scores, use_container_width=True)
    else:
        st.info("No scores found yet for this model.")
else:
    st.info(f"No score database found for `{selected_model}`.")

### Body
# Compact layout
st.markdown('<h4 style="font-size:28px;">📊 Intermediate Performance</h4>', unsafe_allow_html=True)

# Function to plot parity
def plot_parity(x, y, title):
    fig, ax = plt.subplots(figsize=(8, 1.5))  # Smaller height
    val_range = max(x.max(), y.max()) - min(x.min(), y.min())
    max_val = max(x.max(), y.max())
    score_pos = (max_val - 0.1 * val_range, max_val + 0.05 * val_range)

    parity(x, y, scores=True, scores_text_pos=score_pos, ax=ax)
    ax.set_xlabel("Actual", fontsize=6)
    ax.set_ylabel("Predicted", fontsize=6)
    ax.set_title(title, fontsize=8)
    ax.tick_params(axis="both", labelsize=4)
    plt.tight_layout(pad=0.5)
    return fig

# Plot
if split_col:
    for split_value in df[split_col].unique():
        sub_df = df[df[split_col] == split_value]
        combined_df = pd.DataFrame({
            "actual": sub_df[actual_col],
            "predicted": sub_df[pred_col]
        }).dropna()

        fig = plot_parity(
            combined_df["actual"],
            combined_df["predicted"],
            f"{selected_model} – {split_value} Set ({len(combined_df)} samples)"
        )
        st.pyplot(fig)
else:
    combined_df = pd.DataFrame({
        "actual": df[actual_col],
        "predicted": df[pred_col]
    }).dropna()

    fig = plot_parity(
        combined_df["actual"],
        combined_df["predicted"],
        f"{selected_model} – All Data ({len(combined_df)} samples)"
    )
    st.pyplot(fig)

# -------------------------------
# 📊 Data Distribution Viewer
# -------------------------------
st.markdown("---")
st.markdown('<h4 style="font-size:28px;"> 🔢 Data Distribution Viewer</h4>', unsafe_allow_html=True )


# get the split file for the current selected_model
distribution_dir = os.path.join("data/splits", selected_model)
latest_file = sorted([f for f in os.listdir(distribution_dir) if f.endswith(".csv")])[-1]
split_path = os.path.join(distribution_dir, latest_file)
split_df = pd.read_csv(split_path)
target_col = arguments.get(selected_model)

if target_col in split_df.columns:
    st.markdown(f"**File:** `{latest_file}`")
    st.markdown(f"**Column:** `{target_col}`")

    col1, col2 = st.columns([3, 1])  # wider chart column

    with col1:
        fig = px.histogram(
            split_df,
            x=target_col,
            nbins=40,
            title=f"Distribution of `{target_col}`",
            labels={target_col: target_col},
        )
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        st.markdown("### 📊 Summary Statistics")
        st.dataframe(split_df[target_col].describe().to_frame(), use_container_width=True)
else:
    st.warning(f"The expected column `{target_col}` was not found in `{latest_file}`.")

# Raw data viewer
st.markdown("## 📄 Raw Data")
st.dataframe(df)
