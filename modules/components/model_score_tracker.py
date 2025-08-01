# components/model_score_tracker.py

import os
import pandas as pd
import streamlit as st
import plotly.express as px
import sqlite3

def render_model_score_tracker(selected_model: str):
    st.markdown(
    "<h4 style='font-size:28px;'>📉 Model Score Tracker</h4>",
    unsafe_allow_html=True
    )
    score_db_path = os.path.join("data", "score_tracking", selected_model, "scores.db")
    
    if os.path.exists(score_db_path):
        conn = sqlite3.connect(score_db_path)
        df_scores = pd.read_sql_query(
            "SELECT date, filename, rmse, mae, r2, rho FROM scores ORDER BY date", conn
        )
        conn.close()

        if not df_scores.empty:
            df_scores["date"] = pd.to_datetime(df_scores["date"])
            st.markdown("""
            <h4 style='font-size:18px;'>📊 Score Trends</h4>
            <style>
            .stHorizontalBlock {
                background-color: transparent !important;
                border: none !important;
                box-shadow: none !important;
            }
            </style>
        """, unsafe_allow_html=True)
            col1, col2 = st.columns(2)

            with col1:
                fig_rmse_mae = px.line(
                    df_scores,
                    x="date",
                    y=["rmse", "mae"],
                    markers=True,
                    height=250,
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
                    height=250,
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
