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
from modules.components.model_score_tracker import render_model_score_tracker
from modules.components.intermediate_performance import render_intermediate_performance
from modules.components.data_distribution_viewer import render_data_distribution_viewer

st.cache_data.clear()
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

render_model_score_tracker(selected_model)

# -------------------------------
# 📉 Intermediate Performance (Compact)
# -------------------------------
st.markdown("---")
render_intermediate_performance(df, selected_model, actual_col, pred_col, split_col)

# -------------------------------
# 📊 Data Distribution Viewer
# -------------------------------
st.markdown("---")
render_data_distribution_viewer(selected_model, arguments)

# Raw data viewer
st.markdown(
    "<h4 style='font-size:20px;'>📄 Raw Data</h4>",
    unsafe_allow_html=True
    )

st.markdown("""
    <style>
     .scroll-table-container {
        overflow: auto;
        max-height: 400px;
    }
    .custom-table {
            border-collapse: separate;  
    border-spacing: 0; 
        width: 100%;
        font-size: 12px;
    }
    .custom-table th, .custom-table td {
        border: 1px solid #0e0101;
        text-align: center;
        padding: 2px 6px;        
        background-clip: padding-box;     
    }

    .custom-table th {
        background-color: #ecebeb;
        border: 1px solid #0e0101;
        position: sticky;
        top: 0;
        z-index: 2;
             box-shadow: inset 0 -1px 0 #999;
    }</style>
""", unsafe_allow_html=True)

table_html = df.to_html(classes="custom-table", index=False)
st.markdown(f'<div class="scroll-table-container">{table_html}</div>', unsafe_allow_html=True)

# st.dataframe(
#     df.style.set_properties(**{
#         'font-size': '12px',
#         'border': '1px solid #0e0101',
#         'text-align': 'center'
#     }).set_table_styles([
#         {'selector': 'th', 'props': [('background-color', "#ecebeb")]},
#         {'selector': 'td', 'props': [('padding', '2px 6px')]},
#     ]),
#     use_container_width=True
# )
