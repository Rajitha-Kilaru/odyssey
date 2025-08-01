from modules.header import render_header
from modules.subheader import render_subheader
import streamlit as st

def render_main_header(selected_model, selected_file, registration_date, df):
    st.markdown("""
    <style>
    .main-header {
        background-color: #f4f4f4;            
    }
    </style>
    """, unsafe_allow_html=True)
    # Open styled div
    st.markdown('<div class="main-header">', unsafe_allow_html=True)

    # Streamlit content inside the styled div
    with st.container():
        render_header(selected_model, selected_file, registration_date)
        render_subheader(selected_file, registration_date, df)

    # Close div
    st.markdown('</div>', unsafe_allow_html=True)
