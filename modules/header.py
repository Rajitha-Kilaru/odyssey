# modules/dashboard/header.py

import streamlit as st

def render_header(selected_model: str, selected_file: str, registration_date: str):
    """Render a styled header section with gradient background and metadata."""

    # Inject CSS once (only once per session ideally)
    st.markdown("""
        <style>
        .scientific-header {
            background: linear-gradient(90deg, #1e3a8a 0%, #3b82f6 100%);
            text-align: center;
            color: white;
            padding: 1rem;
            border-radius: 0.5rem;
        }
        .scientific-header h1 {
            margin: 0;
            font-size: 1.8rem;
        }
        .scientific-header p {
            margin: 0.3rem 0 0 0;
            font-size: 1rem;
        }
        </style>
    """, unsafe_allow_html=True)

    # Render the styled HTML block
    st.markdown(f"""
        <div class="scientific-header">
            <h1>🧪 ADMET Dashboard – {selected_model}</h1>
        </div>
    """, unsafe_allow_html=True)
