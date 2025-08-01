import streamlit as st

def render_subheader(selected_file: str, registration_date: str, df):
    # CSS styling for code formatting
    st.markdown("""
        <style>
        [data-testid="stHorizontalBlock"] {
            border: 1px solid #d3d3d3;
            border-radius: 8px;
            padding-left: 1rem;
            background-color: #f9f9f9;
            box-shadow: 2px 2px 5px rgba(0,0,0,0.05);
            align-items: center;
        }
        .stMarkdown p {
            margin-bottom: 1rem;
        }
        .stElementContainer  .stDownloadButton button {
            border: none;
            background: transparent;
            padding: 0;
        }
        </style>
    """, unsafe_allow_html=True)

    # Three-column layout
    col1, col2, col3 = st.columns([3, 3, 2])

    with col1:
        st.markdown(f"📁 File: <span class='subheader-code'>{selected_file}</span>", unsafe_allow_html=True)

    with col2:
        st.markdown(f"📅 Registered: {registration_date}", unsafe_allow_html=True)

    with col3:
        st.download_button(
            label="📥 Download Dataset",
            data=df.to_csv(index=False),
            file_name=selected_file,
            mime="text/csv",
            key="download_button"
        )
