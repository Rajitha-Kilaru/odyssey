import streamlit as st

def inject_local_css(file_path: str):
    with open(file_path) as f:
        css = f"<style>{f.read()}</style>"
        st.markdown(css, unsafe_allow_html=True)