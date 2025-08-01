import os
import pandas as pd
import streamlit as st
import plotly.express as px
import streamlit.components.v1 as components

def render_data_distribution_viewer(selected_model: str, arguments: dict):
    st.markdown(
    "<h4 style='font-size:28x;'>🔢 Data Distribution Viewer</h4>",
    unsafe_allow_html=True
    )

    distribution_dir = os.path.join("data/splits", selected_model)

    try:
        latest_file = sorted(
            [f for f in os.listdir(distribution_dir) if f.endswith(".csv")]
        )[-1]
    except IndexError:
        st.warning(f"No CSV files found in `{distribution_dir}`.")
        return

    split_path = os.path.join(distribution_dir, latest_file)
    split_df = pd.read_csv(split_path)

    target_col = arguments.get(selected_model)

    if target_col in split_df.columns:
        # st.markdown(f"**File:** `{latest_file}`")
        # st.markdown(f"**Column:** `{target_col}`")

        tab1, tab2 = st.tabs([f"📈 Distribution of {target_col}", "📊 Summary Statistics"])

        with tab1:
            fig = px.histogram(
                split_df,
                x=target_col,
                nbins=40,
                title=f"Distribution of {target_col}",
                labels={target_col: target_col},
                height=350,
            )
            st.plotly_chart(fig, use_container_width=True)

        with tab2:
            summary_df = split_df[target_col].describe().to_frame()
            table_html = summary_df.to_html(classes="styled-table", border=0)

            custom_html = f"""
            <style>
                .styled-table {{
                    font-size: 12px;
                    width: 300px;
                    border-collapse: collapse;
                }}
                .styled-table th, .styled-table td {{
                    border: 1px solid #ddd;
                    padding: 4px 8px;
                    text-align: center;
                }}
                .table-wrapper {{
                    max-height: 250px;
                    max-width: 300px;
                    overflow: auto;
                    border: 1px solid #ccc;
                    padding: 8px;
                }}
            </style>
            <div class="table-wrapper">
                {table_html}
            </div>
            """
            st.markdown(
                "<h5 style='font-size:16px;font-weight:bold;margin-bottom:8px;margin-top:10px'>Summary Statistics</h5>",
                unsafe_allow_html=True
            )
            components.html(custom_html, height=250)
    else:
        st.warning(f"The expected column `{target_col}` was not found in `{latest_file}`.")
