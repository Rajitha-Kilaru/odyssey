import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
from workflows.visualization import parity  

def plot_parity(x, y, title):
    fig, ax = plt.subplots(figsize=(7, 1.4))  # Small figure
    val_range = max(x.max(), y.max()) - min(x.min(), y.min())
    max_val = max(x.max(), y.max())
    score_pos = (max_val - 0.1 * val_range, max_val + 0.05 * val_range)

    # Pass custom score font size here
    parity(x, y, scores=True, scores_text_pos=score_pos, ax=ax)

    ax.set_xlabel("Actual", fontsize=4)
    ax.set_ylabel("Predicted", fontsize=4)
    ax.set_title(title, fontsize=4)
    ax.tick_params(axis="both", labelsize=4)
    plt.tight_layout(pad=1)
    return fig

def render_intermediate_performance(df: pd.DataFrame, selected_model: str, actual_col: str, pred_col: str, split_col: str = None):
    st.markdown(
    "<h4 style='font-size:28px;'>📊 Intermediate Performance</h4>",
    unsafe_allow_html=True
    )
    if split_col:
        for split_value in df[split_col].unique():
            sub_df = df[df[split_col] == split_value]
            combined_df = pd.DataFrame({
                "actual": sub_df[actual_col],
                "predicted": sub_df[pred_col]
            }).dropna()
            st.write("Min Actual:", combined_df["actual"].min())
            st.write("Max Actual:", combined_df["actual"].max())
            st.write("Min Predicted:", combined_df["predicted"].min())
            st.write("Max Predicted:", combined_df["predicted"].max())
            print("Min Actual:", combined_df["actual"].min())
            print("Max Actual:", combined_df["actual"].max())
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
