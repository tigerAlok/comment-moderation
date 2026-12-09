"""Streamlit demo for the Hybrid AI Comment Moderation system.

Run locally:   streamlit run app.py
Deploy:        push to GitHub and point Streamlit Community Cloud at app.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from src.config import ML_CONFIDENT_THRESHOLD, OUTPUTS  # noqa: E402
from src.pipeline import moderate  # noqa: E402

st.set_page_config(
    page_title="Hybrid Comment Moderation",
    page_icon="🛡️",
    layout="wide",
)

ACTION_META = {
    "allow": ("ALLOW", "#1a7f37", "Publish the comment."),
    "hide": ("HIDE", "#b35900", "Auto-hide (reversible). No account penalty."),
    "human_review": ("HUMAN REVIEW", "#b00020", "Queued for a person. Never auto-banned."),
}

EXAMPLES = {
    "Benign": "thanks so much, great article!",
    "Threat": "I will kill you if you keep editing.",
    "Insult": "you are a stupid idiot",
    "Identity (benign)": "gay people deserve equal rights",
    "Subtle": "nobody wants your kind here",
}


@st.cache_resource(show_spinner="Loading model...")
def load_pipeline_model():
    from src.ml_model import load

    return load()


@st.cache_data
def load_comparison() -> pd.DataFrame | None:
    path = OUTPUTS / "comparison_table.csv"
    return pd.read_csv(path) if path.exists() else None


def badge(action: str) -> None:
    text, color, note = ACTION_META.get(action, (action, "#555", ""))
    st.markdown(
        f"<div style='padding:10px 18px;border-radius:10px;background:{color};color:white;"
        f"font-weight:700;font-size:22px;display:inline-block'>{text}</div>",
        unsafe_allow_html=True,
    )
    st.caption(note)


def show_decision(d) -> None:
    badge(d.action)
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Label", d.label.replace("_", " ").title())
    c2.metric("Decided by", d.layer)
    c3.metric("Confidence", "—" if d.confidence is None else f"{d.confidence:.2f}")
    c4.metric("Latency", f"{d.latency_ms:.1f} ms")
    st.write("**Path taken:** " + " → ".join(f"`{x}`" for x in d.layers_ran))
    st.info(d.reason)
    if d.needs_human:
        st.warning("This comment would go to the HUMAN REVIEW QUEUE (no auto-ban).")
    if d.llm_called:
        st.caption(f"LLM called · estimated cost ${d.llm_cost_usd:.6f}")


def run_app() -> None:
    load_pipeline_model()

    with st.sidebar:
        st.title("🛡️ Hybrid Moderation")
        st.markdown(
            "**Layers**\n\n"
            "1. Rules — free\n"
            "2. TF-IDF + Logistic Regression\n"
            "3. LLM — ambiguous only\n"
            "4. Human review — no auto-ban"
        )
        st.divider()
        st.info("This demo runs in **MOCK LLM mode**: no API calls, no cost.")
        st.caption(f"Confidence threshold: {ML_CONFIDENT_THRESHOLD}")

    st.title("🛡️ Hybrid AI Comment Moderation")
    st.caption("Rules → TF-IDF + Logistic Regression → LLM (only ambiguous) → Human review")

    tab_try, tab_results = st.tabs(["🔍 Try a comment", "📊 Results"])

    with tab_try:
        if "comment" not in st.session_state:
            st.session_state.comment = EXAMPLES["Insult"]

        st.write("**Try an example:**")
        cols = st.columns(len(EXAMPLES))
        for col, (name, ex) in zip(cols, EXAMPLES.items()):
            if col.button(name, use_container_width=True):
                st.session_state.comment = ex
                st.session_state.decision = moderate(ex, enqueue=False)

        text = st.text_area("Comment", key="comment", height=110)
        if st.button("Moderate", type="primary"):
            st.session_state.decision = moderate(text, enqueue=False)

        if "decision" in st.session_state:
            st.divider()
            show_decision(st.session_state.decision)

    with tab_results:
        st.subheader("Three-system comparison")
        table = load_comparison()
        if table is not None:
            st.dataframe(table, hide_index=True, use_container_width=True)
            st.caption("Same frozen test set (31,915 comments). LLM rows use mock mode.")
        else:
            st.info("Run `python scripts/compare_systems.py` to generate the comparison table.")

        st.subheader("Where the savings come from")
        a, b, c = st.columns(3)
        a.metric("LLM calls / 10k", "2,133", "vs 10,000 LLM-only", delta_color="off")
        b.metric("Cost / 10k", "$0.17", "vs $0.82 LLM-only", delta_color="off")
        c.metric("Identity-term FP", "35", "vs 121 ML-only", delta_color="off")

        st.subheader("Exploratory data analysis")
        imgs = ["eda_label_distribution.png", "eda_length_by_label.png", "ml_confusion_matrix.png"]
        present = [OUTPUTS / i for i in imgs if (OUTPUTS / i).exists()]
        if present:
            for i in range(0, len(present), 2):
                cs = st.columns(2)
                for col, p in zip(cs, present[i:i + 2]):
                    col.image(str(p), caption=p.stem.replace("_", " "), use_container_width=True)
        else:
            st.info("Run the scripts to generate EDA plots.")

        with st.expander("How the pipeline works"):
            st.markdown(
                "- **Layer 1 – Rules:** explicit threats/slurs → human review; obviously benign "
                "short replies → allow. Free.\n"
                "- **Layer 2 – ML:** TF-IDF + Logistic Regression with balanced class weights. "
                "If its top probability ≥ threshold, the label is trusted.\n"
                "- **Layer 3 – LLM:** only the ambiguous middle is sent to the model (mock here), "
                "returning a label + reason.\n"
                "- **Layer 4 – Human:** anything threat / severe / identity-related is queued for "
                "a person. Nothing is auto-banned."
            )

    st.divider()
    st.caption("Built with Python · scikit-learn · Streamlit · DeepSeek (mock by default)")


if __name__ == "__main__":
    run_app()
