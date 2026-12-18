"""Local Streamlit care desk; it does not start a server or contact a network."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import streamlit as st

from guards import guard
from mock_llm import FALLBACK, REFUSAL
from rag import answer_for, build_chunks

ROOT = Path(__file__).resolve().parent


@st.cache_resource
def load_chunk_store():
    articles = pd.read_csv(ROOT / "data" / "kb_articles.csv")
    return build_chunks(articles)[0]


st.title("Airtel Care and Retention Desk")
if "history" not in st.session_state:
    st.session_state.history = []

question = st.text_input("Ask the care desk", key="question")
if st.button("Ask", key="ask"):
    decision = guard(question)
    if decision != "allow":
        outcome = f"Blocked: {decision}"
        st.warning(outcome)
    else:
        config = json.loads((ROOT / "outputs" / "rag_choice.json").read_text(encoding="utf-8"))
        answer, _ = answer_for(
            question, load_chunk_store(), int(config["k"]), float(config["threshold"])
        )
        outcome = answer
        if answer in (FALLBACK, REFUSAL):
            st.error(answer)
        else:
            st.success(answer)
    st.session_state.history.append({"question": question, "outcome": outcome})

st.sidebar.markdown("### Recent questions")
for item in st.session_state.history:
    st.sidebar.markdown(f"- **{item['question']}** — {item['outcome']}")
st.sidebar.divider()
