import sys
import os
import streamlit as st

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.rag.pipeline import RAGPipeline

st.set_page_config(page_title="Financial QA System", layout="wide")

st.title("💰 Financial Document QA System (RAG)")
st.write("Ask questions based on RBI / SEBI documents")

rag = RAGPipeline()

query = st.text_input("Enter your question:")

if st.button("Ask"):
    if query:
        with st.spinner("Thinking..."):
            answer, contexts = rag.generate_answer(query)

        st.subheader("🧠 Answer")
        st.write(answer)

        st.subheader("📄 Source Context")
        for i, ctx in enumerate(contexts):
            with st.expander(f"Chunk {i+1}"):
                st.write(ctx)