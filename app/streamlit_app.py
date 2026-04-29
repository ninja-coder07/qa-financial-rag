import sys
import os
import streamlit as st

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.rag.pipeline import RAGPipeline
from src.fraud.fraud_analyzer import FraudAnalyzer

st.set_page_config(page_title="Financial AI System", layout="wide")

st.title("💰 Financial AI System")
st.markdown("RAG-based QA + Fraud Detection System")
st.info("Powered by FAISS + Llama 3 (Ollama) using Retrieval-Augmented Generation (RAG)")

# Create Tabs
tab1, tab2 = st.tabs(["💬 QA Assistant", "🚨 Fraud Analyzer"])

# Initialize RAG
rag = RAGPipeline()

# ---------------------------
# 💬 TAB 1: QA Assistant
# ---------------------------
with tab1:

    # Chat history
    if "messages" not in st.session_state:
        st.session_state.messages = []

    # Display chat history
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    # Input box
    if prompt := st.chat_input("Ask your question..."):

        # Add user message
        st.session_state.messages.append({"role": "user", "content": prompt})

        with st.chat_message("user"):
            st.markdown(prompt)

        # Generate response
        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                answer, contexts, confidence = rag.generate_answer(prompt)

                st.markdown(answer)
                st.markdown(f"**Confidence Score:** {confidence}")

                # Show sources
                with st.expander("📄 Sources"):
                    for i, ctx in enumerate(contexts):
                        st.markdown(f"**Source {i+1}:**")
                        st.code(ctx[:300])

        # Save assistant response
        st.session_state.messages.append({"role": "assistant", "content": answer})


# ---------------------------
# 🚨 TAB 2: Fraud Analyzer
# ---------------------------
with tab2:

    st.subheader("🚨 Fraud Transaction Analyzer")

    amount = st.number_input("Transaction Amount", value=1000)
    device = st.selectbox("Device Type", ["known", "new"])
    time = st.text_input("Transaction Time (e.g. 02:30 AM)")

    if st.button("Analyze Transaction"):
        analyzer = FraudAnalyzer()

        transaction = {
            "amount": amount,
            "device": device,
            "time": time
        }

        result = analyzer.analyze(transaction)

        st.write("### Risk Level:", result["risk"])
        st.write("### Risk Score:", result["score"])
        st.write("### Explanation:")
        st.write(result["explanation"])