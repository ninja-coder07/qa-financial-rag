import sys
import os
import streamlit as st
import time
import random

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.rag.pipeline import RAGPipeline
from src.fraud.fraud_analyzer import FraudAnalyzer

st.set_page_config(page_title="Financial AI Assistance", layout="wide")

# ---------------------------
# SESSION INIT
# ---------------------------
if "messages" not in st.session_state:
    st.session_state.messages = []

# ---------------------------
# SIDEBAR
# ---------------------------
with st.sidebar:
    st.title("💰 Financial AI")

    if st.button("➕ New Chat"):
        st.session_state.messages = []
        st.rerun()

    st.markdown("---")
    st.markdown("### Features")
    st.markdown("- Financial QA (RAG)")
    st.markdown("- Fraud Analyzer (Advanced)")
    st.markdown("- Confidence Scoring")

# ---------------------------
# TABS
# ---------------------------
tab1, tab2 = st.tabs(["💬 Chat", "🚨 Fraud Analyzer"])

rag = RAGPipeline()

# ---------------------------
# 💬 CHAT TAB
# ---------------------------
with tab1:

    chat_container = st.container()

    # Display chat history
    with chat_container:
        for msg in st.session_state.messages:
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])

    # Input (bottom)
    prompt = st.chat_input("Ask your question...")

    if prompt:

        st.session_state.messages.append({"role": "user", "content": prompt})

        with chat_container:
            with st.chat_message("user"):
                st.markdown(prompt)

        with chat_container:
            with st.chat_message("assistant"):
                placeholder = st.empty()
                full_response = ""

                with st.spinner("Thinking..."):
                    answer, contexts, confidence = rag.generate_answer(prompt)

                # Streaming effect
                for word in answer.split():
                    full_response += word + " "
                    placeholder.markdown(full_response)
                    time.sleep(0.01)

                st.markdown(f"**Confidence:** {confidence}")

                with st.expander("📄 Sources"):
                    for ctx in contexts[:3]:
                        st.code(ctx[:300])

        st.session_state.messages.append(
            {"role": "assistant", "content": full_response}
        )

# ---------------------------
# 🚨 FRAUD TAB (FINAL UX)
# ---------------------------
with tab2:

    st.subheader("🚨 Fraud Analyzer (Advanced)")

    col1, col2, col3 = st.columns(3)

    # Column 1
    with col1:
        amount = st.number_input("Transaction Amount", value=1000)
        device = st.selectbox("Device", ["known", "new"])

    # Column 2 (TIME FIXED HERE)
    with col2:

        col_time1, col_time2 = st.columns(2)

        with col_time1:
            time_base = [
                f"{h:02d}:{m:02d}"
                for h in range(1, 13)
                for m in (0, 15, 30, 45)
            ]
            time_selected = st.selectbox("Time", time_base)

        with col_time2:
            period = st.selectbox("AM / PM", ["AM", "PM"])

        # Final time string
        time_input = f"{time_selected} {period}"

        transactions_last_1hr = st.number_input(
            "Transactions (last 1hr)", value=1
        )

    # Column 3
    with col3:
        account_age_slab = st.selectbox(
            "Account Age",
            ["new (<7 days)", "mid (7-90 days)", "old (>90 days)"]
        )

        location = st.selectbox("Location", ["known", "new"])

    if st.button("Analyze Transaction"):

        # ---------------------------
        # Account Age (REALISTIC FIX)
        # ---------------------------
        if "new" in account_age_slab:
            account_age_days = random.randint(1, 6)
        elif "mid" in account_age_slab:
            account_age_days = random.randint(7, 90)
        else:
            account_age_days = random.randint(91, 365)

        # Transaction Object
        transaction = {
            "amount": amount,
            "device": device,
            "time": time_input,
            "transactions_last_1hr": transactions_last_1hr,
            "location": location,
            "account_age_days": account_age_days
        }

        analyzer = FraudAnalyzer()
        result = analyzer.analyze(transaction)

        # ---------------------------
        # RESULTS
        # ---------------------------
    
        st.success(f"Risk Level: {result['risk']}")
        st.info(f"Risk Score: {result['score']}")

        st.markdown("### 🚨 Fraud Type")
        st.warning(result["fraud_type"])

        st.markdown("### 🧠 Explanation")
        st.write(result["explanation"])