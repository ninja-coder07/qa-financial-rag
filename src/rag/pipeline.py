import os
import sys
import ollama

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.retrieval.retriever import HybridRetriever


class RAGPipeline:
    def __init__(self):
        self.retriever = HybridRetriever()

    def generate_answer(self, query, k=5):
        # ---------------------------
        # 🔹 Retrieve
        # ---------------------------
        results = self.retriever.retrieve(query, k)

        contexts = [r["text"] for r in results]
        scores = [r["score"] for r in results]

        # Limit context (for speed)
        top_k = min(3, len(contexts))
        context_text = "\n\n".join(contexts[:top_k])

        # ---------------------------
        # 🔹 Confidence Calculation
        # ---------------------------
        if scores:
            max_score = max(scores)
            normalized = [s / (max_score + 1e-6) for s in scores[:top_k]]
            confidence = round(sum(normalized) / len(normalized), 2)
        else:
            confidence = 0.0

        # ---------------------------
        # 🔥 LOW CONFIDENCE FALLBACK
        # ---------------------------
        if confidence < 0.3:
            context_text = ""  # allow LLM to answer generally

        # ---------------------------
        # 🔹 Prompt
        # ---------------------------
        prompt = f"""
You are a financial assistant.

Rules:
1. If relevant context is available, use it.
2. If context is weak or missing, provide a general explanation.
3. Keep answers concise and structured.

Context:
{context_text}

Question:
{query}

Answer:
"""

        # ---------------------------
        # 🔹 LLM Call
        # ---------------------------
        response = ollama.chat(
            model="llama3:instruct",
            messages=[{"role": "user", "content": prompt}]
        )

        answer = response["message"]["content"]

        return answer, contexts, confidence