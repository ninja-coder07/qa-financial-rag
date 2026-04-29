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

        # ---------------------------
        # 🔹 Limit Context (speed)
        # ---------------------------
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
        # 🔥 SMART ROUTING (IMPORTANT)
        # ---------------------------
        use_context = True

        # Conditions where retrieval is weak
        if confidence < 0.3 or len(context_text.strip()) < 50:
            use_context = False

        # ---------------------------
        # 🔹 Prompt Selection
        # ---------------------------
        if use_context:
            prompt = f"""
You are a financial assistant.

Use ONLY the provided context to answer.
Keep the answer concise and structured.

Context:
{context_text}

Question:
{query}

Answer:
"""
        else:
            prompt = f"""
You are a financial expert.

Answer the question clearly and concisely using your knowledge.
If relevant, include financial context.

Question:
{query}

Answer:
"""
            # Adjust confidence for general answers
            confidence = 0.5

        # ---------------------------
        # 🔹 LLM Call
        # ---------------------------
        response = ollama.chat(
            model="llama3:instruct",
            messages=[{"role": "user", "content": prompt}]
        )

        answer = response["message"]["content"]

        return answer, contexts, confidence