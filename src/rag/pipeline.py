import os
import sys
import ollama

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.retrieval.retriever import Retriever


class RAGPipeline:
    def __init__(self):
        self.retriever = Retriever()

    def generate_answer(self, query, k=5):
        contexts = self.retriever.retrieve(query, k)
        context_text = "\n\n".join(contexts)

        prompt = f"""
You are a financial assistant. Answer ONLY using the context.

Context:
{context_text}

Question:
{query}

Answer:
"""

        response = ollama.chat(
            model="llama3",
            messages=[{"role": "user", "content": prompt}]
        )

        return response['message']['content'], contexts