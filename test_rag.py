import sys
import os

sys.path.append(os.path.abspath(os.path.dirname(__file__)))

from src.rag.pipeline import RAGPipeline

rag = RAGPipeline()

query = "What is KYC?"

answer, contexts = rag.generate_answer(query)

print("\n🧠 Answer:\n", answer)

print("\n📄 Sources:\n")
for i, ctx in enumerate(contexts):
    print(f"\nSource {i+1}:\n{ctx[:200]}")