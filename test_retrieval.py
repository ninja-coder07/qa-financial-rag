import sys
import os

sys.path.append(os.path.abspath(os.path.dirname(__file__)))

from src.retrieval.retriever import Retriever


retriever = Retriever()

query = "What is KYC?"
results = retriever.retrieve(query)

for i, res in enumerate(results):
    print(f"\nResult {i+1}:\n{res[:300]}")