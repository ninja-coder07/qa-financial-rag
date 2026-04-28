import json
import sys
import os

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.embeddings.embedder import Embedder
from src.retrieval.vector_store import VectorStore


CHUNKS_PATH = "data/chunks/chunks.json"
EMBEDDINGS_PATH = "data/embeddings"


def run():
    print("Loading chunks...")

    with open(CHUNKS_PATH, "r") as f:
        data = json.load(f)

    texts = [item["content"] for item in data]

    print("Generating embeddings...")
    embedder = Embedder()
    embeddings = embedder.encode(texts)

    print("Building vector store...")
    vector_store = VectorStore(dim=len(embeddings[0]))
    vector_store.add(embeddings, texts)

    vector_store.save(EMBEDDINGS_PATH)

    print("✅ Embeddings + FAISS index saved!")


if __name__ == "__main__":
    run()