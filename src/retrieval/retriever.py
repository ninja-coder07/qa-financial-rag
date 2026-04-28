from src.embeddings.embedder import Embedder
from src.retrieval.vector_store import VectorStore


class Retriever:
    def __init__(self, path="data/embeddings"):
        self.embedder = Embedder()
        self.vector_store = VectorStore(dim=384)
        self.vector_store.load(path)

    def retrieve(self, query, k=5):
        query_embedding = self.embedder.encode([query])
        return self.vector_store.search(query_embedding, k)