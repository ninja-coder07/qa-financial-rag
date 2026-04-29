import json
from rank_bm25 import BM25Okapi
from src.embeddings.embedder import Embedder
from src.retrieval.vector_store import VectorStore


class HybridRetriever:
    def __init__(self, path="data/embeddings"):
        self.embedder = Embedder()
        self.vector_store = VectorStore(dim=384)
        self.vector_store.load(path)

        # Load texts
        with open(f"{path}/texts.json", "r") as f:
            self.texts = json.load(f)

        # Prepare BM25
        tokenized_corpus = [text.lower().split() for text in self.texts]
        self.bm25 = BM25Okapi(tokenized_corpus)

    def retrieve(self, query, k=5):
        k_large = 8

        # ---------------------------
        # 🔹 Semantic Search
        # ---------------------------
        query_embedding = self.embedder.encode([query])
        semantic_results = self.vector_store.search(query_embedding, k_large)

        semantic_texts = [r["text"] for r in semantic_results]

        # ---------------------------
        # 🔹 Keyword Search (BM25)
        # ---------------------------
        tokenized_query = query.lower().split()
        keyword_scores = self.bm25.get_scores(tokenized_query)

        top_keyword_idx = sorted(
            range(len(keyword_scores)),
            key=lambda i: keyword_scores[i],
            reverse=True
        )[:k_large]

        keyword_texts = [self.texts[i] for i in top_keyword_idx]

        # ---------------------------
        # 🔥 SHORT QUERY HANDLING
        # ---------------------------
        if len(query.split()) <= 3:
            combined = semantic_texts
        else:
            combined = []
            seen = set()

            for text in semantic_texts + keyword_texts:
                if text not in seen:
                    combined.append(text)
                    seen.add(text)

        # ---------------------------
        # 🔹 Re-ranking (keyword overlap)
        # ---------------------------
        def score(text):
            return sum(1 for word in tokenized_query if word in text.lower())

        ranked = sorted(combined, key=score, reverse=True)

        # ---------------------------
        # 🔹 Final Output Format
        # ---------------------------
        results = []
        for text in ranked[:k]:
            results.append({
                "text": text,
                "score": score(text)
            })

        # ---------------------------
        # 🔹 Fallback (semantic only)
        # ---------------------------
        if not results:
            results = [
                {"text": r["text"], "score": 1.0}
                for r in semantic_results[:k]
            ]

        return results