import faiss
import numpy as np
import json
import os


class VectorStore:
    def __init__(self, dim):
        self.index = faiss.IndexFlatL2(dim)
        self.texts = []

    def add(self, embeddings, texts):
        self.index.add(np.array(embeddings).astype("float32"))
        self.texts.extend(texts)

    def save(self, path):
        os.makedirs(path, exist_ok=True)

        faiss.write_index(self.index, os.path.join(path, "faiss.index"))

        with open(os.path.join(path, "texts.json"), "w") as f:
            json.dump(self.texts, f, indent=2)

    def load(self, path):
        self.index = faiss.read_index(os.path.join(path, "faiss.index"))

        with open(os.path.join(path, "texts.json"), "r") as f:
            self.texts = json.load(f)

    def search(self, query_embedding, k=5):
        D, I = self.index.search(query_embedding, k)

        results = []
        for idx, dist in zip(I[0], D[0]):
            text = self.texts[idx]
            score = 1 / (1 + dist)  # convert distance → similarity

            results.append({
                "text": text,
                "score": float(score)
            })

        return results