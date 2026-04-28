import os
import json

from src.ingestion.pdf_loader import load_all_pdfs
from src.processing.text_cleaning import clean_text
from src.processing.chunking import chunk_text


RAW_DOCS_PATH = "data/raw_docs"
CHUNKS_PATH = "data/chunks/chunks.json"


def run():
    print("Loading PDFs...")
    docs = load_all_pdfs(RAW_DOCS_PATH)

    all_chunks = []

    for doc in docs:
        cleaned = clean_text(doc["text"])
        chunks = chunk_text(cleaned)

        for chunk in chunks:
            all_chunks.append({
                "source": doc["file_name"],
                "content": chunk
            })

    os.makedirs("data/chunks", exist_ok=True)

    with open(CHUNKS_PATH, "w") as f:
        json.dump(all_chunks, f, indent=2)

    print(f"Saved {len(all_chunks)} chunks!")


if __name__ == "__main__":
    run()