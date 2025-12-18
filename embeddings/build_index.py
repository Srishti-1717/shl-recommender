import json
import os
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer


DATA_PATH = "data/processed/shl_assessments.json"
INDEX_PATH = "embeddings/faiss_index.bin"


def main():
    # Load SHL assessments
    with open(DATA_PATH, "r", encoding="utf-8") as f:
        assessments = json.load(f)

    print(f"Loaded {len(assessments)} assessments")

    # Prepare text for embeddings
    texts = []
    for a in assessments:
        text = f"""
        Assessment name: {a.get('name', '')}
        Description: {a.get('description', '')}
        Test type: {' '.join(a.get('test_type', []))}
        """
        texts.append(text.strip())

    # Load embedding model
    model = SentenceTransformer("all-MiniLM-L6-v2")

    # Generate embeddings
    embeddings = model.encode(
        texts,
        show_progress_bar=True,
        convert_to_numpy=True
    ).astype("float32")

    # Create FAISS index
    dim = embeddings.shape[1]
    index = faiss.IndexFlatL2(dim)
    index.add(embeddings)

    os.makedirs("embeddings", exist_ok=True)
    faiss.write_index(index, INDEX_PATH)

    print("✅ FAISS index built and saved at:", INDEX_PATH)


if __name__ == "__main__":
    main()
