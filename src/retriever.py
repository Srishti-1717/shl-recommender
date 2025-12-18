import json
import faiss
import numpy as np
from sentence_transformers import SentenceTransformer


class SHLRetriever:
    def __init__(
        self,
        data_path="data/processed/shl_assessments.json",
        index_path="embeddings/faiss_index.bin",
    ):
        # Load assessments
        with open(data_path, "r", encoding="utf-8") as f:
            self.assessments = json.load(f)

        # Load FAISS index
        self.index = faiss.read_index(index_path)

        # Load embedding model
        self.model = SentenceTransformer("all-MiniLM-L6-v2")

    def retrieve(self, query, top_k=5):
        query_embedding = self.model.encode([query])
        query_embedding = np.array(query_embedding).astype("float32")

        distances, indices = self.index.search(query_embedding, top_k)

        results = []
        for idx in indices[0]:
            if idx < len(self.assessments):
                results.append(self.assessments[idx])

        return results
