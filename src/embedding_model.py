import json
import pickle
import os
from sentence_transformers import SentenceTransformer

# Output folder
os.makedirs("embeddings", exist_ok=True)

print("📌 Loading SHL assessments...")
with open("data/processed/shl_assessments.json", "r", encoding="utf-8") as f:
    data = json.load(f)

texts = [f"{x['name']} {x.get('description','')}" for x in data]

print("📌 Loading MiniLM embedding model...")
model = SentenceTransformer("all-MiniLM-L6-v2")

print("📌 Generating embeddings...")
vectors = model.encode(texts, show_progress_bar=True)

pickle.dump(vectors, open("embeddings/assessment_embeddings.pkl", "wb"))

print("✅ Saved: embeddings/assessment_embeddings.pkl")
print("🎉 Done!")
