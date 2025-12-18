from fastapi import FastAPI
from pydantic import BaseModel
import traceback

from src.recommender import SHLRecommender

app = FastAPI(title="SHL Assessment Recommendation API")

# Load recommender ONCE at startup
recommender = SHLRecommender()

class RecommendRequest(BaseModel):
    query: str
    top_k: int = 10

@app.get("/health")
def health():
    return {"status": "healthy"}

@app.post("/recommend")
def recommend(req: RecommendRequest):
    try:
        results = recommender.recommend(req.query, top_k=req.top_k)
        return {"recommended_assessments": results}
    except Exception as e:
        print("❌ ERROR IN /recommend")
        traceback.print_exc()
        return {"error": str(e)}
