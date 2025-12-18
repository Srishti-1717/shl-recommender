from .retriever import SHLRetriever


class SHLRecommender:
    def __init__(self):
        self.retriever = SHLRetriever()

    def recommend(self, query, top_k=5):
        results = self.retriever.retrieve(query, top_k)

        recommendations = []
        for r in results:
            recommendations.append(
                {
                    "name": r.get("assessment_name") or r.get("title") or r.get("name", ""),
                    "url": r.get("url", ""),
                    "description": r.get("description", ""),
                    "test_type": r.get("test_type", []),
                }
            )

        return recommendations
