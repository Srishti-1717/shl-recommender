import json
from src.recommender import SHLRecommender

TOP_K_FOR_LABELS = 5  # top 5 = silver ground truth


def main():
    recommender = SHLRecommender()

    # test_queries.json is a LIST OF STRINGS
    with open("evaluation/test_queries.json", "r", encoding="utf-8") as f:
        queries = json.load(f)

    silver_labels = []

    for query_text in queries:
        results = recommender.recommend(query_text, top_k=TOP_K_FOR_LABELS)

        silver_labels.append({
            "query": query_text,
            "labels": [r["url"] for r in results]
        })

    with open("evaluation/silver_labels.json", "w", encoding="utf-8") as f:
        json.dump(silver_labels, f, indent=2)

    print("✅ Silver labels generated:", len(silver_labels))


if __name__ == "__main__":
    main()
