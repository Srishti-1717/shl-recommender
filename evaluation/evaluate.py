import json
from src.recommender import SHLRecommender


def recall_at_k(recommended, relevant, k=10):
    recommended_k = set(recommended[:k])
    relevant_set = set(relevant)

    if not relevant_set:
        return 0.0

    return len(recommended_k & relevant_set) / len(relevant_set)


def main():
    recommender = SHLRecommender()

    with open("evaluation/silver_labels.json", "r", encoding="utf-8") as f:
        dataset = json.load(f)

    recalls = []

    for item in dataset:
        query = item["query"]
        relevant_urls = item["labels"]

        results = recommender.recommend(query, top_k=10)
        recommended_urls = [r["url"] for r in results]

        r = recall_at_k(recommended_urls, relevant_urls, k=10)
        recalls.append(r)

        print(f"\nQuery: {query[:70]}...")
        print(f"Recall@10: {r:.2f}")

    mean_recall = sum(recalls) / len(recalls) if recalls else 0
    print(f"\n✅ Mean Recall@10: {mean_recall:.3f}")


if __name__ == "__main__":
    main()
