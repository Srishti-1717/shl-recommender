# recommender/ranker.py
import google.genai as genai
import json

API_KEY = "AIzaSyBET_-kFIVgkiTjnuJePCcWrfJ3mwMHK9g"
client = genai.Client(api_key=API_KEY)

class LLMRanker:
    def rerank(self, query, candidates):
        try:
            names = [c["assessment_name"] for c in candidates]

            prompt = f"""
Rank the following SHL assessments for this hiring query:

Query: "{query}"

Assessments:
{json.dumps(names)}

Return ONLY a JSON list of assessment names from most relevant to least relevant.
"""

            response = client.models.generate_content(
                model="models/gemini-2.5-flash",
                contents=prompt
            )

            ranked_list = json.loads(response.output_text)
        except Exception as e:
            print("⚠️ Reranker error:", e)
            return candidates

        ordered = sorted(
            candidates,
            key=lambda x: ranked_list.index(x["assessment_name"])
            if x["assessment_name"] in ranked_list else 999
        )
        return ordered
