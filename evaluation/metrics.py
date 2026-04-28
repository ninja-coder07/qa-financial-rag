import sys
import os

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import json
from src.rag.pipeline import RAGPipeline


def keyword_match_score(answer, keywords):
    answer = answer.lower()
    matches = sum(1 for kw in keywords if kw in answer)
    return matches / len(keywords)


def evaluate():
    rag = RAGPipeline()

    with open("evaluation/test_cases.json", "r") as f:
        test_cases = json.load(f)

    scores = []

    for case in test_cases:
        question = case["question"]
        keywords = case["expected_keywords"]

        print(f"\nEvaluating: {question}")

        answer, _ = rag.generate_answer(question)

        score = keyword_match_score(answer, keywords)
        scores.append(score)

        print(f"Score: {score:.2f}")

    avg_score = sum(scores) / len(scores)

    print("\n📊 Average Score:", round(avg_score, 2))


if __name__ == "__main__":
    evaluate()