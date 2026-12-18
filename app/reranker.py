import math

from functools import lru_cache
from sentence_transformers import CrossEncoder


MODEL_NAME = "cross-encoder/ms-marco-MiniLM-L6-v2"


@lru_cache(maxsize=1)
def load_reranker():

    model = CrossEncoder(
        MODEL_NAME,
        max_length=512
    )

    return model


def rerank_chunks(question, results, top_k=3):

    if not isinstance(question, str):
        raise ValueError(
            "Question must be a string."
        )

    question = question.strip()

    if not question:
        raise ValueError(
            "Question cannot be empty."
        )

    if type(top_k) is not int or top_k < 1:
        raise ValueError(
            "top_k must be a positive integer."
        )

    if not results:
        return []

    model = load_reranker()

    pairs = [
        (question, result["chunk"])
        for result in results
    ]

    scores = model.predict(
        pairs,
        batch_size=16,
        show_progress_bar=False
    )

    # Ensure every retrieved chunk has a corresponding score
    if len(scores) != len(results):
        raise ValueError(
            "Scores and results must match."
        )

    reranked_results = []

    for result, score in zip(results, scores):

        score = float(score)

        if not math.isfinite(score):
            continue

        updated_result = result.copy()

        updated_result["rerank_score"] = score

        reranked_results.append(updated_result)

    reranked_results.sort(
        key=lambda result: result["rerank_score"],
        reverse=True
    )

    return reranked_results[:top_k]
