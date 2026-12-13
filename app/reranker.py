from functools import lru_cache

import numpy as np
from sentence_transformers import CrossEncoder


MODEL_NAME = "cross-encoder/ms-marco-MiniLM-L6-v2"


@lru_cache(maxsize=1)
def load_reranker():
    print("\nLoading cross-encoder model...")

    model = CrossEncoder(
        MODEL_NAME,
        max_length=512
    )

    print("Cross-encoder model loaded.")

    return model


def rerank_chunks(question, results, top_k=3):

    question = question.strip()

    if not question:
        raise ValueError("Question cannot be empty.")

    if top_k <= 0:
        raise ValueError("top_k must be positive.")

    if not results:
        return []

    model = load_reranker()

    # Create question-document pairs
    pairs = [
        (question, result["chunk"])
        for result in results
    ]

    # Generate cross-encoder relevance scores
    scores = model.predict(
        pairs,
        batch_size=16,
        show_progress_bar=False
    )

    scores = np.asarray(scores).reshape(-1)

    if len(scores) != len(results):
        raise ValueError("Scores and results must match.")

    if not np.all(np.isfinite(scores)):
        raise ValueError("Invalid reranking scores.")

    reranked_results = []

    # Preserve original retrieval metadata
    for result, score in zip(results, scores):

        reranked_results.append({
            **result,
            "rerank_score": float(score)
        })

    # Sort by cross-encoder relevance
    reranked_results.sort(
        key=lambda result: result["rerank_score"],
        reverse=True
    )

    print("\n--- CROSS-ENCODER RERANKING DEBUG ---")
    print("Question:", question)
    print("Candidate chunks:", len(results))

    for rank, result in enumerate(
        reranked_results, start=1
    ):
        print(f"\nRank: {rank}")
        print("Chunk ID:", result["chunk_id"])
        print("Page:", result["page"])
        print("Original score:", result["score"])
        print("Rerank score:", result["rerank_score"])

    final_results = reranked_results[:top_k]

    print("\n--- FINAL RERANKED RESULTS ---")
    print("Selected chunks:", len(final_results))
    print(
        "Selected chunk IDs:",
        [result["chunk_id"] for result in final_results]
    )

    return final_results
