import time

from app.reranker import load_reranker, rerank_chunks


def main():

    question = "What is linear regression?"

    results = [
        {
            "chunk_id": 1,
            "page": 1,
            "chunk": (
                "Logistic regression predicts the "
                "probability of a class using "
                "the sigmoid function."
            ),
            "score": 0.85
        },
        {
            "chunk_id": 2,
            "page": 2,
            "chunk": (
                "Linear regression predicts a "
                "continuous numerical target by "
                "fitting a linear relationship "
                "between input features and output."
            ),
            "score": 0.78
        },
        {
            "chunk_id": 3,
            "page": 3,
            "chunk": (
                "Decision trees make predictions "
                "by recursively splitting data "
                "based on feature conditions."
            ),
            "score": 0.65
        },
        {
            "chunk_id": 4,
            "page": 4,
            "chunk": (
                "France is a country in Europe. "
                "Its capital is Paris."
            ),
            "score": 0.40
        },
        {
            "chunk_id": 5,
            "page": 5,
            "chunk": (
                "Ordinary least squares is a method "
                "used in linear regression to minimize "
                "the sum of squared residuals."
            ),
            "score": 0.72
        }
    ]

    print("\n--- ORIGINAL RETRIEVAL RESULTS ---")

    original_results = sorted(
        results,
        key=lambda result: result["score"],
        reverse=True
    )

    for rank, result in enumerate(
        original_results, start=1
    ):
        print(
            f"Rank {rank} | "
            f"Chunk {result['chunk_id']} | "
            f"Score: {result['score']}"
        )

    # Measure initial model loading time
    start = time.perf_counter()

    load_reranker()

    loading_time = time.perf_counter() - start

    # Measure reranking separately
    start = time.perf_counter()

    reranked_results = rerank_chunks(
        question=question,
        results=original_results,
        top_k=3
    )

    reranking_time = time.perf_counter() - start

    print("\n--- RERANKED CONTENT ---")

    for rank, result in enumerate(
        reranked_results, start=1
    ):
        print(f"\nRank: {rank}")
        print("Chunk ID:", result["chunk_id"])
        print("Original score:", result["score"])
        print("Rerank score:", result["rerank_score"])
        print("Content:", result["chunk"])

    print("\n--- PERFORMANCE ---")
    print(f"Model loading time: {loading_time:.4f}s")
    print(f"Reranking time: {reranking_time:.4f}s")

    print("\n--- TEST RESULTS ---")

    relevant_ids = {2, 5}

    selected_ids = [
        result["chunk_id"]
        for result in reranked_results
    ]

    original_ids = [
        result["chunk_id"]
        for result in original_results[:3]
    ]

    original_precision = (
        len(relevant_ids.intersection(original_ids))
        / len(original_ids)
    )

    reranked_precision = (
        len(relevant_ids.intersection(selected_ids))
        / len(selected_ids)
    )

    original_recall = (
        len(relevant_ids.intersection(original_ids))
        / len(relevant_ids)
    )

    reranked_recall = (
        len(relevant_ids.intersection(selected_ids))
        / len(relevant_ids)
    )

    print("Original top 3:", original_ids)
    print("Reranked top 3:", selected_ids)

    print(f"Original precision: {original_precision:.4f}")
    print(f"Reranked precision: {reranked_precision:.4f}")

    print(f"Original recall: {original_recall:.4f}")
    print(f"Reranked recall: {reranked_recall:.4f}")

    assert len(reranked_results) == 3

    assert len(set(selected_ids)) == len(selected_ids)

    assert all(
        "rerank_score" in result
        for result in reranked_results
    )

    assert all(
        "rerank_score" not in result
        for result in results
    )

    assert rerank_chunks(question, []) == []

    print("\nStructural tests passed.")

    if relevant_ids.issubset(selected_ids):
        print("Both relevant chunks successfully retrieved.")
    else:
        print("Warning: Some relevant chunks were missed.")


if __name__ == "__main__":
    main()
