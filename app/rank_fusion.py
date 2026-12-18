
import math


def reciprocal_rank_fusion(
    dense_results,
    sparse_results,
    k=60,
    top_k=10
):
    """
    Combine dense and sparse retrieval results
    using Reciprocal Rank Fusion (RRF).
    """

    if type(k) is not int or k < 1:
        raise ValueError(
            "k must be a positive integer."
        )

    if type(top_k) is not int or top_k < 1:
        raise ValueError(
            "top_k must be a positive integer."
        )

    fused_results = {}

    ranked_lists = [
        ("dense", dense_results),
        ("sparse", sparse_results)
    ]

    for source, results in ranked_lists:

        seen_chunk_ids = set()

        for rank, result in enumerate(
            results,
            start=1
        ):

            chunk_id = result["chunk_id"]

            # Prevent duplicate contributions
            # from the same retrieval system.
            if chunk_id in seen_chunk_ids:
                continue

            seen_chunk_ids.add(chunk_id)

            # Calculate the reciprocal rank score.
            contribution = 1.0 / (k + rank)

            if chunk_id not in fused_results:

                fused_results[chunk_id] = {
                    "chunk_id": chunk_id,
                    "page": result["page"],
                    "chunk": result["chunk"],
                    "rrf_score": 0.0,
                    "dense_rank": None,
                    "sparse_rank": None,
                    "score": None,
                    "bm25_score": None
                }

            fused_chunk = fused_results[chunk_id]

            fused_chunk["rrf_score"] += contribution

            if source == "dense":

                fused_chunk["dense_rank"] = rank

                fused_chunk["score"] = float(
                    result["score"]
                )

            elif source == "sparse":

                fused_chunk["sparse_rank"] = rank

                fused_chunk["bm25_score"] = float(
                    result["bm25_score"]
                )

    # Remove invalid fused scores.
    valid_results = [
        result
        for result in fused_results.values()
        if math.isfinite(result["rrf_score"])
    ]

    # Sort by fused relevance.
    ranked_results = sorted(
        valid_results,
        key=lambda result: result["rrf_score"],
        reverse=True
    )

    return ranked_results[:top_k]
