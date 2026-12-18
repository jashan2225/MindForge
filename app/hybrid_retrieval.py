
import math
from app.reranker import rerank_chunks
from app.retrieval import retrieve_page_chunks

from app.sparse_retrieval import (
    retrieve_sparse_chunks
)

from app.rank_fusion import (
    reciprocal_rank_fusion
)


DEFAULT_DENSE_FETCH_K = 10
DEFAULT_SPARSE_FETCH_K = 10

DEFAULT_DENSE_MIN_SCORE = 0.30
DEFAULT_SPARSE_MIN_SCORE = 0.0

DEFAULT_RRF_K = 60
DEFAULT_FUSION_FETCH_K = 10
DEFAULT_RERANK_THRESHOLD = -6.0


def retrieve_hybrid_chunks(
    question,
    chunks,
    embeddings,
    bm25_index,
    top_k=5,
    dense_fetch_k=DEFAULT_DENSE_FETCH_K,
    sparse_fetch_k=DEFAULT_SPARSE_FETCH_K,
    dense_min_score=DEFAULT_DENSE_MIN_SCORE,
    sparse_min_score=DEFAULT_SPARSE_MIN_SCORE,
    rrf_k=DEFAULT_RRF_K
):
    """
    Retrieve document chunks using semantic search,
    BM25 keyword search and Reciprocal Rank Fusion.
    """

    if not isinstance(question, str):
        raise ValueError(
            "Question must be a string."
        )

    question = question.strip()

    if not question:
        raise ValueError(
            "Question cannot be empty."
        )

    parameters = {
        "top_k": top_k,
        "dense_fetch_k": dense_fetch_k,
        "sparse_fetch_k": sparse_fetch_k,
        "rrf_k": rrf_k
    }

    for name, value in parameters.items():

        if type(value) is not int or value < 1:

            raise ValueError(
                f"{name} must be a positive integer."
            )

    if (
        isinstance(dense_min_score, bool)
        or not isinstance(dense_min_score, (int, float))
        or not math.isfinite(dense_min_score)
        or not -1.0 <= dense_min_score <= 1.0
    ):

        raise ValueError(
            "dense_min_score must be between -1 and 1."
        )

    if (
        isinstance(sparse_min_score, bool)
        or not isinstance(sparse_min_score, (int, float))
        or not math.isfinite(sparse_min_score)
    ):

        raise ValueError(
            "sparse_min_score must be a finite number."
        )

    if not chunks:
        return []

    if embeddings is None:
        raise ValueError(
            "Document embeddings are missing."
        )

    if bm25_index is None:
        raise ValueError(
            "BM25 index is missing."
        )

    if len(chunks) != len(embeddings):
        raise ValueError(
            "Chunks and embeddings size do not match."
        )

    if len(chunks) != bm25_index.corpus_size:
        raise ValueError(
            "Chunks and BM25 index size do not match."
        )

    # Stage 1: Dense semantic retrieval.

    dense_results = retrieve_page_chunks(
        question=question,
        chunks=chunks,
        embeddings=embeddings,
        top_k=dense_fetch_k,
        min_score=dense_min_score,
        use_mmr=False
    )

    # Stage 2: Sparse BM25 retrieval.

    sparse_results = retrieve_sparse_chunks(
        question=question,
        chunks=chunks,
        bm25_index=bm25_index,
        top_k=sparse_fetch_k,
        min_score=sparse_min_score
    )

    # Stage 3: Combine ranked results using RRF.

    fused_results = reciprocal_rank_fusion(
        dense_results=dense_results,
        sparse_results=sparse_results,
        k=rrf_k,
        top_k=top_k
    )

    return fused_results


def retrieve_hybrid_chunks_reranked(
    question,
    chunks,
    embeddings,
    bm25_index,
    top_k=5,
    dense_fetch_k=DEFAULT_DENSE_FETCH_K,
    sparse_fetch_k=DEFAULT_SPARSE_FETCH_K,
    dense_min_score=DEFAULT_DENSE_MIN_SCORE,
    sparse_min_score=DEFAULT_SPARSE_MIN_SCORE,
    rrf_k=DEFAULT_RRF_K,
    fusion_fetch_k=DEFAULT_FUSION_FETCH_K,
    rerank_threshold=DEFAULT_RERANK_THRESHOLD
):
    """
    Perform hybrid retrieval followed by
    cross-encoder reranking and relevance filtering.
    """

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

    if (
        type(fusion_fetch_k) is not int
        or fusion_fetch_k < 1
    ):
        raise ValueError(
            "fusion_fetch_k must be a positive integer."
        )

    if fusion_fetch_k < top_k:
        raise ValueError(
            "fusion_fetch_k must be greater than "
            "or equal to top_k."
        )

    if (
        isinstance(rerank_threshold, bool)
        or not isinstance(rerank_threshold, (int, float))
        or not math.isfinite(rerank_threshold)
    ):
        raise ValueError(
            "rerank_threshold must be a finite number."
        )

    # Stage 1: Generate hybrid candidates.

    candidates = retrieve_hybrid_chunks(
        question=question,
        chunks=chunks,
        embeddings=embeddings,
        bm25_index=bm25_index,
        top_k=fusion_fetch_k,
        dense_fetch_k=dense_fetch_k,
        sparse_fetch_k=sparse_fetch_k,
        dense_min_score=dense_min_score,
        sparse_min_score=sparse_min_score,
        rrf_k=rrf_k
    )

    if not candidates:
        return []

    # Stage 2: Cross-encoder reranking.

    reranked_results = rerank_chunks(
        question=question,
        results=candidates,
        top_k=len(candidates)
    )

    # Stage 3: Relevance filtering.

    filtered_results = [
        result
        for result in reranked_results
        if (
            math.isfinite(result["rerank_score"])
            and result["rerank_score"] >= rerank_threshold
        )
    ]

    # Stage 4: Return final results.

    return filtered_results[:top_k]
