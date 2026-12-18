
import numpy as np

from .embeddings import generate_embeddings
from .token_utils import estimate_tokens


# -----------------------------------
# DIVIDE TEXT INTO OVERLAPPING CHUNKS
# -----------------------------------

def chunk_text(text, chunk_size=150, overlap=30):

    if chunk_size <= 0 or not 0 <= overlap < chunk_size:
        raise ValueError("Invalid chunk size or overlap.")

    words = text.split()

    chunks = []

    step = chunk_size - overlap

    for start in range(0, len(words), step):

        end = start + chunk_size

        chunk = " ".join(words[start:end])

        chunks.append(chunk)

        if end >= len(words):
            break

    return chunks


# -----------------------------------
# DIVIDE PAGES INTO METADATA CHUNKS
# -----------------------------------

def chunk_pages(pages, chunk_size=150, overlap=30):

    chunks = []

    for page in pages:

        page_number = page["page"]

        page_text = page["text"]

        page_chunks = chunk_text(
            page_text,
            chunk_size,
            overlap
        )

        for chunk in page_chunks:

            chunks.append({
                "chunk_id": len(chunks) + 1,
                "page": page_number,
                "text": chunk
            })

    return chunks


# -----------------------------------
# BUILD ORIGINAL DOCUMENT INDEX
# -----------------------------------

def build_document_index(text):

    chunks = chunk_text(text)

    if not chunks:
        raise ValueError("No text available to index.")

    embeddings = generate_embeddings(chunks)

    return chunks, embeddings


# -----------------------------------
# BUILD PAGE-AWARE DOCUMENT INDEX
# -----------------------------------

def build_page_index(pages):

    chunks = chunk_pages(pages)

    if not chunks:
        raise ValueError("No text available to index.")

    texts = [
        chunk["text"]
        for chunk in chunks
    ]

    embeddings = generate_embeddings(texts)

    return chunks, embeddings


# -----------------------------------
# STANDARD SIMILARITY RETRIEVAL
# -----------------------------------

def retrieve_chunks(
    question,
    chunks,
    embeddings,
    top_k=3,
    min_score=0.3
):

    if not question.strip():
        raise ValueError("Question cannot be empty.")

    if top_k <= 0:
        raise ValueError("top_k must be positive.")

    if len(chunks) != len(embeddings):
        raise ValueError("Chunks and embeddings must match.")

    if not chunks:
        return []

    question_embedding = (
        generate_embeddings([question])[0]
    )

    scores = embeddings @ question_embedding

    ranked_indices = np.argsort(scores)[::-1]

    top_indices = ranked_indices[:top_k]

    results = []

    for index in top_indices:

        score = float(scores[index])

        if score >= min_score:

            results.append({
                "chunk": chunks[index],
                "score": score
            })

    return results


# -----------------------------------
# MAXIMUM MARGINAL RELEVANCE SELECTION
# -----------------------------------

def select_mmr_indices(
    scores,
    embeddings,
    top_k=3,
    fetch_k=10,
    min_score=0.3,
    lambda_mult=0.7
):

    if top_k <= 0:
        raise ValueError("top_k must be positive.")

    if fetch_k < top_k:
        raise ValueError(
            "fetch_k must be greater than "
            "or equal to top_k."
        )

    if not 0 <= lambda_mult <= 1:
        raise ValueError(
            "lambda_mult must be between 0 and 1."
        )

    scores = np.asarray(scores)

    embeddings = np.asarray(embeddings)

    if scores.ndim != 1 or embeddings.ndim != 2:
        raise ValueError(
            "Invalid scores or embeddings dimensions."
        )

    if len(scores) != len(embeddings):
        raise ValueError(
            "Scores and embeddings must have "
            "the same number of entries."
        )

    ranked_indices = np.argsort(scores)[::-1]

    candidate_indices = [
        int(index)
        for index in ranked_indices
        if scores[index] >= min_score
    ][:fetch_k]

    print("\n--- MMR SELECTION DEBUG ---")

    print("Candidate pool size:", len(candidate_indices))

    print("Lambda:", lambda_mult)

    if not candidate_indices:
        return []

    selected_indices = [
        candidate_indices.pop(0)
    ]

    print(
        "First selected index:",
        selected_indices[0]
    )

    print(
        "Relevance:",
        float(scores[selected_indices[0]])
    )

    while (
        candidate_indices
        and len(selected_indices) < top_k
    ):

        best_index = None

        best_mmr_score = -np.inf

        best_redundancy = None

        for index in candidate_indices:

            relevance = float(scores[index])

            similarities = (
                embeddings[selected_indices]
                @ embeddings[index]
            )

            redundancy = float(
                np.max(similarities)
            )

            mmr_score = (
                lambda_mult * relevance
                - (1 - lambda_mult) * redundancy
            )

            if mmr_score > best_mmr_score:

                best_mmr_score = mmr_score

                best_index = index

                best_redundancy = redundancy

        selected_indices.append(best_index)

        candidate_indices.remove(best_index)

        print("\nSelected index:", best_index)

        print(
            "Relevance:",
            float(scores[best_index])
        )

        print("Redundancy:", best_redundancy)

        print("MMR score:", best_mmr_score)

    print(
        "\nFinal selected indices:",
        selected_indices
    )

    return selected_indices


# -----------------------------------
# RETRIEVE CHUNKS USING MMR
# -----------------------------------

def retrieve_chunks_mmr(
    question,
    chunks,
    embeddings,
    top_k=3,
    fetch_k=10,
    min_score=0.3,
    lambda_mult=0.7
):

    if not question.strip():
        raise ValueError("Question cannot be empty.")

    if len(chunks) != len(embeddings):
        raise ValueError("Chunks and embeddings must match.")

    question_embedding = (
        generate_embeddings([question])[0]
    )

    scores = embeddings @ question_embedding

    selected_indices = select_mmr_indices(
        scores=scores,
        embeddings=embeddings,
        top_k=top_k,
        fetch_k=fetch_k,
        min_score=min_score,
        lambda_mult=lambda_mult
    )

    results = []

    for index in selected_indices:

        results.append({
            "chunk": chunks[index],
            "score": float(scores[index])
        })

    return results


# -----------------------------------
# RETRIEVE PAGE CHUNKS WITH METADATA
# -----------------------------------

def retrieve_page_chunks(
    question,
    chunks,
    embeddings,
    top_k=3,
    min_score=0.3,
    use_mmr=False,
    fetch_k=10,
    lambda_mult=0.7
):

    if use_mmr:

        results = retrieve_chunks_mmr(
            question=question,
            chunks=chunks,
            embeddings=embeddings,
            top_k=top_k,
            fetch_k=fetch_k,
            min_score=min_score,
            lambda_mult=lambda_mult
        )

    else:

        results = retrieve_chunks(
            question=question,
            chunks=chunks,
            embeddings=embeddings,
            top_k=top_k,
            min_score=min_score
        )

    formatted_results = []

    for result in results:

        chunk = result["chunk"]

        formatted_results.append({
            "chunk_id": chunk["chunk_id"],
            "page": chunk["page"],
            "chunk": chunk["text"],
            "score": result["score"]
        })

    return formatted_results


# -----------------------------------
# CROSS-ENCODER RETRIEVAL
# -----------------------------------

def retrieve_page_chunks_reranked(
    question,
    chunks,
    embeddings,
    top_k=3,
    min_score=0.30,
    fetch_k=10,
    rerank_threshold=-5.0
):

    from .reranker import rerank_chunks

    if not question.strip():
        raise ValueError("Question cannot be empty.")

    if top_k <= 0:
        raise ValueError("top_k must be positive.")

    if fetch_k < top_k:
        raise ValueError(
            "fetch_k must be greater than "
            "or equal to top_k."
        )

    if not np.isfinite(rerank_threshold):
        raise ValueError(
            "Rerank threshold must be finite."
        )

    if len(chunks) != len(embeddings):
        raise ValueError(
            "Chunks and embeddings must match."
        )

    print("\n--- CROSS-ENCODER RETRIEVAL DEBUG ---")

    print("Question:", question)

    print("Semantic threshold:", min_score)

    print("Rerank threshold:", rerank_threshold)

    print("Candidate pool limit:", fetch_k)

    # Stage 1: Semantic candidate retrieval.

    candidates = retrieve_page_chunks(
        question=question,
        chunks=chunks,
        embeddings=embeddings,
        top_k=fetch_k,
        min_score=min_score,
        use_mmr=False
    )

    print("Retrieved candidates:", len(candidates))

    if not candidates:

        print(
            "No candidates passed "
            "the semantic threshold."
        )

        return []

    # Stage 2: Cross-encoder scoring.

    scored_candidates = rerank_chunks(
        question=question,
        results=candidates,
        top_k=fetch_k
    )

    # Stage 3: Relevance filtering.

    filtered_results = [
        result
        for result in scored_candidates
        if result["rerank_score"] >= rerank_threshold
    ]

    print("\n--- RERANKING FILTER DEBUG ---")

    print(
        "Candidates before filtering:",
        len(scored_candidates)
    )

    print(
        "Candidates after filtering:",
        len(filtered_results)
    )

    print(
        "Rejected candidates:",
        len(scored_candidates) - len(filtered_results)
    )

    for result in scored_candidates:

        accepted = (
            result["rerank_score"] >= rerank_threshold
        )

        print(
            f"Chunk {result['chunk_id']} | "
            f"Page {result['page']} | "
            f"Rerank score: "
            f"{result['rerank_score']:.4f} | "
            f"{'ACCEPTED' if accepted else 'REJECTED'}"
        )

    # Stage 4: Final selection.

    final_results = filtered_results[:top_k]

    print("\n--- FINAL CROSS-ENCODER RESULTS ---")

    print("Selected chunks:", len(final_results))

    print(
        "Selected chunk IDs:",
        [
            result["chunk_id"]
            for result in final_results
        ]
    )

    return final_results


# -----------------------------------
# FORMAT RETRIEVED CONTEXT
# -----------------------------------

def format_context(results):

    return "\n\n".join(
        f"[Page {result['page']} | "
        f"Chunk {result['chunk_id']}]\n"
        f"{result['chunk']}"
        for result in results
    )


# ===================================
# UPDATED: MERGE AND DEDUPLICATE RESULTS
# ===================================

def merge_query_results(
    query_results,
    max_chunks=5,
    context_token_budget=1800
):

    if max_chunks <= 0:
        raise ValueError("max_chunks must be positive.")

    if context_token_budget <= 0:
        raise ValueError(
            "context_token_budget must be positive."
        )

    merged_results = []

    seen_chunk_ids = set()

    candidates = {}

    total_candidates = 0

    # Collect unique candidates and preserve metadata.

    for group in query_results:

        query = group["query"]

        for result in group["results"]:

            total_candidates += 1

            chunk_id = result["chunk_id"]

            if chunk_id not in candidates:

                candidates[chunk_id] = {
                    **result,
                    "matched_queries": [query]
                }

                # Preserve per-query reranking scores.

                if "rerank_score" in result:

                    candidates[chunk_id]["rerank_scores"] = {
                        query: result["rerank_score"]
                    }

            else:

                candidate = candidates[chunk_id]

                # NEW:
                # Preserve available retrieval scores.
                # Hybrid retrieval can contain None scores.

                for score_name in (
                    "score",
                    "bm25_score",
                    "rrf_score"
                ):

                    previous_score = candidate.get(
                        score_name
                    )

                    current_score = result.get(
                        score_name
                    )

                    if current_score is not None:

                        if previous_score is None:

                            candidate[score_name] = (
                                current_score
                            )

                        else:

                            candidate[score_name] = max(
                                previous_score,
                                current_score
                            )

                # Preserve all matching queries.

                if query not in candidate["matched_queries"]:

                    candidate["matched_queries"].append(
                        query
                    )

                # Preserve reranking metadata.

                if "rerank_score" in result:

                    rerank_score = result["rerank_score"]

                    if "rerank_scores" not in candidate:

                        candidate["rerank_scores"] = {}

                    previous_query_score = (
                        candidate["rerank_scores"].get(
                            query,
                            -np.inf
                        )
                    )

                    candidate["rerank_scores"][query] = max(
                        previous_query_score,
                        rerank_score
                    )

                    previous_score = candidate.get(
                        "rerank_score",
                        -np.inf
                    )

                    candidate["rerank_score"] = max(
                        previous_score,
                        rerank_score
                    )

    print("\n--- MULTI-QUERY MERGING DEBUG ---")

    print("Total candidates:", total_candidates)

    print("Unique candidates:", len(candidates))

    print(
        "Duplicate candidates:",
        total_candidates - len(candidates)
    )

    # Determine the number of retrieval rounds.

    max_rank = max(
        (
            len(group["results"])
            for group in query_results
        ),
        default=0
    )

    # Select chunks in round-robin order.

    for rank in range(max_rank):

        for group in query_results:

            results = group["results"]

            if rank >= len(results):
                continue

            result = results[rank]

            chunk_id = result["chunk_id"]

            if chunk_id in seen_chunk_ids:
                continue

            candidate = candidates[chunk_id]

            # Estimate complete proposed context.

            proposed_results = (
                merged_results + [candidate]
            )

            proposed_context = format_context(
                proposed_results
            )

            proposed_tokens = estimate_tokens(
                proposed_context
            )

            # Skip chunks that exceed context budget.

            if proposed_tokens > context_token_budget:

                print(
                    f"Skipping chunk {chunk_id}: "
                    "context budget exceeded."
                )

                continue

            merged_results.append(candidate)

            seen_chunk_ids.add(chunk_id)

            print(
                f"Selected chunk {chunk_id} "
                f"from rank {rank + 1}"
            )

            print(
                "Estimated context tokens:",
                proposed_tokens
            )

            if len(merged_results) >= max_chunks:
                break

        if len(merged_results) >= max_chunks:
            break

    final_context = format_context(
        merged_results
    )

    print("\n--- FINAL MERGED RESULTS ---")

    print("Selected chunks:", len(merged_results))

    print(
        "Selected chunk IDs:",
        [
            result["chunk_id"]
            for result in merged_results
        ]
    )

    print(
        "Final context tokens:",
        estimate_tokens(final_context)
    )

    print(
        "Context token budget:",
        context_token_budget
    )

    return merged_results


# ===================================
# UPDATED: MULTI-QUERY RETRIEVAL
# WITH HYBRID SUPPORT
# ===================================

def retrieve_multi_query(
    queries,
    chunks,
    embeddings,
    top_k=3,
    min_score=0.3,
    use_mmr=True,
    fetch_k=10,
    lambda_mult=0.8,
    max_chunks=5,
    context_token_budget=1800,
    use_reranker=False,
    rerank_threshold=-5.0,
    use_hybrid=False,
    bm25_index=None
):

    if not isinstance(queries, list):
        raise ValueError("Queries must be a list.")

    if not queries:
        raise ValueError(
            "At least one query is required."
        )

    if len(chunks) != len(embeddings):
        raise ValueError(
            "Chunks and embeddings must match."
        )

    if top_k <= 0:
        raise ValueError("top_k must be positive.")

    if max_chunks <= 0:
        raise ValueError(
            "max_chunks must be positive."
        )

    if context_token_budget <= 0:
        raise ValueError(
            "context_token_budget must be positive."
        )

    # NEW: Validate hybrid retrieval requirements.

    if use_hybrid:

        if bm25_index is None:
            raise ValueError(
                "BM25 index is required for hybrid retrieval."
            )

        if len(chunks) != bm25_index.corpus_size:
            raise ValueError(
                "Chunks and BM25 index must match."
            )

    if use_reranker:

        if fetch_k < top_k:
            raise ValueError(
                "fetch_k must be greater than "
                "or equal to top_k."
            )

        if not np.isfinite(rerank_threshold):
            raise ValueError(
                "Rerank threshold must be finite."
            )

    clean_queries = []

    seen_queries = set()

    # Normalize and deduplicate search queries.

    for query in queries:

        if not isinstance(query, str):
            raise ValueError(
                "Each query must be a string."
            )

        query = " ".join(query.split())

        if not query:
            continue

        normalized_query = query.casefold()

        if normalized_query in seen_queries:
            continue

        seen_queries.add(normalized_query)

        clean_queries.append(query)

    if not clean_queries:
        raise ValueError(
            "No valid search queries provided."
        )

    # Determine active retrieval strategy.

    if use_hybrid and use_reranker:

        strategy = "Hybrid + Cross-Encoder"

    elif use_hybrid:

        strategy = "Hybrid"

    elif use_reranker:

        strategy = "Cross-Encoder"

    elif use_mmr:

        strategy = "MMR"

    else:

        strategy = "Standard Similarity"

    print("\n--- MULTI-QUERY RETRIEVAL DEBUG ---")

    print("Retrieval strategy:", strategy)

    print("Total search queries:", len(clean_queries))

    print("Semantic threshold:", min_score)

    print("Top K:", top_k)

    print("Maximum final chunks:", max_chunks)

    if use_reranker:

        print("Rerank threshold:", rerank_threshold)

    # NEW:
    # Lazy import to avoid circular imports.

    if use_hybrid:

        from .hybrid_retrieval import (
            retrieve_hybrid_chunks,
            retrieve_hybrid_chunks_reranked
        )

    query_results = []

    # Retrieve chunks independently for each query.

    for index, query in enumerate(
        clean_queries,
        start=1
    ):

        print(
            f"\n--- SEARCH QUERY "
            f"{index}/{len(clean_queries)} ---"
        )

        print("Query:", query)

        # NEW: Hybrid + Cross-Encoder retrieval.

        if use_hybrid and use_reranker:

            results = retrieve_hybrid_chunks_reranked(
                question=query,
                chunks=chunks,
                embeddings=embeddings,
                bm25_index=bm25_index,
                top_k=top_k,
                dense_fetch_k=fetch_k,
                sparse_fetch_k=fetch_k,
                dense_min_score=min_score,
                fusion_fetch_k=fetch_k,
                rerank_threshold=rerank_threshold
            )

        # NEW: Standard hybrid retrieval.

        elif use_hybrid:

            results = retrieve_hybrid_chunks(
                question=query,
                chunks=chunks,
                embeddings=embeddings,
                bm25_index=bm25_index,
                top_k=top_k,
                dense_fetch_k=fetch_k,
                sparse_fetch_k=fetch_k,
                dense_min_score=min_score
            )

        # Existing dense + Cross-Encoder retrieval.

        elif use_reranker:

            results = retrieve_page_chunks_reranked(
                question=query,
                chunks=chunks,
                embeddings=embeddings,
                top_k=top_k,
                min_score=min_score,
                fetch_k=fetch_k,
                rerank_threshold=rerank_threshold
            )

        # Existing standard and MMR retrieval.

        else:

            results = retrieve_page_chunks(
                question=query,
                chunks=chunks,
                embeddings=embeddings,
                top_k=top_k,
                min_score=min_score,
                use_mmr=use_mmr,
                fetch_k=fetch_k,
                lambda_mult=lambda_mult
            )

        print("Retrieved chunks:", len(results))

        print(
            "Retrieved chunk IDs:",
            [
                result["chunk_id"]
                for result in results
            ]
        )

        query_results.append({
            "query": query,
            "results": results
        })

    # Merge all retrieval results.

    merged_results = merge_query_results(
        query_results=query_results,
        max_chunks=max_chunks,
        context_token_budget=context_token_budget
    )

    return merged_results
