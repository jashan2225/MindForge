
from unittest.mock import patch

import numpy as np

from app.retrieval import (
    merge_query_results,
    retrieve_multi_query,
    format_context
)

from app.token_utils import estimate_tokens


# -----------------------------------
# CREATE SYNTHETIC RETRIEVAL RESULTS
# -----------------------------------

def make_result(chunk_id, score):

    return {
        "chunk_id": chunk_id,
        "page": 1,
        "chunk": f"Sample document content for chunk {chunk_id}.",
        "score": score
    }


query_results = [
    {
        "query": "Supervised learning",
        "results": [
            make_result(13, 0.85),
            make_result(5, 0.75),
            make_result(12, 0.65)
        ]
    },
    {
        "query": "Unsupervised learning",
        "results": [
            make_result(14, 0.80),
            make_result(13, 0.70),
            make_result(15, 0.60)
        ]
    },
    {
        "query": "Reinforcement learning",
        "results": [
            make_result(20, 0.82),
            make_result(21, 0.72),
            make_result(5, 0.68)
        ]
    }
]


# -----------------------------------
# TEST 1: DEDUPLICATION
# -----------------------------------

print("\n--- TEST 1: DEDUPLICATION ---")

results = merge_query_results(
    query_results,
    max_chunks=10,
    context_token_budget=1800
)

chunk_ids = [
    result["chunk_id"]
    for result in results
]

assert len(chunk_ids) == 7

assert len(chunk_ids) == len(set(chunk_ids))

print("Selected IDs:", chunk_ids)

print("TEST 1 PASSED")


# -----------------------------------
# TEST 2: BALANCED COVERAGE
# -----------------------------------

print("\n--- TEST 2: BALANCED COVERAGE ---")

results = merge_query_results(
    query_results,
    max_chunks=3,
    context_token_budget=1800
)

chunk_ids = [
    result["chunk_id"]
    for result in results
]

assert chunk_ids == [13, 14, 20]

print("Selected IDs:", chunk_ids)

print("TEST 2 PASSED")


# -----------------------------------
# TEST 3: MAXIMUM CHUNK LIMIT
# -----------------------------------

print("\n--- TEST 3: CHUNK LIMIT ---")

results = merge_query_results(
    query_results,
    max_chunks=5,
    context_token_budget=1800
)

chunk_ids = [
    result["chunk_id"]
    for result in results
]

assert len(results) == 5

assert chunk_ids == [13, 14, 20, 5, 21]

print("Selected IDs:", chunk_ids)

print("TEST 3 PASSED")


# -----------------------------------
# TEST 4: TOKEN BUDGET
# -----------------------------------

print("\n--- TEST 4: TOKEN BUDGET ---")

budget = 40

results = merge_query_results(
    query_results,
    max_chunks=5,
    context_token_budget=budget
)

context = format_context(results)

tokens = estimate_tokens(context)

assert 0 < len(results) < 5

assert tokens <= budget

print("Selected chunks:", len(results))

print("Estimated tokens:", tokens)

print("TEST 4 PASSED")


# -----------------------------------
# TEST 5: EMPTY RETRIEVAL RESULTS
# -----------------------------------

print("\n--- TEST 5: EMPTY RESULTS ---")

results = merge_query_results(
    [
        {
            "query": "Unknown topic",
            "results": []
        }
    ]
)

assert results == []

print("TEST 5 PASSED")


# -----------------------------------
# TEST 6: QUERY METADATA
# -----------------------------------

print("\n--- TEST 6: QUERY METADATA ---")

results = merge_query_results(
    query_results,
    max_chunks=5
)

chunk_13 = next(
    result
    for result in results
    if result["chunk_id"] == 13
)

assert len(chunk_13["matched_queries"]) == 2

assert chunk_13["score"] == 0.85

print(
    "Matched queries:",
    chunk_13["matched_queries"]
)

print("TEST 6 PASSED")


# -----------------------------------
# TEST 7: MULTI-QUERY ORCHESTRATION
# -----------------------------------

print("\n--- TEST 7: MULTI-QUERY RETRIEVAL ---")

# Mock the existing retrieval function so
# this test does not need a real PDF or model.

with patch(
    "app.retrieval.retrieve_page_chunks"
) as mock_retrieval:

    mock_retrieval.side_effect = [
        group["results"]
        for group in query_results
    ]

    results = retrieve_multi_query(
        queries=[
            "Supervised learning",
            "Unsupervised learning",
            "Reinforcement learning"
        ],
        chunks=[],
        embeddings=np.empty((0, 384)),
        max_chunks=5
    )

    assert mock_retrieval.call_count == 3

    assert len(results) == 5

    chunk_ids = [
        result["chunk_id"]
        for result in results
    ]

    assert chunk_ids == [13, 14, 20, 5, 21]

print("TEST 7 PASSED")


# -----------------------------------
# TEST 8: SINGLE QUERY COMPATIBILITY
# -----------------------------------

print("\n--- TEST 8: SINGLE QUERY ---")

with patch(
    "app.retrieval.retrieve_page_chunks"
) as mock_retrieval:

    mock_retrieval.return_value = (
        query_results[0]["results"]
    )

    results = retrieve_multi_query(
        queries=["Supervised learning"],
        chunks=[],
        embeddings=np.empty((0, 384))
    )

    assert mock_retrieval.call_count == 1

    assert [
        result["chunk_id"]
        for result in results
    ] == [13, 5, 12]

print("TEST 8 PASSED")


# -----------------------------------
# TEST 9: INSUFFICIENT TOKEN BUDGET
# -----------------------------------

print("\n--- TEST 9: VERY SMALL BUDGET ---")

results = merge_query_results(
    query_results,
    context_token_budget=1
)

assert results == []

print("TEST 9 PASSED")


# -----------------------------------
# TEST 10: DUPLICATE SEARCH QUERIES
# -----------------------------------

print("\n--- TEST 10: DUPLICATE QUERIES ---")

with patch(
    "app.retrieval.retrieve_page_chunks"
) as mock_retrieval:

    mock_retrieval.return_value = (
        query_results[0]["results"]
    )

    results = retrieve_multi_query(
        queries=[
            "Supervised learning",
            "supervised learning",
            "  Supervised learning  "
        ],
        chunks=[],
        embeddings=np.empty((0, 384))
    )

    assert mock_retrieval.call_count == 1

    assert len(results) == 3

print("TEST 10 PASSED")


print("\n===================================")

print("ALL 10 MULTI-QUERY TESTS PASSED")

print("===================================")
