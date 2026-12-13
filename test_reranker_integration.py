import numpy as np

from unittest.mock import patch

from app.retrieval import (
    retrieve_page_chunks_reranked,
    retrieve_multi_query,
    format_context
)

from app.token_utils import estimate_tokens


# -----------------------------------
# SYNTHETIC TEST DATA
# -----------------------------------

CHUNKS = [
    {
        "chunk_id": 1,
        "page": 1,
        "text": "Linear regression predicts continuous values."
    },
    {
        "chunk_id": 2,
        "page": 2,
        "text": "Logistic regression predicts class probabilities."
    },
    {
        "chunk_id": 3,
        "page": 3,
        "text": "Regression models use input features."
    },
    {
        "chunk_id": 4,
        "page": 4,
        "text": "Paris is the capital of France."
    }
]


EMBEDDINGS = np.array([
    [0.8, 0.6],
    [0.6, 0.8],
    [0.7071, 0.7071],
    [0.0, 1.0]
])


# -----------------------------------
# MOCK QUERY EMBEDDINGS
# -----------------------------------

def fake_embeddings(texts):

    vectors = {
        "Linear regression": [1.0, 0.0],
        "Logistic regression": [0.0, 1.0],
        "Unknown topic": [-1.0, 0.0]
    }

    return np.array([
        vectors[text]
        for text in texts
    ])


# -----------------------------------
# MOCK CROSS-ENCODER
# -----------------------------------

def fake_reranker(question, results, top_k=3):

    score_map = {
        "Linear regression": {
            1: 8.0,
            2: -7.0,
            3: 2.0,
            4: -10.0
        },
        "Logistic regression": {
            1: -8.0,
            2: 9.0,
            3: 3.0,
            4: -9.0
        }
    }

    reranked = []

    for result in results:

        score = score_map.get(
            question, {}
        ).get(
            result["chunk_id"], -10.0
        )

        reranked.append({
            **result,
            "rerank_score": score
        })

    reranked.sort(
        key=lambda result: result["rerank_score"],
        reverse=True
    )

    return reranked[:top_k]


# -----------------------------------
# COMMON RETRIEVAL HELPER
# -----------------------------------

def run_retrieval(queries, **overrides):

    settings = {
        "queries": queries,
        "chunks": CHUNKS,
        "embeddings": EMBEDDINGS,
        "top_k": 3,
        "min_score": 0.3,
        "use_mmr": False,
        "fetch_k": 4,
        "max_chunks": 5,
        "context_token_budget": 1800,
        "use_reranker": True,
        "rerank_threshold": -5.0
    }

    settings.update(overrides)

    return retrieve_multi_query(**settings)


# -----------------------------------
# TEST 1: SINGLE-QUERY RERANKING
# -----------------------------------

def test_single_query():

    results = retrieve_page_chunks_reranked(
        question="Linear regression",
        chunks=CHUNKS,
        embeddings=EMBEDDINGS,
        top_k=3,
        min_score=0.3,
        fetch_k=4,
        rerank_threshold=-5.0
    )

    ids = [
        result["chunk_id"]
        for result in results
    ]

    assert ids == [1, 3]

    assert all(
        "rerank_score" in result
        for result in results
    )

    print("Selected IDs:", ids)


# -----------------------------------
# TEST 2: THRESHOLD FILTERING
# -----------------------------------

def test_threshold_filtering():

    results = run_retrieval(
        ["Linear regression"],
        rerank_threshold=5.0
    )

    ids = [
        result["chunk_id"]
        for result in results
    ]

    assert ids == [1]

    assert all(
        result["rerank_score"] >= 5.0
        for result in results
    )


# -----------------------------------
# TEST 3: MULTI-QUERY COVERAGE
# -----------------------------------

def test_multi_query():

    results = run_retrieval([
        "Linear regression",
        "Logistic regression"
    ])

    ids = [
        result["chunk_id"]
        for result in results
    ]

    assert ids == [1, 2, 3]

    assert len(ids) == len(set(ids))

    print("Selected IDs:", ids)


# -----------------------------------
# TEST 4: RERANKING METADATA
# -----------------------------------

def test_metadata():

    results = run_retrieval([
        "Linear regression",
        "Logistic regression"
    ])

    shared_chunk = next(
        result
        for result in results
        if result["chunk_id"] == 3
    )

    assert set(
        shared_chunk["matched_queries"]
    ) == {
        "Linear regression",
        "Logistic regression"
    }

    assert shared_chunk["rerank_scores"] == {
        "Linear regression": 2.0,
        "Logistic regression": 3.0
    }

    assert shared_chunk["rerank_score"] == 3.0

    assert "score" in shared_chunk
    assert "page" in shared_chunk
    assert "chunk" in shared_chunk

    print("Shared chunk:", shared_chunk)


# -----------------------------------
# TEST 5: MAXIMUM CHUNK LIMIT
# -----------------------------------

def test_chunk_limit():

    results = run_retrieval(
        [
            "Linear regression",
            "Logistic regression"
        ],
        max_chunks=2
    )

    ids = [
        result["chunk_id"]
        for result in results
    ]

    assert ids == [1, 2]


# -----------------------------------
# TEST 6: CONTEXT TOKEN BUDGET
# -----------------------------------

def test_token_budget():

    results = run_retrieval(
        [
            "Linear regression",
            "Logistic regression"
        ],
        context_token_budget=20
    )

    tokens = estimate_tokens(
        format_context(results)
    )

    assert tokens <= 20

    assert len(results) == 1

    print("Estimated context tokens:", tokens)


# -----------------------------------
# TEST 7: NO SEMANTIC CANDIDATES
# -----------------------------------

def test_no_candidates():

    with patch(
        "app.reranker.rerank_chunks",
        side_effect=AssertionError(
            "Reranker should not be called."
        )
    ):

        results = run_retrieval(
            ["Unknown topic"]
        )

    assert results == []


# -----------------------------------
# TEST 8: ALL CANDIDATES REJECTED
# -----------------------------------

def test_all_rejected():

    results = run_retrieval(
        ["Linear regression"],
        rerank_threshold=100.0
    )

    assert results == []


# -----------------------------------
# TEST 9: BACKWARD COMPATIBILITY
# -----------------------------------

def test_standard_retrieval():

    with patch(
        "app.reranker.rerank_chunks",
        side_effect=AssertionError(
            "Reranker should be disabled."
        )
    ):

        results = run_retrieval(
            ["Linear regression"],
            use_reranker=False
        )

    ids = [
        result["chunk_id"]
        for result in results
    ]

    assert ids == [1, 3, 2]

    assert all(
        "rerank_score" not in result
        for result in results
    )


# -----------------------------------
# TEST 10: INVALID CANDIDATE POOL
# -----------------------------------

def test_invalid_candidate_pool():

    try:

        run_retrieval(
            ["Linear regression"],
            top_k=3,
            fetch_k=2
        )

    except ValueError as error:

        print("Expected error:", error)

        return

    raise AssertionError(
        "Expected ValueError was not raised."
    )


# -----------------------------------
# TEST 11: DUPLICATE SEARCH QUERIES
# -----------------------------------

def test_duplicate_queries():

    with patch(
        "app.reranker.rerank_chunks",
        side_effect=fake_reranker
    ) as mocked_reranker:

        results = run_retrieval([
            "Linear regression",
            "linear regression",
            "  Linear regression  "
        ])

        assert mocked_reranker.call_count == 1

    ids = [
        result["chunk_id"]
        for result in results
    ]

    assert ids == [1, 3]


# -----------------------------------
# TEST 12: INVALID RERANK THRESHOLD
# -----------------------------------

def test_invalid_threshold():

    try:

        run_retrieval(
            ["Linear regression"],
            rerank_threshold=float("nan")
        )

    except ValueError as error:

        print("Expected error:", error)

        return

    raise AssertionError(
        "Expected ValueError was not raised."
    )


# -----------------------------------
# RUN ALL TESTS
# -----------------------------------

def main():

    tests = [
        test_single_query,
        test_threshold_filtering,
        test_multi_query,
        test_metadata,
        test_chunk_limit,
        test_token_budget,
        test_no_candidates,
        test_all_rejected,
        test_standard_retrieval,
        test_invalid_candidate_pool,
        test_duplicate_queries,
        test_invalid_threshold
    ]

    passed = 0

    failures = []

    with patch(
        "app.retrieval.generate_embeddings",
        side_effect=fake_embeddings
    ), patch(
        "app.reranker.rerank_chunks",
        side_effect=fake_reranker
    ):

        for index, test in enumerate(
            tests, start=1
        ):

            print("\n" + "=" * 50)

            print(
                f"TEST {index}: "
                f"{test.__name__.upper()}"
            )

            try:

                test()

                passed += 1

                print("TEST PASSED")

            except Exception as error:

                failures.append(
                    (test.__name__, str(error))
                )

                print("TEST FAILED:", repr(error))

    print("\n" + "=" * 50)

    print(
        f"TOTAL TESTS PASSED: "
        f"{passed}/{len(tests)}"
    )

    print("FAILED TESTS:", len(failures))

    if failures:

        for name, error in failures:

            print(name, ":", error)

        raise SystemExit(1)

    print(
        "ALL INTEGRATED RERANKING TESTS PASSED"
    )


if __name__ == "__main__":

    main()
