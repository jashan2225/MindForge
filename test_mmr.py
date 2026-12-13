

import numpy as np

from app.retrieval import select_mmr_indices


# -----------------------------------
# SYNTHETIC DOCUMENT CHUNKS
# -----------------------------------

chunks = [
    "Supervised learning uses labeled data.",
    "Supervised learning uses labeled examples.",
    "Unsupervised learning discovers patterns.",
    "Machine learning has practical applications.",
    "France is a country in Europe."
]


# -----------------------------------
# SYNTHETIC DOCUMENT EMBEDDINGS
# -----------------------------------

embeddings = np.array([
    [1.00, 0.00, 0.00],
    [0.99, 0.10, 0.00],
    [0.80, 0.00, 0.60],
    [0.70, -0.70, 0.10],
    [0.00, 1.00, 0.00]
])


# -----------------------------------
# NORMALIZE DOCUMENT EMBEDDINGS
# -----------------------------------

embeddings = embeddings / np.linalg.norm(
    embeddings,
    axis=1,
    keepdims=True
)


# -----------------------------------
# SYNTHETIC QUESTION EMBEDDING
# -----------------------------------

question_embedding = np.array([
    1.0,
    -0.2,
    0.3
])


# Normalize question embedding

question_embedding = (
    question_embedding
    / np.linalg.norm(question_embedding)
)


# -----------------------------------
# CALCULATE RELEVANCE SCORES
# -----------------------------------

scores = embeddings @ question_embedding


# -----------------------------------
# DISPLAY HELPER
# -----------------------------------

def display_results(indices):

    for rank, index in enumerate(
        indices,
        start=1
    ):

        print(f"\nRank: {rank}")

        print("Index:", index)

        print("Content:", chunks[index])

        print(
            "Relevance:",
            round(float(scores[index]), 4)
        )


# -----------------------------------
# STANDARD SIMILARITY SEARCH
# -----------------------------------

print("\n" + "=" * 50)

print("STANDARD SIMILARITY SEARCH")

standard_indices = [
    int(index)
    for index in np.argsort(scores)[::-1]
    if scores[index] >= 0.3
][:3]

display_results(standard_indices)


# -----------------------------------
# TEST 1: RELEVANCE AND DIVERSITY
# -----------------------------------

print("\n" + "=" * 50)

print("TEST 1: MMR RELEVANCE AND DIVERSITY")

mmr_indices = select_mmr_indices(
    scores=scores,
    embeddings=embeddings,
    top_k=3,
    fetch_k=5,
    min_score=0.3,
    lambda_mult=0.5
)

display_results(mmr_indices)

assert len(mmr_indices) == 3

assert mmr_indices[0] == 0

assert 1 not in mmr_indices

assert 4 not in mmr_indices

assert set(mmr_indices) == {0, 2, 3}

print("\nTEST PASSED")


# -----------------------------------
# TEST 2: RELEVANCE-ONLY SELECTION
# -----------------------------------

print("\n" + "=" * 50)

print("TEST 2: LAMBDA = 1.0")

relevance_indices = select_mmr_indices(
    scores=scores,
    embeddings=embeddings,
    top_k=3,
    fetch_k=5,
    min_score=0.3,
    lambda_mult=1.0
)

assert relevance_indices == standard_indices

print("\nTEST PASSED")


# -----------------------------------
# TEST 3: NO RELEVANT CANDIDATES
# -----------------------------------

print("\n" + "=" * 50)

print("TEST 3: NO RELEVANT CANDIDATES")

empty_indices = select_mmr_indices(
    scores=scores,
    embeddings=embeddings,
    top_k=3,
    fetch_k=5,
    min_score=1.1,
    lambda_mult=0.7
)

assert empty_indices == []

print("\nTEST PASSED")


# -----------------------------------
# TEST 4: LIMITED CANDIDATES
# -----------------------------------

print("\n" + "=" * 50)

print("TEST 4: LIMITED CANDIDATES")

limited_indices = select_mmr_indices(
    scores=scores,
    embeddings=embeddings,
    top_k=3,
    fetch_k=5,
    min_score=0.92,
    lambda_mult=0.7
)

assert len(limited_indices) == 2

assert set(limited_indices) == {0, 2}

print("\nTEST PASSED")


# -----------------------------------
# TEST 5: INVALID LAMBDA
# -----------------------------------

print("\n" + "=" * 50)

print("TEST 5: INVALID LAMBDA")

try:

    select_mmr_indices(
        scores=scores,
        embeddings=embeddings,
        lambda_mult=1.5
    )

except ValueError as error:

    print("Expected error:", error)

else:

    raise AssertionError(
        "Invalid lambda was not rejected."
    )

print("\nTEST PASSED")


# -----------------------------------
# TEST 6: INVALID CANDIDATE POOL
# -----------------------------------

print("\n" + "=" * 50)

print("TEST 6: INVALID CANDIDATE POOL")

try:

    select_mmr_indices(
        scores=scores,
        embeddings=embeddings,
        top_k=3,
        fetch_k=2
    )

except ValueError as error:

    print("Expected error:", error)

else:

    raise AssertionError(
        "Invalid fetch_k was not rejected."
    )

print("\nTEST PASSED")


# -----------------------------------
# TEST 7: NO DUPLICATE INDICES
# -----------------------------------

print("\n" + "=" * 50)

print("TEST 7: NO DUPLICATE INDICES")

selected_indices = select_mmr_indices(
    scores=scores,
    embeddings=embeddings,
    top_k=4,
    fetch_k=5,
    min_score=0.3,
    lambda_mult=0.7
)

assert len(selected_indices) == 4

assert len(selected_indices) == len(
    set(selected_indices)
)

print("\nTEST PASSED")


# -----------------------------------
# FINAL TEST SUMMARY
# -----------------------------------

print("\n" + "=" * 50)

print("TOTAL TESTS PASSED: 7/7")
