

import time

import numpy as np
import pymupdf

from app.embeddings import generate_embeddings

from app.retrieval import (
    build_page_index,
    select_mmr_indices
)


# -----------------------------------
# LOAD PDF
# -----------------------------------

pdf_path = input(
    "Enter PDF file path: "
).strip().strip('"')

pages = []

with pymupdf.open(pdf_path) as doc:

    for page_number, page in enumerate(
        doc,
        start=1
    ):

        text = " ".join(
            page.get_text().split()
        )

        if text:

            pages.append({
                "page": page_number,
                "text": text
            })


# -----------------------------------
# BUILD DOCUMENT INDEX
# -----------------------------------

print("\nBuilding document index...")

start_time = time.perf_counter()

chunks, embeddings = build_page_index(pages)

index_time = time.perf_counter() - start_time

print("\n--- DOCUMENT INDEX ---")

print("Pages:", len(pages))

print("Chunks:", len(chunks))

print("Embedding shape:", embeddings.shape)

print(
    "Indexing time:",
    round(index_time, 4),
    "seconds"
)


# -----------------------------------
# RETRIEVAL CONFIGURATION
# -----------------------------------

TOP_K = 3

FETCH_K = 10

MIN_SCORE = 0.3

LAMBDA_VALUES = [
    0.75,
    0.8,
    0.85
]


# -----------------------------------
# STANDARD SIMILARITY SELECTION
# -----------------------------------

def select_standard_indices(scores):

    ranked_indices = np.argsort(scores)[::-1]

    return [
        int(index)
        for index in ranked_indices
        if scores[index] >= MIN_SCORE
    ][:TOP_K]


# -----------------------------------
# CALCULATE RETRIEVAL METRICS
# -----------------------------------

def calculate_metrics(indices, scores):

    if not indices:

        return {
            "average_relevance": None,
            "average_redundancy": None,
            "maximum_redundancy": None
        }

    average_relevance = float(
        np.mean(scores[indices])
    )

    if len(indices) < 2:

        return {
            "average_relevance": average_relevance,
            "average_redundancy": None,
            "maximum_redundancy": None
        }

    selected_embeddings = embeddings[indices]

    similarity_matrix = (
        selected_embeddings
        @ selected_embeddings.T
    )

    upper_indices = np.triu_indices(
        len(indices),
        k=1
    )

    pairwise_similarities = (
        similarity_matrix[upper_indices]
    )

    return {
        "average_relevance": average_relevance,

        "average_redundancy": float(
            np.mean(pairwise_similarities)
        ),

        "maximum_redundancy": float(
            np.max(pairwise_similarities)
        )
    }


# -----------------------------------
# DISPLAY RETRIEVAL RESULTS
# -----------------------------------

def display_results(
    method,
    indices,
    scores,
    elapsed_time
):

    print("\n" + "=" * 60)

    print(method)

    print("=" * 60)

    if not indices:

        print("No relevant chunks found.")

        return

    for rank, index in enumerate(
        indices,
        start=1
    ):

        chunk = chunks[index]

        print(f"\n--- Rank {rank} ---")

        print("Chunk ID:", chunk["chunk_id"])

        print("Page:", chunk["page"])

        print(
            "Relevance:",
            round(float(scores[index]), 6)
        )

        print("\nContent:")

        print(chunk["text"])

    metrics = calculate_metrics(
        indices,
        scores
    )

    print("\n--- RETRIEVAL METRICS ---")

    for name, value in metrics.items():

        if value is None:

            print(name, ": N/A")

        else:

            print(name, ":", round(value, 6))

    print(
        "Selection time:",
        round(elapsed_time * 1000, 4),
        "milliseconds"
    )


# -----------------------------------
# INTERACTIVE QUESTION LOOP
# -----------------------------------

while True:

    question = input(
        "\nEnter question (or exit): "
    ).strip()

    if question.lower() == "exit":

        break

    if not question:

        print("Question cannot be empty.")

        continue

    # Generate question embedding once

    start_time = time.perf_counter()

    question_embedding = (
        generate_embeddings([question])[0]
    )

    embedding_time = (
        time.perf_counter() - start_time
    )

    # Calculate shared relevance scores

    scores = embeddings @ question_embedding

    print("\nQuestion:", question)

    print(
        "Question embedding time:",
        round(embedding_time, 4),
        "seconds"
    )

    # -----------------------------------
    # STANDARD RETRIEVAL
    # -----------------------------------

    start_time = time.perf_counter()

    standard_indices = (
        select_standard_indices(scores)
    )

    standard_time = (
        time.perf_counter() - start_time
    )

    display_results(
        method="STANDARD SIMILARITY SEARCH",
        indices=standard_indices,
        scores=scores,
        elapsed_time=standard_time
    )

    # -----------------------------------
    # MMR RETRIEVAL
    # -----------------------------------

    for lambda_value in LAMBDA_VALUES:

        start_time = time.perf_counter()

        mmr_indices = select_mmr_indices(
            scores=scores,
            embeddings=embeddings,
            top_k=TOP_K,
            fetch_k=FETCH_K,
            min_score=MIN_SCORE,
            lambda_mult=lambda_value
        )

        mmr_time = (
            time.perf_counter() - start_time
        )

        display_results(
            method=f"MMR (Lambda = {lambda_value})",
            indices=mmr_indices,
            scores=scores,
            elapsed_time=mmr_time
        )


print("\nRetrieval comparison completed.")
