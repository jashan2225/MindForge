
import time
import tomllib

import numpy as np
import pymupdf

from app.embeddings import generate_embeddings

from app.query_decomposition import decompose_query

from app.retrieval import (
    build_page_index,
    retrieve_multi_query,
    format_context
)

from app.token_utils import estimate_tokens


# -----------------------------------
# TEST CONFIGURATION
# -----------------------------------

MIN_SCORE = 0.3
LAMBDA_MULT = 0.8
FETCH_K = 10

CONTEXT_TOKEN_BUDGET = 1800
MAX_FINAL_CHUNKS = 5


# -----------------------------------
# CLEAN PDF TEXT
# -----------------------------------

def clean_text(text):

    lines = text.splitlines()

    cleaned_lines = []

    for line in lines:

        line = " ".join(line.split())

        if line:

            cleaned_lines.append(line)

    return "\n".join(cleaned_lines)


# -----------------------------------
# EXTRACT PDF PAGES
# -----------------------------------

def extract_pdf_pages(pdf_path):

    pages = []

    with pymupdf.open(pdf_path) as document:

        print("Total PDF pages:", len(document))

        for page_number, page in enumerate(
            document,
            start=1
        ):

            text = clean_text(page.get_text())

            if text:

                pages.append({
                    "page": page_number,
                    "text": text
                })

    if not pages:

        raise ValueError(
            "No readable text found in PDF."
        )

    return pages


# -----------------------------------
# CALCULATE RETRIEVAL METRICS
# -----------------------------------

def calculate_metrics(
    results,
    question_embedding,
    embeddings,
    chunk_lookup
):

    if not results:

        return {
            "chunks": 0,
            "pages": 0,
            "context_tokens": 0,
            "average_relevance": None,
            "average_redundancy": None,
            "maximum_redundancy": None
        }

    selected_indices = [
        chunk_lookup[result["chunk_id"]]
        for result in results
    ]

    selected_embeddings = embeddings[
        selected_indices
    ]

    # Evaluate all chunks against the same
    # original question embedding.

    relevance_scores = (
        selected_embeddings
        @ question_embedding
    )

    average_relevance = float(
        np.mean(relevance_scores)
    )

    redundancy_scores = []

    for i in range(len(selected_embeddings)):

        for j in range(
            i + 1,
            len(selected_embeddings)
        ):

            similarity = float(
                selected_embeddings[i]
                @ selected_embeddings[j]
            )

            redundancy_scores.append(similarity)

    average_redundancy = (
        float(np.mean(redundancy_scores))
        if redundancy_scores
        else None
    )

    maximum_redundancy = (
        float(np.max(redundancy_scores))
        if redundancy_scores
        else None
    )

    return {
        "chunks": len(results),

        "pages": len({
            result["page"]
            for result in results
        }),

        "context_tokens": estimate_tokens(
            format_context(results)
        ),

        "average_relevance": average_relevance,

        "average_redundancy": average_redundancy,

        "maximum_redundancy": maximum_redundancy
    }


# -----------------------------------
# DISPLAY RETRIEVAL RESULTS
# -----------------------------------

def display_results(
    title,
    results,
    metrics,
    elapsed_time
):

    print("\n" + "=" * 65)

    print(title)

    print("=" * 65)

    if not results:

        print("No relevant chunks selected.")

    for rank, result in enumerate(
        results,
        start=1
    ):

        print(f"\n--- RESULT {rank} ---")

        print("Chunk ID:", result["chunk_id"])

        print("Page:", result["page"])

        print(
            "Retrieval score:",
            round(result["score"], 6)
        )

        print(
            "Matched queries:",
            result.get("matched_queries", [])
        )

        print("\nContent:")

        print(result["chunk"])

    print("\n--- RETRIEVAL METRICS ---")

    for name, value in metrics.items():

        if isinstance(value, float):

            value = round(value, 6)

        print(f"{name}: {value}")

    print(
        "Retrieval time:",
        round(elapsed_time, 4),
        "seconds"
    )


# -----------------------------------
# RUN ONE RETRIEVAL STRATEGY
# -----------------------------------

def run_retrieval(
    queries,
    chunks,
    embeddings,
    top_k,
    max_chunks
):

    start_time = time.perf_counter()

    results = retrieve_multi_query(
        queries=queries,
        chunks=chunks,
        embeddings=embeddings,
        top_k=top_k,
        min_score=MIN_SCORE,
        use_mmr=True,
        fetch_k=FETCH_K,
        lambda_mult=LAMBDA_MULT,
        max_chunks=max_chunks,
        context_token_budget=CONTEXT_TOKEN_BUDGET
    )

    elapsed_time = (
        time.perf_counter() - start_time
    )

    return results, elapsed_time


# -----------------------------------
# LOAD GROQ API KEY
# -----------------------------------

with open(
    ".streamlit/secrets.toml",
    "rb"
) as file:

    secrets = tomllib.load(file)

api_key = secrets["GROQ_API_KEY"]


# -----------------------------------
# LOAD AND INDEX PDF
# -----------------------------------

pdf_path = input(
    "Enter PDF file path: "
).strip().strip('"')

pages = extract_pdf_pages(pdf_path)

print("\nBuilding document index...")

chunks, embeddings = build_page_index(pages)

chunk_lookup = {
    chunk["chunk_id"]: index
    for index, chunk in enumerate(chunks)
}

print("Readable pages:", len(pages))

print("Total chunks:", len(chunks))

print("Embedding shape:", embeddings.shape)


# -----------------------------------
# INTERACTIVE RETRIEVAL COMPARISON
# -----------------------------------

while True:

    question = input(
        "\nEnter question (or exit): "
    ).strip()

    if question.lower() == "exit":

        break

    if not question:

        continue

    try:

        # Common evaluation embedding

        question_embedding = (
            generate_embeddings([question])[0]
        )

        # ---------------------------
        # QUERY DECOMPOSITION
        # ---------------------------

        decomposition_start = (
            time.perf_counter()
        )

        subqueries = decompose_query(
            question,
            api_key
        )

        decomposition_time = (
            time.perf_counter()
            - decomposition_start
        )

        # ---------------------------
        # STRATEGY 1: SINGLE QUERY
        # TOP K = 3
        # ---------------------------

        single_3, time_3 = run_retrieval(
            queries=[question],
            chunks=chunks,
            embeddings=embeddings,
            top_k=3,
            max_chunks=3
        )

        # ---------------------------
        # STRATEGY 2: SINGLE QUERY
        # TOP K = 5
        # ---------------------------

        single_5, time_5 = run_retrieval(
            queries=[question],
            chunks=chunks,
            embeddings=embeddings,
            top_k=5,
            max_chunks=5
        )

        # ---------------------------
        # STRATEGY 3: MULTI-QUERY
        # ---------------------------

        multi_results, multi_time = run_retrieval(
            queries=subqueries,
            chunks=chunks,
            embeddings=embeddings,
            top_k=3,
            max_chunks=MAX_FINAL_CHUNKS
        )

        # ---------------------------
        # CALCULATE METRICS
        # ---------------------------

        metrics_3 = calculate_metrics(
            single_3,
            question_embedding,
            embeddings,
            chunk_lookup
        )

        metrics_5 = calculate_metrics(
            single_5,
            question_embedding,
            embeddings,
            chunk_lookup
        )

        multi_metrics = calculate_metrics(
            multi_results,
            question_embedding,
            embeddings,
            chunk_lookup
        )

        # ---------------------------
        # DISPLAY ALL RESULTS
        # ---------------------------

        display_results(
            "SINGLE-QUERY MMR (TOP 3)",
            single_3,
            metrics_3,
            time_3
        )

        display_results(
            "SINGLE-QUERY MMR (TOP 5)",
            single_5,
            metrics_5,
            time_5
        )

        display_results(
            "DECOMPOSED MULTI-QUERY MMR",
            multi_results,
            multi_metrics,
            multi_time
        )

        # ---------------------------
        # COMPARISON SUMMARY
        # ---------------------------

        print("\n" + "=" * 65)

        print("FINAL COMPARISON")

        print("=" * 65)

        print("Original question:", question)

        print("Generated subqueries:", subqueries)

        print(
            "Single-query top 3 IDs:",
            [
                result["chunk_id"]
                for result in single_3
            ]
        )

        print(
            "Single-query top 5 IDs:",
            [
                result["chunk_id"]
                for result in single_5
            ]
        )

        print(
            "Multi-query IDs:",
            [
                result["chunk_id"]
                for result in multi_results
            ]
        )

        single_ids = {
            result["chunk_id"]
            for result in single_5
        }

        multi_ids = {
            result["chunk_id"]
            for result in multi_results
        }

        print(
            "New chunks from decomposition:",
            sorted(multi_ids - single_ids)
        )

        print(
            "Shared chunks:",
            sorted(multi_ids & single_ids)
        )

        print(
            "Decomposition time:",
            round(decomposition_time, 4),
            "seconds"
        )

        print(
            "Multi-query retrieval time:",
            round(multi_time, 4),
            "seconds"
        )

        print(
            "Combined decomposition and retrieval time:",
            round(
                decomposition_time + multi_time,
                4
            ),
            "seconds"
        )

        print("\nSingle top 3 metrics:", metrics_3)

        print("\nSingle top 5 metrics:", metrics_5)

        print("\nMulti-query metrics:", multi_metrics)

    except Exception as error:

        print(
            "Test failed:",
            type(error).__name__,
            str(error)
        )

print("\nReal PDF testing completed.")
