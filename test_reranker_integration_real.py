import json
import time

from pathlib import Path

from evaluation.evaluate_retrieval import (
    extract_pdf_pages,
    calculate_metrics
)

from app.retrieval import (
    build_page_index,
    retrieve_multi_query,
    format_context
)

from app.reranker import load_reranker
from app.token_utils import estimate_tokens


# -----------------------------------
# CONFIGURATION
# -----------------------------------

BASE_DIR = Path(__file__).resolve().parent

PDF_PATH = (
    BASE_DIR / "evaluation" / "test_document.pdf"
)

RESULTS_PATH = (
    BASE_DIR / "evaluation" / "reranking_results.json"
)

TOP_K = 3
FETCH_K = 10
MAX_CHUNKS = 5

SEMANTIC_THRESHOLD = 0.30
MULTI_QUERY_THRESHOLD = 0.35
RERANK_THRESHOLD = -5.0

CONTEXT_TOKEN_BUDGET = 1800


# -----------------------------------
# LOAD PREVIOUS EVALUATION RESULTS
# -----------------------------------

def load_previous_results():

    with open(
        RESULTS_PATH,
        "r",
        encoding="utf-8"
    ) as file:

        report = json.load(file)

    if report.get("failed_questions"):
        raise ValueError(
            "Previous evaluation contains failures."
        )

    questions = report["question_results"]

    if not questions:
        raise ValueError(
            "No previous evaluation questions found."
        )

    return questions


# -----------------------------------
# RUN INTEGRATED RETRIEVAL
# -----------------------------------

def run_retrieval(
    queries,
    chunks,
    embeddings,
    min_score,
    max_chunks
):

    start = time.perf_counter()

    results = retrieve_multi_query(
        queries=queries,
        chunks=chunks,
        embeddings=embeddings,
        top_k=TOP_K,
        min_score=min_score,
        use_mmr=False,
        fetch_k=FETCH_K,
        max_chunks=max_chunks,
        context_token_budget=CONTEXT_TOKEN_BUDGET,
        use_reranker=True,
        rerank_threshold=RERANK_THRESHOLD
    )

    elapsed = time.perf_counter() - start

    return results, elapsed


# -----------------------------------
# VALIDATE RETRIEVAL RESULTS
# -----------------------------------

def validate_results(results, max_chunks):

    ids = [
        result["chunk_id"]
        for result in results
    ]

    assert len(ids) == len(set(ids)), (
        "Duplicate chunks found."
    )

    assert len(results) <= max_chunks, (
        "Maximum chunk limit exceeded."
    )

    tokens = estimate_tokens(
        format_context(results)
    )

    assert tokens <= CONTEXT_TOKEN_BUDGET, (
        "Context token budget exceeded."
    )

    for result in results:

        assert result["rerank_score"] >= RERANK_THRESHOLD

        assert "matched_queries" in result

        assert "rerank_scores" in result

        assert "page" in result

        assert "score" in result

        assert "chunk" in result

    return ids


# -----------------------------------
# COMPARE AGAINST PREVIOUS EVALUATION
# -----------------------------------

def compare_results(
    strategy,
    results,
    previous_results,
    expected_pages,
    max_chunks,
    elapsed
):

    current_ids = validate_results(
        results,
        max_chunks
    )

    previous_ids = previous_results["chunk_ids"]

    metrics = calculate_metrics(
        results,
        expected_pages
    )

    equivalent = current_ids == previous_ids

    print("\n--- EQUIVALENCE CHECK ---")

    print("Strategy:", strategy)

    print("Previous chunk IDs:", previous_ids)

    print("Current chunk IDs:", current_ids)

    print("Expected pages:", expected_pages)

    print(
        "Retrieved pages:",
        metrics["retrieved_pages"]
    )

    print("Precision:", metrics["precision"])

    print("Recall:", metrics["recall"])

    print(
        "Context tokens:",
        metrics["context_tokens"]
    )

    print(
        "Retrieval time:",
        f"{elapsed:.4f}s"
    )

    print(
        "Equivalence:",
        "PASSED" if equivalent else "FAILED"
    )

    return equivalent


# -----------------------------------
# MAIN TEST RUNNER
# -----------------------------------

def main():

    print("\nLoading previous evaluation results...")

    questions = load_previous_results()

    print("Total questions:", len(questions))

    print("\nExtracting PDF pages...")

    pages = extract_pdf_pages(PDF_PATH)

    print("\nBuilding document index...")

    chunks, embeddings = build_page_index(pages)

    print("Total chunks:", len(chunks))

    print("Embedding shape:", embeddings.shape)

    print("\nLoading real cross-encoder...")

    start = time.perf_counter()

    load_reranker()

    print(
        "Model loading time:",
        f"{time.perf_counter() - start:.4f}s"
    )

    passed = 0

    failures = []

    total_tests = len(questions) * 2

    for index, item in enumerate(
        questions,
        start=1
    ):

        question = item["question"]

        expected_pages = item["expected_pages"]

        subqueries = item["subqueries"]

        print("\n" + "=" * 60)

        print(
            f"QUESTION {index}/{len(questions)}"
        )

        print("Question:", question)

        print("Subqueries:", subqueries)

        strategies = [
            {
                "name": "Filtered Cross-Encoder",
                "queries": [question],
                "min_score": SEMANTIC_THRESHOLD,
                "max_chunks": TOP_K
            },
            {
                "name": "Multi-Query Cross-Encoder",
                "queries": subqueries,
                "min_score": MULTI_QUERY_THRESHOLD,
                "max_chunks": MAX_CHUNKS
            }
        ]

        for strategy in strategies:

            name = strategy["name"]

            try:

                results, elapsed = run_retrieval(
                    queries=strategy["queries"],
                    chunks=chunks,
                    embeddings=embeddings,
                    min_score=strategy["min_score"],
                    max_chunks=strategy["max_chunks"]
                )

                equivalent = compare_results(
                    strategy=name,
                    results=results,
                    previous_results=(
                        item["strategies"][name]
                    ),
                    expected_pages=expected_pages,
                    max_chunks=strategy["max_chunks"],
                    elapsed=elapsed
                )

                if equivalent:

                    passed += 1

                else:

                    failures.append({
                        "question": question,
                        "strategy": name,
                        "error": "Chunk IDs differ."
                    })

            except Exception as error:

                failures.append({
                    "question": question,
                    "strategy": name,
                    "error": str(error)
                })

                print("TEST FAILED:", repr(error))

    print("\n" + "=" * 60)

    print("FINAL INTEGRATION SUMMARY")

    print("=" * 60)

    print("Questions evaluated:", len(questions))

    print("Total strategy tests:", total_tests)

    print("Passed tests:", passed)

    print("Failed tests:", len(failures))

    if failures:

        print("\n--- FAILURE DETAILS ---")

        for failure in failures:

            print(failure)

        raise SystemExit(1)

    print(
        "\nALL REAL-MODEL INTEGRATION TESTS PASSED"
    )


if __name__ == "__main__":

    main()
