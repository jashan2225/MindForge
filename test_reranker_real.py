import time
from pathlib import Path

import pymupdf

from app.retrieval import (
    build_page_index,
    retrieve_page_chunks
)

from app.reranker import (
    load_reranker,
    rerank_chunks
)


PDF_PATH = (
    Path(__file__).resolve().parent
    / "evaluation"
    / "test_document.pdf"
)

TOP_K = 3
FETCH_K = 10
MIN_SCORE = 0.30
LAMBDA_MULT = 0.80


def clean_text(text):

    return "\n".join(
        " ".join(line.split())
        for line in text.splitlines()
        if line.strip()
    )


def extract_pdf_pages(pdf_path):

    pages = []

    with pymupdf.open(pdf_path) as doc:

        print("Total PDF pages:", len(doc))

        for page_number, page in enumerate(
            doc, start=1
        ):

            text = clean_text(page.get_text())

            if text:
                pages.append({
                    "page": page_number,
                    "text": text
                })

    if not pages:
        raise ValueError(
            "No readable PDF content found."
        )

    return pages


def calculate_metrics(results, expected_pages):

    retrieved_pages = list(dict.fromkeys(
        result["page"]
        for result in results
    ))

    retrieved = set(retrieved_pages)
    expected = set(expected_pages)

    relevant = retrieved.intersection(expected)

    if not expected:

        return {
            "retrieved_pages": retrieved_pages,
            "precision": None,
            "recall": None,
            "f1": None,
            "reciprocal_rank": None,
            "correct_rejection": not retrieved
        }

    precision = (
        len(relevant) / len(retrieved)
        if retrieved else 0.0
    )

    recall = len(relevant) / len(expected)

    f1 = (
        2 * precision * recall
        / (precision + recall)
        if precision + recall > 0
        else 0.0
    )

    reciprocal_rank = 0.0

    for rank, page in enumerate(
        retrieved_pages, start=1
    ):

        if page in expected:

            reciprocal_rank = 1 / rank
            break

    return {
        "retrieved_pages": retrieved_pages,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "reciprocal_rank": reciprocal_rank,
        "correct_rejection": None
    }


def display_results(
    title,
    results,
    expected_pages,
    elapsed_time
):

    print(f"\n--- {title} ---")

    for rank, result in enumerate(
        results, start=1
    ):

        print(f"\nRank: {rank}")
        print("Chunk ID:", result["chunk_id"])
        print("Page:", result["page"])

        print(
            f"Similarity score: "
            f"{result['score']:.4f}"
        )

        if "rerank_score" in result:

            print(
                f"Rerank score: "
                f"{result['rerank_score']:.4f}"
            )

        print("Content:", result["chunk"])

    metrics = calculate_metrics(
        results,
        expected_pages
    )

    print("\nExpected pages:", expected_pages)

    print(
        "Retrieved pages:",
        metrics["retrieved_pages"]
    )

    for key in [
        "precision",
        "recall",
        "f1",
        "reciprocal_rank"
    ]:

        value = metrics[key]

        if value is not None:
            print(f"{key}: {value:.4f}")

    if metrics["correct_rejection"] is not None:

        print(
            "Correct rejection:",
            metrics["correct_rejection"]
        )

    print(f"Execution time: {elapsed_time:.4f}s")

    return metrics


def main():

    print("\n--- PDF EXTRACTION ---")

    pages = extract_pdf_pages(PDF_PATH)

    print("\n--- BUILDING DOCUMENT INDEX ---")

    chunks, embeddings = build_page_index(pages)

    print("Total chunks:", len(chunks))
    print("Embedding shape:", embeddings.shape)

    print("\n--- LOADING RERANKER ---")

    start = time.perf_counter()

    load_reranker()

    print(
        "Model loading time:",
        round(time.perf_counter() - start, 4),
        "seconds"
    )

    questions = [
        {
            "question": "What is linear regression?",
            "expected_pages": [1]
        },
        {
            "question": "Compare linear regression and logistic regression.",
            "expected_pages": [1, 2]
        },
        {
            "question": "Compare KNN, SVM and decision trees.",
            "expected_pages": [3, 4, 5]
        },
        {
            "question": "Compare K-means and DBSCAN.",
            "expected_pages": [6, 7]
        },
        {
            "question": "Compare precision, recall and F1-score.",
            "expected_pages": [9]
        },
        {
            "question": "Explain neural networks and backpropagation.",
            "expected_pages": [10]
        },
        {
            "question": "Explain logistic regression and random forests.",
            "expected_pages": [2]
        },
        {
            "question": "Explain random forests.",
            "expected_pages": []
        },
        {
            "question": "What is the capital of France?",
            "expected_pages": []
        },
        {
            "question": "Explain the architecture of a transformer.",
            "expected_pages": []
        }
    ]

    for index, item in enumerate(
        questions, start=1
    ):

        question = item["question"]
        expected_pages = item["expected_pages"]

        print("\n" + "=" * 70)
        print(f"QUESTION {index}/{len(questions)}")
        print(question)
        print("=" * 70)

        # Strategy 1: Semantic retrieval

        start = time.perf_counter()

        candidates = retrieve_page_chunks(
            question=question,
            chunks=chunks,
            embeddings=embeddings,
            top_k=FETCH_K,
            min_score=MIN_SCORE,
            use_mmr=False
        )

        candidate_time = (
            time.perf_counter() - start
        )

        standard_results = candidates[:TOP_K]

        standard_metrics = display_results(
            "STANDARD RETRIEVAL",
            standard_results,
            expected_pages,
            candidate_time
        )

        # Candidate pool coverage

        candidate_metrics = calculate_metrics(
            candidates,
            expected_pages
        )

        print("\n--- CANDIDATE POOL ---")
        print("Total candidates:", len(candidates))

        print(
            "Candidate pages:",
            candidate_metrics["retrieved_pages"]
        )

        print(
            "Candidate recall:",
            candidate_metrics["recall"]
        )

        # Strategy 2: MMR retrieval

        start = time.perf_counter()

        mmr_results = retrieve_page_chunks(
            question=question,
            chunks=chunks,
            embeddings=embeddings,
            top_k=TOP_K,
            min_score=MIN_SCORE,
            use_mmr=True,
            fetch_k=FETCH_K,
            lambda_mult=LAMBDA_MULT
        )

        mmr_time = time.perf_counter() - start

        mmr_metrics = display_results(
            "MMR RETRIEVAL",
            mmr_results,
            expected_pages,
            mmr_time
        )

        # Strategy 3: Cross-encoder reranking

        start = time.perf_counter()

        scored_candidates = rerank_chunks(
            question=question,
            results=candidates,
            top_k=FETCH_K
        )

        reranking_time = (
            time.perf_counter() - start
        )

        reranked_results = scored_candidates[:TOP_K]

        reranked_metrics = display_results(
            "CROSS-ENCODER RERANKING",
            reranked_results,
            expected_pages,
            candidate_time + reranking_time
        )

        print("\n--- RERANKING LATENCY ---")

        print(
            f"Candidate retrieval: "
            f"{candidate_time:.4f}s"
        )

        print(
            f"Cross-encoder inference: "
            f"{reranking_time:.4f}s"
        )

        print("\n--- STRATEGY COMPARISON ---")

        print(
            "Standard pages:",
            standard_metrics["retrieved_pages"]
        )

        print(
            "MMR pages:",
            mmr_metrics["retrieved_pages"]
        )

        print(
            "Reranked pages:",
            reranked_metrics["retrieved_pages"]
        )

        # Inspect potential filtering thresholds.
        # These are experimental, not production defaults.

        print("\n--- EXPERIMENTAL SCORE FILTERING ---")

        for threshold in [-5.0, 0.0, 2.0, 5.0]:

            filtered_results = [
                result
                for result in scored_candidates
                if result["rerank_score"] >= threshold
            ][:TOP_K]

            metrics = calculate_metrics(
                filtered_results,
                expected_pages
            )

            print(f"\nThreshold: {threshold}")

            print(
                "Retrieved pages:",
                metrics["retrieved_pages"]
            )

            print("Precision:", metrics["precision"])
            print("Recall:", metrics["recall"])
            print("F1:", metrics["f1"])

            print(
                "Correct rejection:",
                metrics["correct_rejection"]
            )

    print("\n" + "=" * 70)
    print("REAL DOCUMENT RERANKING TEST COMPLETE")
    print("=" * 70)


if __name__ == "__main__":
    main()
