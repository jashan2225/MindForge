
import time
from pathlib import Path
from statistics import mean

import pymupdf

from app.retrieval import (
    build_page_index,
    retrieve_page_chunks
)

from app.sparse_retrieval import (
    build_sparse_index,
    retrieve_sparse_chunks
)

from app.hybrid_retrieval import (
    retrieve_hybrid_chunks
)


# ==================================================
# CONFIGURATION
# ==================================================

BASE_DIR = Path(__file__).resolve().parent

PDF_PATH = BASE_DIR / "evaluation" / "test_document.pdf"

TOP_K = 5

DENSE_FETCH_K = 10
SPARSE_FETCH_K = 10

DENSE_MIN_SCORE = 0.30
SPARSE_MIN_SCORE = 0.0

RRF_K = 60


# ==================================================
# TEST QUESTIONS
# ==================================================

TEST_CASES = [
    {
        "question": "What is linear regression?",
        "expected_pages": [1]
    },
    {
        "question": "What is logistic regression?",
        "expected_pages": [2]
    },
    {
        "question": "How does KNN work?",
        "expected_pages": [3]
    },
    {
        "question": "Explain support vector machines.",
        "expected_pages": [4]
    },
    {
        "question": "Compare KNN and SVM.",
        "expected_pages": [3, 4]
    },
    {
        "question": "Explain decision trees.",
        "expected_pages": [5]
    },
    {
        "question": "Compare K-means and DBSCAN.",
        "expected_pages": [6, 7]
    },
    {
        "question": "How does DBSCAN handle noise?",
        "expected_pages": [7]
    },
    {
        "question": "What is L2 regularization?",
        "expected_pages": [8]
    },
    {
        "question": "Explain precision, recall and F1 score.",
        "expected_pages": [9]
    },
    {
        "question": "Explain neural networks.",
        "expected_pages": [10]
    },
    {
        "question": "How can a model avoid memorizing training data?",
        "expected_pages": [8]
    },
    {
        "question": "What is the capital of France?",
        "expected_pages": []
    },
    {
        "question": "Explain transformer architecture.",
        "expected_pages": []
    },
    {
        "question": "How does Random Forest work?",
        "expected_pages": []
    }
]


# ==================================================
# PDF EXTRACTION
# ==================================================

def clean_text(text):

    return " ".join(text.split())


def extract_pdf_pages(pdf_path):

    if not pdf_path.exists():

        raise FileNotFoundError(
            f"PDF not found: {pdf_path}"
        )

    pages = []

    with pymupdf.open(str(pdf_path)) as document:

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


# ==================================================
# EVALUATION METRICS
# ==================================================

def calculate_metrics(results, expected_pages):

    retrieved_pages = list(
        dict.fromkeys(
            result["page"]
            for result in results
        )
    )

    expected_set = set(expected_pages)
    retrieved_set = set(retrieved_pages)

    relevant_pages = (
        expected_set & retrieved_set
    )

    irrelevant_pages = (
        retrieved_set - expected_set
    )

    missing_pages = (
        expected_set - retrieved_set
    )

    metrics = {
        "retrieved_pages": retrieved_pages,
        "relevant_pages": sorted(relevant_pages),
        "irrelevant_pages": sorted(irrelevant_pages),
        "missing_pages": sorted(missing_pages),
        "precision": None,
        "recall": None,
        "f1": None,
        "reciprocal_rank": None,
        "full_coverage": None,
        "correct_rejection": None,
        "false_positive": None
    }

    # Unanswerable questions.

    if not expected_pages:

        metrics["correct_rejection"] = not bool(
            results
        )

        metrics["false_positive"] = bool(
            results
        )

        return metrics

    # Answerable questions.

    precision = (
        len(relevant_pages) / len(retrieved_set)
        if retrieved_set else 0.0
    )

    recall = (
        len(relevant_pages) / len(expected_set)
    )

    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall > 0 else 0.0
    )

    reciprocal_rank = 0.0

    for rank, page in enumerate(
        retrieved_pages,
        start=1
    ):

        if page in expected_set:

            reciprocal_rank = 1.0 / rank

            break

    metrics.update({
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "reciprocal_rank": reciprocal_rank,
        "full_coverage": expected_set.issubset(
            retrieved_set
        )
    })

    return metrics


# ==================================================
# RETRIEVAL STRATEGIES
# ==================================================

def run_strategy(
    strategy,
    question,
    chunks,
    embeddings,
    bm25_index
):

    start_time = time.perf_counter()

    if strategy == "Dense":

        results = retrieve_page_chunks(
            question=question,
            chunks=chunks,
            embeddings=embeddings,
            top_k=TOP_K,
            min_score=DENSE_MIN_SCORE,
            use_mmr=False
        )

    elif strategy == "BM25":

        results = retrieve_sparse_chunks(
            question=question,
            chunks=chunks,
            bm25_index=bm25_index,
            top_k=TOP_K,
            min_score=SPARSE_MIN_SCORE
        )

    elif strategy == "Hybrid":

        results = retrieve_hybrid_chunks(
            question=question,
            chunks=chunks,
            embeddings=embeddings,
            bm25_index=bm25_index,
            top_k=TOP_K,
            dense_fetch_k=DENSE_FETCH_K,
            sparse_fetch_k=SPARSE_FETCH_K,
            dense_min_score=DENSE_MIN_SCORE,
            sparse_min_score=SPARSE_MIN_SCORE,
            rrf_k=RRF_K
        )

    else:

        raise ValueError(
            f"Unknown strategy: {strategy}"
        )

    elapsed_time = (
        time.perf_counter() - start_time
    )

    return results, elapsed_time


# ==================================================
# DISPLAY INDIVIDUAL RESULTS
# ==================================================

def print_results(
    strategy,
    results,
    metrics,
    elapsed_time
):

    print(f"\n--- {strategy.upper()} ---")

    print(
        f"Retrieved pages: "
        f"{metrics['retrieved_pages']}"
    )

    print(
        f"Relevant pages: "
        f"{metrics['relevant_pages']}"
    )

    print(
        f"Irrelevant pages: "
        f"{metrics['irrelevant_pages']}"
    )

    print(
        f"Missing pages: "
        f"{metrics['missing_pages']}"
    )

    if not results:

        print("No chunks retrieved.")

    for rank, result in enumerate(
        results,
        start=1
    ):

        print(
            f"\nRank {rank} | "
            f"Chunk {result['chunk_id']} | "
            f"Page {result['page']}"
        )

        for key, label in [
            ("score", "Semantic score"),
            ("bm25_score", "BM25 score"),
            ("rrf_score", "RRF score")
        ]:

            value = result.get(key)

            if value is not None:

                print(f"{label}: {value:.6f}")

        if strategy == "Hybrid":

            print(
                f"Dense rank: "
                f"{result.get('dense_rank')}"
            )

            print(
                f"Sparse rank: "
                f"{result.get('sparse_rank')}"
            )

        print(
            f"Content: {result['chunk'][:150]}"
        )

    if metrics["precision"] is not None:

        print(
            f"\nPrecision: "
            f"{metrics['precision']:.4f}"
        )

        print(
            f"Recall: {metrics['recall']:.4f}"
        )

        print(
            f"F1: {metrics['f1']:.4f}"
        )

        print(
            f"Reciprocal rank: "
            f"{metrics['reciprocal_rank']:.4f}"
        )

        print(
            f"Full coverage: "
            f"{metrics['full_coverage']}"
        )

    else:

        print(
            f"\nCorrect rejection: "
            f"{metrics['correct_rejection']}"
        )

        print(
            f"False positive: "
            f"{metrics['false_positive']}"
        )

    print(
        f"Retrieval time: "
        f"{elapsed_time:.6f} seconds"
    )


# ==================================================
# SUMMARY
# ==================================================

def safe_mean(values):

    return mean(values) if values else 0.0


def summarize_strategy(records):

    answerable = [
        record for record in records
        if record["precision"] is not None
    ]

    unanswerable = [
        record for record in records
        if record["correct_rejection"] is not None
    ]

    precision = safe_mean([
        record["precision"]
        for record in answerable
    ])

    recall = safe_mean([
        record["recall"]
        for record in answerable
    ])

    f1_from_means = (
        2 * precision * recall / (precision + recall)
        if precision + recall > 0 else 0.0
    )

    return {
        "Completed": len(records),

        "Precision": precision,

        "Recall": recall,

        "F1 from mean P/R": f1_from_means,

        "Mean question F1": safe_mean([
            record["f1"]
            for record in answerable
        ]),

        "MRR": safe_mean([
            record["reciprocal_rank"]
            for record in answerable
        ]),

        "Full coverage": safe_mean([
            record["full_coverage"]
            for record in answerable
        ]),

        "Correct rejection": safe_mean([
            record["correct_rejection"]
            for record in unanswerable
        ]),

        "False positive rate": safe_mean([
            record["false_positive"]
            for record in unanswerable
        ]),

        "Avg retrieved chunks": safe_mean([
            record["chunk_count"]
            for record in records
        ]),

        "Avg latency (seconds)": safe_mean([
            record["elapsed_time"]
            for record in records
        ])
    }


# ==================================================
# MAIN EVALUATION
# ==================================================

def main():

    evaluation_start = time.perf_counter()

    print("=" * 75)
    print("MINDFORGE HYBRID RETRIEVAL EVALUATION")
    print("=" * 75)

    print(f"PDF: {PDF_PATH}")
    print(f"Top K: {TOP_K}")
    print(f"Dense fetch K: {DENSE_FETCH_K}")
    print(f"Sparse fetch K: {SPARSE_FETCH_K}")
    print(f"Dense threshold: {DENSE_MIN_SCORE}")
    print(f"Sparse threshold: {SPARSE_MIN_SCORE}")
    print(f"RRF K: {RRF_K}")

    pages = extract_pdf_pages(PDF_PATH)

    print(f"\nExtracted pages: {len(pages)}")

    # Build semantic index.

    print("\nBuilding semantic index...")

    start_time = time.perf_counter()

    chunks, embeddings = build_page_index(pages)

    dense_index_time = (
        time.perf_counter() - start_time
    )

    print(f"Total chunks: {len(chunks)}")
    print(f"Embedding shape: {embeddings.shape}")

    # Build BM25 index.

    print("\nBuilding BM25 index...")

    start_time = time.perf_counter()

    bm25_index = build_sparse_index(chunks)

    sparse_index_time = (
        time.perf_counter() - start_time
    )

    print(
        f"BM25 corpus size: "
        f"{bm25_index.corpus_size}"
    )

    # Warm up dense retrieval before timing.

    print("\nWarming up semantic retrieval...")

    retrieve_page_chunks(
        question="Linear regression",
        chunks=chunks,
        embeddings=embeddings,
        top_k=1,
        min_score=DENSE_MIN_SCORE,
        use_mmr=False
    )

    strategies = [
        "Dense",
        "BM25",
        "Hybrid"
    ]

    all_records = {
        strategy: []
        for strategy in strategies
    }

    failures = []

    # Run every question against every strategy.

    for index, case in enumerate(
        TEST_CASES,
        start=1
    ):

        question = case["question"]
        expected_pages = case["expected_pages"]

        print("\n" + "=" * 75)

        print(
            f"QUESTION {index}/{len(TEST_CASES)}"
        )

        print(f"Question: {question}")
        print(f"Expected pages: {expected_pages}")

        for strategy in strategies:

            try:

                results, elapsed_time = run_strategy(
                    strategy=strategy,
                    question=question,
                    chunks=chunks,
                    embeddings=embeddings,
                    bm25_index=bm25_index
                )

                metrics = calculate_metrics(
                    results,
                    expected_pages
                )

                metrics["elapsed_time"] = (
                    elapsed_time
                )

                metrics["chunk_count"] = len(results)

                all_records[strategy].append(
                    metrics
                )

                print_results(
                    strategy,
                    results,
                    metrics,
                    elapsed_time
                )

            except Exception as error:

                failures.append({
                    "question": question,
                    "strategy": strategy,
                    "error": str(error)
                })

                print(
                    f"\nERROR [{strategy}]: {error}"
                )

    # Generate comparative summary.

    summaries = {
        strategy: summarize_strategy(
            all_records[strategy]
        )
        for strategy in strategies
    }

    print("\n" + "=" * 75)
    print("COMPARATIVE EVALUATION SUMMARY")
    print("=" * 75)

    print(
        f"{'Metric':<28}"
        f"{'Dense':>14}"
        f"{'BM25':>14}"
        f"{'Hybrid':>14}"
    )

    print("-" * 70)

    for metric in summaries["Dense"]:

        values = [
            summaries[strategy][metric]
            for strategy in strategies
        ]

        if metric == "Completed":

            print(
                f"{metric:<28}"
                + "".join(
                    f"{value:>14d}"
                    for value in values
                )
            )

        else:

            print(
                f"{metric:<28}"
                + "".join(
                    f"{value:>14.6f}"
                    for value in values
                )
            )

    total_tests = (
        len(TEST_CASES) * len(strategies)
    )

    completed_tests = sum(
        len(records)
        for records in all_records.values()
    )

    total_time = (
        time.perf_counter() - evaluation_start
    )

    print("\n" + "=" * 75)
    print("EXECUTION SUMMARY")
    print("=" * 75)

    print(f"Questions: {len(TEST_CASES)}")
    print(f"Strategies: {len(strategies)}")
    print(f"Total evaluations: {total_tests}")
    print(f"Completed evaluations: {completed_tests}")
    print(f"Runtime failures: {len(failures)}")

    print(
        f"Dense index time: "
        f"{dense_index_time:.6f} seconds"
    )

    print(
        f"BM25 index time: "
        f"{sparse_index_time:.6f} seconds"
    )

    print(
        f"Total execution time: "
        f"{total_time:.6f} seconds"
    )

    if failures:

        print("\nFAILED EVALUATIONS:")

        for failure in failures:

            print(failure)

        raise SystemExit(1)


if __name__ == "__main__":
    main()
