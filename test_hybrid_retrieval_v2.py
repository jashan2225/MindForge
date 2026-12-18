
import time

from pathlib import Path
from statistics import mean

import pymupdf

from app.retrieval import (
    build_page_index,
    retrieve_page_chunks,
    retrieve_page_chunks_reranked
)

from app.sparse_retrieval import (
    build_sparse_index,
    retrieve_sparse_chunks
)

from app.hybrid_retrieval import (
    retrieve_hybrid_chunks,
    retrieve_hybrid_chunks_reranked
)

from app.reranker import rerank_chunks


# ==================================================
# CONFIGURATION
# ==================================================

BASE_DIR = Path(__file__).resolve().parent

PDF_PATH = (
    BASE_DIR / "evaluation" / "test_document.pdf"
)

TOP_K = 5

DENSE_FETCH_K = 10
SPARSE_FETCH_K = 10
FUSION_FETCH_K = 10

DENSE_MIN_SCORE = 0.30
SPARSE_MIN_SCORE = 0.0

RRF_K = 60
RERANK_THRESHOLD = -6.0


STRATEGIES = [
    "Dense",
    "BM25",
    "Hybrid",
    "Dense + Cross-Encoder",
    "Hybrid + Cross-Encoder"
]


# ==================================================
# BENCHMARK QUESTIONS
# ==================================================

TEST_CASES = [
    {
        "id": 1,
        "question": "What is linear regression?",
        "expected_pages": [1]
    },
    {
        "id": 2,
        "question": "What is logistic regression?",
        "expected_pages": [2]
    },
    {
        "id": 3,
        "question": "How does KNN work?",
        "expected_pages": [3]
    },
    {
        "id": 4,
        "question": "Explain support vector machines.",
        "expected_pages": [4]
    },
    {
        "id": 5,
        "question": "Compare KNN and SVM.",
        "expected_pages": [3, 4]
    },
    {
        "id": 6,
        "question": "Explain decision trees.",
        "expected_pages": [5]
    },
    {
        "id": 7,
        "question": "Compare K-means and DBSCAN.",
        "expected_pages": [6, 7]
    },
    {
        "id": 8,
        "question": "How does DBSCAN handle noise?",
        "expected_pages": [7]
    },
    {
        "id": 9,
        "question": "What is L2 regularization?",
        "expected_pages": [8]
    },
    {
        "id": 10,
        "question": "Explain precision, recall and F1 score.",
        "expected_pages": [9]
    },
    {
        "id": 11,
        "question": "Explain neural networks.",
        "expected_pages": [10]
    },
    {
        "id": 12,
        "question": "How can a model avoid memorizing training data?",
        "expected_pages": [8]
    },
    {
        "id": 13,
        "question": "What is the capital of France?",
        "expected_pages": []
    },
    {
        "id": 14,
        "question": "Explain transformer architecture.",
        "expected_pages": []
    },
    {
        "id": 15,
        "question": "How does Random Forest work?",
        "expected_pages": []
    }
]


# ==================================================
# DOCUMENT PROCESSING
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

            text = clean_text(
                page.get_text()
            )

            if text:

                pages.append({
                    "page": page_number,
                    "text": text
                })

    if not pages:

        raise ValueError(
            "No extractable text found."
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

    retrieved_set = set(retrieved_pages)
    expected_set = set(expected_pages)

    relevant = retrieved_set & expected_set

    irrelevant = retrieved_set - expected_set

    missing = expected_set - retrieved_set

    metrics = {
        "retrieved_pages": retrieved_pages,
        "relevant_pages": sorted(relevant),
        "irrelevant_pages": sorted(irrelevant),
        "missing_pages": sorted(missing),
        "precision": None,
        "recall": None,
        "f1": None,
        "reciprocal_rank": None,
        "full_coverage": None,
        "correct_rejection": None,
        "false_positive": None,
        "chunk_count": len(results)
    }

    # Unanswerable questions.

    if not expected_set:

        metrics["correct_rejection"] = (
            not bool(results)
        )

        metrics["false_positive"] = bool(results)

        return metrics

    # Answerable questions.

    precision = (
        len(relevant) / len(retrieved_set)
        if retrieved_set
        else 0.0
    )

    recall = (
        len(relevant) / len(expected_set)
    )

    f1 = (
        2 * precision * recall
        / (precision + recall)
        if precision + recall > 0
        else 0.0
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

    elif strategy == "Dense + Cross-Encoder":

        results = retrieve_page_chunks_reranked(
            question=question,
            chunks=chunks,
            embeddings=embeddings,
            top_k=TOP_K,
            min_score=DENSE_MIN_SCORE,
            fetch_k=DENSE_FETCH_K,
            rerank_threshold=RERANK_THRESHOLD
        )

    elif strategy == "Hybrid + Cross-Encoder":

        results = retrieve_hybrid_chunks_reranked(
            question=question,
            chunks=chunks,
            embeddings=embeddings,
            bm25_index=bm25_index,
            top_k=TOP_K,
            dense_fetch_k=DENSE_FETCH_K,
            sparse_fetch_k=SPARSE_FETCH_K,
            dense_min_score=DENSE_MIN_SCORE,
            sparse_min_score=SPARSE_MIN_SCORE,
            rrf_k=RRF_K,
            fusion_fetch_k=FUSION_FETCH_K,
            rerank_threshold=RERANK_THRESHOLD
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
# RESULT DISPLAY
# ==================================================

def format_score(value):

    if value is None:

        return "N/A"

    return f"{value:.6f}"


def print_results(
    strategy,
    results,
    metrics,
    elapsed_time
):

    print("\n" + "-" * 65)

    print(f"STRATEGY: {strategy}")

    print("-" * 65)

    if not results:

        print("No relevant chunks returned.")

    for rank, result in enumerate(
        results,
        start=1
    ):

        print(f"\nRank: {rank}")

        print(f"Chunk ID: {result['chunk_id']}")

        print(f"Page: {result['page']}")

        print(
            "Dense score:",
            format_score(result.get("score"))
        )

        print(
            "BM25 score:",
            format_score(result.get("bm25_score"))
        )

        print(
            "RRF score:",
            format_score(result.get("rrf_score"))
        )

        print(
            "Cross-encoder score:",
            format_score(result.get("rerank_score"))
        )

        print(
            "Dense rank:",
            result.get("dense_rank")
        )

        print(
            "Sparse rank:",
            result.get("sparse_rank")
        )

        print(
            "Content:",
            result["chunk"][:150]
        )

    print("\nMETRICS")

    print(
        "Retrieved pages:",
        metrics["retrieved_pages"]
    )

    print(
        "Relevant pages:",
        metrics["relevant_pages"]
    )

    print(
        "Irrelevant pages:",
        metrics["irrelevant_pages"]
    )

    print(
        "Missing pages:",
        metrics["missing_pages"]
    )

    if metrics["precision"] is not None:

        print(
            f"Precision: {metrics['precision']:.6f}"
        )

        print(
            f"Recall: {metrics['recall']:.6f}"
        )

        print(
            f"F1: {metrics['f1']:.6f}"
        )

        print(
            "Reciprocal rank:",
            metrics["reciprocal_rank"]
        )

        print(
            "Full coverage:",
            metrics["full_coverage"]
        )

    else:

        print(
            "Correct rejection:",
            metrics["correct_rejection"]
        )

        print(
            "False positive:",
            metrics["false_positive"]
        )

    print(
        f"Retrieval time: {elapsed_time:.6f}s"
    )


# ==================================================
# SUMMARY CALCULATION
# ==================================================

def safe_mean(values):

    return mean(values) if values else None


def summarize_strategy(records):

    answerable = [
        record
        for record in records
        if record["precision"] is not None
    ]

    unanswerable = [
        record
        for record in records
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

    if precision is None or recall is None:

        f1_from_means = None

    elif precision + recall > 0:

        f1_from_means = (
            2 * precision * recall
            / (precision + recall)
        )

    else:

        f1_from_means = 0.0

    return {
        "completed": len(records),

        "mean_precision": precision,

        "mean_recall": recall,

        "f1_from_means": f1_from_means,

        "mean_question_f1": safe_mean([
            record["f1"]
            for record in answerable
        ]),

        "mrr": safe_mean([
            record["reciprocal_rank"]
            for record in answerable
        ]),

        "full_coverage": safe_mean([
            record["full_coverage"]
            for record in answerable
        ]),

        "correct_rejection": safe_mean([
            record["correct_rejection"]
            for record in unanswerable
        ]),

        "false_positive_rate": safe_mean([
            record["false_positive"]
            for record in unanswerable
        ]),

        "average_chunks": safe_mean([
            record["chunk_count"]
            for record in records
        ]),

        "average_latency": safe_mean([
            record["elapsed_time"]
            for record in records
        ])
    }


# ==================================================
# COMPARATIVE SUMMARY
# ==================================================

def print_summary(all_records):

    summaries = {
        strategy: summarize_strategy(
            all_records[strategy]
        )
        for strategy in STRATEGIES
    }

    print("\n" + "=" * 100)

    print("COMPARATIVE EVALUATION V2 SUMMARY")

    print("=" * 100)

    for strategy, summary in summaries.items():

        print(f"\n{strategy}")

        print("-" * 55)

        for metric, value in summary.items():

            if isinstance(value, float):

                print(f"{metric}: {value:.6f}")

            else:

                print(f"{metric}: {value}")

    print("\n" + "=" * 100)

    print("COMPARISON TABLE")

    print("=" * 100)

    print(
        f"{'Strategy':<27}"
        f"{'Precision':>11}"
        f"{'Recall':>11}"
        f"{'Mean F1':>11}"
        f"{'MRR':>10}"
        f"{'FPR':>10}"
        f"{'Latency':>12}"
    )

    for strategy, summary in summaries.items():

        print(
            f"{strategy:<27}"
            f"{format_score(summary['mean_precision']):>11}"
            f"{format_score(summary['mean_recall']):>11}"
            f"{format_score(summary['mean_question_f1']):>11}"
            f"{format_score(summary['mrr']):>10}"
            f"{format_score(summary['false_positive_rate']):>10}"
            f"{format_score(summary['average_latency']):>12}"
        )


# ==================================================
# MAIN EVALUATION
# ==================================================

def main():

    total_start = time.perf_counter()

    print("=" * 65)

    print("MINDFORGE COMPARATIVE EVALUATION V2")

    print("=" * 65)

    print(f"PDF: {PDF_PATH}")

    print(f"Questions: {len(TEST_CASES)}")

    print(f"Strategies: {len(STRATEGIES)}")

    print(
        "Total experiments:",
        len(TEST_CASES) * len(STRATEGIES)
    )

    print(f"Top K: {TOP_K}")

    print(f"Dense fetch K: {DENSE_FETCH_K}")

    print(f"Sparse fetch K: {SPARSE_FETCH_K}")

    print(f"Fusion fetch K: {FUSION_FETCH_K}")

    print(f"Dense threshold: {DENSE_MIN_SCORE}")

    print(f"Sparse threshold: {SPARSE_MIN_SCORE}")

    print(f"RRF K: {RRF_K}")

    print(f"Rerank threshold: {RERANK_THRESHOLD}")

    # Extract document.

    pages = extract_pdf_pages(PDF_PATH)

    print(f"\nExtracted pages: {len(pages)}")

    # Build dense index.

    print("\nBuilding dense index...")

    dense_start = time.perf_counter()

    chunks, embeddings = build_page_index(pages)

    dense_index_time = (
        time.perf_counter() - dense_start
    )

    print(f"Total chunks: {len(chunks)}")

    print(f"Embedding shape: {embeddings.shape}")

    # Build sparse index.

    print("\nBuilding BM25 index...")

    sparse_start = time.perf_counter()

    bm25_index = build_sparse_index(chunks)

    sparse_index_time = (
        time.perf_counter() - sparse_start
    )

    # Warm up models before measuring latency.

    print("\nWarming up embedding model...")

    warmup_start = time.perf_counter()

    retrieve_page_chunks(
        question="Linear regression",
        chunks=chunks,
        embeddings=embeddings,
        top_k=1,
        min_score=-1.0,
        use_mmr=False
    )

    print("Warming up cross-encoder model...")

    rerank_chunks(
        question="Linear regression",
        results=[
            {
                "chunk_id": chunks[0]["chunk_id"],
                "page": chunks[0]["page"],
                "chunk": chunks[0]["text"]
            }
        ],
        top_k=1
    )

    warmup_time = (
        time.perf_counter() - warmup_start
    )

    # Prepare evaluation records.

    all_records = {
        strategy: []
        for strategy in STRATEGIES
    }

    failures = []

    completed = 0

    # Run all experiments.

    for case in TEST_CASES:

        question = case["question"]

        expected_pages = case["expected_pages"]

        print("\n" + "=" * 65)

        print(f"QUESTION {case['id']}")

        print(question)

        print(
            f"Expected pages: {expected_pages}"
        )

        print("=" * 65)

        for strategy in STRATEGIES:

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

                print_results(
                    strategy,
                    results,
                    metrics,
                    elapsed_time
                )

                all_records[strategy].append(
                    metrics
                )

                completed += 1

            except Exception as error:

                failures.append({
                    "question_id": case["id"],
                    "strategy": strategy,
                    "error": str(error)
                })

                print(
                    f"\nERROR: {strategy}"
                )

                print(
                    f"{type(error).__name__}: {error}"
                )

    # Final summary.

    print_summary(all_records)

    total_time = (
        time.perf_counter() - total_start
    )

    expected_experiments = (
        len(TEST_CASES) * len(STRATEGIES)
    )

    print("\n" + "=" * 65)

    print("EXECUTION SUMMARY")

    print("=" * 65)

    print(
        f"Completed: {completed}/{expected_experiments}"
    )

    print(f"Failed: {len(failures)}")

    print(
        f"Dense index time: {dense_index_time:.6f}s"
    )

    print(
        f"Sparse index time: {sparse_index_time:.6f}s"
    )

    print(
        f"Model warmup time: {warmup_time:.6f}s"
    )

    print(
        f"Total evaluation time: {total_time:.6f}s"
    )

    if failures:

        print("\nFAILED EXPERIMENTS")

        for failure in failures:

            print(failure)

        raise SystemExit(1)


if __name__ == "__main__":

    main()
