
import time
from pathlib import Path

import pymupdf

from app.retrieval import chunk_pages

from app.sparse_retrieval import (
    build_sparse_index,
    retrieve_sparse_chunks
)


BASE_DIR = Path(__file__).resolve().parent

PDF_PATH = BASE_DIR / "evaluation" / "test_document.pdf"

TOP_K = 5
MIN_SCORE = 0.0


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


def clean_text(text):

    return " ".join(text.split())


def extract_pdf_pages(pdf_path):

    if not pdf_path.exists():
        raise FileNotFoundError(
            f"PDF not found: {pdf_path}"
        )

    pages = []

    with pymupdf.open(pdf_path) as document:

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

    return pages


def calculate_metrics(results, expected_pages):

    retrieved_pages = list(dict.fromkeys(
        result["page"]
        for result in results
    ))

    retrieved_set = set(retrieved_pages)
    expected_set = set(expected_pages)

    relevant_pages = retrieved_set & expected_set

    irrelevant_pages = retrieved_set - expected_set

    missing_pages = expected_set - retrieved_set

    if not expected_set:

        return {
            "retrieved_pages": retrieved_pages,
            "relevant_pages": [],
            "irrelevant_pages": sorted(irrelevant_pages),
            "missing_pages": [],
            "precision": None,
            "recall": None,
            "full_coverage": None,
            "correct_rejection": not bool(results)
        }

    precision = (
        len(relevant_pages) / len(retrieved_set)
        if retrieved_set
        else 0.0
    )

    recall = (
        len(relevant_pages) / len(expected_set)
    )

    return {
        "retrieved_pages": retrieved_pages,
        "relevant_pages": sorted(relevant_pages),
        "irrelevant_pages": sorted(irrelevant_pages),
        "missing_pages": sorted(missing_pages),
        "precision": precision,
        "recall": recall,
        "full_coverage": expected_set.issubset(
            retrieved_set
        ),
        "correct_rejection": None
    }


def main():

    print("=" * 70)
    print("BM25 REAL PDF RETRIEVAL TEST")
    print("=" * 70)

    pages = extract_pdf_pages(PDF_PATH)

    chunks = chunk_pages(pages)

    print(f"PDF: {PDF_PATH.name}")
    print(f"Total pages: {len(pages)}")
    print(f"Total chunks: {len(chunks)}")
    print(f"Top K: {TOP_K}")
    print(f"Minimum BM25 score: {MIN_SCORE}")

    index_start = time.perf_counter()

    bm25_index = build_sparse_index(chunks)

    index_time = time.perf_counter() - index_start

    print(f"Index building time: {index_time:.6f}s")

    precisions = []
    recalls = []
    retrieval_times = []

    answerable_count = 0
    unanswerable_count = 0

    full_coverage_count = 0
    correct_rejections = 0

    completed_tests = 0
    failed_tests = 0

    for test_number, test_case in enumerate(
        TEST_CASES,
        start=1
    ):

        question = test_case["question"]
        expected_pages = test_case["expected_pages"]

        print("\n" + "=" * 70)

        print(
            f"TEST {test_number}/{len(TEST_CASES)}"
        )

        print(f"Question: {question}")
        print(f"Expected pages: {expected_pages}")

        try:

            start_time = time.perf_counter()

            results = retrieve_sparse_chunks(
                question=question,
                chunks=chunks,
                bm25_index=bm25_index,
                top_k=TOP_K,
                min_score=MIN_SCORE
            )

            elapsed = time.perf_counter() - start_time

            retrieval_times.append(elapsed)

            metrics = calculate_metrics(
                results,
                expected_pages
            )

            print(
                "Retrieved pages:",
                metrics["retrieved_pages"]
            )

            print(f"Retrieved chunks: {len(results)}")

            print(f"Retrieval time: {elapsed:.6f}s")

            print("\nRETRIEVAL RESULTS")

            if not results:
                print("No chunks retrieved.")

            for rank, result in enumerate(
                results,
                start=1
            ):

                print(f"\nRank: {rank}")

                print(
                    f"Chunk ID: {result['chunk_id']}"
                )

                print(f"Page: {result['page']}")

                print(
                    f"BM25 score: "
                    f"{result['bm25_score']:.6f}"
                )

                print(
                    f"Content: {result['chunk'][:200]}"
                )

            print("\nMETRICS")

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

            if expected_pages:

                answerable_count += 1

                precisions.append(
                    metrics["precision"]
                )

                recalls.append(
                    metrics["recall"]
                )

                if metrics["full_coverage"]:
                    full_coverage_count += 1

                print(
                    f"Precision: "
                    f"{metrics['precision']:.4f}"
                )

                print(
                    f"Recall: "
                    f"{metrics['recall']:.4f}"
                )

                print(
                    "Full coverage:",
                    metrics["full_coverage"]
                )

            else:

                unanswerable_count += 1

                if metrics["correct_rejection"]:
                    correct_rejections += 1

                print(
                    "Correct rejection:",
                    metrics["correct_rejection"]
                )

            completed_tests += 1

        except Exception as error:

            failed_tests += 1

            print(f"TEST ERROR: {error}")

    print("\n" + "=" * 70)
    print("FINAL BM25 EVALUATION SUMMARY")
    print("=" * 70)

    print(f"Total tests: {len(TEST_CASES)}")
    print(f"Completed tests: {completed_tests}")
    print(f"Failed tests: {failed_tests}")

    print(f"Answerable questions: {answerable_count}")
    print(f"Unanswerable questions: {unanswerable_count}")

    if precisions:

        mean_precision = sum(precisions) / len(
            precisions
        )

        mean_recall = sum(recalls) / len(recalls)

        f1 = (
            2 * mean_precision * mean_recall
            / (mean_precision + mean_recall)
            if mean_precision + mean_recall > 0
            else 0.0
        )

        print(f"Mean precision: {mean_precision:.4f}")
        print(f"Mean recall: {mean_recall:.4f}")
        print(f"F1 from mean P/R: {f1:.4f}")

    if answerable_count:

        coverage = (
            full_coverage_count / answerable_count
        )

        print(f"Full coverage rate: {coverage:.4f}")

    if unanswerable_count:

        rejection_rate = (
            correct_rejections / unanswerable_count
        )

        false_positive_rate = 1 - rejection_rate

        print(
            f"Correct rejection rate: "
            f"{rejection_rate:.4f}"
        )

        print(
            f"False positive rate: "
            f"{false_positive_rate:.4f}"
        )

    if retrieval_times:

        average_time = (
            sum(retrieval_times)
            / len(retrieval_times)
        )

        print(
            f"Average retrieval time: "
            f"{average_time:.6f}s"
        )

    print(f"Index building time: {index_time:.6f}s")

    if failed_tests:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
