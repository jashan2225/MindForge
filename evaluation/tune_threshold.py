import json
import time

from evaluation import evaluate_retrieval as evaluator

from app.query_decomposition import decompose_query
from app.retrieval import build_page_index


# Thresholds to evaluate

THRESHOLDS = [
    0.30,
    0.35,
    0.40,
    0.45,
    0.50,
    0.55
]

RESULTS_PATH = (
    evaluator.BASE_DIR / "threshold_results.json"
)


def main():

    print("\nMINDFORGE THRESHOLD TUNING")
    print("=" * 65)

    api_key = evaluator.load_api_key()

    dataset = evaluator.load_ground_truth()

    pages = evaluator.extract_pdf_pages(
        evaluator.PDF_PATH
    )

    print("\nBuilding document index...")

    chunks, embeddings = build_page_index(pages)

    print("Total chunks:", len(chunks))
    print("Total questions:", len(dataset))

    # ===================================
    # CACHE QUERY DECOMPOSITION
    # ===================================

    query_cache = {}

    print("\nPreparing search queries...")

    for item in dataset:

        question = item["question"]

        start_time = time.perf_counter()

        subqueries = decompose_query(
            question,
            api_key
        )

        decomposition_time = (
            time.perf_counter() - start_time
        )

        query_cache[item["id"]] = {
            "queries": subqueries,
            "decomposition_time": decomposition_time
        }

        print(
            item["id"],
            "->",
            subqueries
        )

    # ===================================
    # EVALUATE ALL THRESHOLDS
    # ===================================

    all_results = []

    original_threshold = evaluator.MIN_SCORE

    try:

        for threshold in THRESHOLDS:

            print("\n" + "=" * 65)
            print("TESTING THRESHOLD:", threshold)
            print("=" * 65)

            evaluator.MIN_SCORE = threshold

            strategy_results = {
                "Standard Top 3": [],
                "MMR Top 3": [],
                "MMR Top 5": [],
                "Multi-Query MMR": []
            }

            question_results = []

            for item in dataset:

                question = item["question"]

                expected_pages = item[
                    "expected_pages"
                ]

                cached = query_cache[item["id"]]

                subqueries = cached["queries"]

                decomposition_time = cached[
                    "decomposition_time"
                ]

                print("\nQuestion:", question)
                print("Expected pages:", expected_pages)

                # Standard similarity search

                standard_3 = evaluator.run_strategy(
                    queries=[question],
                    chunks=chunks,
                    embeddings=embeddings,
                    top_k=3,
                    max_chunks=3,
                    expected_pages=expected_pages,
                    use_mmr=False
                )

                # MMR Top 3

                mmr_3 = evaluator.run_strategy(
                    queries=[question],
                    chunks=chunks,
                    embeddings=embeddings,
                    top_k=3,
                    max_chunks=3,
                    expected_pages=expected_pages
                )

                # MMR Top 5

                mmr_5 = evaluator.run_strategy(
                    queries=[question],
                    chunks=chunks,
                    embeddings=embeddings,
                    top_k=5,
                    max_chunks=5,
                    expected_pages=expected_pages
                )

                # Multi-query MMR

                multi_query = evaluator.run_strategy(
                    queries=subqueries,
                    chunks=chunks,
                    embeddings=embeddings,
                    top_k=3,
                    max_chunks=5,
                    expected_pages=expected_pages,
                    decomposition_time=decomposition_time
                )

                current_results = {
                    "Standard Top 3": standard_3,
                    "MMR Top 3": mmr_3,
                    "MMR Top 5": mmr_5,
                    "Multi-Query MMR": multi_query
                }

                for strategy, metrics in (
                    current_results.items()
                ):

                    strategy_results[strategy].append(
                        metrics
                    )

                question_results.append({
                    "id": item["id"],
                    "question": question,
                    "type": item["type"],
                    "expected_pages": expected_pages,
                    "subqueries": subqueries,
                    "strategies": current_results
                })

            # ===================================
            # SUMMARIZE CURRENT THRESHOLD
            # ===================================

            summaries = {}

            for strategy, results in (
                strategy_results.items()
            ):

                summary = evaluator.summarize_strategy(
                    results
                )

                precision = summary["mean_precision"]

                recall = summary["mean_recall"]

                # Harmonic mean of macro-averaged
                # precision and recall.

                if precision is None or recall is None:

                    f1 = None

                elif precision + recall > 0:

                    f1 = (
                        2 * precision * recall
                        / (precision + recall)
                    )

                else:

                    f1 = 0.0

                summary["f1"] = f1

                summaries[strategy] = summary

            all_results.append({
                "threshold": threshold,
                "summary": summaries,
                "question_results": question_results
            })

            evaluator.display_summary(summaries)

    finally:

        # Restore the original setting even
        # if an evaluation fails.

        evaluator.MIN_SCORE = original_threshold

    # ===================================
    # FINAL THRESHOLD COMPARISON
    # ===================================

    print("\n" + "=" * 100)
    print("FINAL THRESHOLD COMPARISON")
    print("=" * 100)

    print(
        f"{'Threshold':<12}"
        f"{'Strategy':<22}"
        f"{'Precision':>11}"
        f"{'Recall':>11}"
        f"{'F1':>11}"
        f"{'Coverage':>11}"
        f"{'FPR':>11}"
        f"{'Tokens':>11}"
    )

    print("-" * 100)

    for result in all_results:

        threshold = result["threshold"]

        for strategy, metrics in (
            result["summary"].items()
        ):

            precision = evaluator.format_value(
                metrics["mean_precision"]
            )

            recall = evaluator.format_value(
                metrics["mean_recall"]
            )

            f1 = evaluator.format_value(
                metrics["f1"]
            )

            coverage = evaluator.format_value(
                metrics["complete_coverage_rate"]
            )

            fpr = evaluator.format_value(
                metrics["false_positive_rate"]
            )

            tokens = evaluator.format_value(
                metrics["average_context_tokens"]
            )

            print(
                f"{threshold:<12.2f}"
                f"{strategy:<22}"
                f"{precision:>11}"
                f"{recall:>11}"
                f"{f1:>11}"
                f"{coverage:>11}"
                f"{fpr:>11}"
                f"{tokens:>11}"
            )

        print("-" * 100)

    # ===================================
    # SAVE RESULTS
    # ===================================

    final_report = {
        "thresholds": THRESHOLDS,
        "total_questions": len(dataset),
        "configuration": {
            "lambda_mult": evaluator.LAMBDA_MULT,
            "fetch_k": evaluator.FETCH_K,
            "context_token_budget":
                evaluator.CONTEXT_TOKEN_BUDGET
        },
        "query_cache": query_cache,
        "results": all_results
    }

    with open(
        RESULTS_PATH,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            final_report,
            file,
            indent=4,
            ensure_ascii=False
        )

    print("\nTHRESHOLD TUNING COMPLETED")

    print("Results saved to:", RESULTS_PATH)


if __name__ == "__main__":

    main()
