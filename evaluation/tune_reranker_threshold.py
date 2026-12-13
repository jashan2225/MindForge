import json
import time

from evaluation import evaluate_retrieval as evaluator

from evaluation.evaluate_reranking import (
    build_metrics,
    summarize_results
)

from app.retrieval import merge_query_results


# File paths

BASE_DIR = evaluator.BASE_DIR

INPUT_PATH = BASE_DIR / "reranking_results.json"

RESULTS_PATH = (
    BASE_DIR / "reranker_threshold_results.json"
)


# Thresholds to evaluate

THRESHOLDS = [
    -10.0,
    -8.0,
    -7.0,
    -6.0,
    -5.0,
    -4.0,
    -3.0,
    -2.0,
    0.0,
    2.0,
    5.0
]


STRATEGIES = [
    "Filtered Cross-Encoder",
    "Multi-Query Cross-Encoder"
]


def load_evaluation_results():

    if not INPUT_PATH.exists():

        raise FileNotFoundError(
            f"Evaluation results not found: {INPUT_PATH}"
        )

    with open(
        INPUT_PATH,
        "r",
        encoding="utf-8"
    ) as file:

        report = json.load(file)

    if not report.get("question_results"):

        raise ValueError(
            "No question results found."
        )

    if report.get("failed_questions"):

        raise ValueError(
            "Previous evaluation contains failed questions."
        )

    if (
        len(report["question_results"])
        != report["total_questions"]
    ):

        raise ValueError(
            "Previous evaluation is incomplete."
        )

    return report


def filter_candidates(
    candidates,
    threshold,
    top_k
):

    filtered = [
        result
        for result in candidates
        if result["rerank_score"] >= threshold
    ]

    filtered.sort(
        key=lambda result: result["rerank_score"],
        reverse=True
    )

    return filtered[:top_k]


def simulate_single_query(
    item,
    threshold,
    configuration
):

    question = item["question"]

    candidates = item["single_query_scores"]

    filtered_results = filter_candidates(
        candidates=candidates,
        threshold=threshold,
        top_k=configuration["top_k"]
    )

    results = merge_query_results(
        query_results=[
            {
                "query": question,
                "results": filtered_results
            }
        ],
        max_chunks=configuration["top_k"],
        context_token_budget=configuration[
            "context_token_budget"
        ]
    )

    return results


def simulate_multi_query(
    item,
    threshold,
    configuration
):

    query_results = []

    for group in item["multi_query_scores"]:

        query = group["query"]

        candidates = group["scored_candidates"]

        filtered_results = filter_candidates(
            candidates=candidates,
            threshold=threshold,
            top_k=configuration["top_k"]
        )

        query_results.append({
            "query": query,
            "results": filtered_results
        })

    results = merge_query_results(
        query_results=query_results,
        max_chunks=configuration["max_chunks"],
        context_token_budget=configuration[
            "context_token_budget"
        ]
    )

    return results


def evaluate_threshold(
    threshold,
    dataset,
    configuration
):

    strategy_results = {
        name: []
        for name in STRATEGIES
    }

    question_results = []

    for item in dataset:

        question = item["question"]

        expected_pages = item["expected_pages"]

        print("\n" + "-" * 70)

        print("Question:", question)

        print("Threshold:", threshold)

        print("Expected pages:", expected_pages)

        # Single-query cross-encoder

        single_results = simulate_single_query(
            item=item,
            threshold=threshold,
            configuration=configuration
        )

        single_metrics = build_metrics(
            results=single_results,
            expected_pages=expected_pages
        )

        # Multi-query cross-encoder

        multi_results = simulate_multi_query(
            item=item,
            threshold=threshold,
            configuration=configuration
        )

        multi_metrics = build_metrics(
            results=multi_results,
            expected_pages=expected_pages
        )

        current_results = {
            "Filtered Cross-Encoder": single_metrics,
            "Multi-Query Cross-Encoder": multi_metrics
        }

        for name, metrics in current_results.items():

            strategy_results[name].append(metrics)

            print(f"\n--- {name} ---")

            print(
                "Retrieved pages:",
                metrics["retrieved_pages"]
            )

            print(
                "Missing pages:",
                metrics["missing_pages"]
            )

            print(
                "Irrelevant pages:",
                metrics["irrelevant_pages"]
            )

            print("Precision:", metrics["precision"])
            print("Recall:", metrics["recall"])
            print("F1:", metrics["f1"])

            print(
                "Correct rejection:",
                metrics["correct_rejection"]
            )

            print(
                "Context tokens:",
                metrics["context_tokens"]
            )

        question_results.append({
            "id": item["id"],
            "question": question,
            "type": item["type"],
            "expected_pages": expected_pages,
            "strategies": current_results
        })

    summary = {}

    for name, results in strategy_results.items():

        metrics = summarize_results(results)

        # Offline simulation does not measure
        # actual retrieval or inference latency.

        for key in list(metrics):

            if key.endswith("_time"):

                metrics.pop(key)

        summary[name] = metrics

    return {
        "threshold": threshold,
        "summary": summary,
        "question_results": question_results
    }


def format_value(value):

    if value is None:

        return "N/A"

    if isinstance(value, float):

        return f"{value:.4f}"

    return str(value)


def display_summary(all_results):

    print("\n" + "=" * 120)

    print("CROSS-ENCODER THRESHOLD CALIBRATION")

    print("=" * 120)

    for strategy in STRATEGIES:

        print(f"\n--- {strategy} ---")

        print(
            f"{'Threshold':<12}"
            f"{'Precision':<12}"
            f"{'Recall':<12}"
            f"{'F1':<12}"
            f"{'Mean F1':<12}"
            f"{'Coverage':<12}"
            f"{'FPR':<12}"
            f"{'Tokens':<12}"
        )

        print("-" * 96)

        for result in all_results:

            metrics = result["summary"][strategy]

            print(
                f"{result['threshold']:<12.1f}"
                f"{format_value(metrics['mean_precision']):<12}"
                f"{format_value(metrics['mean_recall']):<12}"
                f"{format_value(metrics['f1']):<12}"
                f"{format_value(metrics['mean_question_f1']):<12}"
                f"{format_value(metrics['complete_coverage_rate']):<12}"
                f"{format_value(metrics['false_positive_rate']):<12}"
                f"{format_value(metrics['average_context_tokens']):<12}"
            )


def find_best_threshold(
    all_results,
    strategy
):

    ranked_results = []

    for result in all_results:

        metrics = result["summary"][strategy]

        ranked_results.append({
            "threshold": result["threshold"],
            "metrics": metrics
        })

    # Ranking priorities:
    #
    # 1. Higher recall
    # 2. Higher complete evidence coverage
    # 3. Lower false positive rate
    # 4. Higher mean question F1
    # 5. Lower context token consumption

    ranked_results.sort(
        key=lambda item: (
            -item["metrics"]["mean_recall"],
            -item["metrics"]["complete_coverage_rate"],
            item["metrics"]["false_positive_rate"],
            -item["metrics"]["mean_question_f1"],
            item["metrics"]["average_context_tokens"]
        )
    )

    best = ranked_results[0]

    # Preserve tied thresholds instead of
    # arbitrarily declaring one the winner.

    metric_keys = [
        "mean_recall",
        "complete_coverage_rate",
        "false_positive_rate",
        "mean_question_f1",
        "average_context_tokens"
    ]

    tied_thresholds = []

    for item in ranked_results:

        same_metrics = all(
            abs(
                item["metrics"][key]
                - best["metrics"][key]
            ) < 1e-9
            for key in metric_keys
        )

        if same_metrics:

            tied_thresholds.append(
                item["threshold"]
            )

    return {
        "best_thresholds": sorted(tied_thresholds),
        "metrics": best["metrics"]
    }


def verify_original_threshold(
    all_results,
    original_report
):

    original_threshold = original_report[
        "configuration"
    ]["rerank_threshold"]

    matching_result = next(
        (
            result
            for result in all_results
            if result["threshold"] == original_threshold
        ),
        None
    )

    if matching_result is None:

        raise ValueError(
            "Original threshold missing from sweep."
        )

    original_questions = {
        item["id"]: item
        for item in original_report["question_results"]
    }

    mismatches = []

    for item in matching_result["question_results"]:

        original_item = original_questions[item["id"]]

        for strategy in STRATEGIES:

            original_ids = original_item[
                "strategies"
            ][strategy]["chunk_ids"]

            simulated_ids = item[
                "strategies"
            ][strategy]["chunk_ids"]

            if original_ids != simulated_ids:

                mismatches.append({
                    "id": item["id"],
                    "strategy": strategy,
                    "original_chunk_ids": original_ids,
                    "simulated_chunk_ids": simulated_ids
                })

    return {
        "original_threshold": original_threshold,
        "passed": not mismatches,
        "mismatches": mismatches
    }


def main():

    print("\nMIND FORGE RERANKER THRESHOLD TUNING")

    start = time.perf_counter()

    original_report = load_evaluation_results()

    dataset = original_report["question_results"]

    configuration = original_report["configuration"]

    print("Loaded questions:", len(dataset))

    print("Thresholds:", THRESHOLDS)

    print("Total thresholds:", len(THRESHOLDS))

    print(
        "Total strategy evaluations:",
        len(dataset) * len(THRESHOLDS) * len(STRATEGIES)
    )

    all_results = []

    for index, threshold in enumerate(
        THRESHOLDS,
        start=1
    ):

        print("\n" + "=" * 100)

        print(
            f"THRESHOLD {index}/{len(THRESHOLDS)}"
        )

        print("Current threshold:", threshold)

        print("=" * 100)

        result = evaluate_threshold(
            threshold=threshold,
            dataset=dataset,
            configuration=configuration
        )

        all_results.append(result)

    display_summary(all_results)

    # Verify that offline simulation reproduces
    # the original evaluation at threshold -5.

    verification = verify_original_threshold(
        all_results,
        original_report
    )

    print("\n--- REPRODUCIBILITY CHECK ---")

    print(
        "Original threshold:",
        verification["original_threshold"]
    )

    print("Passed:", verification["passed"])

    print(
        "Mismatches:",
        len(verification["mismatches"])
    )

    if not verification["passed"]:

        for mismatch in verification["mismatches"]:

            print(mismatch)

        raise RuntimeError(
            "Offline simulation does not reproduce "
            "the original evaluation."
        )

    # Find strongest experimental thresholds

    best_thresholds = {}

    print("\n--- BEST EXPERIMENTAL THRESHOLDS ---")

    for strategy in STRATEGIES:

        best = find_best_threshold(
            all_results,
            strategy
        )

        best_thresholds[strategy] = best

        print(f"\nStrategy: {strategy}")

        print(
            "Best thresholds:",
            best["best_thresholds"]
        )

        metrics = best["metrics"]

        print(
            "Precision:",
            metrics["mean_precision"]
        )

        print(
            "Recall:",
            metrics["mean_recall"]
        )

        print("F1:", metrics["f1"])

        print(
            "Coverage:",
            metrics["complete_coverage_rate"]
        )

        print(
            "False positive rate:",
            metrics["false_positive_rate"]
        )

        print(
            "Average context tokens:",
            metrics["average_context_tokens"]
        )

    elapsed = time.perf_counter() - start

    report = {
        "source_file": INPUT_PATH.name,
        "configuration": configuration,
        "thresholds": THRESHOLDS,
        "total_questions": len(dataset),
        "total_strategy_evaluations": (
            len(dataset)
            * len(THRESHOLDS)
            * len(STRATEGIES)
        ),
        "reproducibility_check": verification,
        "best_thresholds": best_thresholds,
        "results": all_results,
        "simulation_time": elapsed
    }

    with open(
        RESULTS_PATH,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            report,
            file,
            indent=4,
            ensure_ascii=False
        )

    print("\n" + "=" * 100)

    print("THRESHOLD CALIBRATION COMPLETE")

    print("=" * 100)

    print(
        f"Total simulation time: {elapsed:.4f}s"
    )

    print("Results saved to:", RESULTS_PATH)


if __name__ == "__main__":
    main()
