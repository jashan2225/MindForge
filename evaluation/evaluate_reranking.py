import json
import time
from statistics import mean

from evaluation import evaluate_retrieval as evaluator

from app.retrieval import (
    build_page_index,
    retrieve_page_chunks,
    retrieve_multi_query,
    merge_query_results
)

from app.query_decomposition import decompose_query

from app.reranker import (
    load_reranker,
    rerank_chunks
)


# Evaluation configuration

TOP_K = 3
FETCH_K = 10
MAX_CHUNKS = 5
MAX_SUBQUERIES = 3

SEMANTIC_THRESHOLD = 0.30
MULTI_QUERY_THRESHOLD = 0.35

RERANK_THRESHOLD = -5.0

LAMBDA_MULT = 0.80
CONTEXT_TOKEN_BUDGET = 1800

RESULTS_PATH = (
    evaluator.BASE_DIR / "reranking_results.json"
)


STRATEGIES = [
    "Standard",
    "MMR",
    "Multi-Query MMR",
    "Cross-Encoder",
    "Filtered Cross-Encoder",
    "Multi-Query Cross-Encoder"
]


def run_semantic_retrieval(
    queries,
    chunks,
    embeddings,
    use_mmr=False,
    min_score=SEMANTIC_THRESHOLD,
    max_chunks=TOP_K
):

    start = time.perf_counter()

    results = retrieve_multi_query(
        queries=queries,
        chunks=chunks,
        embeddings=embeddings,
        top_k=TOP_K,
        min_score=min_score,
        use_mmr=use_mmr,
        fetch_k=FETCH_K,
        lambda_mult=LAMBDA_MULT,
        max_chunks=max_chunks,
        context_token_budget=CONTEXT_TOKEN_BUDGET
    )

    elapsed = time.perf_counter() - start

    return results, elapsed


def retrieve_candidates(
    question,
    chunks,
    embeddings,
    min_score=SEMANTIC_THRESHOLD
):

    return retrieve_page_chunks(
        question=question,
        chunks=chunks,
        embeddings=embeddings,
        top_k=FETCH_K,
        min_score=min_score,
        use_mmr=False
    )


def filter_reranked_results(
    results,
    threshold=RERANK_THRESHOLD
):

    return [
        result
        for result in results
        if result["rerank_score"] >= threshold
    ]


def select_context(
    question,
    results,
    max_chunks=TOP_K
):

    return merge_query_results(
        query_results=[
            {
                "query": question,
                "results": results
            }
        ],
        max_chunks=max_chunks,
        context_token_budget=CONTEXT_TOKEN_BUDGET
    )


def run_cross_encoder(
    question,
    chunks,
    embeddings
):

    # Stage 1: Candidate retrieval

    start = time.perf_counter()

    candidates = retrieve_candidates(
        question=question,
        chunks=chunks,
        embeddings=embeddings
    )

    retrieval_time = time.perf_counter() - start

    # Stage 2: Cross-encoder scoring

    start = time.perf_counter()

    scored_candidates = rerank_chunks(
        question=question,
        results=candidates,
        top_k=FETCH_K
    )

    reranking_time = time.perf_counter() - start

    # Stage 3: Selection without filtering

    start = time.perf_counter()

    unfiltered_results = select_context(
        question,
        scored_candidates[:TOP_K]
    )

    unfiltered_selection_time = (
        time.perf_counter() - start
    )

    # Stage 4: Selection with filtering

    start = time.perf_counter()

    filtered_candidates = filter_reranked_results(
        scored_candidates
    )

    filtered_results = select_context(
        question,
        filtered_candidates[:TOP_K]
    )

    filtered_selection_time = (
        time.perf_counter() - start
    )

    return {
        "candidates": candidates,
        "scored_candidates": scored_candidates,
        "unfiltered_results": unfiltered_results,
        "filtered_results": filtered_results,
        "retrieval_time": retrieval_time,
        "reranking_time": reranking_time,
        "unfiltered_selection_time":
            unfiltered_selection_time,
        "filtered_selection_time":
            filtered_selection_time
    }


def run_multi_query_cross_encoder(
    queries,
    chunks,
    embeddings
):

    query_results = []
    all_candidates = []
    scoring_details = []

    retrieval_time = 0.0
    reranking_time = 0.0

    for query in queries:

        print("\n--- SUBQUERY RERANKING ---")
        print("Query:", query)

        # Retrieve candidates for this subquery

        start = time.perf_counter()

        candidates = retrieve_candidates(
            question=query,
            chunks=chunks,
            embeddings=embeddings,
            min_score=MULTI_QUERY_THRESHOLD
        )

        retrieval_time += (
            time.perf_counter() - start
        )

        all_candidates.extend(candidates)

        # Rerank against this individual subquery

        start = time.perf_counter()

        scored_candidates = rerank_chunks(
            question=query,
            results=candidates,
            top_k=FETCH_K
        )

        reranking_time += (
            time.perf_counter() - start
        )

        # Remove low-relevance candidates

        filtered_results = filter_reranked_results(
            scored_candidates
        )

        selected_results = filtered_results[:TOP_K]

        scoring_details.append({
            "query": query,
            "scored_candidates": scored_candidates
        })

        query_results.append({
            "query": query,
            "results": selected_results
        })

        print(
            "Candidates before filtering:",
            len(scored_candidates)
        )

        print(
            "Candidates after filtering:",
            len(filtered_results)
        )

        print(
            "Selected chunk IDs:",
            [
                result["chunk_id"]
                for result in selected_results
            ]
        )

    # Merge results from all subqueries

    start = time.perf_counter()

    final_results = merge_query_results(
        query_results=query_results,
        max_chunks=MAX_CHUNKS,
        context_token_budget=CONTEXT_TOKEN_BUDGET
    )

    selection_time = time.perf_counter() - start

    return {
        "results": final_results,
        "candidates": all_candidates,
        "scoring_details": scoring_details,
        "retrieval_time": retrieval_time,
        "reranking_time": reranking_time,
        "selection_time": selection_time
    }


def build_metrics(
    results,
    expected_pages,
    retrieval_time=0.0,
    reranking_time=0.0,
    decomposition_time=0.0,
    selection_time=0.0,
    candidates=None
):

    metrics = evaluator.calculate_metrics(
        results,
        expected_pages
    )

    precision = metrics["precision"]
    recall = metrics["recall"]

    if precision is None or recall is None:

        metrics["f1"] = None

    elif precision + recall == 0:

        metrics["f1"] = 0.0

    else:

        metrics["f1"] = (
            2 * precision * recall
            / (precision + recall)
        )

    metrics["retrieval_time"] = retrieval_time
    metrics["reranking_time"] = reranking_time

    metrics["decomposition_time"] = (
        decomposition_time
    )

    metrics["selection_time"] = selection_time

    metrics["total_time"] = (
        retrieval_time
        + reranking_time
        + decomposition_time
        + selection_time
    )

    metrics["chunk_ids"] = [
        result["chunk_id"]
        for result in results
    ]

    if candidates is not None:

        candidate_metrics = evaluator.calculate_metrics(
            candidates,
            expected_pages
        )

        metrics["candidate_recall"] = (
            candidate_metrics["recall"]
        )

        metrics["candidate_pages"] = (
            candidate_metrics["retrieved_pages"]
        )

    else:

        metrics["candidate_recall"] = None
        metrics["candidate_pages"] = None

    return metrics


def safe_mean(values):

    valid_values = [
        value
        for value in values
        if value is not None
    ]

    return mean(valid_values) if valid_values else None


def summarize_results(results):

    summary = evaluator.summarize_strategy(results)

    summary["mean_question_f1"] = safe_mean(
        [result["f1"] for result in results]
    )

    precision = summary["mean_precision"]
    recall = summary["mean_recall"]

    if precision is None or recall is None:

        summary["f1"] = None

    elif precision + recall == 0:

        summary["f1"] = 0.0

    else:

        summary["f1"] = (
            2 * precision * recall
            / (precision + recall)
        )

    summary["average_reranking_time"] = safe_mean(
        [
            result["reranking_time"]
            for result in results
        ]
    )

    summary["average_candidate_recall"] = safe_mean(
        [
            result["candidate_recall"]
            for result in results
        ]
    )

    return summary


def display_question_result(name, metrics):

    print(f"\n--- {name} ---")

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

    for key in [
        "precision",
        "recall",
        "f1",
        "reciprocal_rank",
        "candidate_recall"
    ]:

        value = metrics[key]

        if value is not None:
            print(f"{key}: {value:.4f}")

    if metrics["correct_rejection"] is not None:

        print(
            "Correct rejection:",
            metrics["correct_rejection"]
        )

    print(
        "Context tokens:",
        metrics["context_tokens"]
    )

    print(
        f"Reranking time: "
        f"{metrics['reranking_time']:.4f}s"
    )

    print(
        f"Total time: "
        f"{metrics['total_time']:.4f}s"
    )


def display_summary(summary):

    print("\n" + "=" * 100)
    print("FINAL RERANKING EVALUATION SUMMARY")
    print("=" * 100)

    metric_names = [
        ("Precision", "mean_precision"),
        ("Recall", "mean_recall"),
        ("F1", "f1"),
        ("Mean question F1", "mean_question_f1"),
        ("MRR", "mrr"),
        ("Coverage", "complete_coverage_rate"),
        ("False positive rate", "false_positive_rate"),
        ("Correct rejection", "correct_rejection_rate"),
        ("Candidate recall", "average_candidate_recall"),
        ("Context tokens", "average_context_tokens"),
        ("Reranking time", "average_reranking_time"),
        ("Total time", "average_total_time")
    ]

    for strategy, metrics in summary.items():

        print(f"\n--- {strategy} ---")

        for label, key in metric_names:

            value = metrics.get(key)

            formatted = (
                f"{value:.4f}"
                if value is not None
                else "N/A"
            )

            print(f"{label:<25}: {formatted}")


def main():

    print("\nMIND FORGE RERANKING EVALUATION")

    api_key = evaluator.load_api_key()

    dataset = evaluator.load_ground_truth()

    # Additional hard-negative question

    dataset = list(dataset)

    dataset.append({
        "id": "q13",
        "question": "Explain random forests.",
        "expected_pages": [],
        "type": "unanswerable"
    })

    pages = evaluator.extract_pdf_pages(
        evaluator.PDF_PATH
    )

    chunks, embeddings = build_page_index(pages)

    print("Total questions:", len(dataset))
    print("Total chunks:", len(chunks))

    # Load model before measuring inference latency

    start = time.perf_counter()

    load_reranker()

    model_loading_time = (
        time.perf_counter() - start
    )

    print(
        f"Reranker loading time: "
        f"{model_loading_time:.4f}s"
    )

    strategy_results = {
        name: []
        for name in STRATEGIES
    }

    question_results = []
    failed_questions = []

    for index, item in enumerate(
        dataset, start=1
    ):

        question = item["question"]
        expected_pages = item["expected_pages"]

        print("\n" + "=" * 70)
        print(f"QUESTION {index}/{len(dataset)}")
        print(question)
        print("=" * 70)

        try:

            # Decompose once for both multi-query strategies

            start = time.perf_counter()

            queries = decompose_query(
                question=question,
                api_key=api_key,
                max_subqueries=MAX_SUBQUERIES
            )

            decomposition_time = (
                time.perf_counter() - start
            )

            current_results = {}

            # Strategy 1: Standard

            results, elapsed = run_semantic_retrieval(
                queries=[question],
                chunks=chunks,
                embeddings=embeddings
            )

            current_results["Standard"] = build_metrics(
                results,
                expected_pages,
                retrieval_time=elapsed
            )

            # Strategy 2: MMR

            results, elapsed = run_semantic_retrieval(
                queries=[question],
                chunks=chunks,
                embeddings=embeddings,
                use_mmr=True
            )

            current_results["MMR"] = build_metrics(
                results,
                expected_pages,
                retrieval_time=elapsed
            )

            # Strategy 3: Multi-query MMR

            results, elapsed = run_semantic_retrieval(
                queries=queries,
                chunks=chunks,
                embeddings=embeddings,
                use_mmr=True,
                min_score=MULTI_QUERY_THRESHOLD,
                max_chunks=MAX_CHUNKS
            )

            current_results["Multi-Query MMR"] = (
                build_metrics(
                    results,
                    expected_pages,
                    retrieval_time=elapsed,
                    decomposition_time=decomposition_time
                )
            )

            # Strategies 4 and 5: Cross-encoder

            cross_encoder = run_cross_encoder(
                question,
                chunks,
                embeddings
            )

            current_results["Cross-Encoder"] = (
                build_metrics(
                    cross_encoder["unfiltered_results"],
                    expected_pages,
                    retrieval_time=cross_encoder[
                        "retrieval_time"
                    ],
                    reranking_time=cross_encoder[
                        "reranking_time"
                    ],
                    selection_time=cross_encoder[
                        "unfiltered_selection_time"
                    ],
                    candidates=cross_encoder["candidates"]
                )
            )

            current_results["Filtered Cross-Encoder"] = (
                build_metrics(
                    cross_encoder["filtered_results"],
                    expected_pages,
                    retrieval_time=cross_encoder[
                        "retrieval_time"
                    ],
                    reranking_time=cross_encoder[
                        "reranking_time"
                    ],
                    selection_time=cross_encoder[
                        "filtered_selection_time"
                    ],
                    candidates=cross_encoder["candidates"]
                )
            )

            # Strategy 6: Multi-query cross-encoder

            multi_encoder = run_multi_query_cross_encoder(
                queries,
                chunks,
                embeddings
            )

            current_results[
                "Multi-Query Cross-Encoder"
            ] = build_metrics(
                multi_encoder["results"],
                expected_pages,
                retrieval_time=multi_encoder[
                    "retrieval_time"
                ],
                reranking_time=multi_encoder[
                    "reranking_time"
                ],
                selection_time=multi_encoder[
                    "selection_time"
                ],
                decomposition_time=decomposition_time,
                candidates=multi_encoder["candidates"]
            )

            # Display and store results

            for name, metrics in current_results.items():

                display_question_result(name, metrics)

            for name, metrics in current_results.items():

                strategy_results[name].append(metrics)

            question_results.append({
                "id": item["id"],
                "question": question,
                "type": item["type"],
                "expected_pages": expected_pages,
                "subqueries": queries,
                "strategies": current_results,
                "single_query_scores": cross_encoder[
                    "scored_candidates"
                ],
                "multi_query_scores": multi_encoder[
                    "scoring_details"
                ]
            })

        except Exception as error:

            print("\nQUESTION FAILED")
            print(type(error).__name__)
            print(str(error))

            failed_questions.append({
                "id": item["id"],
                "question": question,
                "error_type": type(error).__name__,
                "error": str(error)
            })

    # Calculate aggregate metrics

    summary = {
        name: summarize_results(results)
        for name, results in strategy_results.items()
        if results
    }

    display_summary(summary)

    # Save evaluation report

    report = {
        "configuration": {
            "top_k": TOP_K,
            "fetch_k": FETCH_K,
            "max_chunks": MAX_CHUNKS,
            "max_subqueries": MAX_SUBQUERIES,
            "semantic_threshold": SEMANTIC_THRESHOLD,
            "multi_query_threshold":
                MULTI_QUERY_THRESHOLD,
            "rerank_threshold": RERANK_THRESHOLD,
            "lambda_mult": LAMBDA_MULT,
            "context_token_budget":
                CONTEXT_TOKEN_BUDGET
        },
        "model_loading_time": model_loading_time,
        "total_questions": len(dataset),
        "completed_questions": len(question_results),
        "failed_questions": failed_questions,
        "summary": summary,
        "question_results": question_results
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

    print("\n--- EVALUATION COMPLETE ---")

    print(
        "Completed questions:",
        len(question_results)
    )

    print(
        "Failed questions:",
        len(failed_questions)
    )

    print("Results saved to:", RESULTS_PATH)

    if failed_questions:

        print(
            "WARNING: Evaluation is incomplete."
        )


if __name__ == "__main__":
    main()
