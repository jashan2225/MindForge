
import json
import time
import tomllib

from pathlib import Path
from statistics import mean

import pymupdf

from app.query_decomposition import decompose_query

from app.retrieval import (
    build_page_index,
    retrieve_multi_query,
    format_context
)

from app.token_utils import estimate_tokens


# ===================================
# EVALUATION CONFIGURATION
# ===================================

BASE_DIR = Path(__file__).resolve().parent

PROJECT_DIR = BASE_DIR.parent

PDF_PATH = BASE_DIR / "test_document.pdf"

GROUND_TRUTH_PATH = BASE_DIR / "ground_truth.json"

RESULTS_PATH = BASE_DIR / "evaluation_results.json"

SECRETS_PATH = (
    PROJECT_DIR / ".streamlit" / "secrets.toml"
)

MIN_SCORE = 0.3

LAMBDA_MULT = 0.8

FETCH_K = 10

CONTEXT_TOKEN_BUDGET = 1800


# ===================================
# LOAD API KEY
# ===================================

def load_api_key():

    with open(SECRETS_PATH, "rb") as file:

        secrets = tomllib.load(file)

    return secrets["GROQ_API_KEY"]


# ===================================
# CLEAN PDF TEXT
# ===================================

def clean_text(text):

    cleaned_lines = []

    for line in text.splitlines():

        line = " ".join(line.split())

        if line:

            cleaned_lines.append(line)

    return "\n".join(cleaned_lines)


# ===================================
# EXTRACT PDF PAGES
# ===================================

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
            "No readable PDF content found."
        )

    return pages


# ===================================
# LOAD GROUND TRUTH DATASET
# ===================================

def load_ground_truth():

    with open(
        GROUND_TRUTH_PATH,
        "r",
        encoding="utf-8"
    ) as file:

        data = json.load(file)

    # Support either a direct list or
    # a dictionary containing questions.

    if isinstance(data, dict):

        data = data.get("questions")

    if not isinstance(data, list) or not data:

        raise ValueError(
            "Invalid ground truth dataset."
        )

    required_fields = {
        "id",
        "question",
        "expected_pages",
        "type"
    }

    seen_ids = set()

    for item in data:

        if not isinstance(item, dict):

            raise ValueError(
                "Each question must be an object."
            )

        if not required_fields.issubset(item):

            raise ValueError(
                f"Missing fields in question: {item}"
            )

        if item["id"] in seen_ids:

            raise ValueError(
                f"Duplicate question ID: {item['id']}"
            )

        seen_ids.add(item["id"])

        if not isinstance(
            item["expected_pages"], list
        ):

            raise ValueError(
                "Expected pages must be a list."
            )

    return data


# ===================================
# CALCULATE EVALUATION METRICS
# ===================================

def calculate_metrics(
    results,
    expected_pages
):

    expected_pages = set(expected_pages)

    # Remove duplicate pages while
    # preserving retrieval order.

    retrieved_pages = list(dict.fromkeys(
        result["page"]
        for result in results
    ))

    retrieved_page_set = set(retrieved_pages)

    relevant_pages = (
        retrieved_page_set & expected_pages
    )

    irrelevant_pages = (
        retrieved_page_set - expected_pages
    )

    missing_pages = (
        expected_pages - retrieved_page_set
    )

    context_tokens = estimate_tokens(
        format_context(results)
    )

    # -----------------------------------
    # UNANSWERABLE QUESTION
    # -----------------------------------

    if not expected_pages:

        return {
            "retrieved_pages": retrieved_pages,

            "relevant_pages": [],

            "irrelevant_pages": sorted(
                irrelevant_pages
            ),

            "missing_pages": [],

            "precision": None,

            "recall": None,

            "reciprocal_rank": None,

            "complete_coverage": None,

            "false_positive": bool(results),

            "correct_rejection": not bool(results),

            "context_tokens": context_tokens,

            "retrieved_chunks": len(results)
        }

    # -----------------------------------
    # PAGE-LEVEL PRECISION
    # -----------------------------------

    precision = (
        len(relevant_pages) / len(retrieved_pages)
        if retrieved_pages
        else 0.0
    )

    # -----------------------------------
    # PAGE-LEVEL RECALL
    # -----------------------------------

    recall = (
        len(relevant_pages) / len(expected_pages)
    )

    # -----------------------------------
    # RECIPROCAL RANK
    # -----------------------------------

    reciprocal_rank = 0.0

    for rank, page in enumerate(
        retrieved_pages,
        start=1
    ):

        if page in expected_pages:

            reciprocal_rank = 1 / rank

            break

    # -----------------------------------
    # COMPLETE EVIDENCE COVERAGE
    # -----------------------------------

    complete_coverage = (
        expected_pages.issubset(
            retrieved_page_set
        )
    )

    return {
        "retrieved_pages": retrieved_pages,

        "relevant_pages": sorted(
            relevant_pages
        ),

        "irrelevant_pages": sorted(
            irrelevant_pages
        ),

        "missing_pages": sorted(
            missing_pages
        ),

        "precision": precision,

        "recall": recall,

        "reciprocal_rank": reciprocal_rank,

        "complete_coverage": complete_coverage,

        "false_positive": None,

        "correct_rejection": None,

        "context_tokens": context_tokens,

        "retrieved_chunks": len(results)
    }


# ===================================
# RUN RETRIEVAL STRATEGY
# ===================================

def run_strategy(
    queries,
    chunks,
    embeddings,
    top_k,
    max_chunks,
    expected_pages,
    use_mmr=True,
    decomposition_time=0.0
):

    start_time = time.perf_counter()

    results = retrieve_multi_query(
        queries=queries,

        chunks=chunks,

        embeddings=embeddings,

        top_k=top_k,

        min_score=MIN_SCORE,

        use_mmr=use_mmr,

        fetch_k=FETCH_K,

        lambda_mult=LAMBDA_MULT,

        max_chunks=max_chunks,

        context_token_budget=CONTEXT_TOKEN_BUDGET
    )

    retrieval_time = (
        time.perf_counter() - start_time
    )

    metrics = calculate_metrics(
        results,
        expected_pages
    )

    metrics["retrieval_time"] = retrieval_time

    metrics["decomposition_time"] = (
        decomposition_time
    )

    metrics["total_time"] = (
        retrieval_time + decomposition_time
    )

    metrics["chunk_ids"] = [
        result["chunk_id"]
        for result in results
    ]

    metrics["search_queries"] = queries

    return metrics


# ===================================
# DISPLAY INDIVIDUAL RESULTS
# ===================================

def display_question_result(
    strategy,
    metrics
):

    print(f"\n--- {strategy} ---")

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
            "Precision:",
            round(metrics["precision"], 4)
        )

        print(
            "Recall:",
            round(metrics["recall"], 4)
        )

        print(
            "Reciprocal rank:",
            round(
                metrics["reciprocal_rank"],
                4
            )
        )

        print(
            "Complete coverage:",
            metrics["complete_coverage"]
        )

    else:

        print(
            "False positive:",
            metrics["false_positive"]
        )

        print(
            "Correct rejection:",
            metrics["correct_rejection"]
        )

    print(
        "Context tokens:",
        metrics["context_tokens"]
    )

    print(
        "Retrieved chunks:",
        metrics["retrieved_chunks"]
    )

    print(
        "Total time:",
        round(metrics["total_time"], 4),
        "seconds"
    )


# ===================================
# SAFE AVERAGE
# ===================================

def safe_mean(values):

    valid_values = [
        value
        for value in values
        if value is not None
    ]

    if not valid_values:

        return None

    return mean(valid_values)


# ===================================
# AGGREGATE STRATEGY METRICS
# ===================================

def summarize_strategy(results):

    answerable = [
        result
        for result in results
        if result["precision"] is not None
    ]

    unanswerable = [
        result
        for result in results
        if result["false_positive"] is not None
    ]

    return {
        "questions_evaluated": len(results),

        "answerable_questions": len(answerable),

        "unanswerable_questions": len(
            unanswerable
        ),

        "mean_precision": safe_mean([
            result["precision"]
            for result in answerable
        ]),

        "mean_recall": safe_mean([
            result["recall"]
            for result in answerable
        ]),

        "mrr": safe_mean([
            result["reciprocal_rank"]
            for result in answerable
        ]),

        "complete_coverage_rate": safe_mean([
            int(result["complete_coverage"])
            for result in answerable
        ]),

        "false_positive_rate": safe_mean([
            int(result["false_positive"])
            for result in unanswerable
        ]),

        "correct_rejection_rate": safe_mean([
            int(result["correct_rejection"])
            for result in unanswerable
        ]),

        "average_context_tokens": safe_mean([
            result["context_tokens"]
            for result in results
        ]),

        "average_retrieved_chunks": safe_mean([
            result["retrieved_chunks"]
            for result in results
        ]),

        "average_retrieval_time": safe_mean([
            result["retrieval_time"]
            for result in results
        ]),

        "average_decomposition_time": safe_mean([
            result["decomposition_time"]
            for result in results
        ]),

        "average_total_time": safe_mean([
            result["total_time"]
            for result in results
        ])
    }


# ===================================
# FORMAT SUMMARY VALUES
# ===================================

def format_value(value):

    if value is None:

        return "N/A"

    if isinstance(value, float):

        return f"{value:.4f}"

    return str(value)


# ===================================
# DISPLAY FINAL COMPARISON
# ===================================

def display_summary(summaries):

    print("\n" + "=" * 90)

    print("MINDFORGE RETRIEVAL EVALUATION")

    print("=" * 90)

    strategies = list(summaries.keys())

    metric_names = list(
        summaries[strategies[0]].keys()
    )

    print(
        f"{'Metric':<32}",
        end=""
    )

    for strategy in strategies:

        print(
            f"{strategy:>20}",
            end=""
        )

    print()

    print("-" * 112)

    for metric in metric_names:

        print(
            f"{metric:<32}",
            end=""
        )

        for strategy in strategies:

            value = summaries[strategy][metric]

            print(
                f"{format_value(value):>20}",
                end=""
            )

        print()

    print("-" * 112)


# ===================================
# MAIN EVALUATION FUNCTION
# ===================================

def main():

    print("\nMINDFORGE EVALUATION FRAMEWORK")

    print("=" * 65)

    api_key = load_api_key()

    dataset = load_ground_truth()

    pages = extract_pdf_pages(PDF_PATH)

    available_pages = {
        page["page"]
        for page in pages
    }

    # Validate expected source pages.

    for item in dataset:

        expected = set(item["expected_pages"])

        if not expected.issubset(available_pages):

            raise ValueError(
                f"Invalid expected pages for "
                f"question {item['id']}"
            )

    print("\nBuilding document index...")

    chunks, embeddings = build_page_index(pages)

    print("Readable pages:", len(pages))

    print("Total chunks:", len(chunks))

    print("Embedding shape:", embeddings.shape)

    print("Evaluation questions:", len(dataset))

    # -----------------------------------
    # RETRIEVAL STRATEGIES
    # -----------------------------------

    strategy_results = {
        "Standard Top 3": [],
        "MMR Top 3": [],
        "MMR Top 5": [],
        "Multi-Query MMR": []
    }

    question_results = []

    failed_questions = []

    # -----------------------------------
    # EVALUATE EVERY QUESTION
    # -----------------------------------

    for index, item in enumerate(
        dataset,
        start=1
    ):

        question_id = item["id"]

        question = item["question"]

        expected_pages = item["expected_pages"]

        question_type = item["type"]

        print("\n" + "=" * 65)

        print(
            f"QUESTION {index}/{len(dataset)}"
        )

        print("ID:", question_id)

        print("Type:", question_type)

        print("Question:", question)

        print("Expected pages:", expected_pages)

        print("=" * 65)

        try:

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

            print(
                "Generated subqueries:",
                subqueries
            )

            # ---------------------------
            # STRATEGY 1
            # STANDARD SIMILARITY
            # ---------------------------

            standard_3 = run_strategy(
                queries=[question],

                chunks=chunks,

                embeddings=embeddings,

                top_k=3,

                max_chunks=3,

                expected_pages=expected_pages,

                use_mmr=False
            )

            # ---------------------------
            # STRATEGY 2
            # MMR TOP 3
            # ---------------------------

            mmr_3 = run_strategy(
                queries=[question],

                chunks=chunks,

                embeddings=embeddings,

                top_k=3,

                max_chunks=3,

                expected_pages=expected_pages
            )

            # ---------------------------
            # STRATEGY 3
            # MMR TOP 5
            # ---------------------------

            mmr_5 = run_strategy(
                queries=[question],

                chunks=chunks,

                embeddings=embeddings,

                top_k=5,

                max_chunks=5,

                expected_pages=expected_pages
            )

            # ---------------------------
            # STRATEGY 4
            # MULTI-QUERY MMR
            # ---------------------------

            multi_query = run_strategy(
                queries=subqueries,

                chunks=chunks,

                embeddings=embeddings,

                top_k=3,

                max_chunks=5,

                expected_pages=expected_pages,

                decomposition_time=decomposition_time
            )

            # ---------------------------
            # COLLECT QUESTION RESULTS
            # ---------------------------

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

                display_question_result(
                    strategy,
                    metrics
                )

            question_results.append({
                "id": question_id,

                "question": question,

                "type": question_type,

                "expected_pages": expected_pages,

                "subqueries": subqueries,

                "strategies": current_results
            })

        except Exception as error:

            print(
                "\nEvaluation failed:",
                type(error).__name__,
                str(error)
            )

            failed_questions.append({
                "id": question_id,

                "error_type": type(error).__name__,

                "error": str(error)
            })

    # -----------------------------------
    # CALCULATE OVERALL SUMMARY
    # -----------------------------------

    summaries = {}

    for strategy, results in (
        strategy_results.items()
    ):

        summaries[strategy] = (
            summarize_strategy(results)
        )

    display_summary(summaries)

    # -----------------------------------
    # SUMMARIZE BY QUESTION TYPE
    # -----------------------------------

    type_summaries = {}

    question_types = sorted({
        item["type"]
        for item in dataset
    })

    for question_type in question_types:

        type_summaries[question_type] = {}

        for strategy in strategy_results:

            matching_results = [
                item["strategies"][strategy]

                for item in question_results

                if item["type"] == question_type
            ]

            type_summaries[
                question_type
            ][strategy] = summarize_strategy(
                matching_results
            )

    # -----------------------------------
    # SAVE EVALUATION RESULTS
    # -----------------------------------

    final_report = {
        "configuration": {
            "min_score": MIN_SCORE,

            "lambda_mult": LAMBDA_MULT,

            "fetch_k": FETCH_K,

            "context_token_budget":
                CONTEXT_TOKEN_BUDGET
        },

        "total_questions": len(dataset),

        "completed_questions": len(
            question_results
        ),

        "failed_questions": failed_questions,

        "summary": summaries,

        "summary_by_question_type":
            type_summaries,

        "question_results": question_results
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

    print("\n" + "=" * 65)

    print("EVALUATION COMPLETED")

    print("=" * 65)

    print(
        "Completed questions:",
        len(question_results),
        "/",
        len(dataset)
    )

    print(
        "Failed questions:",
        len(failed_questions)
    )

    print(
        "Results saved to:",
        RESULTS_PATH
    )

    if failed_questions:

        print(
            "WARNING: Evaluation is incomplete. "
            "Review failed questions before "
            "comparing strategies."
        )


# ===================================
# SCRIPT ENTRY POINT
# ===================================

if __name__ == "__main__":

    main()
