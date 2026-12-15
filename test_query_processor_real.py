import time
import tomllib
from pathlib import Path

from app.query_processor import process_query


# -----------------------------------
# CONFIGURATION
# -----------------------------------

BASE_DIR = Path(__file__).resolve().parent

SECRETS_PATH = BASE_DIR / ".streamlit" / "secrets.toml"

MAX_SUBQUERIES = 3
REQUEST_DELAY = 1


def load_api_key():

    with open(SECRETS_PATH, "rb") as file:

        secrets = tomllib.load(file)

    return secrets["GROQ_API_KEY"]


# -----------------------------------
# CONVERSATION HISTORY
# -----------------------------------

LOGISTIC_HISTORY = [
    {
        "role": "user",
        "content": "Explain logistic regression."
    },
    {
        "role": "assistant",
        "content": (
            "Logistic regression is a supervised "
            "learning algorithm used for classification."
        )
    }
]


COMPARISON_HISTORY = [
    {
        "role": "user",
        "content": "Explain KNN and SVM."
    },
    {
        "role": "assistant",
        "content": (
            "KNN classifies data using neighboring "
            "samples, while SVM finds a separating "
            "hyperplane between classes."
        )
    }
]


# -----------------------------------
# TEST CASES
# -----------------------------------

TEST_CASES = [

    {
        "name": "Standalone question without history",
        "question": "What is linear regression?",
        "history": [],
        "allow_decomposition": True,
        "expected_status": "success",
        "expected_history": False,
        "expected_decomposition": False
    },

    {
        "name": "Standalone question with history",
        "question": "Explain neural networks.",
        "history": LOGISTIC_HISTORY,
        "allow_decomposition": True,
        "expected_status": "success",
        "expected_history": False,
        "expected_decomposition": False
    },

    {
        "name": "Explicit follow-up",
        "question": "How does it work?",
        "history": LOGISTIC_HISTORY,
        "allow_decomposition": True,
        "expected_status": "success",
        "expected_history": True,
        "expected_decomposition": False,
        "required_terms": ["logistic regression"]
    },

    {
        "name": "Implicit follow-up",
        "question": "What are the main drawbacks?",
        "history": LOGISTIC_HISTORY,
        "allow_decomposition": True,
        "expected_status": "success",
        "expected_history": True,
        "expected_decomposition": False,
        "required_terms": ["logistic regression"]
    },

    {
        "name": "Standalone comparison",
        "question": "Compare KNN and SVM.",
        "history": [],
        "allow_decomposition": True,
        "expected_status": "success",
        "expected_history": False,
        "expected_decomposition": True,
        "required_terms": ["knn", "svm"],
        "separate_entities": ["knn", "svm"]
    },

    {
        "name": "Context-dependent comparison",
        "question": "Compare the two approaches.",
        "history": COMPARISON_HISTORY,
        "allow_decomposition": True,
        "expected_status": "success",
        "expected_history": True,
        "expected_decomposition": True,
        "required_terms": ["knn", "svm"],
        "separate_entities": ["knn", "svm"]
    },

    {
        "name": "Multiple information needs",
        "question": (
            "Explain KNN, SVM and decision trees, "
            "including their applications."
        ),
        "history": [],
        "allow_decomposition": True,
        "expected_status": "success",
        "expected_history": False,
        "expected_decomposition": True,
        "required_terms": [
            "knn", "svm", "decision tree"
        ],
        "separate_entities": [
            "knn", "svm", "decision tree"
        ]
    },

    {
        "name": "New unrelated topic",
        "question": "What is the capital of France?",
        "history": LOGISTIC_HISTORY,
        "allow_decomposition": True,
        "expected_status": "success",
        "expected_history": False,
        "expected_decomposition": False
    },

    {
        "name": "Decomposition disabled",
        "question": "Compare KNN and SVM.",
        "history": COMPARISON_HISTORY,
        "allow_decomposition": False,
        "expected_status": "success",
        "expected_history": False,
        "expected_decomposition": False
    },

    {
        "name": "API skipping",
        "question": "Explain linear regression.",
        "history": [],
        "allow_decomposition": False,
        "expected_status": "skipped",
        "expected_history": False,
        "expected_decomposition": False
    },

    {
        "name": "Missing conversation reference",
        "question": "How does it work?",
        "history": [],
        "allow_decomposition": True,
        "expected_status": "needs_clarification",
        "expected_history": True,
        "expected_decomposition": False
    },

    {
        "name": "Context-dependent multiple requests",
        "question": (
            "Explain its advantages and limitations."
        ),
        "history": LOGISTIC_HISTORY,
        "allow_decomposition": True,
        "expected_status": "success",
        "expected_history": True,
        "expected_decomposition": True,
        "required_terms": ["logistic regression"],
        "all_query_terms": ["logistic regression"]
    },

    {
        "name": "Comparison with specific constraints",
        "question": (
            "Compare KNN and SVM in terms "
            "of computational cost."
        ),
        "history": [],
        "allow_decomposition": True,
        "expected_status": "success",
        "expected_history": False,
        "expected_decomposition": True,
        "required_terms": ["knn", "svm"],
        "separate_entities": ["knn", "svm"],
        "all_query_term_groups": [
            [
                "computational cost",
                "computational complexity",
                "time complexity",
                "computational expense"
            ]
        ]
    },

    {
        "name": "Context rewriting without decomposition",
        "question": "How does it work?",
        "history": LOGISTIC_HISTORY,
        "allow_decomposition": False,
        "expected_status": "success",
        "expected_history": True,
        "expected_decomposition": False,
        "required_terms": ["logistic regression"]
    },

    {
        "name": "Ambiguous reference without history",
        "question": "Explain the second algorithm.",
        "history": [],
        "allow_decomposition": True,
        "expected_status": "needs_clarification",
        "expected_history": True,
        "expected_decomposition": False
    },

    {
        "name": "Known limitation of API skipping",
        "question": "How does it work?",
        "history": [],
        "allow_decomposition": False,
        "expected_status": "needs_clarification",
        "expected_history": True,
        "expected_decomposition": False,
        "known_limitation": True
    }
]


# -----------------------------------
# STRUCTURAL VALIDATION
# -----------------------------------

def validate_structure(result, case):

    assert isinstance(result, dict)

    assert result["status"] in (
        "success",
        "skipped",
        "needs_clarification"
    ), "Unexpected processing status."

    assert type(result["requires_history"]) is bool

    assert type(result["requires_decomposition"]) is bool

    rewritten_query = result["rewritten_query"]

    assert isinstance(rewritten_query, str)

    assert rewritten_query.strip()

    queries = result["search_queries"]

    assert isinstance(queries, list)

    # Clarification must not trigger retrieval.

    if result["status"] == "needs_clarification":

        assert queries == []

        assert result["clarification_message"].strip()

        assert result["requires_history"] is True

        assert result["requires_decomposition"] is False

        assert rewritten_query == case["question"]

        return

    assert 1 <= len(queries) <= MAX_SUBQUERIES

    assert all(
        isinstance(query, str) and query.strip()
        for query in queries
    )

    normalized_queries = [
        " ".join(query.casefold().split())
        for query in queries
    ]

    assert len(normalized_queries) == len(
        set(normalized_queries)
    ), "Duplicate search queries."

    if not case["allow_decomposition"]:

        assert len(queries) == 1

        assert not result["requires_decomposition"]

    if not result["requires_history"]:

        assert rewritten_query == case["question"]

    if result["requires_decomposition"]:

        assert len(queries) >= 2

    else:

        assert queries == [rewritten_query]


# -----------------------------------
# BEHAVIORAL VALIDATION
# -----------------------------------

def validate_behavior(result, case):

    assert (
        result["status"] == case["expected_status"]
    ), (
        f"Expected status: {case['expected_status']}, "
        f"received: {result['status']}"
    )

    assert (
        result["requires_history"]
        == case["expected_history"]
    ), "Incorrect history decision."

    assert (
        result["requires_decomposition"]
        == case["expected_decomposition"]
    ), "Unexpected decomposition decision."

    rewritten_query = (
        result["rewritten_query"].casefold()
    )

    queries = [
        query.casefold()
        for query in result["search_queries"]
    ]

    combined_queries = " ".join(queries)

    # Check whether required entities are preserved.

    for term in case.get("required_terms", []):

        assert term.casefold() in rewritten_query, (
            f"Missing term in rewritten query: {term}"
        )

        assert term.casefold() in combined_queries, (
            f"Missing term in search queries: {term}"
        )

    # Check whether each comparison entity has
    # at least one separately focused search query.

    entities = case.get("separate_entities", [])

    for entity in entities:

        assert any(
            entity in query
            and not any(
                other in query
                for other in entities
                if other != entity
            )
            for query in queries
        ), f"No separate search query for: {entity}"

    # Check requirements that must appear
    # in every generated search query.

    for term in case.get("all_query_terms", []):

        assert all(
            term.casefold() in query
            for query in queries
        ), f"Not all queries preserve: {term}"

    # Allow alternative wording for constraints.

    for alternatives in case.get(
        "all_query_term_groups", []
    ):

        assert all(
            any(
                term.casefold() in query
                for term in alternatives
            )
            for query in queries
        ), "Comparison constraint was not preserved."


# -----------------------------------
# TEST EXECUTION
# -----------------------------------

def main():

    api_key = load_api_key()

    passed = 0
    failed = 0
    expected_failures = 0
    unexpected_passes = 0
    structural_passes = 0
    skipped_calls = 0
    clarification_results = 0

    processing_times = []

    total_start = time.perf_counter()

    print("\n--- REAL QUERY PROCESSOR V2 TESTS ---")

    for index, case in enumerate(
        TEST_CASES,
        start=1
    ):

        print("\n" + "=" * 65)

        print(f"TEST {index}: {case['name']}")

        print("Question:", case["question"])

        print("History messages:", len(case["history"]))

        print(
            "Decomposition enabled:",
            case["allow_decomposition"]
        )

        start_time = time.perf_counter()

        try:

            result = process_query(
                question=case["question"],
                chat_history=case["history"],
                api_key=api_key,
                max_subqueries=MAX_SUBQUERIES,
                allow_decomposition=(
                    case["allow_decomposition"]
                )
            )

            print("\nStatus:", result["status"])

            print(
                "Rewritten query:",
                result["rewritten_query"]
            )

            print(
                "Search queries:",
                result["search_queries"]
            )

            if result["status"] == "skipped":

                skipped_calls += 1

            if result["status"] == "needs_clarification":

                clarification_results += 1

                print(
                    "Clarification:",
                    result["clarification_message"]
                )

            validate_structure(result, case)

            structural_passes += 1

            print("STRUCTURAL TEST: PASS")

            try:

                validate_behavior(result, case)

                if case.get("known_limitation"):

                    unexpected_passes += 1

                    print("BEHAVIORAL TEST: UNEXPECTED PASS")

                else:

                    passed += 1

                    print("BEHAVIORAL TEST: PASS")

            except AssertionError as error:

                if (
                    case.get("known_limitation")
                    and result["status"] == "skipped"
                ):

                    expected_failures += 1

                    print("BEHAVIORAL TEST: EXPECTED FAILURE")

                    print("Known limitation:", str(error))

                else:

                    failed += 1

                    print("BEHAVIORAL TEST: FAIL")

                    print("Details:", str(error))

        except Exception as error:

            failed += 1

            print("TEST: FAIL")

            print("Error:", type(error).__name__)

            print("Details:", str(error))

        elapsed = time.perf_counter() - start_time

        processing_times.append(elapsed)

        print(f"Elapsed time: {elapsed:.4f}s")

        if index < len(TEST_CASES):

            time.sleep(REQUEST_DELAY)

    total_elapsed = time.perf_counter() - total_start

    total_tests = len(TEST_CASES)

    print("\n" + "=" * 65)

    print("--- FINAL V2 TEST SUMMARY ---")

    print("Total tests:", total_tests)

    print("Structural passes:", structural_passes)

    print("Behavioral passes:", passed)

    print("Unexpected failures:", failed)

    print("Expected failures:", expected_failures)

    print("Unexpected passes:", unexpected_passes)

    print("API calls skipped:", skipped_calls)

    print("Clarification results:", clarification_results)

    print(
        f"Structural pass rate: "
        f"{structural_passes / total_tests * 100:.2f}%"
    )

    print(
        f"Behavioral pass rate: "
        f"{(passed + unexpected_passes) / total_tests * 100:.2f}%"
    )

    print(
        f"Average processing latency: "
        f"{sum(processing_times) / total_tests:.4f}s"
    )

    print(
        f"Total execution time: "
        f"{total_elapsed:.4f}s"
    )

    if failed:

        raise SystemExit(1)


if __name__ == "__main__":

    main()
