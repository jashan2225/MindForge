
import tomllib

from app.query_decomposition import (
    needs_decomposition,
    validate_subqueries,
    decompose_query
)


# -----------------------------------
# TEST COMPLEXITY DETECTION
# -----------------------------------

print("\n--- COMPLEXITY DETECTION TEST ---")

test_questions = [
    "What is machine learning?",
    "Explain supervised learning.",
    "Compare supervised and unsupervised learning.",
    "Explain linear regression and logistic regression.",
    "What is the difference between SVM and KNN?",
    "What is the capital of France?"
]

for question in test_questions:

    result = needs_decomposition(question)

    print("\nQuestion:", question)
    print("Decomposition candidate:", result)


# -----------------------------------
# TEST SUBQUERY VALIDATION
# -----------------------------------

print("\n--- SUBQUERY VALIDATION TEST ---")

original_question = "Compare Python and Java."

raw_queries = [
    "Explain Python",
    "Explain Python",
    "",
    None,
    "Explain Java",
    "Compare their applications",
    "Extra query"
]

validated_queries = validate_subqueries(
    raw_queries,
    original_question,
    max_subqueries=3
)

print("Raw queries:", raw_queries)

print("Validated queries:", validated_queries)

assert validated_queries == [
    "Explain Python",
    "Explain Java",
    "Compare their applications"
]

assert validate_subqueries(
    [],
    original_question
) == [original_question]

assert validate_subqueries(
    "Invalid response",
    original_question
) == [original_question]

assert validate_subqueries(
    ["Only one query"],
    original_question
) == [original_question]

print("Validation tests passed.")


# -----------------------------------
# LOAD API KEY
# -----------------------------------

with open(
    ".streamlit/secrets.toml",
    "rb"
) as file:

    secrets = tomllib.load(file)

api_key = secrets["GROQ_API_KEY"]


# -----------------------------------
# LIVE DECOMPOSITION TEST
# -----------------------------------

print("\n--- LIVE QUERY DECOMPOSITION TEST ---")

while True:

    question = input(
        "\nEnter question (or exit): "
    ).strip()

    if question.lower() == "exit":
        break

    if not question:

        print("Question cannot be empty.")

        continue

    try:

        subqueries = decompose_query(
            question,
            api_key
        )

        print("\n--- RESULTS ---")

        for index, query in enumerate(
            subqueries,
            start=1
        ):

            print(f"{index}. {query}")

    except Exception as error:

        print("Test failed:", error)

print("\nQuery decomposition testing completed.")
