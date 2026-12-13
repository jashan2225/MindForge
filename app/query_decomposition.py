
import json
import re

from groq import (
    Groq,
    RateLimitError,
    APIConnectionError,
    InternalServerError
)


MAX_SUBQUERIES = 3
MODEL_NAME = "openai/gpt-oss-20b"


# -----------------------------------
# DETECT COMPLEX QUESTIONS
# -----------------------------------

def needs_decomposition(question):

    question = question.lower().strip()

    if not question:
        return False

    comparison_patterns = [
        r"\bcompare\b",
        r"\bcomparison\b",
        r"\bdifference\b",
        r"\bdifferences\b",
        r"\bversus\b",
        r"\bvs\b",
        r"\bcontrast\b"
    ]

    for pattern in comparison_patterns:

        if re.search(pattern, question):
            return True

    if question.count("?") > 1:
        return True

    if re.search(r"\band\b", question):
        return True

    return False


# -----------------------------------
# VALIDATE GENERATED SUBQUERIES
# -----------------------------------

def validate_subqueries(
    subqueries,
    original_question,
    max_subqueries=MAX_SUBQUERIES
):

    if max_subqueries <= 0:
        raise ValueError(
            "max_subqueries must be positive."
        )

    if not isinstance(subqueries, list):
        return [original_question]

    valid_queries = []
    seen_queries = set()

    for query in subqueries:

        if not isinstance(query, str):
            continue

        query = " ".join(query.split())

        if not query:
            continue

        normalized_query = query.casefold()

        if normalized_query in seen_queries:
            continue

        seen_queries.add(normalized_query)

        valid_queries.append(query)

        if len(valid_queries) >= max_subqueries:
            break

    if len(valid_queries) < 2:
        return [original_question]

    return valid_queries


# -----------------------------------
# QUERY DECOMPOSITION
# -----------------------------------

def decompose_query(
    question,
    api_key,
    max_subqueries=MAX_SUBQUERIES
):

    question = question.strip()

    if not question:
        raise ValueError(
            "Question cannot be empty."
        )

    if max_subqueries <= 0:
        raise ValueError(
            "max_subqueries must be positive."
        )

    print("\n--- QUERY DECOMPOSITION DEBUG ---")

    print("Original query:", question)

    # Avoid unnecessary API calls

    if max_subqueries == 1 or not needs_decomposition(question):

        print("Decomposition required: False")
        print("Using original query.")

        return [question]

    print("Decomposition candidate: True")

    client = Groq(api_key=api_key)

    system_prompt = f"""
You are a query decomposition component
for a document retrieval system.

Your task is to determine whether a search
question should be divided into smaller,
independent search queries.

RULES:

1. Preserve the original question's intent.

2. Generate no more than {max_subqueries}
   focused search queries.

3. Each subquery must be understandable
   independently.

4. Preserve important entities, topics,
   constraints and information requirements.

5. Do not introduce unrelated topics.

6. Do not answer the question.

7. Avoid duplicate or redundant subqueries.

8. If the question is simple or decomposition
   would not improve retrieval, return the
   original question as the only query.

9. Return only a valid JSON object.

OUTPUT FORMAT:

{{
    "subqueries": [
        "First search query",
        "Second search query"
    ]
}}

EXAMPLES:

Question:
What is supervised learning?

Output:
{{
    "subqueries": [
        "What is supervised learning?"
    ]
}}

Question:
Compare supervised and unsupervised learning.

Output:
{{
    "subqueries": [
        "What is supervised learning and how does it work?",
        "What is unsupervised learning and how does it work?"
    ]
}}

Question:
Explain linear regression and logistic regression
with their applications and limitations.

Output:
{{
    "subqueries": [
        "Linear regression working, applications and limitations",
        "Logistic regression working, applications and limitations"
    ]
}}
"""

    try:

        response = client.chat.completions.create(
            model=MODEL_NAME,
            messages=[
                {
                    "role": "system",
                    "content": system_prompt
                },
                {
                    "role": "user",
                    "content": question
                }
            ],
            temperature=0.1,
            max_completion_tokens=1024,
            response_format={
                "type": "json_object"
            }
        )

        content = response.choices[0].message.content

        if response.usage:

            print("\n--- DECOMPOSITION TOKEN USAGE ---")

            print(
                "Input tokens:",
                response.usage.prompt_tokens
            )

            print(
                "Output tokens:",
                response.usage.completion_tokens
            )

            print(
                "Total tokens:",
                response.usage.total_tokens
            )

        if not content:

            print("Empty decomposition response.")

            return [question]

        parsed_response = json.loads(content)

        if not isinstance(parsed_response, dict):

            print("Unexpected response structure.")

            return [question]

        subqueries = validate_subqueries(
            parsed_response.get("subqueries"),
            question,
            max_subqueries
        )

        print("\n--- FINAL SEARCH QUERIES ---")

        print("Total queries:", len(subqueries))

        for index, query in enumerate(
            subqueries,
            start=1
        ):

            print(f"Query {index}: {query}")

        return subqueries

    except (
        RateLimitError,
        APIConnectionError,
        InternalServerError,
        json.JSONDecodeError
    ) as error:

        print("\n--- DECOMPOSITION FALLBACK ---")

        print("Error type:", type(error).__name__)

        print("Using original question.")

        return [question]
