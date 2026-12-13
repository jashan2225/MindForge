
from app.citations import (
    generate_validated_answer,
    INSUFFICIENT_INFORMATION,
    CITATION_FAILURE_MESSAGE
)


# -----------------------------------
# SAMPLE RETRIEVED CHUNKS
# -----------------------------------

retrieved_chunks = [
    {
        "page": 3,
        "chunk_id": 13,
        "chunk": "Supervised learning uses labeled data."
    },
    {
        "page": 3,
        "chunk_id": 14,
        "chunk": "Unsupervised learning uses unlabeled data."
    }
]


# -----------------------------------
# MOCK ANSWER GENERATOR
# -----------------------------------

def create_mock_generator(responses):

    response_iterator = iter(responses)

    def mock_generate(correction_instruction):

        if correction_instruction:

            print("\nCorrection instructions received.")

        return next(response_iterator)

    return mock_generate


# -----------------------------------
# TEST CASES
# -----------------------------------

test_cases = [
    {
        "name": "Valid on first attempt",
        "responses": [
            "Supervised learning uses labeled data. "
            "[Page 3, Chunk 13]"
        ],
        "expected_status": "valid",
        "expected_attempts": 1
    },
    {
        "name": "Missing citation corrected",
        "responses": [
            "Supervised learning uses labeled data.",
            "Supervised learning uses labeled data. "
            "[Page 3, Chunk 13]"
        ],
        "expected_status": "valid",
        "expected_attempts": 2
    },
    {
        "name": "Invalid citation corrected",
        "responses": [
            "Supervised learning uses labeled data. "
            "[Page 3, Chunk 99]",
            "Supervised learning uses labeled data. "
            "[Page 3, Chunk 13]"
        ],
        "expected_status": "valid",
        "expected_attempts": 2
    },
    {
        "name": "Both attempts fail",
        "responses": [
            "Supervised learning uses labeled data.",
            "Supervised learning uses labeled data. "
            "[Page 9, Chunk 99]"
        ],
        "expected_status": "citation_failure",
        "expected_attempts": 2
    },
    {
        "name": "Insufficient information",
        "responses": [
            INSUFFICIENT_INFORMATION
        ],
        "expected_status": "insufficient_information",
        "expected_attempts": 1
    },
    {
        "name": "Correction results in abstention",
        "responses": [
            "An unsupported answer.",
            INSUFFICIENT_INFORMATION
        ],
        "expected_status": "insufficient_information",
        "expected_attempts": 2
    }
]


# -----------------------------------
# RUN TESTS
# -----------------------------------

passed = 0

for test in test_cases:

    print("\n" + "=" * 50)

    print("TEST:", test["name"])

    mock_generator = create_mock_generator(
        test["responses"]
    )

    result = generate_validated_answer(
        mock_generator,
        retrieved_chunks,
        max_retries=1
    )

    assert result["status"] == test["expected_status"]

    assert result["attempts"] == test["expected_attempts"]

    if result["status"] == "citation_failure":

        assert result["answer"] == CITATION_FAILURE_MESSAGE

    if result["status"] == "insufficient_information":

        assert result["answer"] == INSUFFICIENT_INFORMATION

    print("\nFinal status:", result["status"])

    print("Attempts:", result["attempts"])

    print("Final answer:", result["answer"])

    print("TEST PASSED")

    passed += 1


print("\n" + "=" * 50)

print(f"TOTAL TESTS PASSED: {passed}/{len(test_cases)}")
