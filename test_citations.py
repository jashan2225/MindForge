
from app.citations import validate_citations


# Simulated retrieved chunks

retrieved_chunks = [
    {"page": 3, "chunk_id": 13},
    {"page": 3, "chunk_id": 14},
    {"page": 3, "chunk_id": 15}
]


# Different test cases

test_cases = {
    "Valid citations":
        "Supervised learning uses labels. [Page 3, Chunk 13]",

    "Invalid chunk ID":
        "Supervised learning uses labels. [Page 3, Chunk 99]",

    "Incorrect page number":
        "Supervised learning uses labels. [Page 2, Chunk 13]",

    "Mixed citations":
        "Supervised learning uses labels. [Page 3, Chunk 13] "
        "Unsupervised learning discovers patterns. [Page 8, Chunk 99]",

    "Missing citations":
        "Supervised learning uses labeled data.",

    "Unicode whitespace":
        "Supervised learning uses labels. [Page\u202f3, Chunk\u202f13]",

    "Multiple valid citations":
        "Supervised learning uses labels. [Page 3, Chunk 13] "
        "Unsupervised learning discovers patterns. [Page 3, Chunk 14]"
}


# Run tests

for test_name, answer in test_cases.items():

    result = validate_citations(
        answer,
        retrieved_chunks
    )

    print(f"\n--- {test_name} ---")

    print("Valid citations:", result["valid_citations"])
    print("Invalid citations:", result["invalid_citations"])
    print("Has citations:", result["has_citations"])
    print("Is valid:", result["is_valid"])
