

import re


# -----------------------------------
# CONFIGURATION
# -----------------------------------

INSUFFICIENT_INFORMATION = (
    "I couldn't find sufficient information "
    "in the retrieved PDF content."
)

CITATION_FAILURE_MESSAGE = (
    "I couldn't generate an answer with "
    "verifiable source citations. "
    "Please try rephrasing your question."
)


# -----------------------------------
# EXTRACT CITATIONS
# -----------------------------------

def extract_citations(answer):

    pattern = r"\[Page\s+(\d+),\s*Chunk\s+(\d+)\]"

    matches = re.findall(pattern, answer)

    citations = []

    for page, chunk_id in matches:

        citations.append(
            (int(page), int(chunk_id))
        )

    return citations


# -----------------------------------
# VALIDATE CITATIONS
# -----------------------------------

def validate_citations(answer, retrieved_chunks):

    citations = extract_citations(answer)

    valid_sources = {
        (chunk["page"], chunk["chunk_id"])
        for chunk in retrieved_chunks
    }

    valid_citations = []
    invalid_citations = []

    for citation in citations:

        if citation in valid_sources:

            valid_citations.append(citation)

        else:

            invalid_citations.append(citation)

    return {
        "valid_citations": valid_citations,
        "invalid_citations": invalid_citations,
        "has_citations": bool(citations),
        "is_valid": bool(citations) and not invalid_citations
    }


# -----------------------------------
# CHECK INSUFFICIENT INFORMATION
# -----------------------------------

def is_insufficient_information(answer):

    return (
        answer.strip() == INSUFFICIENT_INFORMATION
    )


# -----------------------------------
# BUILD CORRECTION INSTRUCTIONS
# -----------------------------------

def build_correction_instruction(
    validation,
    retrieved_chunks
):

    allowed_sources = "\n".join(
        f"[Page {chunk['page']}, "
        f"Chunk {chunk['chunk_id']}]"
        for chunk in retrieved_chunks
    )

    problems = []

    if not validation["has_citations"]:

        problems.append(
            "The previous answer contained no "
            "recognizable source citations."
        )

    if validation["invalid_citations"]:

        problems.append(
            "The previous answer contained invalid "
            f"citations: {validation['invalid_citations']}"
        )

    problem_text = "\n".join(problems)

    return f"""
The previous answer failed citation validation.

Detected problems:

{problem_text}

Generate a new answer from the retrieved PDF content.

Do not simply attach citations to unsupported claims.

Every factual paragraph, bullet point, or table row
must have a directly supporting citation.

The only allowed source identifiers are:

{allowed_sources}

Use the exact citation format:

[Page X, Chunk Y]

If the retrieved content cannot support an answer,
return exactly:

{INSUFFICIENT_INFORMATION}
"""


# -----------------------------------
# GENERATE ANSWER WITH VALIDATION
# -----------------------------------

def generate_validated_answer(
    generate_answer,
    retrieved_chunks,
    max_retries=1
):

    if max_retries < 0:

        raise ValueError(
            "max_retries cannot be negative."
        )

    correction_instruction = ""

    total_attempts = max_retries + 1

    for attempt in range(total_attempts):

        print(
            f"\n--- ANSWER ATTEMPT "
            f"{attempt + 1}/{total_attempts} ---"
        )

        # Generate or regenerate the answer

        answer = generate_answer(
            correction_instruction
        )

        # Accept explicit insufficient-information response

        if is_insufficient_information(answer):

            print(
                "Model reported insufficient information."
            )

            return {
                "answer": INSUFFICIENT_INFORMATION,
                "status": "insufficient_information",
                "attempts": attempt + 1,
                "validation": None
            }

        # Validate source identifiers

        validation = validate_citations(
            answer,
            retrieved_chunks
        )

        print("\n--- CITATION VALIDATION DEBUG ---")

        print(
            "Has citations:",
            validation["has_citations"]
        )

        print(
            "Valid citations:",
            validation["valid_citations"]
        )

        print(
            "Invalid citations:",
            validation["invalid_citations"]
        )

        print(
            "Validation passed:",
            validation["is_valid"]
        )

        # Return answer if validation passes

        if validation["is_valid"]:

            return {
                "answer": answer,
                "status": "valid",
                "attempts": attempt + 1,
                "validation": validation
            }

        # Prepare correction if retries remain

        if attempt < max_retries:

            print(
                "Citation validation failed. "
                "Preparing correction attempt."
            )

            correction_instruction = (
                build_correction_instruction(
                    validation,
                    retrieved_chunks
                )
            )

    # All attempts failed

    print(
        "Citation validation failed "
        "after all attempts."
    )

    return {
        "answer": CITATION_FAILURE_MESSAGE,
        "status": "citation_failure",
        "attempts": total_attempts,
        "validation": validation
    }
