import re


# ===================================
# CONFIGURATION
# ===================================

INSUFFICIENT_INFORMATION = (
    "I couldn't find sufficient information "
    "in the retrieved PDF content."
)

CITATION_FAILURE_MESSAGE = (
    "I couldn't generate an answer with "
    "verifiable source citations. "
    "Please try rephrasing your question."
)

PARTIAL_ANSWER_WARNING = (
    "**Note:** Some sections were omitted because "
    "their source citations could not be validated. "
    "This answer may be incomplete."
)

CITATION_PATTERN = (
    r"\[Page\s+(\d+)\s*[,|]\s*Chunk\s+(\d+)\s*\]"
)

LIST_PATTERN = r"^(?:[-*+]|\d+[.)])\s+"


# ===================================
# CITATION HELPERS
# ===================================

def normalize_citations(answer):
    return re.sub(
        CITATION_PATTERN,
        lambda match: (
            f"[Page {int(match.group(1))}, "
            f"Chunk {int(match.group(2))}]"
        ),
        answer
    )


def extract_citations(answer):
    matches = re.findall(CITATION_PATTERN, answer)

    return [
        (int(page), int(chunk_id))
        for page, chunk_id in matches
    ]


# ===================================
# MARKDOWN HELPERS
# ===================================

def is_table_separator(line):
    if "|" not in line:
        return False

    cells = line.strip("|").split("|")

    return all(
        re.fullmatch(r":?-{3,}:?", cell.strip())
        for cell in cells
    )


def is_heading(line):
    if re.match(r"^#{1,6}\s+", line):
        return True

    match = re.fullmatch(r"\*\*([^*]+)\*\*", line)

    if match:
        heading = match.group(1).strip()

        if (
            len(heading.split()) <= 20
            and not heading.endswith((".", "!", "?"))
            and not extract_citations(heading)
        ):
            return True

    return False


def is_citation_only(line):
    remaining_text = re.sub(
        CITATION_PATTERN, "", line
    )

    return (
        bool(extract_citations(line))
        and not remaining_text.strip(" \t\\")
    )


def is_list_introduction(line):
    if not line.endswith(":"):
        return False

    return bool(
        re.search(
            r"\b(?:following|include|includes|"
            r"such as|as follows|are)\b",
            line,
            flags=re.IGNORECASE
        )
    )


# ===================================
# NON-FACTUAL SECTION HELPERS
# ===================================

def is_generic_introduction(section):
    text = section.strip()

    if extract_citations(text):
        return False

    if len(text.split()) > 30:
        return False

    patterns = [
        r"here (?:is|are) (?:a |the )?"
        r"(?:brief |short )?"
        r"(?:overview|comparison|explanation|summary)"
        r"(?: of [^.!?;:]+)?:",

        r"(?:the )?(?:following|main|key) "
        r"(?:points|differences|aspects|topics)"
        r"(?: are| include)?:",

        r"[^.!?;:]+ each contribute to "
        r"[^.!?;:]+ in the following ways:"
    ]

    return any(
        re.fullmatch(pattern, text, flags=re.IGNORECASE)
        for pattern in patterns
    )


def is_missing_information_statement(section):
    text = section.strip()
    text = re.sub(LIST_PATTERN, "", text)
    text = text.replace("**", "").replace("`", "")

    if extract_citations(text):
        return False

    if len(text.split()) > 35:
        return False

    if any(
        character in text
        for character in ("(", ")", ";", "=", "\\")
    ):
        return False

    patterns = [
        r"the (?:retrieved )?"
        r"(?:pdf(?: content)?|document|source|content) "
        r"does not (?:specify|provide|mention|state|explain) "
        r"[^.!?;:]+\.?",

        r"the [^.!?;:]+ "
        r"(?:is|are) not "
        r"(?:specified|provided|mentioned|stated|available) "
        r"in the (?:retrieved )?"
        r"(?:pdf(?: content)?|document|source|content)\.?"
    ]

    return any(
        re.fullmatch(pattern, text, flags=re.IGNORECASE)
        for pattern in patterns
    )


def is_exempt_section(section):
    return (
        is_generic_introduction(section)
        or is_missing_information_statement(section)
    )


# ===================================
# EXTRACT ANSWER SECTIONS
# ===================================

def extract_answer_sections(answer):
    answer = normalize_citations(answer)

    sections = []
    paragraph = []

    def flush_paragraph():
        if paragraph:
            sections.append(" ".join(paragraph))
            paragraph.clear()

    lines = answer.splitlines()

    for index, raw_line in enumerate(lines):
        line = raw_line.strip()

        # Empty lines separate paragraphs.
        if not line:
            flush_paragraph()
            continue

        # Attach standalone citations.
        if is_citation_only(line):
            if paragraph:
                paragraph.append(line)
            elif sections:
                sections[-1] += " " + line
            else:
                sections.append(line)

            continue

        # Ignore organizational headings.
        if is_heading(line):
            flush_paragraph()
            continue

        # Ignore horizontal separators.
        if re.fullmatch(r"[-*_]{3,}", line):
            flush_paragraph()
            continue

        # Handle Markdown tables.
        if line.startswith("|") and line.endswith("|"):
            flush_paragraph()

            if is_table_separator(line):
                continue

            if index + 1 < len(lines):
                next_line = lines[index + 1].strip()

                if is_table_separator(next_line):
                    continue

            sections.append(line)
            continue

        # Handle bullets and numbered lists.
        if re.match(LIST_PATTERN, line):
            flush_paragraph()
            paragraph.append(line)
            continue

        paragraph.append(line)

    flush_paragraph()

    return sections


# ===================================
# VALIDATE CITATION COVERAGE
# ===================================

def validate_citation_coverage(answer):
    sections = extract_answer_sections(answer)

    cited_sections = []
    uncited_sections = []
    exempt_sections = []

    for section in sections:

        if is_citation_only(section):
            uncited_sections.append(section)
            continue

        if is_exempt_section(section):
            exempt_sections.append(section)
            continue

        if extract_citations(section):
            cited_sections.append(section)
        else:
            uncited_sections.append(section)

    total_sections = (
        len(cited_sections) + len(uncited_sections)
    )

    coverage = (
        len(cited_sections) / total_sections
        if total_sections
        else 0.0
    )

    return {
        "total_sections": total_sections,
        "cited_sections": cited_sections,
        "uncited_sections": uncited_sections,
        "exempt_sections": exempt_sections,
        "coverage": coverage,
        "is_complete": (
            bool(cited_sections)
            and not uncited_sections
        )
    }


# ===================================
# VALIDATE CITATION IDENTIFIERS
# ===================================

def validate_citations(answer, retrieved_chunks):
    answer = normalize_citations(answer)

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

    coverage_result = validate_citation_coverage(answer)

    return {
        "valid_citations": valid_citations,
        "invalid_citations": invalid_citations,
        "has_citations": bool(citations),
        "coverage": coverage_result["coverage"],
        "total_sections": coverage_result["total_sections"],
        "cited_sections": coverage_result["cited_sections"],
        "uncited_sections": coverage_result["uncited_sections"],
        "exempt_sections": coverage_result["exempt_sections"],
        "is_valid": (
            bool(citations)
            and not invalid_citations
            and coverage_result["is_complete"]
        )
    }


# ===================================
# INSUFFICIENT INFORMATION
# ===================================

def is_insufficient_information(answer):
    return answer.strip() == INSUFFICIENT_INFORMATION


# ===================================
# BUILD PARTIAL ANSWER
# ===================================

def build_partial_answer(answer, retrieved_chunks):
    validation = validate_citations(
        answer, retrieved_chunks
    )

    # Reject attempts with invalid source identifiers.
    if validation["invalid_citations"]:
        return None

    valid_sources = {
        (chunk["page"], chunk["chunk_id"])
        for chunk in retrieved_chunks
    }

    retained_sections = []

    for section in extract_answer_sections(answer):

        if is_citation_only(section):
            continue

        citations = extract_citations(section)

        if not citations:
            continue

        if not all(
            citation in valid_sources
            for citation in citations
        ):
            continue

        # Avoid isolated table rows and list fragments.
        if section.startswith("|"):
            continue

        if re.match(LIST_PATTERN, section):
            continue

        text_without_citations = re.sub(
            CITATION_PATTERN, "", section
        ).strip(" \t\\")

        if text_without_citations.endswith(":"):
            continue

        # Do not return a limitation statement alone.
        if is_missing_information_statement(
            text_without_citations
        ):
            continue

        retained_sections.append(section)

    if not retained_sections:
        return None

    partial_answer = "\n\n".join(retained_sections)

    partial_validation = validate_citations(
        partial_answer, retrieved_chunks
    )

    if not partial_validation["is_valid"]:
        return None

    return partial_answer


# ===================================
# BUILD CORRECTION INSTRUCTIONS
# ===================================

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
            "The answer contained no recognizable citations."
        )

    if validation["invalid_citations"]:
        problems.append(
            "Invalid source identifiers: "
            f"{validation['invalid_citations']}"
        )

    uncited_sections = validation.get(
        "uncited_sections", []
    )

    if uncited_sections:
        problems.append(
            f"{len(uncited_sections)} answer sections "
            "were missing citations."
        )

    problem_text = "\n".join(problems)

    return f"""
The previous answer failed citation validation.

Problems:
{problem_text}

Rewrite the answer using these requirements:

1. Answer directly and concisely.
2. Prefer short, self-contained paragraphs.
3. Avoid tables and nested lists during correction.
4. Cite every factual paragraph and bullet point.
5. Put citations at the end of the relevant section.
6. Remove unsupported claims.
7. Preserve conditions and limitations in the source.
8. If only part of the question is supported, answer
   that part and explicitly explain what information
   is missing.
9. Do not repeat the answer in a separate summary.
10. Do not add unnecessary introductions or headings.
11. Do not omit requested details without explaining
    that the retrieved content does not specify them.
12. Include each paragraph's citation before starting
    the next paragraph.

Allowed source identifiers:

{allowed_sources}

Example format:

A supported factual statement. [Page X, Chunk Y]

Replace X and Y with actual allowed identifiers.

Only if no meaningful part of the question can be
answered from the retrieved content, return exactly:

{INSUFFICIENT_INFORMATION}
"""


# ===================================
# GENERATE VALIDATED ANSWER
# ===================================

def generate_validated_answer(
    generate_answer,
    retrieved_chunks,
    max_retries=1
):
    if type(max_retries) is not int or max_retries < 0:
        raise ValueError(
            "max_retries must be a non-negative integer."
        )

    correction_instruction = ""
    total_attempts = max_retries + 1

    best_partial_answer = None
    best_partial_validation = None
    best_partial_score = 0

    for attempt in range(total_attempts):

        print(
            f"\n--- ANSWER ATTEMPT "
            f"{attempt + 1}/{total_attempts} ---"
        )

        answer = generate_answer(correction_instruction)
        answer = normalize_citations(answer)

        # Accept explicit insufficient information.
        if is_insufficient_information(answer):

            print("Model reported insufficient information.")

            if best_partial_answer is not None:
                return {
                    "answer": (
                        PARTIAL_ANSWER_WARNING
                        + "\n\n"
                        + best_partial_answer
                    ),
                    "status": "partial_answer",
                    "attempts": attempt + 1,
                    "validation": best_partial_validation
                }

            return {
                "answer": INSUFFICIENT_INFORMATION,
                "status": "insufficient_information",
                "attempts": attempt + 1,
                "validation": None
            }

        # Validate the generated answer.
        validation = validate_citations(
            answer, retrieved_chunks
        )

        print("\n--- CITATION VALIDATION DEBUG ---")

        print("Has citations:", validation["has_citations"])

        print(
            "Valid citations:",
            validation["valid_citations"]
        )

        print(
            "Invalid citations:",
            validation["invalid_citations"]
        )

        print(
            "Total answer sections:",
            validation["total_sections"]
        )

        print(
            "Exempt sections:",
            len(validation["exempt_sections"])
        )

        print(
            "Uncited sections:",
            len(validation["uncited_sections"])
        )

        print(
            "Citation coverage:",
            f"{validation['coverage']:.2%}"
        )

        for section in validation["exempt_sections"]:
            print("Exempt section:", section)

        for section in validation["uncited_sections"]:
            print("Missing citation:", section)

        print("Validation passed:", validation["is_valid"])

        # Return a fully valid answer.
        if validation["is_valid"]:
            return {
                "answer": answer,
                "status": "valid",
                "attempts": attempt + 1,
                "validation": validation
            }

        # Preserve a possible partial answer.
        partial_answer = build_partial_answer(
            answer, retrieved_chunks
        )

        if partial_answer is not None:

            partial_validation = validate_citations(
                partial_answer, retrieved_chunks
            )

            partial_score = len(
                partial_validation["cited_sections"]
            )

            if partial_score > best_partial_score:
                best_partial_answer = partial_answer
                best_partial_validation = partial_validation
                best_partial_score = partial_score

                print("Usable partial answer preserved.")

        # Prepare the correction attempt.
        if attempt < max_retries:

            print(
                "Citation validation failed. "
                "Preparing correction attempt."
            )

            correction_instruction = (
                build_correction_instruction(
                    validation, retrieved_chunks
                )
            )

    # Return a partial answer if available.
    if best_partial_answer is not None:

        print("\n--- PARTIAL ANSWER FALLBACK ---")

        print(
            "Retained cited sections:",
            best_partial_score
        )

        return {
            "answer": (
                PARTIAL_ANSWER_WARNING
                + "\n\n"
                + best_partial_answer
            ),
            "status": "partial_answer",
            "attempts": total_attempts,
            "validation": best_partial_validation
        }

    # No usable answer remains.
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
