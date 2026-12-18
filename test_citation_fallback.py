import unittest
from unittest.mock import Mock

from app.citations import (
    validate_citations,
    build_partial_answer,
    generate_validated_answer,
    is_generic_introduction,
    is_missing_information_statement,
    PARTIAL_ANSWER_WARNING,
    CITATION_FAILURE_MESSAGE
)


class TestCitationFallback(unittest.TestCase):

    def setUp(self):
        self.chunks = [
            {"page": 5, "chunk_id": 6},
            {"page": 6, "chunk_id": 7},
            {"page": 8, "chunk_id": 9}
        ]

    def test_generic_introduction(self):
        text = (
            "Transactions, concurrency control, and "
            "write-ahead logging each contribute to "
            "database reliability in the following ways:"
        )

        self.assertTrue(
            is_generic_introduction(text)
        )

    def test_introduction_with_cited_answer(self):
        answer = (
            "Here is a brief explanation:\n\n"
            "Transactions provide atomicity. "
            "[Page 5, Chunk 6]"
        )

        result = validate_citations(
            answer, self.chunks
        )

        self.assertTrue(result["is_valid"])
        self.assertEqual(result["coverage"], 1.0)
        self.assertEqual(
            len(result["exempt_sections"]), 1
        )

    def test_missing_information_statement(self):
        text = (
            "The exact time complexity is not "
            "specified in the retrieved PDF content."
        )

        self.assertTrue(
            is_missing_information_statement(text)
        )

    def test_missing_information_with_formula(self):
        text = (
            "The exact complexity (O(log n)) is not "
            "specified in the retrieved PDF content."
        )

        self.assertFalse(
            is_missing_information_statement(text)
        )

    def test_partial_information_valid(self):
        answer = (
            "Transactions provide atomicity. "
            "[Page 5, Chunk 6]\n\n"
            "The retrieved PDF does not specify "
            "the implementation details."
        )

        result = validate_citations(
            answer, self.chunks
        )

        self.assertTrue(result["is_valid"])

    def test_exempt_sections_alone_rejected(self):
        answer = (
            "The retrieved PDF does not specify "
            "the implementation details."
        )

        result = validate_citations(
            answer, self.chunks
        )

        self.assertFalse(result["is_valid"])

    def test_factual_claim_not_exempt(self):
        answer = (
            "Transactions provide atomicity. "
            "[Page 5, Chunk 6]\n\n"
            "Transactions always prevent deadlocks."
        )

        result = validate_citations(
            answer, self.chunks
        )

        self.assertFalse(result["is_valid"])

    def test_partial_answer_retains_cited_content(self):
        answer = (
            "Transactions provide atomicity. "
            "[Page 5, Chunk 6]\n\n"
            "Uncited technical information."
        )

        result = build_partial_answer(
            answer, self.chunks
        )

        self.assertEqual(
            result,
            "Transactions provide atomicity. "
            "[Page 5, Chunk 6]"
        )

    def test_partial_answer_rejects_invalid_source(self):
        answer = (
            "Transactions provide atomicity. "
            "[Page 5, Chunk 6]\n\n"
            "Other information. [Page 99, Chunk 99]"
        )

        result = build_partial_answer(
            answer, self.chunks
        )

        self.assertIsNone(result)

    def test_partial_answer_rejects_uncited_content(self):
        result = build_partial_answer(
            "An answer without citations.",
            self.chunks
        )

        self.assertIsNone(result)

    def test_partial_answer_rejects_list_fragments(self):
        answer = (
            "- Atomicity. [Page 5, Chunk 6]\n"
            "- Uncited information."
        )

        result = build_partial_answer(
            answer, self.chunks
        )

        self.assertIsNone(result)

    def test_fallback_after_failed_correction(self):
        generator = Mock(side_effect=[
            (
                "Transactions provide atomicity. "
                "[Page 5, Chunk 6]\n\n"
                "Uncited information."
            ),
            "Another answer without citations."
        ])

        result = generate_validated_answer(
            generator,
            self.chunks,
            max_retries=1
        )

        self.assertEqual(
            result["status"], "partial_answer"
        )

        self.assertIn(
            PARTIAL_ANSWER_WARNING,
            result["answer"]
        )

        self.assertIn(
            "[Page 5, Chunk 6]",
            result["answer"]
        )

        self.assertNotIn(
            "Uncited information.",
            result["answer"]
        )

        self.assertEqual(result["attempts"], 2)

    def test_successful_correction_preferred(self):
        generator = Mock(side_effect=[
            (
                "Transactions provide atomicity. "
                "[Page 5, Chunk 6]\n\n"
                "Uncited information."
            ),
            (
                "Transactions provide atomicity. "
                "[Page 5, Chunk 6]"
            )
        ])

        result = generate_validated_answer(
            generator,
            self.chunks
        )

        self.assertEqual(result["status"], "valid")
        self.assertNotIn(
            PARTIAL_ANSWER_WARNING,
            result["answer"]
        )

    def test_failure_without_usable_content(self):
        generator = Mock(
            return_value="An answer without citations."
        )

        result = generate_validated_answer(
            generator,
            self.chunks
        )

        self.assertEqual(
            result["status"], "citation_failure"
        )

        self.assertEqual(
            result["answer"],
            CITATION_FAILURE_MESSAGE
        )


if __name__ == "__main__":
    unittest.main()
