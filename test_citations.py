
import unittest

from unittest.mock import Mock

from app.citations import (
    normalize_citations,
    extract_citations,
    extract_answer_sections,
    validate_citation_coverage,
    validate_citations,
    generate_validated_answer,
    INSUFFICIENT_INFORMATION,
    CITATION_FAILURE_MESSAGE
)


class TestCitations(unittest.TestCase):

    def setUp(self):

        self.retrieved_chunks = [
            {"page": 3, "chunk_id": 13},
            {"page": 3, "chunk_id": 14},
            {"page": 3, "chunk_id": 15}
        ]

    def validate(self, answer):

        return validate_citations(
            answer,
            self.retrieved_chunks
        )

    # ===================================
    # ORIGINAL CITATION TESTS
    # ===================================

    def test_valid_citation(self):

        result = self.validate(
            "Uses labels. [Page 3, Chunk 13]"
        )

        self.assertTrue(result["is_valid"])

    def test_invalid_chunk_id(self):

        result = self.validate(
            "Uses labels. [Page 3, Chunk 99]"
        )

        self.assertFalse(result["is_valid"])

    def test_incorrect_page_number(self):

        result = self.validate(
            "Uses labels. [Page 2, Chunk 13]"
        )

        self.assertFalse(result["is_valid"])

    def test_mixed_citations(self):

        result = self.validate(
            "Uses labels. [Page 3, Chunk 13] "
            "Finds patterns. [Page 8, Chunk 99]"
        )

        self.assertFalse(result["is_valid"])

    def test_missing_citations(self):

        result = self.validate("Uses labels.")

        self.assertFalse(result["is_valid"])

    def test_unicode_whitespace(self):

        result = self.validate(
            "Uses labels. "
            "[Page\u202f3, Chunk\u202f13]"
        )

        self.assertTrue(result["is_valid"])

    def test_multiple_valid_citations(self):

        result = self.validate(
            "Uses labels. [Page 3, Chunk 13] "
            "Finds patterns. [Page 3, Chunk 14]"
        )

        self.assertTrue(result["is_valid"])

    # ===================================
    # PARAGRAPH COVERAGE
    # ===================================

    def test_all_paragraphs_cited(self):

        result = self.validate(
            "Uses labels. [Page 3, Chunk 13]\n\n"
            "Finds patterns. [Page 3, Chunk 14]"
        )

        self.assertTrue(result["is_valid"])
        self.assertEqual(result["coverage"], 1.0)

    def test_uncited_paragraph(self):

        result = self.validate(
            "Uses labels. [Page 3, Chunk 13]\n\n"
            "Finds patterns."
        )

        self.assertFalse(result["is_valid"])
        self.assertEqual(result["coverage"], 0.5)

    def test_multiline_paragraph(self):

        result = self.validate(
            "Supervised learning uses\n"
            "labeled data. [Page 3, Chunk 13]"
        )

        self.assertTrue(result["is_valid"])
        self.assertEqual(result["total_sections"], 1)

    # ===================================
    # BULLET POINT COVERAGE
    # ===================================

    def test_all_bullets_cited(self):

        result = self.validate(
            "- Uses labels. [Page 3, Chunk 13]\n"
            "- Finds patterns. [Page 3, Chunk 14]"
        )

        self.assertTrue(result["is_valid"])

    def test_uncited_bullet(self):

        result = self.validate(
            "- Uses labels. [Page 3, Chunk 13]\n"
            "- Finds patterns."
        )

        self.assertFalse(result["is_valid"])
        self.assertEqual(result["coverage"], 0.5)

    def test_numbered_list(self):

        result = self.validate(
            "1. Uses labels. [Page 3, Chunk 13]\n"
            "2. Finds patterns. [Page 3, Chunk 14]"
        )

        self.assertTrue(result["is_valid"])

    def test_multiline_bullet(self):

        result = self.validate(
            "- Supervised learning uses\n"
            "  labeled data. [Page 3, Chunk 13]"
        )

        self.assertTrue(result["is_valid"])
        self.assertEqual(result["total_sections"], 1)

    # ===================================
    # MARKDOWN HEADINGS
    # ===================================

    def test_heading_ignored(self):

        result = self.validate(
            "## Supervised Learning\n\n"
            "Uses labels. [Page 3, Chunk 13]"
        )

        self.assertTrue(result["is_valid"])
        self.assertEqual(result["total_sections"], 1)

    def test_bold_label_ignored(self):

        result = self.validate(
            "**Definition:**\n\n"
            "Uses labels. [Page 3, Chunk 13]"
        )

        self.assertTrue(result["is_valid"])

    def test_horizontal_separator_ignored(self):

        result = self.validate(
            "Uses labels. [Page 3, Chunk 13]\n\n"
            "---\n\n"
            "Finds patterns. [Page 3, Chunk 14]"
        )

        self.assertTrue(result["is_valid"])
        self.assertEqual(result["total_sections"], 2)

    # ===================================
    # MARKDOWN TABLES
    # ===================================

    def test_valid_table(self):

        result = self.validate(
            "| Method | Description |\n"
            "|---|---|\n"
            "| Supervised | Uses labels. "
            "[Page 3, Chunk 13] |\n"
            "| Unsupervised | Finds patterns. "
            "[Page 3, Chunk 14] |"
        )

        self.assertTrue(result["is_valid"])
        self.assertEqual(result["total_sections"], 2)

    def test_uncited_table_row(self):

        result = self.validate(
            "| Method | Description |\n"
            "|---|---|\n"
            "| Supervised | Uses labels. "
            "[Page 3, Chunk 13] |\n"
            "| Unsupervised | Finds patterns. |"
        )

        self.assertFalse(result["is_valid"])
        self.assertEqual(result["coverage"], 0.5)

    # ===================================
    # EDGE CASES
    # ===================================

    def test_empty_answer(self):

        result = self.validate("")

        self.assertFalse(result["is_valid"])
        self.assertEqual(result["coverage"], 0.0)

    def test_only_heading(self):

        result = self.validate("## Machine Learning")

        self.assertFalse(result["is_valid"])

    def test_empty_retrieved_chunks(self):

        result = validate_citations(
            "Uses labels. [Page 3, Chunk 13]",
            []
        )

        self.assertFalse(result["is_valid"])

    def test_extract_citations(self):

        citations = extract_citations(
            "[Page 3, Chunk 13] "
            "[Page 3, Chunk 14]"
        )

        self.assertEqual(
            citations,
            [(3, 13), (3, 14)]
        )

    def test_extract_sections(self):

        sections = extract_answer_sections(
            "## Definition\n\n"
            "First paragraph.\n\n"
            "- First bullet\n"
            "- Second bullet"
        )

        self.assertEqual(len(sections), 3)

    def test_coverage_calculation(self):

        result = validate_citation_coverage(
            "First paragraph. [Page 3, Chunk 13]\n\n"
            "Second paragraph."
        )

        self.assertEqual(result["coverage"], 0.5)
        self.assertFalse(result["is_complete"])

    # ===================================
    # ANSWER REGENERATION
    # ===================================

    def test_first_attempt_success(self):

        generator = Mock(
            return_value=(
                "Uses labels. [Page 3, Chunk 13]"
            )
        )

        result = generate_validated_answer(
            generator,
            self.retrieved_chunks
        )

        self.assertEqual(result["status"], "valid")
        self.assertEqual(result["attempts"], 1)

        generator.assert_called_once_with("")

    def test_successful_correction(self):

        generator = Mock(
            side_effect=[
                "Uses labels.",
                "Uses labels. [Page 3, Chunk 13]"
            ]
        )

        result = generate_validated_answer(
            generator,
            self.retrieved_chunks
        )

        self.assertEqual(result["status"], "valid")
        self.assertEqual(result["attempts"], 2)
        self.assertEqual(generator.call_count, 2)

        correction = generator.call_args_list[1][0][0]

        self.assertIn(
            "failed citation validation",
            correction
        )

    def test_coverage_correction(self):

        generator = Mock(
            side_effect=[
                "Uses labels. [Page 3, Chunk 13]\n\n"
                "Finds patterns.",

                "Uses labels. [Page 3, Chunk 13]\n\n"
                "Finds patterns. [Page 3, Chunk 14]"
            ]
        )

        result = generate_validated_answer(
            generator,
            self.retrieved_chunks
        )

        self.assertEqual(result["status"], "valid")
        self.assertEqual(result["attempts"], 2)

        self.assertEqual(
            result["validation"]["coverage"],
            1.0
        )

    def test_correction_failure(self):

        generator = Mock(
            return_value="Unsupported answer."
        )

        result = generate_validated_answer(
            generator,
            self.retrieved_chunks
        )

        self.assertEqual(
            result["status"],
            "citation_failure"
        )

        self.assertEqual(
            result["answer"],
            CITATION_FAILURE_MESSAGE
        )

        self.assertEqual(result["attempts"], 2)

    def test_insufficient_information(self):

        generator = Mock(
            return_value=INSUFFICIENT_INFORMATION
        )

        result = generate_validated_answer(
            generator,
            self.retrieved_chunks
        )

        self.assertEqual(
            result["status"],
            "insufficient_information"
        )

        self.assertEqual(result["attempts"], 1)
        self.assertIsNone(result["validation"])

    def test_no_retries(self):

        generator = Mock(
            return_value="Missing citation."
        )

        result = generate_validated_answer(
            generator,
            self.retrieved_chunks,
            max_retries=0
        )

        self.assertEqual(
            result["status"],
            "citation_failure"
        )

        self.assertEqual(result["attempts"], 1)

    def test_invalid_retry_count(self):

        generator = Mock()

        with self.assertRaises(ValueError):

            generate_validated_answer(
                generator,
                self.retrieved_chunks,
                max_retries=-1
            )

    # ===================================
    # NEW REGRESSION TESTS
    # ===================================

    def test_pipe_citation(self):

        result = self.validate(
            "Uses labels. [Page 3 | Chunk 13]"
        )

        self.assertTrue(result["is_valid"])

    def test_normalize_pipe_citation(self):

        answer = normalize_citations(
            "Uses labels. [Page 3 | Chunk 13]"
        )

        self.assertEqual(
            answer,
            "Uses labels. [Page 3, Chunk 13]"
        )

    def test_mixed_citation_formats(self):

        result = self.validate(
            "Uses labels. [Page 3 | Chunk 13]\n\n"
            "Finds patterns. [Page 3, Chunk 14]"
        )

        self.assertTrue(result["is_valid"])
        self.assertEqual(result["coverage"], 1.0)

    def test_invalid_pipe_citation(self):

        result = self.validate(
            "Uses labels. [Page 3 | Chunk 99]"
        )

        self.assertFalse(result["is_valid"])

    def test_bold_heading_without_colon(self):

        result = self.validate(
            "**Key takeaways**\n\n"
            "- Uses labels. [Page 3, Chunk 13]"
        )

        self.assertTrue(result["is_valid"])
        self.assertEqual(result["total_sections"], 1)

    def test_bold_summary_heading(self):

        result = self.validate(
            "**Putting it together**\n\n"
            "Uses labels. [Page 3, Chunk 13]"
        )

        self.assertTrue(result["is_valid"])

    def test_standalone_citation(self):

        result = self.validate(
            "Uses labels.\n\n"
            "[Page 3, Chunk 13]"
        )

        self.assertTrue(result["is_valid"])
        self.assertEqual(result["total_sections"], 1)

    def test_standalone_pipe_citation(self):

        result = self.validate(
            "- Uses labels.\n\n"
            "[Page 3 | Chunk 13]"
        )

        self.assertTrue(result["is_valid"])

    def test_only_citation(self):

        result = self.validate(
            "[Page 3, Chunk 13]"
        )

        self.assertFalse(result["is_valid"])

    def test_nested_cited_bullets(self):

        result = self.validate(
            "- Uses labels. [Page 3, Chunk 13]\n"
            "  - Finds patterns. [Page 3, Chunk 14]"
        )

        self.assertTrue(result["is_valid"])

    def test_nested_uncited_bullet(self):

        result = self.validate(
            "- Uses labels. [Page 3, Chunk 13]\n"
            "  - Finds patterns."
        )

        self.assertFalse(result["is_valid"])

    def test_normalized_generated_answer(self):

        generator = Mock(
            return_value=(
                "Uses labels. [Page 3 | Chunk 13]"
            )
        )

        result = generate_validated_answer(
            generator,
            self.retrieved_chunks
        )

        self.assertEqual(result["status"], "valid")

        self.assertEqual(
            result["answer"],
            "Uses labels. [Page 3, Chunk 13]"
        )

        self.assertEqual(result["attempts"], 1)

    def test_partial_information_answer(self):

        result = self.validate(
            "The index supports equality searches. "
            "The retrieved content does not specify "
            "its exact time complexity. "
            "[Page 3, Chunk 13]"
        )

        self.assertTrue(result["is_valid"])

    def test_bold_factual_sentence_not_ignored(self):

        result = self.validate(
            "**This is an unsupported statement.**\n\n"
            "Uses labels. [Page 3, Chunk 13]"
        )

        self.assertFalse(result["is_valid"])

    def test_correction_uses_simple_format(self):

        generator = Mock(
            side_effect=[
                "Uses labels.",
                "Uses labels. [Page 3, Chunk 13]"
            ]
        )

        generate_validated_answer(
            generator,
            self.retrieved_chunks
        )

        correction = generator.call_args_list[1][0][0]

        self.assertIn(
            "Avoid tables and nested lists",
            correction
        )


if __name__ == "__main__":

    unittest.main()
