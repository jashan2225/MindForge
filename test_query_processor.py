import unittest
from unittest.mock import patch, Mock

from app.query_processor import (
    validate_query_result,
    fallback_result,
    process_query
)


class TestQueryProcessor(unittest.TestCase):

    def setUp(self):

        self.question = "Compare KNN and SVM."

        self.valid_result = {
            "requires_history": False,
            "requires_decomposition": True,
            "rewritten_query": self.question,
            "search_queries": [
                "Explain KNN.",
                "Explain SVM."
            ]
        }

    # -----------------------------------
    # 1. VALID DECOMPOSITION
    # -----------------------------------

    def test_valid_decomposition(self):

        result = validate_query_result(
            self.valid_result,
            self.question
        )

        self.assertEqual(result["status"], "success")

        self.assertTrue(
            result["requires_decomposition"]
        )

        self.assertEqual(
            len(result["search_queries"]), 2
        )

    # -----------------------------------
    # 2. PRESERVE ORIGINAL QUESTION
    # -----------------------------------

    def test_preserve_original_question(self):

        data = {
            "requires_history": False,
            "requires_decomposition": False,
            "rewritten_query": "Explain neural networks.",
            "search_queries": ["Explain neural networks."]
        }

        result = validate_query_result(
            data,
            self.question
        )

        self.assertEqual(
            result["rewritten_query"],
            self.question
        )

        self.assertEqual(
            result["search_queries"],
            [self.question]
        )

    # -----------------------------------
    # 3. CONTEXT-DEPENDENT REWRITING
    # -----------------------------------

    def test_context_dependent_rewriting(self):

        data = {
            "requires_history": True,
            "requires_decomposition": False,
            "rewritten_query": "How does KNN work?",
            "search_queries": ["How does KNN work?"]
        }

        result = validate_query_result(
            data,
            "How does it work?"
        )

        self.assertEqual(
            result["rewritten_query"],
            "How does KNN work?"
        )

        self.assertTrue(result["requires_history"])

    # -----------------------------------
    # 4. DUPLICATE QUERIES
    # -----------------------------------

    def test_duplicate_queries(self):

        data = {
            **self.valid_result,
            "search_queries": [
                "Explain KNN.",
                "explain knn.",
                "Explain SVM."
            ]
        }

        result = validate_query_result(
            data,
            self.question
        )

        self.assertEqual(
            len(result["search_queries"]), 2
        )

    # -----------------------------------
    # 5. EMPTY AND INVALID QUERIES
    # -----------------------------------

    def test_invalid_search_queries(self):

        data = {
            **self.valid_result,
            "search_queries": [
                "",
                None,
                123,
                "Explain KNN.",
                "Explain SVM."
            ]
        }

        result = validate_query_result(
            data,
            self.question
        )

        self.assertEqual(
            result["search_queries"],
            ["Explain KNN.", "Explain SVM."]
        )

    # -----------------------------------
    # 6. MAXIMUM SUBQUERY LIMIT
    # -----------------------------------

    def test_max_subqueries(self):

        data = {
            **self.valid_result,
            "search_queries": [
                "Query one",
                "Query two",
                "Query three",
                "Query four"
            ]
        }

        result = validate_query_result(
            data,
            self.question,
            max_subqueries=3
        )

        self.assertEqual(
            len(result["search_queries"]), 3
        )

    # -----------------------------------
    # 7. DECOMPOSITION DISABLED
    # -----------------------------------

    def test_decomposition_disabled(self):

        result = validate_query_result(
            self.valid_result,
            self.question,
            allow_decomposition=False
        )

        self.assertFalse(
            result["requires_decomposition"]
        )

        self.assertEqual(
            result["search_queries"],
            [self.question]
        )

    # -----------------------------------
    # 8. INSUFFICIENT SUBQUERIES
    # -----------------------------------

    def test_insufficient_subqueries(self):

        data = {
            **self.valid_result,
            "search_queries": ["Explain KNN."]
        }

        result = validate_query_result(
            data,
            self.question
        )

        self.assertFalse(
            result["requires_decomposition"]
        )

        self.assertEqual(
            result["search_queries"],
            [self.question]
        )

    # -----------------------------------
    # 9. INVALID OUTPUT STRUCTURE
    # -----------------------------------

    def test_invalid_structure(self):

        with self.assertRaises(ValueError):

            validate_query_result(
                ["invalid"],
                self.question
            )

    # -----------------------------------
    # 10. INVALID BOOLEAN VALUE
    # -----------------------------------

    def test_invalid_boolean(self):

        data = {
            **self.valid_result,
            "requires_history": "false"
        }

        with self.assertRaises(ValueError):

            validate_query_result(
                data,
                self.question
            )

    # -----------------------------------
    # 11. EMPTY REWRITTEN QUESTION
    # -----------------------------------

    def test_empty_rewritten_query(self):

        data = {
            **self.valid_result,
            "rewritten_query": ""
        }

        with self.assertRaises(ValueError):

            validate_query_result(
                data,
                self.question
            )

    # -----------------------------------
    # 12. INVALID SEARCH QUERY TYPE
    # -----------------------------------

    def test_invalid_search_query_type(self):

        data = {
            **self.valid_result,
            "search_queries": "Explain KNN."
        }

        with self.assertRaises(ValueError):

            validate_query_result(
                data,
                self.question
            )

    # -----------------------------------
    # 13. FALLBACK RESULT
    # -----------------------------------

    def test_fallback_result(self):

        result = fallback_result(self.question)

        self.assertEqual(
            result["status"], "fallback"
        )

        self.assertEqual(
            result["rewritten_query"],
            self.question
        )

        self.assertEqual(
            result["search_queries"],
            [self.question]
        )

    # -----------------------------------
    # 14. EMPTY INPUT QUESTION
    # -----------------------------------

    def test_empty_question(self):

        with self.assertRaises(ValueError):

            process_query(
                question="",
                chat_history=[],
                api_key="test-key"
            )

    # -----------------------------------
    # 15. INVALID SUBQUERY LIMIT
    # -----------------------------------

    def test_invalid_subquery_limit(self):

        with self.assertRaises(ValueError):

            process_query(
                question=self.question,
                chat_history=[],
                api_key="test-key",
                max_subqueries=0
            )

    # -----------------------------------
    # 16. API CALL SKIPPING
    # -----------------------------------

    @patch("app.query_processor.Groq")
    def test_skip_api_call(self, mock_groq):

        result = process_query(
            question=self.question,
            chat_history=[],
            api_key="test-key",
            allow_decomposition=False
        )

        self.assertEqual(
            result["status"], "skipped"
        )

        self.assertEqual(
            result["search_queries"],
            [self.question]
        )

        mock_groq.assert_not_called()

    # -----------------------------------
    # 17. MALFORMED JSON FALLBACK
    # -----------------------------------

    @patch("app.query_processor.Groq")
    def test_malformed_json_fallback(self, mock_groq):

        client = mock_groq.return_value

        response = (
            client.chat.completions.create.return_value
        )

        response.choices = [Mock()]

        response.choices[0].message.content = (
            "This is not valid JSON."
        )

        result = process_query(
            question=self.question,
            chat_history=[],
            api_key="test-key"
        )

        self.assertEqual(
            result["status"], "fallback"
        )

        self.assertEqual(
            result["search_queries"],
            [self.question]
        )


# -----------------------------------
# MAIN EXECUTION
# -----------------------------------
    # -----------------------------------
    # 18. UNRESOLVED REFERENCE
    # -----------------------------------


    def test_unresolved_reference(self):

        data = {
            "requires_history": True,
            "requires_decomposition": False,
            "needs_clarification": True,
            "rewritten_query": "How does it work?",
            "search_queries": []
        }

        result = validate_query_result(
            data,
            "How does it work?"
        )

        self.assertEqual(
            result["status"],
            "needs_clarification"
        )

        self.assertEqual(
            result["search_queries"],
            []
        )

        self.assertTrue(
            result["clarification_message"]
        )

    # -----------------------------------
    # 19. EMPTY REWRITE WITH CLARIFICATION
    # -----------------------------------

    def test_clarification_with_empty_rewrite(self):

        data = {
            "requires_history": True,
            "requires_decomposition": False,
            "needs_clarification": True,
            "rewritten_query": "",
            "search_queries": []
        }

        result = validate_query_result(
            data,
            "How does it work?"
        )

        self.assertEqual(
            result["status"],
            "needs_clarification"
        )

        self.assertEqual(
            result["rewritten_query"],
            "How does it work?"
        )

    # -----------------------------------
    # 20. INCONSISTENT CLARIFICATION
    # -----------------------------------

    def test_inconsistent_clarification(self):

        data = {
            **self.valid_result,
            "requires_history": False,
            "needs_clarification": True
        }

        with self.assertRaises(ValueError):

            validate_query_result(
                data,
                self.question
            )

    # -----------------------------------
    # 21. INVALID CLARIFICATION TYPE
    # -----------------------------------

    def test_invalid_clarification_type(self):

        data = {
            **self.valid_result,
            "needs_clarification": "true"
        }

        with self.assertRaises(ValueError):

            validate_query_result(
                data,
                self.question
            )

    # -----------------------------------
    # 22. SINGLE QUERY OPTIMIZATION
    # -----------------------------------

    @patch("app.query_processor.Groq")
    def test_single_query_optimization(self, mock_groq):

        result = process_query(
            question=self.question,
            chat_history=[],
            api_key="test-key",
            max_subqueries=1,
            allow_decomposition=True
        )

        self.assertEqual(
            result["status"],
            "skipped"
        )

        self.assertEqual(
            result["search_queries"],
            [self.question]
        )

        mock_groq.assert_not_called()

    # -----------------------------------
    # 23. EMPTY API RESPONSE
    # -----------------------------------

    @patch("app.query_processor.Groq")
    def test_empty_api_response(self, mock_groq):

        client = mock_groq.return_value

        response = (
            client.chat.completions.create.return_value
        )

        response.choices = []
        response.usage = None

        result = process_query(
            question=self.question,
            chat_history=[],
            api_key="test-key"
        )

        self.assertEqual(
            result["status"],
            "fallback"
        )

        self.assertEqual(
            result["search_queries"],
            [self.question]
        )

    # -----------------------------------
    # 24. INVALID SUBQUERY LIMIT TYPES
    # -----------------------------------

    def test_invalid_subquery_limit_types(self):

        for limit in [0, -1, 1.5, "3", True]:

            with self.subTest(limit=limit):

                with self.assertRaises(ValueError):

                    process_query(
                        question=self.question,
                        chat_history=[],
                        api_key="test-key",
                        max_subqueries=limit
                    )


if __name__ == "__main__":

    unittest.main(verbosity=2)
