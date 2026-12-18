
import unittest

from app.sparse_retrieval import (
    tokenize,
    build_sparse_index,
    retrieve_sparse_chunks
)


class TestSparseRetrieval(unittest.TestCase):

    def setUp(self):

        self.chunks = [
            {
                "chunk_id": 1,
                "page": 1,
                "text": "Linear regression predicts continuous numerical values."
            },
            {
                "chunk_id": 2,
                "page": 2,
                "text": "Logistic regression is used for binary classification."
            },
            {
                "chunk_id": 3,
                "page": 3,
                "text": "KNN classifies samples using nearest neighbors."
            },
            {
                "chunk_id": 4,
                "page": 4,
                "text": "SVM separates classes using an optimal hyperplane."
            },
            {
                "chunk_id": 5,
                "page": 5,
                "text": "Decision trees make predictions using decision rules."
            },
            {
                "chunk_id": 6,
                "page": 6,
                "text": "ERR_1042 indicates a database connection failure."
            }
        ]

        self.bm25_index = build_sparse_index(self.chunks)

    def test_tokenization(self):

        tokens = tokenize("Linear Regression!")

        self.assertEqual(
            tokens,
            ["linear", "regression"]
        )

    def test_case_insensitivity(self):

        self.assertEqual(
            tokenize("KNN"),
            tokenize("knn")
        )

    def test_technical_identifier(self):

        tokens = tokenize("Error: ERR_1042")

        self.assertIn("err_1042", tokens)

    def test_empty_tokenization(self):

        self.assertEqual(tokenize(""), [])

    def test_index_creation(self):

        self.assertEqual(
            self.bm25_index.corpus_size,
            len(self.chunks)
        )

    def test_keyword_retrieval(self):

        results = retrieve_sparse_chunks(
            question="Logistic regression",
            chunks=self.chunks,
            bm25_index=self.bm25_index,
            top_k=3
        )

        self.assertTrue(results)
        self.assertEqual(results[0]["page"], 2)

    def test_exact_identifier_retrieval(self):

        results = retrieve_sparse_chunks(
            question="ERR_1042",
            chunks=self.chunks,
            bm25_index=self.bm25_index
        )

        self.assertTrue(results)
        self.assertEqual(results[0]["page"], 6)

    def test_ranking_order(self):

        results = retrieve_sparse_chunks(
            question="Logistic regression",
            chunks=self.chunks,
            bm25_index=self.bm25_index
        )

        self.assertGreaterEqual(len(results), 2)

        scores = [
            result["bm25_score"]
            for result in results
        ]

        self.assertEqual(
            scores,
            sorted(scores, reverse=True)
        )

    def test_top_k_limit(self):

        results = retrieve_sparse_chunks(
            question="regression",
            chunks=self.chunks,
            bm25_index=self.bm25_index,
            top_k=1
        )

        self.assertEqual(len(results), 1)

    def test_unrelated_question(self):

        results = retrieve_sparse_chunks(
            question="capital France Paris",
            chunks=self.chunks,
            bm25_index=self.bm25_index
        )

        self.assertEqual(results, [])

    def test_empty_question(self):

        with self.assertRaises(ValueError):

            retrieve_sparse_chunks(
                question="",
                chunks=self.chunks,
                bm25_index=self.bm25_index
            )

    def test_empty_chunks(self):

        with self.assertRaises(ValueError):

            build_sparse_index([])

    def test_no_searchable_tokens(self):

        chunks = [
            {
                "chunk_id": 1,
                "page": 1,
                "text": "!!!"
            }
        ]

        with self.assertRaises(ValueError):

            build_sparse_index(chunks)

    def test_invalid_top_k(self):

        for invalid_value in [0, -1, 1.5, "3", True]:

            with self.subTest(top_k=invalid_value):

                with self.assertRaises(ValueError):

                    retrieve_sparse_chunks(
                        question="KNN",
                        chunks=self.chunks,
                        bm25_index=self.bm25_index,
                        top_k=invalid_value
                    )

    def test_index_mismatch(self):

        with self.assertRaises(ValueError):

            retrieve_sparse_chunks(
                question="KNN",
                chunks=self.chunks[:-1],
                bm25_index=self.bm25_index
            )

    def test_score_filtering(self):

        results = retrieve_sparse_chunks(
            question="KNN",
            chunks=self.chunks,
            bm25_index=self.bm25_index,
            min_score=1000.0
        )

        self.assertEqual(results, [])

    def test_result_structure(self):

        results = retrieve_sparse_chunks(
            question="KNN",
            chunks=self.chunks,
            bm25_index=self.bm25_index
        )

        self.assertTrue(results)

        required_keys = {
            "chunk_id",
            "page",
            "chunk",
            "bm25_score"
        }

        self.assertEqual(
            set(results[0].keys()),
            required_keys
        )

    def test_punctuation_only_question(self):

        results = retrieve_sparse_chunks(
            question="???",
            chunks=self.chunks,
            bm25_index=self.bm25_index
        )

        self.assertEqual(results, [])

    def test_stop_word_removal(self):

        self.assertEqual(
            tokenize("What is the capital of France?"),
            ["capital", "france"]
        )

    def test_stop_word_only_question(self):

        results = retrieve_sparse_chunks(
            question="What is the",
            chunks=self.chunks,
            bm25_index=self.bm25_index
        )

        self.assertEqual(results, [])

    def test_negation_preservation(self):

        tokens = tokenize("Do not use regression")

        self.assertIn("not", tokens)

    def test_duplicate_query_tokens(self):

        original = retrieve_sparse_chunks(
            question="KNN",
            chunks=self.chunks,
            bm25_index=self.bm25_index
        )

        repeated = retrieve_sparse_chunks(
            question="KNN KNN KNN",
            chunks=self.chunks,
            bm25_index=self.bm25_index
        )

        self.assertEqual(original, repeated)

    def test_single_chunk_corpus(self):

        chunks = [
            {
                "chunk_id": 1,
                "page": 1,
                "text": "Python programming"
            }
        ]

        index = build_sparse_index(chunks)

        results = retrieve_sparse_chunks(
            question="Python",
            chunks=chunks,
            bm25_index=index
        )

        self.assertEqual(len(results), 1)
        self.assertEqual(results[0]["chunk_id"], 1)

    def test_invalid_min_score(self):

        for value in [
            True,
            "invalid",
            float("nan"),
            float("inf"),
            None
        ]:

            with self.subTest(min_score=value):

                with self.assertRaises(ValueError):

                    retrieve_sparse_chunks(
                        question="KNN",
                        chunks=self.chunks,
                        bm25_index=self.bm25_index,
                        min_score=value
                    )


if __name__ == "__main__":
    unittest.main(verbosity=2)
