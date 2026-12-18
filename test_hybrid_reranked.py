
import unittest

from copy import deepcopy
from unittest.mock import patch

from app.hybrid_retrieval import (
    retrieve_hybrid_chunks_reranked
)


class TestHybridReranked(unittest.TestCase):

    def setUp(self):

        self.question = "Explain support vector machines."

        self.candidates = [
            {
                "chunk_id": 1,
                "page": 1,
                "chunk": "Linear regression predicts numerical values.",
                "score": 0.42,
                "bm25_score": 2.5,
                "dense_rank": 1,
                "sparse_rank": 1,
                "rrf_score": 0.0327
            },
            {
                "chunk_id": 2,
                "page": 4,
                "chunk": "SVM uses an optimal separating hyperplane.",
                "score": 0.38,
                "bm25_score": 4.2,
                "dense_rank": 2,
                "sparse_rank": 2,
                "rrf_score": 0.0322
            },
            {
                "chunk_id": 3,
                "page": 5,
                "chunk": "Decision trees use decision rules.",
                "score": None,
                "bm25_score": 1.8,
                "dense_rank": None,
                "sparse_rank": 3,
                "rrf_score": 0.0159
            },
            {
                "chunk_id": 4,
                "page": 4,
                "chunk": "Support vectors define the decision boundary.",
                "score": 0.35,
                "bm25_score": None,
                "dense_rank": 3,
                "sparse_rank": None,
                "rrf_score": 0.0159
            }
        ]

        self.reranked = [
            {
                **self.candidates[1],
                "rerank_score": 7.5
            },
            {
                **self.candidates[3],
                "rerank_score": 4.0
            },
            {
                **self.candidates[2],
                "rerank_score": -5.0
            },
            {
                **self.candidates[0],
                "rerank_score": -8.0
            }
        ]

    def retrieve(self, **kwargs):

        parameters = {
            "question": self.question,
            "chunks": [],
            "embeddings": None,
            "bm25_index": None,
            "top_k": 5,
            "fusion_fetch_k": 10,
            "rerank_threshold": -6.0
        }

        parameters.update(kwargs)

        return retrieve_hybrid_chunks_reranked(
            **parameters
        )

    # ==============================================
    # RETRIEVAL AND RERANKING TESTS
    # ==============================================

    @patch("app.hybrid_retrieval.rerank_chunks")
    @patch("app.hybrid_retrieval.retrieve_hybrid_chunks")
    def test_reranking_order(
        self,
        mock_hybrid,
        mock_reranker
    ):

        mock_hybrid.return_value = self.candidates
        mock_reranker.return_value = self.reranked

        results = self.retrieve()

        self.assertEqual(
            [result["chunk_id"] for result in results],
            [2, 4, 3]
        )

    @patch("app.hybrid_retrieval.rerank_chunks")
    @patch("app.hybrid_retrieval.retrieve_hybrid_chunks")
    def test_relevance_filtering(
        self,
        mock_hybrid,
        mock_reranker
    ):

        mock_hybrid.return_value = self.candidates
        mock_reranker.return_value = self.reranked

        results = self.retrieve(
            rerank_threshold=-4.0
        )

        self.assertEqual(
            [result["chunk_id"] for result in results],
            [2, 4]
        )

    @patch("app.hybrid_retrieval.rerank_chunks")
    @patch("app.hybrid_retrieval.retrieve_hybrid_chunks")
    def test_top_k_limit(
        self,
        mock_hybrid,
        mock_reranker
    ):

        mock_hybrid.return_value = self.candidates
        mock_reranker.return_value = self.reranked

        results = self.retrieve(top_k=1)

        self.assertEqual(len(results), 1)
        self.assertEqual(results[0]["chunk_id"], 2)

    @patch("app.hybrid_retrieval.rerank_chunks")
    @patch("app.hybrid_retrieval.retrieve_hybrid_chunks")
    def test_empty_candidates(
        self,
        mock_hybrid,
        mock_reranker
    ):

        mock_hybrid.return_value = []

        results = self.retrieve()

        self.assertEqual(results, [])

        mock_reranker.assert_not_called()

    @patch("app.hybrid_retrieval.rerank_chunks")
    @patch("app.hybrid_retrieval.retrieve_hybrid_chunks")
    def test_all_candidates_rejected(
        self,
        mock_hybrid,
        mock_reranker
    ):

        mock_hybrid.return_value = self.candidates
        mock_reranker.return_value = self.reranked

        results = self.retrieve(
            rerank_threshold=10.0
        )

        self.assertEqual(results, [])

    @patch("app.hybrid_retrieval.rerank_chunks")
    @patch("app.hybrid_retrieval.retrieve_hybrid_chunks")
    def test_threshold_boundary(
        self,
        mock_hybrid,
        mock_reranker
    ):

        mock_hybrid.return_value = self.candidates

        mock_reranker.return_value = [
            {
                **self.candidates[0],
                "rerank_score": -6.0
            }
        ]

        results = self.retrieve(
            rerank_threshold=-6.0
        )

        self.assertEqual(len(results), 1)

    @patch("app.hybrid_retrieval.rerank_chunks")
    @patch("app.hybrid_retrieval.retrieve_hybrid_chunks")
    def test_sparse_only_candidate(
        self,
        mock_hybrid,
        mock_reranker
    ):

        mock_hybrid.return_value = [
            self.candidates[2]
        ]

        mock_reranker.return_value = [
            {
                **self.candidates[2],
                "rerank_score": 3.0
            }
        ]

        results = self.retrieve()

        self.assertEqual(len(results), 1)

        self.assertIsNone(results[0]["score"])

        self.assertEqual(
            results[0]["bm25_score"],
            1.8
        )

    @patch("app.hybrid_retrieval.rerank_chunks")
    @patch("app.hybrid_retrieval.retrieve_hybrid_chunks")
    def test_dense_only_candidate(
        self,
        mock_hybrid,
        mock_reranker
    ):

        mock_hybrid.return_value = [
            self.candidates[3]
        ]

        mock_reranker.return_value = [
            {
                **self.candidates[3],
                "rerank_score": 4.0
            }
        ]

        results = self.retrieve()

        self.assertEqual(len(results), 1)

        self.assertIsNone(
            results[0]["bm25_score"]
        )

    @patch("app.hybrid_retrieval.rerank_chunks")
    @patch("app.hybrid_retrieval.retrieve_hybrid_chunks")
    def test_metadata_preservation(
        self,
        mock_hybrid,
        mock_reranker
    ):

        mock_hybrid.return_value = self.candidates
        mock_reranker.return_value = self.reranked

        results = self.retrieve()

        expected = {
            **self.candidates[1],
            "rerank_score": 7.5
        }

        self.assertEqual(results[0], expected)

    @patch("app.hybrid_retrieval.rerank_chunks")
    @patch("app.hybrid_retrieval.retrieve_hybrid_chunks")
    def test_parameter_forwarding(
        self,
        mock_hybrid,
        mock_reranker
    ):

        mock_hybrid.return_value = self.candidates
        mock_reranker.return_value = self.reranked

        self.retrieve(
            dense_fetch_k=8,
            sparse_fetch_k=9,
            dense_min_score=0.40,
            sparse_min_score=1.0,
            rrf_k=30,
            fusion_fetch_k=7
        )

        mock_hybrid.assert_called_once_with(
            question=self.question,
            chunks=[],
            embeddings=None,
            bm25_index=None,
            top_k=7,
            dense_fetch_k=8,
            sparse_fetch_k=9,
            dense_min_score=0.40,
            sparse_min_score=1.0,
            rrf_k=30
        )

        mock_reranker.assert_called_once_with(
            question=self.question,
            results=self.candidates,
            top_k=len(self.candidates)
        )

    @patch("app.hybrid_retrieval.rerank_chunks")
    @patch("app.hybrid_retrieval.retrieve_hybrid_chunks")
    def test_non_finite_scores(
        self,
        mock_hybrid,
        mock_reranker
    ):

        mock_hybrid.return_value = self.candidates

        mock_reranker.return_value = [
            {
                **self.candidates[0],
                "rerank_score": float("nan")
            },
            {
                **self.candidates[1],
                "rerank_score": float("inf")
            },
            {
                **self.candidates[2],
                "rerank_score": float("-inf")
            },
            {
                **self.candidates[3],
                "rerank_score": 4.0
            }
        ]

        results = self.retrieve()

        self.assertEqual(len(results), 1)

        self.assertEqual(
            results[0]["chunk_id"],
            4
        )

    @patch("app.hybrid_retrieval.rerank_chunks")
    @patch("app.hybrid_retrieval.retrieve_hybrid_chunks")
    def test_input_not_modified(
        self,
        mock_hybrid,
        mock_reranker
    ):

        original = deepcopy(self.candidates)
        original_reranked = deepcopy(self.reranked)

        mock_hybrid.return_value = self.candidates
        mock_reranker.return_value = self.reranked

        self.retrieve()

        self.assertEqual(
            self.candidates,
            original
        )

        self.assertEqual(
            self.reranked,
            original_reranked
        )

    # ==============================================
    # INPUT VALIDATION TESTS
    # ==============================================

    def test_empty_question(self):

        with self.assertRaises(ValueError):

            self.retrieve(question="   ")

    def test_invalid_question_type(self):

        with self.assertRaises(ValueError):

            self.retrieve(question=None)

    def test_invalid_top_k(self):

        invalid_values = [
            0, -1, 1.5, "5", True
        ]

        for value in invalid_values:

            with self.subTest(value=value):

                with self.assertRaises(ValueError):

                    self.retrieve(top_k=value)

    def test_invalid_fusion_fetch_k(self):

        invalid_values = [
            0, -1, 1.5, "10", True
        ]

        for value in invalid_values:

            with self.subTest(value=value):

                with self.assertRaises(ValueError):

                    self.retrieve(
                        fusion_fetch_k=value
                    )

    def test_fusion_fetch_smaller_than_top_k(self):

        with self.assertRaises(ValueError):

            self.retrieve(
                top_k=5,
                fusion_fetch_k=3
            )

    def test_invalid_rerank_threshold(self):

        invalid_values = [
            None,
            True,
            "-6.0",
            float("nan"),
            float("inf"),
            float("-inf")
        ]

        for value in invalid_values:

            with self.subTest(value=value):

                with self.assertRaises(ValueError):

                    self.retrieve(
                        rerank_threshold=value
                    )


if __name__ == "__main__":

    unittest.main(verbosity=2)
