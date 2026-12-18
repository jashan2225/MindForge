
import unittest
from unittest.mock import patch

import numpy as np

from app.hybrid_retrieval import retrieve_hybrid_chunks
from app.sparse_retrieval import build_sparse_index


class TestHybridRetrieval(unittest.TestCase):

    def setUp(self):

        self.chunks = [
            {
                "chunk_id": 1,
                "page": 1,
                "text": "Linear regression predicts numerical values."
            },
            {
                "chunk_id": 2,
                "page": 2,
                "text": "Logistic regression performs classification."
            },
            {
                "chunk_id": 3,
                "page": 3,
                "text": "KNN uses nearest neighbors."
            },
            {
                "chunk_id": 4,
                "page": 4,
                "text": "SVM uses an optimal hyperplane."
            }
        ]

        # Dummy embeddings for isolated unit testing.
        self.embeddings = np.eye(4)

        self.bm25_index = build_sparse_index(
            self.chunks
        )

        self.dense_results = [
            {
                "chunk_id": 1,
                "page": 1,
                "chunk": self.chunks[0]["text"],
                "score": 0.85
            },
            {
                "chunk_id": 2,
                "page": 2,
                "chunk": self.chunks[1]["text"],
                "score": 0.78
            }
        ]

        self.sparse_results = [
            {
                "chunk_id": 2,
                "page": 2,
                "chunk": self.chunks[1]["text"],
                "bm25_score": 5.2
            },
            {
                "chunk_id": 3,
                "page": 3,
                "chunk": self.chunks[2]["text"],
                "bm25_score": 3.4
            }
        ]

    def retrieve(self, **kwargs):

        parameters = {
            "question": "Explain regression",
            "chunks": self.chunks,
            "embeddings": self.embeddings,
            "bm25_index": self.bm25_index
        }

        parameters.update(kwargs)

        return retrieve_hybrid_chunks(
            **parameters
        )

    @patch(
        "app.hybrid_retrieval.retrieve_sparse_chunks"
    )
    @patch(
        "app.hybrid_retrieval.retrieve_page_chunks"
    )
    def test_combined_retrieval(
        self,
        mock_dense,
        mock_sparse
    ):

        mock_dense.return_value = self.dense_results
        mock_sparse.return_value = self.sparse_results

        results = self.retrieve()

        self.assertEqual(len(results), 3)

        self.assertEqual(
            results[0]["chunk_id"],
            2
        )

    @patch(
        "app.hybrid_retrieval.retrieve_sparse_chunks"
    )
    @patch(
        "app.hybrid_retrieval.retrieve_page_chunks"
    )
    def test_dense_only(
        self,
        mock_dense,
        mock_sparse
    ):

        mock_dense.return_value = self.dense_results
        mock_sparse.return_value = []

        results = self.retrieve()

        self.assertEqual(
            [r["chunk_id"] for r in results],
            [1, 2]
        )

        self.assertIsNone(
            results[0]["bm25_score"]
        )

    @patch(
        "app.hybrid_retrieval.retrieve_sparse_chunks"
    )
    @patch(
        "app.hybrid_retrieval.retrieve_page_chunks"
    )
    def test_sparse_only(
        self,
        mock_dense,
        mock_sparse
    ):

        mock_dense.return_value = []
        mock_sparse.return_value = self.sparse_results

        results = self.retrieve()

        self.assertEqual(
            [r["chunk_id"] for r in results],
            [2, 3]
        )

        self.assertIsNone(
            results[0]["score"]
        )

    @patch(
        "app.hybrid_retrieval.retrieve_sparse_chunks"
    )
    @patch(
        "app.hybrid_retrieval.retrieve_page_chunks"
    )
    def test_empty_results(
        self,
        mock_dense,
        mock_sparse
    ):

        mock_dense.return_value = []
        mock_sparse.return_value = []

        self.assertEqual(
            self.retrieve(),
            []
        )

    @patch(
        "app.hybrid_retrieval.retrieve_sparse_chunks"
    )
    @patch(
        "app.hybrid_retrieval.retrieve_page_chunks"
    )
    def test_top_k_limit(
        self,
        mock_dense,
        mock_sparse
    ):

        mock_dense.return_value = self.dense_results
        mock_sparse.return_value = self.sparse_results

        results = self.retrieve(top_k=1)

        self.assertEqual(len(results), 1)

        self.assertEqual(
            results[0]["chunk_id"],
            2
        )

    @patch(
        "app.hybrid_retrieval.retrieve_sparse_chunks"
    )
    @patch(
        "app.hybrid_retrieval.retrieve_page_chunks"
    )
    def test_parameter_forwarding(
        self,
        mock_dense,
        mock_sparse
    ):

        mock_dense.return_value = []
        mock_sparse.return_value = []

        self.retrieve(
            dense_fetch_k=7,
            sparse_fetch_k=8,
            dense_min_score=0.40,
            sparse_min_score=1.5
        )

        dense_args = mock_dense.call_args.kwargs
        sparse_args = mock_sparse.call_args.kwargs

        self.assertEqual(dense_args["top_k"], 7)

        self.assertEqual(
            dense_args["min_score"],
            0.40
        )

        self.assertFalse(
            dense_args["use_mmr"]
        )

        self.assertEqual(
            sparse_args["top_k"],
            8
        )

        self.assertEqual(
            sparse_args["min_score"],
            1.5
        )

        mock_dense.assert_called_once()
        mock_sparse.assert_called_once()

    @patch(
        "app.hybrid_retrieval.retrieve_sparse_chunks"
    )
    @patch(
        "app.hybrid_retrieval.retrieve_page_chunks"
    )
    def test_metadata_preservation(
        self,
        mock_dense,
        mock_sparse
    ):

        mock_dense.return_value = self.dense_results
        mock_sparse.return_value = self.sparse_results

        result = self.retrieve()[0]

        self.assertEqual(result["chunk_id"], 2)
        self.assertEqual(result["page"], 2)
        self.assertEqual(result["dense_rank"], 2)
        self.assertEqual(result["sparse_rank"], 1)

        self.assertAlmostEqual(
            result["score"],
            0.78
        )

        self.assertAlmostEqual(
            result["bm25_score"],
            5.2
        )

    @patch(
        "app.hybrid_retrieval.retrieve_sparse_chunks"
    )
    @patch(
        "app.hybrid_retrieval.retrieve_page_chunks"
    )
    def test_rrf_score(
        self,
        mock_dense,
        mock_sparse
    ):

        mock_dense.return_value = self.dense_results
        mock_sparse.return_value = self.sparse_results

        result = self.retrieve(rrf_k=20)[0]

        expected = 1 / 22 + 1 / 21

        self.assertAlmostEqual(
            result["rrf_score"],
            expected,
            places=10
        )

    def test_empty_chunks(self):

        self.assertEqual(
            self.retrieve(chunks=[]),
            []
        )

    def test_empty_question(self):

        with self.assertRaises(ValueError):

            self.retrieve(question="   ")

    def test_invalid_question_type(self):

        with self.assertRaises(ValueError):

            self.retrieve(question=None)

    def test_missing_embeddings(self):

        with self.assertRaises(ValueError):

            self.retrieve(embeddings=None)

    def test_missing_bm25_index(self):

        with self.assertRaises(ValueError):

            self.retrieve(bm25_index=None)

    def test_embedding_size_mismatch(self):

        with self.assertRaises(ValueError):

            self.retrieve(
                embeddings=np.eye(3)
            )

    def test_bm25_index_size_mismatch(self):

        smaller_index = build_sparse_index(
            self.chunks[:2]
        )

        with self.assertRaises(ValueError):

            self.retrieve(
                bm25_index=smaller_index
            )

    def test_invalid_integer_parameters(self):

        parameters = [
            "top_k",
            "dense_fetch_k",
            "sparse_fetch_k",
            "rrf_k"
        ]

        invalid_values = [
            0, -1, 1.5, "5", True
        ]

        for parameter in parameters:

            for value in invalid_values:

                with self.subTest(
                    parameter=parameter,
                    value=value
                ):

                    with self.assertRaises(ValueError):

                        self.retrieve(
                            **{parameter: value}
                        )

    def test_invalid_dense_threshold(self):

        invalid_values = [
            -1.1,
            1.1,
            True,
            None,
            "0.3",
            float("nan"),
            float("inf")
        ]

        for value in invalid_values:

            with self.subTest(value=value):

                with self.assertRaises(ValueError):

                    self.retrieve(
                        dense_min_score=value
                    )

    def test_invalid_sparse_threshold(self):

        invalid_values = [
            True,
            None,
            "0.5",
            float("nan"),
            float("inf")
        ]

        for value in invalid_values:

            with self.subTest(value=value):

                with self.assertRaises(ValueError):

                    self.retrieve(
                        sparse_min_score=value
                    )


if __name__ == "__main__":
    unittest.main(verbosity=2)
