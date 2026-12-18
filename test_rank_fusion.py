
import unittest
from copy import deepcopy

from app.rank_fusion import reciprocal_rank_fusion


class TestRankFusion(unittest.TestCase):

    def setUp(self):

        self.dense_results = [
            {
                "chunk_id": 1,
                "page": 1,
                "chunk": "Linear regression",
                "score": 0.85
            },
            {
                "chunk_id": 2,
                "page": 2,
                "chunk": "Logistic regression",
                "score": 0.78
            },
            {
                "chunk_id": 3,
                "page": 3,
                "chunk": "KNN",
                "score": 0.65
            }
        ]

        self.sparse_results = [
            {
                "chunk_id": 2,
                "page": 2,
                "chunk": "Logistic regression",
                "bm25_score": 5.2
            },
            {
                "chunk_id": 4,
                "page": 4,
                "chunk": "SVM",
                "bm25_score": 4.1
            },
            {
                "chunk_id": 1,
                "page": 1,
                "chunk": "Linear regression",
                "bm25_score": 3.8
            }
        ]

    def fuse(self, **kwargs):

        return reciprocal_rank_fusion(
            self.dense_results,
            self.sparse_results,
            **kwargs
        )

    def test_score_calculation(self):

        results = self.fuse(k=60)

        chunk = next(
            result for result in results
            if result["chunk_id"] == 2
        )

        expected_score = (
            1 / (60 + 2)
            + 1 / (60 + 1)
        )

        self.assertAlmostEqual(
            chunk["rrf_score"],
            expected_score,
            places=10
        )

    def test_combined_ranking(self):

        results = self.fuse()

        chunk_ids = [
            result["chunk_id"]
            for result in results
        ]

        self.assertEqual(
            chunk_ids,
            [2, 1, 4, 3]
        )

    def test_deduplication(self):

        results = self.fuse()

        chunk_ids = [
            result["chunk_id"]
            for result in results
        ]

        self.assertEqual(len(chunk_ids), 4)

        self.assertEqual(
            len(chunk_ids),
            len(set(chunk_ids))
        )

    def test_dense_only_chunk(self):

        results = self.fuse()

        chunk = next(
            result for result in results
            if result["chunk_id"] == 3
        )

        self.assertEqual(chunk["dense_rank"], 3)
        self.assertIsNone(chunk["sparse_rank"])
        self.assertIsNone(chunk["bm25_score"])

    def test_sparse_only_chunk(self):

        results = self.fuse()

        chunk = next(
            result for result in results
            if result["chunk_id"] == 4
        )

        self.assertEqual(chunk["sparse_rank"], 2)
        self.assertIsNone(chunk["dense_rank"])
        self.assertIsNone(chunk["score"])

    def test_empty_results(self):

        results = reciprocal_rank_fusion([], [])

        self.assertEqual(results, [])

    def test_empty_dense_results(self):

        results = reciprocal_rank_fusion(
            [],
            self.sparse_results
        )

        self.assertEqual(
            [result["chunk_id"] for result in results],
            [2, 4, 1]
        )

    def test_empty_sparse_results(self):

        results = reciprocal_rank_fusion(
            self.dense_results,
            []
        )

        self.assertEqual(
            [result["chunk_id"] for result in results],
            [1, 2, 3]
        )

    def test_metadata_preservation(self):

        results = self.fuse()

        chunk = next(
            result for result in results
            if result["chunk_id"] == 2
        )

        self.assertEqual(chunk["page"], 2)

        self.assertEqual(
            chunk["chunk"],
            "Logistic regression"
        )

        self.assertAlmostEqual(chunk["score"], 0.78)

        self.assertAlmostEqual(
            chunk["bm25_score"],
            5.2
        )

        self.assertEqual(chunk["dense_rank"], 2)
        self.assertEqual(chunk["sparse_rank"], 1)

    def test_top_k_limit(self):

        results = self.fuse(top_k=2)

        self.assertEqual(len(results), 2)

        self.assertEqual(
            [result["chunk_id"] for result in results],
            [2, 1]
        )

    def test_duplicate_contributions(self):

        dense_results = [
            self.dense_results[0],
            self.dense_results[0]
        ]

        results = reciprocal_rank_fusion(
            dense_results,
            [],
            k=60
        )

        self.assertEqual(len(results), 1)

        self.assertAlmostEqual(
            results[0]["rrf_score"],
            1 / 61,
            places=10
        )

    def test_invalid_k(self):

        for value in [0, -1, 1.5, "60", True]:

            with self.subTest(k=value):

                with self.assertRaises(ValueError):

                    self.fuse(k=value)

    def test_invalid_top_k(self):

        for value in [0, -1, 1.5, "10", True]:

            with self.subTest(top_k=value):

                with self.assertRaises(ValueError):

                    self.fuse(top_k=value)

    def test_ranking_constant(self):

        results_small_k = self.fuse(k=1)

        results_large_k = self.fuse(k=60)

        self.assertGreater(
            results_small_k[0]["rrf_score"],
            results_large_k[0]["rrf_score"]
        )

    def test_input_not_modified(self):

        original_dense = deepcopy(
            self.dense_results
        )

        original_sparse = deepcopy(
            self.sparse_results
        )

        self.fuse()

        self.assertEqual(
            self.dense_results,
            original_dense
        )

        self.assertEqual(
            self.sparse_results,
            original_sparse
        )

    def test_descending_scores(self):

        results = self.fuse()

        scores = [
            result["rrf_score"]
            for result in results
        ]

        self.assertEqual(
            scores,
            sorted(scores, reverse=True)
        )

    def test_result_structure(self):

        results = self.fuse()

        expected_keys = {
            "chunk_id",
            "page",
            "chunk",
            "rrf_score",
            "dense_rank",
            "sparse_rank",
            "score",
            "bm25_score"
        }

        for result in results:

            self.assertEqual(
                set(result.keys()),
                expected_keys
            )

    def test_top_k_larger_than_results(self):

        results = self.fuse(top_k=100)

        self.assertEqual(len(results), 4)


if __name__ == "__main__":
    unittest.main(verbosity=2)
