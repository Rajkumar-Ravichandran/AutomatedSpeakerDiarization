import unittest

from diarization_utils import can_cluster_embedding_count, validate_cluster_count


class ClusterInputTests(unittest.TestCase):
    def test_validate_cluster_count_returns_positive_integer(self):
        self.assertEqual(validate_cluster_count(3), 3)

    def test_validate_cluster_count_rejects_invalid_values(self):
        for value in (0, -1, True, 1.5, "2"):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    validate_cluster_count(value)

    def test_requires_at_least_one_embedding_per_cluster(self):
        self.assertTrue(can_cluster_embedding_count(3, 3))
        self.assertFalse(can_cluster_embedding_count(2, 3))
        self.assertFalse(can_cluster_embedding_count(0, 1))

    def test_rejects_invalid_counts(self):
        for embedding_count, n_clusters in ((-1, 1), (True, 1), (1, 0), (1, False)):
            with self.subTest(embedding_count=embedding_count, n_clusters=n_clusters):
                with self.assertRaises(ValueError):
                    can_cluster_embedding_count(embedding_count, n_clusters)


if __name__ == "__main__":
    unittest.main()
