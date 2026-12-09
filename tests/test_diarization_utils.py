import unittest

from diarization_utils import can_cluster_embedding_count


class ClusterInputTests(unittest.TestCase):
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
