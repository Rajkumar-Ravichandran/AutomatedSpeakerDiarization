import unittest

from diarization_utils import (
    can_cluster_embedding_count,
    compare_durations,
    speaker_label_from_path,
    speaker_labels_from_paths,
    validate_cluster_count,
    validate_known_speaker_embeddings,
    validate_similarity_threshold,
)


class DurationComparisonTests(unittest.TestCase):
    def test_reports_absolute_and_percentage_change(self):
        difference, percentage = compare_durations(120, 150)
        self.assertEqual(difference, 30)
        self.assertEqual(percentage, 25)

    def test_zero_clean_duration_has_no_percentage_baseline(self):
        self.assertEqual(compare_durations(0, 12), (12, None))

    def test_rejects_invalid_durations(self):
        for value in (-1, float("nan"), float("inf"), True, "12"):
            with self.subTest(value=value), self.assertRaises(ValueError):
                compare_durations(value, 12)


class SpeakerLabelTests(unittest.TestCase):
    def test_removes_only_the_last_filename_extension(self):
        self.assertEqual(speaker_label_from_path("/recordings/john.doe.wav"), "john.doe")
        self.assertEqual(speaker_label_from_path("speaker_A.wav"), "speaker_A")

    def test_rejects_reference_files_that_would_overwrite_a_speaker(self):
        with self.assertRaisesRegex(ValueError, "duplicate labels: 'alice'"):
            speaker_labels_from_paths(("/clean/alice.wav", "/noisy/alice.mp3"))

    def test_returns_labels_for_distinct_speakers(self):
        self.assertEqual(
            speaker_labels_from_paths(("/recordings/alice.wav", "/recordings/bob.wav")),
            ["alice", "bob"],
        )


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


class SimilarityThresholdTests(unittest.TestCase):
    def test_accepts_cosine_similarity_range(self):
        self.assertEqual(validate_similarity_threshold(-1), -1.0)
        self.assertEqual(validate_similarity_threshold(0.7), 0.7)
        self.assertEqual(validate_similarity_threshold(1), 1.0)

    def test_rejects_nonfinite_or_out_of_range_values(self):
        for value in (float("nan"), float("inf"), -1.01, 1.01, True, "0.7"):
            with self.subTest(value=value), self.assertRaises(ValueError):
                validate_similarity_threshold(value)


class KnownSpeakerEmbeddingTests(unittest.TestCase):
    def test_requires_at_least_one_loaded_reference(self):
        with self.assertRaisesRegex(ValueError, "at least one known-speaker embedding"):
            validate_known_speaker_embeddings({})

    def test_preserves_nonempty_reference_mapping(self):
        embeddings = {"speaker_A": [0.1, 0.2]}
        self.assertIs(validate_known_speaker_embeddings(embeddings), embeddings)

    def test_checks_dimensions_against_current_embedding_model(self):
        embeddings = {"speaker_A": [0.1, 0.2], "speaker_B": [0.3, 0.4]}

        self.assertIs(validate_known_speaker_embeddings(embeddings, 2), embeddings)
        with self.assertRaisesRegex(ValueError, "must have dimension 3"):
            validate_known_speaker_embeddings(embeddings, 3)
        with self.assertRaisesRegex(ValueError, "expected_dimension must be a positive integer"):
            validate_known_speaker_embeddings(embeddings, True)

    def test_rejects_malformed_reference_vectors(self):
        for embeddings, message in (
            ({"speaker_A": [[0.1, 0.2]]}, "non-empty 1D vector"),
            ({"speaker_A": [0.1, float("nan")]}, "finite values"),
            ({"speaker_A": [0.0, 0.0]}, "all zeros"),
            (
                {"speaker_A": [0.1, 0.2], "speaker_B": [0.3]},
                "same dimension",
            ),
        ):
            with self.subTest(embeddings=embeddings), self.assertRaisesRegex(ValueError, message):
                validate_known_speaker_embeddings(embeddings)


if __name__ == "__main__":
    unittest.main()
