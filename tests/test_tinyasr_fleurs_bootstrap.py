from __future__ import annotations

import unittest

from scripts.summarize_tinyasr_fleurs_bootstrap import summarize_comparison


class TinyAsrFleursBootstrapTests(unittest.TestCase):
    def test_bootstrap_is_deterministic_and_keeps_prompt_rows_clustered(self) -> None:
        result = {
            "config": "en_us",
            "split": "test",
            "examples": [
                {
                    "id": "prompt-a",
                    "tinyasr": {
                        "word_errors": 1,
                        "reference_words": 10,
                        "character_errors": 1,
                        "reference_characters": 50,
                    },
                    "faster_whisper_base": {
                        "word_errors": 2,
                        "reference_words": 10,
                        "character_errors": 2,
                        "reference_characters": 50,
                    },
                },
                {
                    "id": "prompt-a",
                    "tinyasr": {
                        "word_errors": 2,
                        "reference_words": 20,
                        "character_errors": 4,
                        "reference_characters": 100,
                    },
                    "faster_whisper_base": {
                        "word_errors": 3,
                        "reference_words": 20,
                        "character_errors": 6,
                        "reference_characters": 100,
                    },
                },
                {
                    "id": "prompt-b",
                    "tinyasr": {
                        "word_errors": 4,
                        "reference_words": 10,
                        "character_errors": 8,
                        "reference_characters": 50,
                    },
                    "faster_whisper_base": {
                        "word_errors": 1,
                        "reference_words": 10,
                        "character_errors": 2,
                        "reference_characters": 50,
                    },
                },
            ],
        }

        first = summarize_comparison(result, bootstrap_replicates=200, seed=42)
        second = summarize_comparison(result, bootstrap_replicates=200, seed=42)

        self.assertEqual(first, second)
        self.assertEqual(first["recordings"], 3)
        self.assertEqual(first["sentence_clusters"], 2)
        self.assertEqual(first["sentence_cluster_size_min"], 1)
        self.assertEqual(first["sentence_cluster_size_max"], 2)
        self.assertAlmostEqual(
            first["tinyasr_minus_faster_whisper_wer_percentage_points"],
            100 * (7 / 40 - 6 / 40),
        )
        self.assertEqual(len(first["wer_difference_ci_95_percentage_points"]), 2)
        self.assertEqual(len(first["cer_difference_ci_95_percentage_points"]), 2)

    def test_bootstrap_rejects_unpaired_reference_totals(self) -> None:
        result = {
            "examples": [
                {
                    "id": "prompt-a",
                    "tinyasr": {
                        "word_errors": 0,
                        "reference_words": 5,
                        "character_errors": 0,
                        "reference_characters": 10,
                    },
                    "faster_whisper_base": {
                        "word_errors": 0,
                        "reference_words": 6,
                        "character_errors": 0,
                        "reference_characters": 10,
                    },
                },
                {
                    "id": "prompt-b",
                    "tinyasr": {
                        "word_errors": 0,
                        "reference_words": 5,
                        "character_errors": 0,
                        "reference_characters": 10,
                    },
                    "faster_whisper_base": {
                        "word_errors": 0,
                        "reference_words": 5,
                        "character_errors": 0,
                        "reference_characters": 10,
                    },
                },
            ]
        }

        with self.assertRaisesRegex(ValueError, "same reference word totals"):
            summarize_comparison(result, bootstrap_replicates=10, seed=1)


if __name__ == "__main__":
    unittest.main()
