from __future__ import annotations

import unittest

from scripts.summarize_tinyasr_noise_bootstrap import (
    markdown_report,
    summarize_noise_condition,
    summarize_run,
)


def _example(sentence_id: int, clean_errors: int, noisy_errors: int) -> dict:
    clean = {
        "word_errors": clean_errors,
        "reference_words": 10,
        "character_errors": clean_errors,
        "reference_characters": 50,
    }
    noisy = {
        "word_errors": noisy_errors,
        "reference_words": 10,
        "character_errors": noisy_errors,
        "reference_characters": 50,
    }
    return {
        "id": sentence_id,
        "tinyasr": clean,
        "noise_conditions": {
            "10db": {"tinyasr": noisy},
            "0db": {"tinyasr": noisy},
        },
    }


class TinyAsrNoiseBootstrapTests(unittest.TestCase):
    def test_bootstrap_keeps_repeated_sentence_ids_together_and_is_deterministic(self) -> None:
        examples = [
            _example(1, 0, 2),
            _example(1, 1, 3),
            _example(2, 2, 4),
            _example(3, 1, 2),
        ]
        first = summarize_noise_condition(
            examples, "10db", bootstrap_replicates=500, seed=19
        )
        second = summarize_noise_condition(
            examples, "10db", bootstrap_replicates=500, seed=19
        )

        self.assertEqual(first, second)
        self.assertEqual(first["recordings"], 4)
        self.assertEqual(first["sentence_clusters"], 3)
        self.assertAlmostEqual(first["wer_delta_percentage_points"], 17.5)
        self.assertAlmostEqual(first["cer_delta_percentage_points"], 3.5)
        self.assertLessEqual(
            first["wer_delta_ci_95_percentage_points"][0],
            first["wer_delta_ci_95_percentage_points"][1],
        )

    def test_summary_reports_every_noise_condition(self) -> None:
        result = {
            "dataset": "google/fleurs",
            "dataset_revision": "pinned",
            "config": "en_us",
            "split": "validation",
            "noise_robustness": {
                "noise_type": "white noise",
                "base_seed": 4,
                "conditions": {"10db": {}, "0db": {}},
            },
            "examples": [_example(1, 0, 1), _example(2, 1, 3)],
        }

        summary = summarize_run(result, bootstrap_replicates=100, seed=8)

        self.assertEqual([row["condition"] for row in summary["results"]], ["10db", "0db"])
        self.assertEqual(summary["results"][1]["seed"], 9)
        self.assertEqual(summary["wer_and_cer_delta_units"], "percentage points")
        self.assertIn("| SNR | Rows | Sentence groups |", markdown_report(summary))

    def test_bootstrap_rejects_missing_pair_or_invalid_replicates(self) -> None:
        with self.assertRaisesRegex(ValueError, "paired noise result row"):
            summarize_noise_condition(
                [_example(1, 0, 1), {"id": 2}], "10db", bootstrap_replicates=10
            )
        with self.assertRaisesRegex(ValueError, "positive integer"):
            summarize_noise_condition(
                [_example(1, 0, 1), _example(2, 0, 1)],
                "10db",
                bootstrap_replicates=0,
            )


if __name__ == "__main__":
    unittest.main()
