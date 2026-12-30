from __future__ import annotations

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from scripts.analyze_tinyasr_fleurs_gender import (
    DATASET_ID,
    DATASET_REVISION,
    DEFAULT_INPUTS,
    join_gender_labels,
    main,
    render_markdown,
    summarize_gender_groups,
)


def _score(word_errors: int, character_errors: int) -> dict[str, int]:
    return {
        "word_errors": word_errors,
        "reference_words": 5,
        "character_errors": character_errors,
        "reference_characters": 10,
    }


def _example(
    ordinal: int,
    sentence_id: int,
    label: str,
    tiny_word_errors: int,
    whisper_word_errors: int,
) -> dict[str, object]:
    return {
        "ordinal": ordinal,
        "id": sentence_id,
        "gender_label": label,
        "tinyasr": _score(tiny_word_errors, tiny_word_errors * 2),
        "faster_whisper_base": _score(whisper_word_errors, whisper_word_errors * 2),
    }


class TinyAsrFleursGenderTests(unittest.TestCase):
    def setUp(self) -> None:
        self.result = {
            "dataset": DATASET_ID,
            "dataset_revision": DATASET_REVISION,
            "config": "en_us",
            "split": "test",
            "split_rows": 4,
            "examples": [
                {"ordinal": 0, "id": 10},
                {"ordinal": 1, "id": 10},
                {"ordinal": 2, "id": 11},
                {"ordinal": 3, "id": 12},
            ],
        }

    def test_join_uses_ordinal_when_sentence_ids_repeat(self) -> None:
        metadata = [
            {"id": 10, "gender": 0},
            {"id": 10, "gender": 1},
            {"id": 11, "gender": 0},
            {"id": 12, "gender": 2},
        ]

        joined = join_gender_labels(
            self.result, metadata, ["male", "female", "other"], config="en_us"
        )

        self.assertEqual(
            [row["gender_label"] for row in joined],
            ["male", "female", "male", "other"],
        )
        self.assertEqual(joined[0]["id"], joined[1]["id"])

    def test_join_rejects_id_mismatch_at_ordinal(self) -> None:
        metadata = [{"id": 999, "gender": 0}]

        with self.assertRaisesRegex(ValueError, "id mismatch at ordinal 0"):
            join_gender_labels(
                self.result, metadata, ["male", "female", "other"], config="en_us"
            )

    def test_stratified_rates_and_paired_delta_use_weighted_totals(self) -> None:
        examples = [
            _example(0, 10, "male", 0, 1),
            _example(1, 10, "male", 1, 2),
            _example(2, 11, "male", 1, 1),
            _example(3, 12, "female", 2, 1),
            _example(4, 13, "female", 0, 1),
        ]

        groups = summarize_gender_groups(examples, replicates=100, seed=7)

        male = groups[1]
        self.assertEqual(male["gender_label"], "male")
        self.assertEqual(male["recordings"], 3)
        self.assertEqual(male["sentence_ids"], 2)
        self.assertAlmostEqual(male["metrics"]["tinyasr"]["wer"], 2 / 15)
        self.assertAlmostEqual(
            male["metrics"]["tinyasr_minus_faster_whisper_base"][
                "wer_percentage_points"
            ],
            -200 / 15,
        )

    def test_bootstrap_is_deterministic_and_has_bounded_intervals(self) -> None:
        examples = [
            _example(0, 10, "male", 0, 1),
            _example(1, 10, "male", 1, 2),
            _example(2, 11, "male", 1, 1),
            _example(3, 12, "female", 2, 1),
            _example(4, 13, "female", 0, 1),
        ]

        first = summarize_gender_groups(examples, replicates=100, seed=11)
        second = summarize_gender_groups(examples, replicates=100, seed=11)

        self.assertEqual(first, second)
        for group in first:
            interval = group["metrics"]["tinyasr"]["wer_ci_95"]
            self.assertLessEqual(0.0, interval[0])
            self.assertLessEqual(interval[0], interval[1])
            self.assertLessEqual(interval[1], 1.0)

    def test_reports_point_estimate_when_cluster_interval_is_not_estimable(
        self,
    ) -> None:
        groups = summarize_gender_groups(
            [_example(0, 10, "male", 0, 1)], replicates=10, seed=1
        )

        self.assertEqual(groups[0]["sentence_ids"], 1)
        self.assertIsNone(groups[0]["metrics"]["tinyasr"]["wer_ci_95"])
        self.assertIsNone(
            groups[0]["metrics"]["tinyasr_minus_faster_whisper_base"][
                "wer_ci_95_percentage_points"
            ]
        )

    def test_report_names_data_and_inference_limits(self) -> None:
        report = {
            "dataset_revision": DATASET_REVISION,
            "bootstrap": {"replicates_per_group": 10, "seed": 1},
            "results": [
                {
                    "config": "en_us",
                    "absent_labels": ["other"],
                    "groups": [
                        {
                            "gender_label": "male",
                            "recordings": 2,
                            "sentence_ids": 2,
                            "metrics": {
                                "tinyasr": {
                                    "wer": 0.1,
                                    "wer_ci_95": [0.05, 0.2],
                                    "cer": 0.08,
                                    "cer_ci_95": [0.04, 0.15],
                                },
                                "tinyasr_minus_faster_whisper_base": {
                                    "wer_percentage_points": -3.0,
                                    "wer_ci_95_percentage_points": [-5.0, -1.0],
                                    "cer_percentage_points": -1.0,
                                    "cer_ci_95_percentage_points": [-2.0, 0.0],
                                },
                            },
                        }
                    ],
                }
            ],
            "limits": ["These do not establish fairness or speaker-level performance."],
        }

        rendered = render_markdown(report)

        self.assertIn("dataset-provided gender label", rendered)
        self.assertIn("sentence IDs", rendered)
        self.assertIn("do not establish fairness", rendered)
        self.assertIn("no evaluated rows carry the `other` label", rendered)
        self.assertIn("-3.00 [-5.00, -1.00]", rendered)

    def test_cli_refuses_to_replace_a_saved_evaluation_input(self) -> None:
        with TemporaryDirectory() as directory:
            markdown_output = Path(directory) / "summary.md"
            arguments = [
                "analyze_tinyasr_fleurs_gender",
                "--output",
                str(DEFAULT_INPUTS["en_us"]),
                "--markdown-output",
                str(markdown_output),
            ]
            with patch("sys.argv", arguments), self.assertRaises(SystemExit) as error:
                main()

        self.assertEqual(error.exception.code, 2)


if __name__ == "__main__":
    unittest.main()
