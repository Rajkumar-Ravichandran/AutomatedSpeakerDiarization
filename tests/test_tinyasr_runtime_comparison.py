from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts.compare_tinyasr_runtime_reports import (
    _output_paths,
    _write_text_atomically,
    compare_reports,
    main,
    render_markdown,
)


def make_report(
    revision: str, word_errors: list[int], character_errors: list[int]
) -> dict:
    ids = ["repeat", "repeat", "second", "third"]
    words = [10, 10, 20, 8]
    characters = [40, 40, 80, 32]
    return {
        "dataset": "google/fleurs",
        "dataset_revision": "d" * 40,
        "datasets_version": "4.8.5",
        "config": "en_us",
        "split": "test",
        "split_rows": 100,
        "sample_count": 4,
        "sample_method": "evenly spaced",
        "normalization_version": "test-v1",
        "tinyasr_language": "en",
        "beam_size": 5,
        "threads": 4,
        "python_version": "3.13.18",
        "platform": "Darwin arm64",
        "asr_model_sha256": "e" * 64,
        "vad_model_sha256": "f" * 64,
        "tinyasr_source_revision": revision,
        "tinyasr_inference_seconds": 3.0,
        "examples": [
            {
                "ordinal": index,
                "id": sentence_id,
                "tinyasr": {
                    "word_errors": word_errors[index],
                    "reference_words": words[index],
                    "character_errors": character_errors[index],
                    "reference_characters": characters[index],
                },
            }
            for index, sentence_id in enumerate(ids)
        ],
    }


class TinyAsrRuntimeComparisonTests(unittest.TestCase):
    def setUp(self) -> None:
        self.baseline = make_report("a" * 40, [4, 2, 3, 1], [8, 3, 8, 1])
        self.candidate = make_report("b" * 40, [1, 2, 4, 0], [2, 3, 4, 0])

    def test_comparison_uses_paired_rows_and_sentence_clusters(self) -> None:
        report = compare_reports(
            self.baseline, self.candidate, bootstrap_replicates=500, seed=17
        )
        self.assertEqual(report["recordings"], 4)
        self.assertEqual(report["sentence_clusters"], 3)
        self.assertAlmostEqual(
            report["candidate_minus_baseline_wer_percentage_points"], -6.25
        )
        self.assertEqual(report["recordings_word_errors_lower"], 2)
        self.assertEqual(report["recordings_word_errors_higher"], 1)
        self.assertEqual(report["recordings_word_errors_equal"], 1)
        self.assertEqual(report["candidate_source_revision"], "b" * 40)

    def test_identical_reports_have_zero_differences(self) -> None:
        report = compare_reports(
            self.baseline, self.baseline, bootstrap_replicates=20, seed=1
        )
        self.assertEqual(report["candidate_minus_baseline_wer_percentage_points"], 0)
        self.assertEqual(report["candidate_minus_baseline_cer_percentage_points"], 0)
        self.assertEqual(report["wer_difference_ci_95_percentage_points"], [0, 0])
        self.assertEqual(report["cer_difference_ci_95_percentage_points"], [0, 0])

    def test_total_worker_time_uses_the_mode_specific_complete_lifecycle(self) -> None:
        baseline = {**self.baseline, "tinyasr_worker_mode": "per-recording"}
        candidate = {
            **self.candidate,
            "tinyasr_worker_mode": "persistent",
            "tinyasr_worker_process_seconds": 1.5,
        }

        report = compare_reports(baseline, candidate, bootstrap_replicates=20, seed=3)

        self.assertEqual(report["baseline_worker_mode"], "per-recording")
        self.assertEqual(report["candidate_worker_mode"], "persistent")
        self.assertEqual(report["baseline_total_worker_seconds"], 3.0)
        self.assertEqual(report["candidate_total_worker_seconds"], 1.5)
        self.assertEqual(report["candidate_minus_baseline_worker_seconds"], -1.5)
        self.assertEqual(report["candidate_worker_time_change_percent"], -50.0)

    def test_persistent_report_requires_complete_worker_time(self) -> None:
        candidate = {**self.candidate, "tinyasr_worker_mode": "persistent"}
        with self.assertRaisesRegex(ValueError, "persistent reports need"):
            compare_reports(self.baseline, candidate, bootstrap_replicates=10)

    def test_bootstrap_is_deterministic(self) -> None:
        first = compare_reports(
            self.baseline, self.candidate, bootstrap_replicates=200, seed=17
        )
        second = compare_reports(
            self.baseline, self.candidate, bootstrap_replicates=200, seed=17
        )
        self.assertEqual(
            first["wer_difference_ci_95_percentage_points"],
            second["wer_difference_ci_95_percentage_points"],
        )
        self.assertEqual(
            first["cer_difference_ci_95_percentage_points"],
            second["cer_difference_ci_95_percentage_points"],
        )

    def test_rejects_mismatched_normalization_and_rows(self) -> None:
        mismatch = {**self.candidate, "normalization_version": "test-v2"}
        with self.assertRaisesRegex(ValueError, "normalization_version"):
            compare_reports(self.baseline, mismatch, bootstrap_replicates=10)
        mismatch = {**self.candidate, "asr_model_sha256": "0" * 64}
        with self.assertRaisesRegex(ValueError, "asr_model_sha256"):
            compare_reports(self.baseline, mismatch, bootstrap_replicates=10)
        wrong_count = {**self.baseline, "sample_count": 5}
        with self.assertRaisesRegex(ValueError, "sample_count"):
            compare_reports(wrong_count, wrong_count, bootstrap_replicates=10)
        mismatch = {**self.candidate, "examples": list(self.candidate["examples"])}
        mismatch["examples"][0] = {**mismatch["examples"][0], "id": "different"}
        with self.assertRaisesRegex(ValueError, "same rows"):
            compare_reports(self.baseline, mismatch, bootstrap_replicates=10)

    def test_rejects_reference_mismatch_and_missing_revision(self) -> None:
        rows = list(self.candidate["examples"])
        rows[0] = {
            **rows[0],
            "tinyasr": {**rows[0]["tinyasr"], "reference_words": 11},
        }
        with self.assertRaisesRegex(ValueError, "reference word totals"):
            compare_reports(
                self.baseline,
                {**self.candidate, "examples": rows},
                bootstrap_replicates=10,
            )
        with self.assertRaisesRegex(TypeError, "source revision"):
            compare_reports(
                self.baseline,
                {**self.candidate, "tinyasr_source_revision": None},
                bootstrap_replicates=10,
            )

    def test_rejects_invalid_bootstrap_settings(self) -> None:
        with self.assertRaisesRegex(ValueError, "positive integer"):
            compare_reports(self.baseline, self.candidate, bootstrap_replicates=0)
        with self.assertRaisesRegex(ValueError, "non-negative integer"):
            compare_reports(self.baseline, self.candidate, seed=-1)

    def test_markdown_names_the_limit_and_revision(self) -> None:
        report = compare_reports(
            self.baseline, self.candidate, bootstrap_replicates=20, seed=3
        )
        markdown = render_markdown(report)
        self.assertIn("a" * 40, markdown)
        self.assertIn("b" * 40, markdown)
        self.assertIn("not a direct comparison", markdown)

    def test_output_paths_reject_same_file_and_symlinks(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            output = root / "report.json"
            with self.assertRaisesRegex(ValueError, "different files"):
                _output_paths(output, root / "." / "report.json")

            target = root / "external.txt"
            target.write_text("preserve", encoding="utf-8")
            link = root / "report.md"
            link.symlink_to(target)
            with self.assertRaisesRegex(ValueError, "symlinks"):
                _output_paths(output, link)
            self.assertEqual(target.read_text(encoding="utf-8"), "preserve")

    def test_atomic_writer_replaces_output_without_following_symlink(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            target = root / "external.txt"
            target.write_text("preserve", encoding="utf-8")
            output = root / "report.json"
            output.symlink_to(target)

            _write_text_atomically(output, '{"complete": true}\n')

            self.assertFalse(output.is_symlink())
            self.assertEqual(output.read_text(encoding="utf-8"), '{"complete": true}\n')
            self.assertEqual(target.read_text(encoding="utf-8"), "preserve")

    def test_cli_rejects_colliding_output_paths_before_reading_inputs(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            output = str(Path(directory) / "same-report")
            arguments = [
                "compare",
                "missing-baseline",
                "missing-candidate",
                "--output",
                output,
                "--markdown-output",
                output,
            ]
            with patch("sys.argv", arguments), self.assertRaises(SystemExit) as raised:
                main()
            self.assertEqual(raised.exception.code, 2)


if __name__ == "__main__":
    unittest.main()
