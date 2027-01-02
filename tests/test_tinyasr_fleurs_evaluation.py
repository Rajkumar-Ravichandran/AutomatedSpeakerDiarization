from __future__ import annotations

import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import soundfile as sf

from scripts.evaluate_tinyasr_fleurs import (
    ASR_MODEL_BY_CONFIG,
    LANGUAGE_BY_CONFIG,
    TEST_ROWS_BY_CONFIG,
    VALIDATION_ROWS_BY_CONFIG,
    _sample_indices,
    add_scores,
    edit_distance,
    evaluate,
    format_metrics,
    get_parser,
    get_tinyasr_source_revision,
    normalize,
    score_text,
    summarize_latency,
    summarize_latency_ratio,
    validate_noise_conditions,
    write_noisy_audio,
)
from tinyasr_backend import TinyASRBatchResult


class TinyAsrFleursEvaluationTests(unittest.TestCase):
    def test_source_revision_comes_from_the_worker_manifest(self) -> None:
        revision = get_tinyasr_source_revision()
        self.assertEqual(len(revision), 40)
        self.assertEqual(revision, "82df8aaa266baacd80f54f80459028dd24e55b31")

    def test_custom_worker_source_revision_requires_a_full_commit_id(self) -> None:
        revision = "c2e03f26442ab2e4b9e14c3919a85eede2f86d84"
        self.assertEqual(get_tinyasr_source_revision(revision), revision)
        with self.assertRaisesRegex(ValueError, "custom worker requires"):
            get_tinyasr_source_revision(custom_worker=True)
        self.assertEqual(
            get_tinyasr_source_revision(revision, custom_worker=True), revision
        )
        for invalid in ("c2e03f", "g" * 40, ""):
            with (
                self.subTest(invalid=invalid),
                self.assertRaisesRegex(ValueError, "full 40-character"),
            ):
                get_tinyasr_source_revision(invalid)

    def test_normalize(self) -> None:
        cases = [
            ("The café—OPEN!", "the café open"),
            ("don't  stop", "dont stop"),
            ("don’t stop", "dont stop"),
            ("the dog's toy", "the dogs toy"),
            ("你好，世界！", "你好 世界"),
            ("यह एक अच्छा वाक्य है।", "यह एक अच्छा वाक्य है"),
            ("", ""),
        ]
        for text, expected in cases:
            with self.subTest(text=text):
                self.assertEqual(normalize(text), expected)

    def test_wer_treats_apostrophe_spelling_as_one_word(self) -> None:
        self.assertEqual(
            score_text(normalize("don't stop"), normalize("dont stop"))["word_errors"],
            0,
        )
        self.assertEqual(
            score_text(normalize("don't"), normalize("do not"))["word_errors"], 2
        )

    def test_edit_distance_counts_word_edits(self) -> None:
        self.assertEqual(
            edit_distance(["the", "quick", "fox"], ["a", "quick", "foxes"]), 2
        )

    def test_noise_conditions_validate_range_and_unique_values(self) -> None:
        self.assertEqual(validate_noise_conditions([20, 10.0, -5]), [20.0, 10.0, -5.0])
        for values in ([float("nan")], [float("inf")], [-20.1], [60.1], [10, 10]):
            with self.subTest(values=values), self.assertRaises(ValueError):
                validate_noise_conditions(values)

    def test_noisy_audio_is_reproducible_and_hits_requested_snr(self) -> None:
        sample_rate = 16_000
        time = np.arange(sample_rate, dtype=np.float64) / sample_rate
        signal = (0.3 * np.sin(2 * np.pi * 440 * time)).astype(np.float32)
        encoded = io.BytesIO()
        sf.write(encoded, signal, sample_rate, format="WAV", subtype="FLOAT")
        source = encoded.getvalue()

        with tempfile.TemporaryDirectory() as directory:
            first = Path(directory) / "first.wav"
            second = Path(directory) / "second.wav"
            first_snr = write_noisy_audio(source, first, snr_db=10, seed=17)
            second_snr = write_noisy_audio(source, second, snr_db=10, seed=17)
            first_audio, first_rate = sf.read(first, dtype="float32")
            second_audio, second_rate = sf.read(second, dtype="float32")

        self.assertEqual(first_rate, sample_rate)
        self.assertEqual(second_rate, sample_rate)
        self.assertTrue(np.array_equal(first_audio, second_audio))
        self.assertAlmostEqual(first_snr, 10.0, places=6)
        self.assertAlmostEqual(second_snr, 10.0, places=6)
        self.assertLessEqual(float(np.max(np.abs(first_audio))), 0.999)

    def test_noisy_audio_rejects_silence_and_invalid_seed(self) -> None:
        silence = io.BytesIO()
        sf.write(silence, np.zeros(128, dtype=np.float32), 16_000, format="WAV")
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory) / "noise.wav"
            with self.assertRaisesRegex(ValueError, "non-zero signal power"):
                write_noisy_audio(silence.getvalue(), target, snr_db=10, seed=1)
            with self.assertRaisesRegex(ValueError, "non-negative integer"):
                write_noisy_audio(silence.getvalue(), target, snr_db=10, seed=-1)

    def test_score_text_and_aggregate_metrics(self) -> None:
        score = score_text("the cat", "the dog")
        self.assertEqual(score["word_errors"], 1)
        self.assertEqual(score["reference_words"], 2)
        self.assertEqual(score["character_errors"], 3)
        total = dict.fromkeys(score, 0)
        add_scores(total, score)
        metrics = format_metrics(total)
        self.assertEqual(metrics["wer"], 0.5)
        self.assertEqual(metrics["cer"], 0.5)

    def test_latency_summary_uses_median_and_nearest_rank_p95(self) -> None:
        self.assertEqual(
            summarize_latency([0.4, 0.1, 0.2, 0.3]),
            {"median_seconds": 0.25, "p95_nearest_rank_seconds": 0.4},
        )
        self.assertEqual(
            summarize_latency([]),
            {"median_seconds": None, "p95_nearest_rank_seconds": None},
        )

    def test_latency_summary_rejects_invalid_values(self) -> None:
        for values in ([float("nan")], [float("inf")], [-0.1], [True]):
            with (
                self.subTest(values=values),
                self.assertRaises((TypeError, ValueError)),
            ):
                summarize_latency(values)

    def test_noise_latency_ratio_summary_uses_available_paired_rows(self) -> None:
        examples = [
            {"noise_conditions": {"10db": {"latency_ratio_vs_clean": 1.5}}},
            {"noise_conditions": {"10db": {"latency_ratio_vs_clean": 0.5}}},
            {"noise_conditions": {"10db": {"latency_ratio_vs_clean": None}}},
        ]
        self.assertEqual(summarize_latency_ratio(examples, "10db"), 1.0)
        self.assertIsNone(summarize_latency_ratio(examples, "0db"))

    def test_sample_indices_cover_endpoints_and_have_no_duplicates(self) -> None:
        indices = _sample_indices(50)
        self.assertEqual(len(indices), 50)
        self.assertEqual(len(set(indices)), 50)
        self.assertEqual(indices[0], 0)
        self.assertEqual(indices[-1], 646)

    def test_full_limit_selects_every_split_row_once(self) -> None:
        for split_rows in TEST_ROWS_BY_CONFIG.values():
            with self.subTest(split_rows=split_rows):
                self.assertEqual(
                    _sample_indices(split_rows, split_rows), list(range(split_rows))
                )

    def test_sample_indices_reject_out_of_range_limits(self) -> None:
        for limit in (0, 648):
            with (
                self.subTest(limit=limit),
                self.assertRaisesRegex(ValueError, "between 1 and 647"),
            ):
                _sample_indices(limit, 647)

    def test_locale_defaults_and_language_mapping(self) -> None:
        for config, language in LANGUAGE_BY_CONFIG.items():
            with self.subTest(config=config):
                args = get_parser().parse_args(["--config", config])
                self.assertEqual(args.config, config)
                self.assertEqual(args.split, "test")
                self.assertIsNone(args.language)
                self.assertEqual(LANGUAGE_BY_CONFIG[args.config], language)

    def test_locale_row_counts_match_the_pinned_test_splits(self) -> None:
        self.assertEqual(
            TEST_ROWS_BY_CONFIG,
            {
                "en_us": 647,
                "es_419": 908,
                "it_it": 865,
                "pt_br": 919,
                "hi_in": 418,
                "bn_in": 920,
            },
        )

    def test_locale_row_counts_match_the_pinned_validation_splits(self) -> None:
        self.assertEqual(
            VALIDATION_ROWS_BY_CONFIG,
            {
                "en_us": 394,
                "es_419": 408,
                "it_it": 391,
                "pt_br": 386,
                "hi_in": 239,
                "bn_in": 402,
            },
        )

    def test_full_validation_limit_selects_every_row_once(self) -> None:
        for split_rows in VALIDATION_ROWS_BY_CONFIG.values():
            with self.subTest(split_rows=split_rows):
                self.assertEqual(
                    _sample_indices(split_rows, split_rows), list(range(split_rows))
                )

    def test_validation_split_can_be_selected(self) -> None:
        args = get_parser().parse_args(["--split", "validation"])
        self.assertEqual(args.split, "validation")

    def test_worker_lifecycle_can_be_selected_for_evaluation(self) -> None:
        default = get_parser().parse_args([])
        persistent = get_parser().parse_args(["--worker-mode", "persistent"])
        self.assertEqual(default.worker_mode, "per-recording")
        self.assertEqual(persistent.worker_mode, "persistent")
        with self.assertRaises(SystemExit):
            get_parser().parse_args(["--worker-mode", "unknown"])

    def test_persistent_evaluation_records_one_load_and_pairs_rows(self) -> None:
        audio = io.BytesIO()
        sf.write(audio, np.zeros(16_000, dtype=np.float32), 16_000, format="WAV")
        rows = [
            {
                "id": 100 + index,
                "transcription": "test speech",
                "raw_transcription": "test speech",
                "num_samples": 16_000,
                "audio": {"bytes": audio.getvalue()},
            }
            for index in range(2)
        ]

        class Dataset:
            def cast_column(self, *_args):
                return self

            def __iter__(self):
                return iter(rows)

        segments = [
            [{"start": 0.0, "end": 0.5, "text": "test speech"}],
            [{"start": 0.0, "end": 0.5, "text": "test peach"}],
        ]
        batch = TinyASRBatchResult(
            segments=segments,
            model_load_seconds=0.25,
            inference_seconds=[0.1, 0.2],
            process_seconds=0.6,
        )
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            model, vad = folder / "model.tzf", folder / "vad.onnx"
            model.touch()
            vad.touch()
            args = get_parser().parse_args(
                [
                    "--limit",
                    "2",
                    "--worker-mode",
                    "persistent",
                    "--asr-model",
                    str(model),
                    "--vad-model",
                    str(vad),
                ]
            )
            with (
                patch.dict(TEST_ROWS_BY_CONFIG, {"en_us": 2}),
                patch("datasets.load_dataset", return_value=Dataset()),
                patch(
                    "scripts.evaluate_tinyasr_fleurs.transcribe_many_with_tinyasr",
                    return_value=batch,
                ) as transcribe,
            ):
                report = evaluate(args)

        self.assertEqual(transcribe.call_count, 1)
        self.assertEqual(len(transcribe.call_args.args[0]), 2)
        self.assertEqual(report["sample_count"], 2)
        self.assertEqual(report["tinyasr_worker_mode"], "persistent")
        self.assertEqual(report["tinyasr_worker_model_load_seconds"], 0.25)
        self.assertEqual(report["tinyasr_worker_process_seconds"], 0.6)
        self.assertEqual(report["examples"][0]["id"], 100)
        self.assertEqual(report["examples"][1]["id"], 101)
        self.assertEqual(report["tinyasr_inference_seconds"], 0.3)
        self.assertEqual(report["wer"], 0.25)

    def test_hindi_locale_selects_hindi_model_pack(self) -> None:
        args = get_parser().parse_args(["--config", "hi_in"])
        self.assertEqual(LANGUAGE_BY_CONFIG[args.config], "hi")
        self.assertEqual(ASR_MODEL_BY_CONFIG[args.config], "hi-mr-ur.tzf")
        self.assertIsNone(args.asr_model)

    def test_bengali_locale_selects_bengali_model_pack(self) -> None:
        args = get_parser().parse_args(["--config", "bn_in"])
        self.assertEqual(LANGUAGE_BY_CONFIG[args.config], "bn")
        self.assertEqual(ASR_MODEL_BY_CONFIG[args.config], "bn.tzf")
        self.assertIsNone(args.asr_model)


if __name__ == "__main__":
    unittest.main()
