from __future__ import annotations

import unittest

from scripts.evaluate_tinyasr_fleurs import (
    ASR_MODEL_BY_CONFIG,
    LANGUAGE_BY_CONFIG,
    TEST_ROWS_BY_CONFIG,
    VALIDATION_ROWS_BY_CONFIG,
    _sample_indices,
    add_scores,
    edit_distance,
    format_metrics,
    get_parser,
    normalize,
    score_text,
)


class TinyAsrFleursEvaluationTests(unittest.TestCase):
    def test_normalize(self) -> None:
        cases = [
            ("The café—OPEN!", "the café open"),
            ("don't  stop", "don t stop"),
            ("你好，世界！", "你好 世界"),
            ("यह एक अच्छा वाक्य है।", "यह एक अच्छा वाक्य है"),
            ("", ""),
        ]
        for text, expected in cases:
            with self.subTest(text=text):
                self.assertEqual(normalize(text), expected)

    def test_edit_distance_counts_word_edits(self) -> None:
        self.assertEqual(
            edit_distance(["the", "quick", "fox"], ["a", "quick", "foxes"]), 2
        )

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
