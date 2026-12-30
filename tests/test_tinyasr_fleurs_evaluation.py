from __future__ import annotations

import unittest

from scripts.evaluate_tinyasr_fleurs import (
    _sample_indices,
    add_scores,
    edit_distance,
    format_metrics,
    normalize,
    score_text,
)


class TinyAsrFleursEvaluationTests(unittest.TestCase):
    def test_normalize(self) -> None:
        cases = [
            ("The café—OPEN!", "the café open"),
            ("don't  stop", "don t stop"),
            ("你好，世界！", "你好 世界"),
            ("", ""),
        ]
        for text, expected in cases:
            with self.subTest(text=text):
                self.assertEqual(normalize(text), expected)

    def test_edit_distance_counts_word_edits(self) -> None:
        self.assertEqual(edit_distance(["the", "quick", "fox"], ["a", "quick", "foxes"]), 2)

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
        self.assertEqual(_sample_indices(647), list(range(647)))

    def test_sample_indices_reject_out_of_range_limits(self) -> None:
        for limit in (0, 648):
            with self.subTest(limit=limit), self.assertRaisesRegex(
                ValueError, "between 1 and 647"
            ):
                _sample_indices(limit)


if __name__ == "__main__":
    unittest.main()
