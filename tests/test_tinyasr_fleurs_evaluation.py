from __future__ import annotations

import unittest

from scripts.evaluate_tinyasr_fleurs import _sample_indices, edit_distance, normalize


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
