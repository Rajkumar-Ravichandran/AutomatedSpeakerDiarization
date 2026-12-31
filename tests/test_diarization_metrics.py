"""Deterministic DER scoring tests with hand-calculated time intervals."""

from __future__ import annotations

import csv
import json
import tempfile
import unittest
from pathlib import Path

from diarization_metrics import (
    SpeakerTurn,
    read_pipeline_csv,
    read_rttm,
    read_uem,
    score_diarization,
)


class DiarizationMetricTests(unittest.TestCase):
    def test_perfect_match_is_invariant_to_speaker_names(self):
        report = score_diarization(
            [SpeakerTurn(0, 2, "ref-a"), SpeakerTurn(2, 4, "ref-b")],
            [SpeakerTurn(0, 2, "hyp-x"), SpeakerTurn(2, 4, "hyp-y")],
        )
        self.assertEqual(report["der"], 0)
        self.assertEqual(
            report["speaker_mapping"], {"hyp-x": "ref-a", "hyp-y": "ref-b"}
        )
        self.assertEqual(report["reference_speaker_seconds"], 4)

    def test_speaker_mapping_and_scores_do_not_depend_on_turn_order(self):
        reference = [SpeakerTurn(0, 2, "A"), SpeakerTurn(2, 4, "B")]
        hypothesis = [SpeakerTurn(0, 2, "X"), SpeakerTurn(2, 4, "Y")]
        forward = score_diarization(reference, hypothesis)
        reverse = score_diarization(
            list(reversed(reference)), list(reversed(hypothesis))
        )
        self.assertEqual(forward, reverse)

    def test_all_missing_hypothesis_is_missed_speaker_time(self):
        report = score_diarization([SpeakerTurn(1, 3, "A")], [])
        self.assertEqual(report["der"], 1)
        self.assertEqual(report["missed_speaker_seconds"], 2)
        self.assertEqual(report["false_alarm_speaker_seconds"], 0)
        self.assertEqual(report["speaker_confusion_seconds"], 0)

    def test_hypothesis_in_silence_is_false_alarm(self):
        report = score_diarization(
            [SpeakerTurn(0, 2, "A")],
            [SpeakerTurn(0, 2, "X"), SpeakerTurn(2, 3, "Y")],
        )
        self.assertEqual(report["false_alarm_speaker_seconds"], 1)
        self.assertEqual(report["der"], 0.5)

    def test_speaker_change_inside_one_hypothesis_turn_is_confusion(self):
        report = score_diarization(
            [SpeakerTurn(0, 1, "A"), SpeakerTurn(1, 2, "B")],
            [SpeakerTurn(0, 2, "X")],
        )
        self.assertEqual(report["missed_speaker_seconds"], 0)
        self.assertEqual(report["false_alarm_speaker_seconds"], 0)
        self.assertEqual(report["speaker_confusion_seconds"], 1)
        self.assertEqual(report["der"], 0.5)
        self.assertEqual(
            report["error_intervals"],
            [
                {
                    "start_seconds": 1.0,
                    "end_seconds": 2.0,
                    "reference_speakers": ["B"],
                    "hypothesis_speakers": ["X"],
                    "mapped_hypothesis_speakers": ["A"],
                    "missed_speaker_seconds": 0.0,
                    "false_alarm_speaker_seconds": 0.0,
                    "speaker_confusion_seconds": 1.0,
                }
            ],
        )

    def test_error_intervals_localize_missed_and_false_alarm_activity(self):
        report = score_diarization(
            [SpeakerTurn(0, 2, "A")],
            [SpeakerTurn(0, 1, "X"), SpeakerTurn(3, 4, "Y")],
        )

        self.assertEqual(
            [
                (row["start_seconds"], row["end_seconds"])
                for row in report["error_intervals"]
            ],
            [(1.0, 2.0), (3.0, 4.0)],
        )
        self.assertEqual(
            [row["missed_speaker_seconds"] for row in report["error_intervals"]],
            [1.0, 0.0],
        )
        self.assertEqual(
            [
                row["false_alarm_speaker_seconds"]
                for row in report["error_intervals"]
            ],
            [0.0, 1.0],
        )

    def test_perfect_match_has_no_error_intervals(self):
        report = score_diarization(
            [SpeakerTurn(0, 2, "A")], [SpeakerTurn(0, 2, "X")]
        )
        self.assertEqual(report["error_intervals"], [])

    def test_global_mapping_beats_a_greedy_speaker_choice(self):
        reference = [SpeakerTurn(0, 10, "A"), SpeakerTurn(10, 20, "B")]
        hypothesis = [
            SpeakerTurn(0, 6, "X"),
            SpeakerTurn(10, 15, "X"),
            SpeakerTurn(5, 10, "Y"),
        ]
        report = score_diarization(reference, hypothesis)
        self.assertEqual(report["speaker_mapping"], {"X": "B", "Y": "A"})
        self.assertEqual(report["speaker_confusion_seconds"], 5)
        self.assertEqual(report["false_alarm_speaker_seconds"], 1)
        self.assertEqual(report["missed_speaker_seconds"], 5)
        self.assertEqual(report["der"], 0.55)

    def test_reference_overlap_counts_each_active_speaker(self):
        report = score_diarization(
            [SpeakerTurn(0, 2, "A"), SpeakerTurn(1, 2, "B")],
            [SpeakerTurn(0, 2, "X")],
        )
        self.assertEqual(report["reference_speaker_seconds"], 3)
        self.assertEqual(report["missed_speaker_seconds"], 1)
        self.assertAlmostEqual(report["der"], 1 / 3)

    def test_hypothesis_overlap_only_counts_extra_speaker_time(self):
        report = score_diarization(
            [SpeakerTurn(0, 2, "A")],
            [SpeakerTurn(0, 2, "X"), SpeakerTurn(1, 2, "Y")],
        )
        self.assertEqual(report["false_alarm_speaker_seconds"], 1)
        self.assertEqual(report["reference_speaker_seconds"], 2)
        self.assertEqual(report["der"], 0.5)

    def test_collar_excludes_total_width_around_each_reference_boundary(self):
        report = score_diarization(
            [SpeakerTurn(0, 2, "A")],
            [SpeakerTurn(0.1, 1.9, "X")],
            collar_seconds=0.2,
        )
        self.assertAlmostEqual(report["der"], 0)
        self.assertAlmostEqual(report["reference_speaker_seconds"], 1.8)

    def test_collars_are_unioned_when_they_overlap(self):
        with self.assertRaisesRegex(ValueError, "no scored speaker time"):
            score_diarization(
                [SpeakerTurn(0, 0.2, "A")],
                [],
                collar_seconds=0.4,
            )

    def test_uem_limits_false_alarm_and_reference_time(self):
        report = score_diarization(
            [SpeakerTurn(0, 4, "A")],
            [SpeakerTurn(0, 4, "X"), SpeakerTurn(5, 6, "Y")],
            scoring_regions=[(1, 3)],
        )
        self.assertEqual(report["false_alarm_speaker_seconds"], 0)
        self.assertEqual(report["reference_speaker_seconds"], 2)
        self.assertEqual(report["evaluated_wall_seconds"], 2)
        self.assertEqual(report["scoring_regions"], [(1.0, 3.0)])

    def test_uem_regions_are_merged_before_scoring(self):
        report = score_diarization(
            [SpeakerTurn(0, 5, "A")],
            [SpeakerTurn(0, 5, "X")],
            scoring_regions=[(0, 2), (1, 3), (3, 4)],
        )
        self.assertEqual(report["scoring_regions"], [(0.0, 4.0)])
        self.assertEqual(report["reference_speaker_seconds"], 4)

    def test_uem_reader_selects_uri_and_rejects_bad_regions(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "regions.uem"
            path.write_text("one 1 0.0 2.0\none 1 1.5 3.0\ntwo 1 0 4\n")
            self.assertEqual(read_uem(path, uri="one"), [(0.0, 3.0)])
            with self.assertRaisesRegex(ValueError, "multiple recording IDs"):
                read_uem(path)
            path.write_text("one 1 2.0 1.0\n")
            with self.assertRaisesRegex(ValueError, "positive duration"):
                read_uem(path, uri="one")

    def test_unassigned_unknown_speaker_cannot_receive_identity_credit(self):
        report = score_diarization(
            [SpeakerTurn(0, 1, "A"), SpeakerTurn(1, 2, "B")],
            [SpeakerTurn(0, 2, "Unknown", assignable=False)],
        )
        self.assertEqual(report["speaker_mapping"], {})
        self.assertEqual(report["speaker_confusion_seconds"], 2)
        self.assertEqual(report["unassigned_hypothesis_speaker_seconds"], 2)
        self.assertEqual(report["der"], 1)

    def test_rttm_requires_channel_selection_for_multichannel_recording(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "multichannel.rttm"
            path.write_text(
                "SPEAKER one 1 0.0 1.0 <NA> <NA> speaker-a <NA> <NA>\n"
                "SPEAKER one 2 0.0 1.0 <NA> <NA> speaker-b <NA> <NA>\n"
            )
            with self.assertRaisesRegex(ValueError, "multiple channels"):
                read_rttm(path, uri="one")
            self.assertEqual(
                read_rttm(path, uri="one", channel="2"),
                [SpeakerTurn(0, 1, "speaker-b")],
            )

    def test_uem_channel_selection_accepts_wildcard_regions(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "regions.uem"
            path.write_text("one * 0.0 4.0\none 1 1.0 2.0\none 2 2.0 3.0\n")
            self.assertEqual(read_uem(path, uri="one", channel="2"), [(0.0, 4.0)])
            with self.assertRaisesRegex(ValueError, "multiple channels"):
                read_uem(path, uri="one")

    def test_invalid_turns_and_collar_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "reference must contain"):
            score_diarization([], [])
        for turn in (
            SpeakerTurn(-1, 1, "A"),
            SpeakerTurn(1, 1, "A"),
            SpeakerTurn(0, float("inf"), "A"),
            SpeakerTurn(0, 1, " "),
        ):
            with self.subTest(turn=turn), self.assertRaises(ValueError):
                score_diarization([turn], [])
        with self.assertRaisesRegex(ValueError, "collar_seconds"):
            score_diarization([SpeakerTurn(0, 1, "A")], [], collar_seconds=float("nan"))

    def test_rttm_selects_one_uri_and_keeps_overlaps(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "reference.rttm"
            path.write_text(
                "SPEAKER meeting-a 1 0.000 2.000 <NA> <NA> speaker-a <NA> <NA>\n"
                "SPEAKER meeting-a 1 1.000 1.000 <NA> <NA> speaker-b <NA> <NA>\n"
                "SPEAKER meeting-b 1 0.000 3.000 <NA> <NA> speaker-c <NA> <NA>\n",
                encoding="utf-8",
            )
            turns = read_rttm(path, uri="meeting-a")
            self.assertEqual(len(turns), 2)
            self.assertEqual(turns[1], SpeakerTurn(1, 2, "speaker-b"))
            with self.assertRaisesRegex(ValueError, "multiple recording IDs"):
                read_rttm(path)

    def test_pipeline_csv_reader_uses_output_columns_and_rejects_invalid_rows(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "output.csv"
            with path.open("w", newline="", encoding="utf-8") as output:
                writer = csv.DictWriter(
                    output,
                    fieldnames=["Start_Seconds", "End_Seconds", "Text", "Speaker_ID"],
                )
                writer.writeheader()
                writer.writerow(
                    {
                        "Start_Seconds": "0",
                        "End_Seconds": "1.5",
                        "Speaker_ID": "Speaker A",
                    }
                )
            self.assertEqual(
                read_pipeline_csv(path), [SpeakerTurn(0, 1.5, "Speaker A")]
            )

    def test_anonymous_pipeline_clusters_are_not_collapsed_to_unknown(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "anonymous.csv"
            path.write_text(
                "Start_Seconds,End_Seconds,Cluster,Speaker_ID\n"
                "0,1,0,Unknown\n"
                "1,2,1,Unknown\n"
                "2,3,2,\n",
                encoding="utf-8",
            )
            self.assertEqual(
                read_pipeline_csv(path),
                [
                    SpeakerTurn(0, 1, "cluster:0"),
                    SpeakerTurn(1, 2, "cluster:1"),
                    SpeakerTurn(2, 3, "cluster:2"),
                ],
            )

    def test_overlapping_unassigned_rows_remain_separate_activity(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "unassigned.csv"
            path.write_text(
                "Start_Seconds,End_Seconds,Cluster,Speaker_ID\n"
                "0,2,,Unknown\n"
                "1,2,,Unknown\n"
            )
            hypothesis = read_pipeline_csv(path)
            self.assertEqual(len({turn.speaker for turn in hypothesis}), 2)
            report = score_diarization(
                [SpeakerTurn(0, 2, "A"), SpeakerTurn(1, 2, "B")], hypothesis
            )
            self.assertEqual(report["missed_speaker_seconds"], 0)
            self.assertEqual(report["speaker_confusion_seconds"], 3)
            self.assertEqual(report["unassigned_hypothesis_speaker_seconds"], 3)
            self.assertEqual(report["der"], 1)

    def test_overlap_can_have_one_correct_mapping_and_one_confusion(self):
        reference = [
            SpeakerTurn(0, 4, "A"),
            SpeakerTurn(2, 6, "B"),
            SpeakerTurn(6, 12, "C"),
        ]
        hypothesis = [SpeakerTurn(0, 4, "X"), SpeakerTurn(2, 12, "Y")]
        report = score_diarization(reference, hypothesis)
        self.assertEqual(report["speaker_mapping"], {"X": "A", "Y": "C"})
        self.assertEqual(report["missed_speaker_seconds"], 0)
        self.assertEqual(report["false_alarm_speaker_seconds"], 0)
        self.assertEqual(report["speaker_confusion_seconds"], 4)
        self.assertEqual(report["reference_speaker_seconds"], 14)
        self.assertAlmostEqual(report["der"], 4 / 14)

    def test_cli_writes_parseable_report(self):
        from scripts.evaluate_diarization import main

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            reference = root / "reference.rttm"
            hypothesis = root / "hypothesis.csv"
            output = root / "report.json"
            reference.write_text(
                "SPEAKER one 1 0.000 1.000 <NA> <NA> ref <NA> <NA>\n",
                encoding="utf-8",
            )
            hypothesis.write_text(
                "Start_Seconds,End_Seconds,Speaker_ID\n0,1,hyp\n",
                encoding="utf-8",
            )
            import sys

            original = sys.argv
            try:
                sys.argv = [
                    "evaluate_diarization",
                    "--reference",
                    str(reference),
                    "--hypothesis",
                    str(hypothesis),
                    "--output",
                    str(output),
                    "--channel",
                    "1",
                ]
                self.assertEqual(main(), 0)
            finally:
                sys.argv = original
            report = json.loads(output.read_text())
            self.assertEqual(report["der"], 0)
            self.assertEqual(report["channel_filter"], "1")

    def test_bundled_overlap_fixture_has_zero_der(self):
        root = Path(__file__).parents[1]
        report = score_diarization(
            read_rttm(
                root / "examples/diarization-reference.rttm", uri="synthetic-meeting"
            ),
            read_pipeline_csv(root / "examples/diarization-hypothesis.csv"),
        )
        report["recording_id_filter"] = "synthetic-meeting"
        report["channel_filter"] = None
        expected = json.loads(
            (root / "examples/diarization-example-report.json").read_text(
                encoding="utf-8"
            )
        )
        self.assertEqual(report, expected)


if __name__ == "__main__":
    unittest.main()
