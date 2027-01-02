from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import soundfile as sf

from scripts.evaluate_recorded_speech import (
    _write_json_atomically,
    evaluate,
    get_parser,
    load_manifest,
    paired_bootstrap_interval,
)
from tinyasr_backend import TinyASRBatchResult


class RecordedSpeechEvaluationTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.audio_root = self.root / "audio"
        self.audio_root.mkdir()
        self.manifest = self.root / "manifest.jsonl"
        self._write_pair("turn-1", "The quick brown fox", "The quick brown fox")
        self._write_pair("turn-2", "A second example", "A second example")

    def tearDown(self) -> None:
        self.temp.cleanup()

    def _write_audio(self, relative: str) -> Path:
        path = self.audio_root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        sf.write(path, [0.0] * 1_600, 16_000, format="WAV")
        return path

    def _write_pair(self, turn_id: str, baseline: str, candidate: str) -> None:
        rows = []
        for variant, name in (("baseline", "base"), ("candidate", "candidate")):
            relative = f"{name}/{turn_id}.wav"
            self._write_audio(relative)
            rows.append({
                "turn_id": turn_id,
                "variant": variant,
                "audio": relative,
                "reference": baseline if variant == "baseline" else candidate,
            })
        previous = self.manifest.read_text(encoding="utf-8") if self.manifest.exists() else ""
        self.manifest.write_text(
            previous + "".join(json.dumps(row) + "\n" for row in rows),
            encoding="utf-8",
        )

    def test_load_manifest_requires_complete_paired_turns_and_sorts_rows(self) -> None:
        rows, manifest, audio_root = load_manifest(
            self.manifest, self.audio_root, "baseline", "candidate"
        )
        self.assertEqual(manifest, self.manifest.resolve())
        self.assertEqual(audio_root, self.audio_root.resolve())
        self.assertEqual(
            [(row["turn_id"], row["variant"]) for row in rows],
            [
                ("turn-1", "baseline"),
                ("turn-1", "candidate"),
                ("turn-2", "baseline"),
                ("turn-2", "candidate"),
            ],
        )
        self.assertEqual(rows[0]["audio_seconds"], 0.1)

    def test_rejects_incomplete_pair_and_mismatched_reference(self) -> None:
        records = [json.loads(line) for line in self.manifest.read_text().splitlines()]
        self.manifest.write_text(json.dumps(records[0]) + "\n", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "every turn"):
            load_manifest(self.manifest, self.audio_root, "baseline", "candidate")
        self.manifest.write_text("", encoding="utf-8")
        self._write_pair("turn-1", "same words", "different words")
        with self.assertRaisesRegex(ValueError, "references do not match"):
            load_manifest(self.manifest, self.audio_root, "baseline", "candidate")

    def test_rejects_path_traversal_and_symbolic_link_audio(self) -> None:
        records = [json.loads(line) for line in self.manifest.read_text().splitlines()]
        records[0]["audio"] = "../outside.wav"
        self.manifest.write_text("\n".join(json.dumps(row) for row in records) + "\n")
        with self.assertRaisesRegex(ValueError, "unsafe"):
            load_manifest(self.manifest, self.audio_root, "baseline", "candidate")
        records[0]["audio"] = "base/turn-1.wav"
        original = self.audio_root / records[0]["audio"]
        target = self.audio_root / "real.wav"
        target.write_bytes(original.read_bytes())
        original.unlink()
        original.symlink_to(target)
        self.manifest.write_text("\n".join(json.dumps(row) for row in records) + "\n")
        with self.assertRaisesRegex(ValueError, "symbolic link"):
            load_manifest(self.manifest, self.audio_root, "baseline", "candidate")

    def test_rejects_duplicate_rows_and_invalid_variant_types(self) -> None:
        records = [json.loads(line) for line in self.manifest.read_text().splitlines()]
        records.append(records[0])
        self.manifest.write_text("\n".join(json.dumps(row) for row in records) + "\n")
        with self.assertRaisesRegex(ValueError, "duplicate"):
            load_manifest(self.manifest, self.audio_root, "baseline", "candidate")
        records[0]["variant"] = []
        self.manifest.write_text("\n".join(json.dumps(row) for row in records[:4]) + "\n")
        with self.assertRaisesRegex(ValueError, "unexpected variant"):
            load_manifest(self.manifest, self.audio_root, "baseline", "candidate")

    def test_paired_bootstrap_is_reproducible_and_keeps_turns_paired(self) -> None:
        rows = [
            {"turn_id": "one", "variant": "baseline", "word_errors": 2, "reference_words": 10},
            {"turn_id": "one", "variant": "candidate", "word_errors": 0, "reference_words": 10},
            {"turn_id": "two", "variant": "baseline", "word_errors": 1, "reference_words": 10},
            {"turn_id": "two", "variant": "candidate", "word_errors": 2, "reference_words": 10},
        ]
        first = paired_bootstrap_interval(rows, "baseline", "candidate", replicates=500, seed=7)
        second = paired_bootstrap_interval(rows, "baseline", "candidate", replicates=500, seed=7)
        self.assertEqual(first, second)
        self.assertIsNotNone(first)
        self.assertIsNone(paired_bootstrap_interval(rows[:2], "baseline", "candidate"))
        with self.assertRaisesRegex(ValueError, "at least 100"):
            paired_bootstrap_interval(rows, "baseline", "candidate", replicates=99)

    def test_evaluation_uses_local_batch_worker_and_omits_text_and_paths(self) -> None:
        model = self.root / "model.tzf"
        vad = self.root / "vad.onnx"
        worker = self.root / "worker"
        for path in (model, vad, worker):
            path.write_bytes(path.name.encode())
        args = get_parser().parse_args([
            "--manifest", str(self.manifest),
            "--audio-root", str(self.audio_root),
            "--language", "en",
            "--asr-model", str(model),
            "--vad-model", str(vad),
            "--worker", str(worker),
            "--tinyasr-source-revision", "a" * 40,
            "--output", str(self.root / "report.json"),
            "--bootstrap-replicates", "200",
        ])
        batch_results = [
            TinyASRBatchResult(
                segments=[[{"start": 0.0, "end": 1.0, "text": "the quick brown fox"}],
                          [{"start": 0.0, "end": 1.0, "text": "a second sample"}]],
                model_load_seconds=0.2,
                inference_seconds=[0.1, 0.2],
                process_seconds=0.6,
            ),
            TinyASRBatchResult(
                segments=[[{"start": 0.0, "end": 1.0, "text": "the quick brown fox"}],
                          [{"start": 0.0, "end": 1.0, "text": "a second example"}]],
                model_load_seconds=0.2,
                inference_seconds=[0.11, 0.21],
                process_seconds=0.61,
            ),
        ]
        with (
            patch("scripts.evaluate_recorded_speech.transcribe_many_with_tinyasr", side_effect=batch_results) as transcribe,
            patch("scripts.evaluate_recorded_speech.get_tinyasr_source_revision", return_value="a" * 40),
        ):
            report = evaluate(args)
        self.assertEqual(transcribe.call_count, 2)
        self.assertEqual(report["pairing"]["turns"], 2)
        self.assertEqual(report["variants"]["baseline"]["word_errors"], 1)
        self.assertEqual(report["variants"]["candidate"]["wer"], 0)
        self.assertEqual(report["pairing"]["candidate_minus_baseline_wer_percentage_points"], -14.285714)
        self.assertEqual(report["examples"][3]["word_errors"], 0)
        serialized = json.dumps(report)
        self.assertNotIn("The quick brown fox", serialized)
        self.assertNotIn(str(self.audio_root), serialized)
        self.assertNotIn("the quick brown fox", serialized)

    def test_atomic_report_write_rejects_symlinks(self) -> None:
        target = self.root / "target.json"
        link = self.root / "report.json"
        target.write_text("original", encoding="utf-8")
        link.symlink_to(target)
        with self.assertRaisesRegex(ValueError, "symbolic link"):
            _write_json_atomically(link, {"status": "ok"})
        self.assertEqual(target.read_text(encoding="utf-8"), "original")


if __name__ == "__main__":
    unittest.main()
