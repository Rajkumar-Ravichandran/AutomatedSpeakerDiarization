import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from tinyasr_backend import transcribe_with_tinyasr, words_to_segments


class TinyAsrSegmentationTests(unittest.TestCase):
    def test_groups_words_until_sentence_end_and_keeps_spaces(self):
        words = [
            {"text": "This", "start": 0.0, "end": 0.2, "join": False},
            {"text": "is", "start": 0.22, "end": 0.35, "join": False},
            {"text": "clear.", "start": 0.4, "end": 0.8, "join": False},
            {"text": "Next", "start": 1.0, "end": 1.3, "join": False},
        ]

        self.assertEqual(
            words_to_segments(words),
            [
                {"start": 0.0, "end": 0.8, "text": "This is clear."},
                {"start": 1.0, "end": 1.3, "text": "Next"},
            ],
        )

    def test_splits_on_pause_and_preserves_joined_script_tokens(self):
        words = [
            {"text": "नम", "start": 0.0, "end": 0.2, "join": False},
            {"text": "स्ते", "start": 0.2, "end": 0.4, "join": True},
            {"text": "there", "start": 1.5, "end": 1.9, "join": False},
        ]

        self.assertEqual(
            words_to_segments(words),
            [
                {"start": 0.0, "end": 0.4, "text": "नमस्ते"},
                {"start": 1.5, "end": 1.9, "text": "there"},
            ],
        )

    def test_splits_long_runs_at_the_maximum_duration(self):
        words = [
            {"text": str(index), "start": index * 5.0, "end": index * 5.0 + 4.0}
            for index in range(4)
        ]

        self.assertEqual(
            [segment["text"] for segment in words_to_segments(
                words, max_seconds=10, pause_seconds=2
            )],
            ["0 1", "2 3"],
        )

    def test_splits_before_a_word_would_cross_the_maximum_duration(self):
        words = [
            {"text": "first", "start": 0.0, "end": 9.5},
            {"text": "second", "start": 9.6, "end": 10.2},
        ]

        segments = words_to_segments(words, max_seconds=10, pause_seconds=2)

        self.assertEqual([segment["text"] for segment in segments], ["first", "second"])
        self.assertTrue(all(segment["end"] - segment["start"] <= 10 for segment in segments))

    def test_empty_input_returns_no_segments(self):
        self.assertEqual(words_to_segments([]), [])

    def test_rejects_bad_times_and_word_shapes(self):
        bad_words = [
            ["not an object"],
            [{"text": "bad", "start": True, "end": 1.0}],
            [{"text": "bad", "start": 2.0, "end": 1.0}],
            [{"text": "bad", "start": float("nan"), "end": 1.0}],
            [{"text": "first", "start": 1.0, "end": 2.0}, {"text": "second", "start": 0.5, "end": 1.5}],
            [{"text": "bad", "start": 0.0, "end": 1.0, "join": "false"}],
        ]
        for words in bad_words:
            with self.subTest(words=words), self.assertRaises((TypeError, ValueError)):
                words_to_segments(words)

    def test_rejects_invalid_grouping_limits(self):
        with self.assertRaises(ValueError):
            words_to_segments([], pause_seconds=float("inf"))
        with self.assertRaises(ValueError):
            words_to_segments([], max_seconds=0)


class TinyAsrWorkerTests(unittest.TestCase):
    def _temporary_directory(self):
        root = Path(__file__).resolve().parents[1] / "test-tmp"
        root.mkdir(exist_ok=True)
        return tempfile.TemporaryDirectory(dir=root)

    def _write_worker(self, folder: Path, body: str) -> Path:
        worker = folder / "tinyasr-worker-test"
        worker.write_text(f"#!/usr/bin/env python3\n{body}", encoding="utf-8")
        worker.chmod(0o755)
        return worker

    def test_sends_resampled_float_audio_and_reads_worker_segments(self):
        with self._temporary_directory() as temporary:
            folder = Path(temporary)
            audio = folder / "input.aiff"
            model = folder / "model.tzf"
            vad = folder / "vad.onnx"
            lid = folder / "tinylid.bin"
            audio.touch()
            model.touch()
            vad.touch()
            lid.touch()
            worker = self._write_worker(
                folder,
                "import json, sys\n"
                "data = sys.stdin.buffer.read()\n"
                "assert len(data) == 8\n"
                "print(json.dumps({'language': 'en', 'language_probability': 0.98, 'words': ["
                "{'text': 'Offline.', 'start': 0.0, 'end': 0.5, 'join': False}]}))\n",
            )

            with patch(
                "librosa.load",
                return_value=(np.array([0.25, -0.25], dtype=np.float32), 16_000),
            ):
                result = transcribe_with_tinyasr(
                    audio,
                    language="en",
                    asr_model=model,
                    vad_model=vad,
                    worker=worker,
                )

        self.assertEqual(result, [{"start": 0.0, "end": 0.5, "text": "Offline."}])

    def test_auto_mode_requires_and_passes_the_tinylid_model(self):
        with self._temporary_directory() as temporary:
            folder = Path(temporary)
            audio, model, vad, lid = (folder / name for name in ("in.wav", "asr.tzf", "vad.onnx", "lid.bin"))
            for path in (audio, model, vad, lid):
                path.touch()
            worker = self._write_worker(
                folder,
                "import json, sys\n"
                "assert sys.argv[-1].endswith('lid.bin')\n"
                "print(json.dumps({'language': 'es', 'language_probability': 0.91, 'words': []}))\n",
            )
            with patch("librosa.load", return_value=(np.array([0.1], dtype=np.float32), 16_000)):
                with self.assertRaisesRegex(ValueError, "requires the optional TinyLID"):
                    transcribe_with_tinyasr(audio, language="auto", asr_model=model, vad_model=vad, worker=worker)
                result = transcribe_with_tinyasr(
                    audio, language="auto", asr_model=model, vad_model=vad,
                    language_id_model=lid, worker=worker,
                )
            self.assertEqual(result, [])

    def test_rejects_tinylid_model_for_explicit_language(self):
        with self._temporary_directory() as temporary:
            folder = Path(temporary)
            audio, model, vad, lid = (folder / name for name in ("in.wav", "asr.tzf", "vad.onnx", "lid.bin"))
            for path in (audio, model, vad, lid):
                path.touch()
            with self.assertRaisesRegex(ValueError, "only used with language='auto'"):
                transcribe_with_tinyasr(
                    audio, language="en", asr_model=model, vad_model=vad, language_id_model=lid
                )

    def test_surfaces_worker_errors_without_hiding_the_reason(self):
        with self._temporary_directory() as temporary:
            folder = Path(temporary)
            audio = folder / "input.wav"
            model = folder / "model.tzf"
            vad = folder / "vad.onnx"
            audio.touch()
            model.touch()
            vad.touch()
            worker = self._write_worker(folder, "import sys\nsys.stderr.write('model mismatch')\nsys.exit(2)\n")

            with (
                patch(
                    "librosa.load",
                    return_value=(np.array([0.25], dtype=np.float32), 16_000),
                ),
                self.assertRaisesRegex(RuntimeError, "model mismatch"),
            ):
                transcribe_with_tinyasr(
                    audio,
                    language="en",
                    asr_model=model,
                    vad_model=vad,
                    worker=worker,
                )


if __name__ == "__main__":
    unittest.main()
