import json
import os
import subprocess
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import soundfile as sf

from tinyasr_backend import (
    CONTEXT_PHRASES_ENV,
    _iter_audio_chunks,
    load_context_phrases,
    normalize_context_phrases,
    transcribe_many_with_tinyasr,
    transcribe_with_tinyasr,
    words_to_segments,
)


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
            [
                segment["text"]
                for segment in words_to_segments(words, max_seconds=10, pause_seconds=2)
            ],
            ["0 1", "2 3"],
        )

    def test_splits_before_a_word_would_cross_the_maximum_duration(self):
        words = [
            {"text": "first", "start": 0.0, "end": 9.5},
            {"text": "second", "start": 9.6, "end": 10.2},
        ]

        segments = words_to_segments(words, max_seconds=10, pause_seconds=2)

        self.assertEqual([segment["text"] for segment in segments], ["first", "second"])
        self.assertTrue(
            all(segment["end"] - segment["start"] <= 10 for segment in segments)
        )

    def test_empty_input_returns_no_segments(self):
        self.assertEqual(words_to_segments([]), [])

    def test_rejects_bad_times_and_word_shapes(self):
        bad_words = [
            ["not an object"],
            [{"text": "bad", "start": True, "end": 1.0}],
            [{"text": "bad", "start": 2.0, "end": 1.0}],
            [{"text": "bad", "start": float("nan"), "end": 1.0}],
            [
                {"text": "first", "start": 1.0, "end": 2.0},
                {"text": "second", "start": 0.5, "end": 1.5},
            ],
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

    def _write_audio(
        self, folder: Path, name: str, samples: np.ndarray, sample_rate: int = 16_000
    ) -> Path:
        audio = folder / name
        sf.write(audio, samples, sample_rate, subtype="FLOAT")
        return audio

    def test_context_phrases_are_normalized_and_bounded(self):
        self.assertEqual(
            normalize_context_phrases(
                ["  OpenTelemetry ", "opentelemetry", "Kubernetes"]
            ),
            ["OpenTelemetry", "Kubernetes"],
        )
        for phrases in (
            "one phrase",
            [""],
            ["x" * 257],
            ["line\nbreak"],
            ["line\u0085break"],
            ["\ud800"],
            ["x"] * 65,
            ["é"] * 4097,
            [None],
        ):
            with (
                self.subTest(phrases=phrases),
                self.assertRaises((TypeError, ValueError)),
            ):
                normalize_context_phrases(phrases)

    def test_context_file_requires_a_bounded_json_string_array(self):
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary)
            context = folder / "context.json"
            context.write_text('["Northstar DB", "Kubernetes"]', encoding="utf-8")
            self.assertEqual(
                load_context_phrases(context), ["Northstar DB", "Kubernetes"]
            )
            context.write_text('{"term": "value"}', encoding="utf-8")
            with self.assertRaisesRegex(TypeError, "JSON array"):
                load_context_phrases(context)
            context.write_bytes(b" " * (16 * 1024 + 1))
            with self.assertRaisesRegex(ValueError, "16384-byte limit"):
                load_context_phrases(context)

    def test_context_phrases_reach_only_the_local_worker_environment(self):
        with self._temporary_directory() as temporary:
            folder = Path(temporary)
            audio = self._write_audio(
                folder, "input.wav", np.array([0.25], dtype=np.float32)
            )
            model, vad = folder / "model.tzf", folder / "vad.onnx"
            model.touch()
            vad.touch()
            captured = folder / "context.json"
            worker = self._write_worker(
                folder,
                "import json, os\n"
                f"open({str(captured)!r}, 'w', encoding='utf-8').write(os.environ.get({CONTEXT_PHRASES_ENV!r}, 'missing'))\n"
                "print(json.dumps({'words': []}))\n",
            )

            transcribe_with_tinyasr(
                audio,
                language="en",
                asr_model=model,
                vad_model=vad,
                worker=worker,
                context_phrases=["Causal Forest", "PostgreSQL"],
            )
            self.assertEqual(
                json.loads(captured.read_text(encoding="utf-8")),
                ["Causal Forest", "PostgreSQL"],
            )

    def test_ambient_context_environment_is_removed_when_no_phrases_are_given(self):
        with self._temporary_directory() as temporary:
            folder = Path(temporary)
            audio = self._write_audio(
                folder, "input.wav", np.array([0.25], dtype=np.float32)
            )
            model, vad = folder / "model.tzf", folder / "vad.onnx"
            model.touch()
            vad.touch()
            captured = folder / "context.txt"
            worker = self._write_worker(
                folder,
                "import json, os\n"
                f"open({str(captured)!r}, 'w', encoding='utf-8').write(json.dumps(os.environ.get({CONTEXT_PHRASES_ENV!r})))\n"
                "print(json.dumps({'words': []}))\n",
            )

            with patch.dict(os.environ, {CONTEXT_PHRASES_ENV: '["ambient"]'}):
                transcribe_with_tinyasr(
                    audio,
                    language="en",
                    asr_model=model,
                    vad_model=vad,
                    worker=worker,
                )
            self.assertEqual(captured.read_text(encoding="utf-8"), "null")

    def test_sends_resampled_float_audio_and_reads_worker_segments(self):
        with self._temporary_directory() as temporary:
            folder = Path(temporary)
            audio = self._write_audio(
                folder, "input.wav", np.array([0.25, -0.25], dtype=np.float32)
            )
            model = folder / "model.tzf"
            vad = folder / "vad.onnx"
            lid = folder / "tinylid.bin"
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
            audio = self._write_audio(
                folder, "in.wav", np.array([0.1], dtype=np.float32)
            )
            model, vad, lid = (
                folder / name for name in ("asr.tzf", "vad.onnx", "lid.bin")
            )
            for path in (model, vad, lid):
                path.touch()
            worker = self._write_worker(
                folder,
                "import json, sys\n"
                "assert sys.argv[-1].endswith('lid.bin')\n"
                "print(json.dumps({'language': 'es', 'language_probability': 0.91, 'words': []}))\n",
            )
            with self.assertRaisesRegex(ValueError, "requires the optional TinyLID"):
                transcribe_with_tinyasr(
                    audio,
                    language="auto",
                    asr_model=model,
                    vad_model=vad,
                    worker=worker,
                )
            result = transcribe_with_tinyasr(
                audio,
                language="auto",
                asr_model=model,
                vad_model=vad,
                language_id_model=lid,
                worker=worker,
            )
            self.assertEqual(result, [])

    def test_rejects_tinylid_model_for_explicit_language(self):
        with self._temporary_directory() as temporary:
            folder = Path(temporary)
            audio = self._write_audio(
                folder, "in.wav", np.array([0.1], dtype=np.float32)
            )
            model, vad, lid = (
                folder / name for name in ("asr.tzf", "vad.onnx", "lid.bin")
            )
            for path in (model, vad, lid):
                path.touch()
            with self.assertRaisesRegex(ValueError, "only used with language='auto'"):
                transcribe_with_tinyasr(
                    audio,
                    language="en",
                    asr_model=model,
                    vad_model=vad,
                    language_id_model=lid,
                )

    def test_batch_worker_loads_once_and_returns_ordered_results(self):
        with self._temporary_directory() as temporary:
            folder = Path(temporary)
            audio_files = [
                self._write_audio(
                    folder, f"input-{index}.wav", np.full(32, value, dtype=np.float32)
                )
                for index, value in enumerate((0.25, -0.25))
            ]
            model, vad = folder / "model.tzf", folder / "vad.onnx"
            model.touch()
            vad.touch()
            startup_file = folder / "startup.txt"
            worker = self._write_worker(
                folder,
                "import json, pathlib, struct, sys\n"
                f"pathlib.Path({str(startup_file)!r}).write_text('loaded')\n"
                "source = sys.stdin.buffer\n"
                "print(json.dumps({'type': 'ready', 'model_load_seconds': 0.25}), flush=True)\n"
                "while True:\n"
                "    marker = source.read(4)\n"
                "    if not marker: break\n"
                "    assert struct.unpack('<I', marker)[0] == 0xffffffff\n"
                "    samples = 0\n"
                "    while True:\n"
                "        header = source.read(4)\n"
                "        count = struct.unpack('<I', header)[0]\n"
                "        if count == 0: break\n"
                "        data = source.read(count * 4)\n"
                "        assert len(data) == count * 4\n"
                "        samples += count\n"
                "    print(json.dumps({'type': 'result', 'language': sys.argv[3], 'elapsed_seconds': samples / 1000, 'words': [{'text': str(samples), 'start': 0.0, 'end': 0.1, 'join': False}]}), flush=True)\n",
            )

            result = transcribe_many_with_tinyasr(
                audio_files,
                language="en",
                asr_model=model,
                vad_model=vad,
                worker=worker,
            )

            self.assertEqual(startup_file.read_text(encoding="utf-8"), "loaded")
            self.assertEqual(len(result.segments), 2)
            self.assertEqual(
                [segments[0]["text"] for segments in result.segments], ["32", "32"]
            )
            self.assertEqual(result.model_load_seconds, 0.25)
            self.assertEqual(result.inference_seconds, [0.032, 0.032])
            self.assertGreater(result.process_seconds, 0)

    def test_batch_worker_rejects_automatic_language_and_empty_batch(self):
        with self._temporary_directory() as temporary:
            folder = Path(temporary)
            model, vad = folder / "model.tzf", folder / "vad.onnx"
            model.touch()
            vad.touch()
            with self.assertRaisesRegex(ValueError, "explicit TinyASR language"):
                transcribe_many_with_tinyasr(
                    [folder / "missing.wav"],
                    language="auto",
                    asr_model=model,
                    vad_model=vad,
                )
            with self.assertRaisesRegex(ValueError, "at least one"):
                transcribe_many_with_tinyasr(
                    [], language="en", asr_model=model, vad_model=vad
                )

    def test_surfaces_worker_errors_without_hiding_the_reason(self):
        with self._temporary_directory() as temporary:
            folder = Path(temporary)
            audio = self._write_audio(
                folder, "input.wav", np.array([0.25], dtype=np.float32)
            )
            model = folder / "model.tzf"
            vad = folder / "vad.onnx"
            model.touch()
            vad.touch()
            worker = self._write_worker(
                folder, "import sys\nsys.stderr.write('model mismatch')\nsys.exit(2)\n"
            )

            with self.assertRaisesRegex(RuntimeError, "model mismatch"):
                transcribe_with_tinyasr(
                    audio,
                    language="en",
                    asr_model=model,
                    vad_model=vad,
                    worker=worker,
                )

    def test_timeout_stops_a_worker_that_does_not_finish(self):
        with self._temporary_directory() as temporary:
            folder = Path(temporary)
            audio = self._write_audio(
                folder, "input.wav", np.array([0.25], dtype=np.float32)
            )
            model, vad = folder / "model.tzf", folder / "vad.onnx"
            model.touch()
            vad.touch()
            pid_file = folder / "worker.pid"
            worker = self._write_worker(
                folder,
                f"import os, sys, time\n"
                f"open({str(pid_file)!r}, 'w').write(str(os.getpid()))\n"
                "sys.stdin.buffer.read()\n"
                "time.sleep(5)\n",
            )

            with self.assertRaises(subprocess.TimeoutExpired):
                transcribe_with_tinyasr(
                    audio,
                    language="en",
                    asr_model=model,
                    vad_model=vad,
                    worker=worker,
                    timeout_seconds=1,
                )

            with self.assertRaises(ProcessLookupError):
                os.kill(int(pid_file.read_text(encoding="utf-8")), 0)
            self.assertFalse(
                any(
                    thread.name == "tinyasr-audio-feeder"
                    for thread in threading.enumerate()
                )
            )

    def test_timeout_stops_a_worker_that_does_not_read_audio(self):
        with self._temporary_directory() as temporary:
            folder = Path(temporary)
            audio = self._write_audio(
                folder, "long.wav", np.zeros(1_000_000, dtype=np.float32)
            )
            model, vad = folder / "model.tzf", folder / "vad.onnx"
            model.touch()
            vad.touch()
            pid_file = folder / "worker.pid"
            worker = self._write_worker(
                folder,
                f"import os, time\n"
                f"open({str(pid_file)!r}, 'w').write(str(os.getpid()))\n"
                "time.sleep(5)\n",
            )

            with self.assertRaises(subprocess.TimeoutExpired):
                transcribe_with_tinyasr(
                    audio,
                    language="en",
                    asr_model=model,
                    vad_model=vad,
                    worker=worker,
                    timeout_seconds=1,
                )

            with self.assertRaises(ProcessLookupError):
                os.kill(int(pid_file.read_text(encoding="utf-8")), 0)
            self.assertFalse(
                any(
                    thread.name == "tinyasr-audio-feeder"
                    for thread in threading.enumerate()
                )
            )

    def test_streaming_rejects_nonfinite_audio_samples(self):
        with self._temporary_directory() as temporary:
            folder = Path(temporary)
            audio = self._write_audio(
                folder, "input.wav", np.array([float("nan")], dtype=np.float32)
            )
            model, vad = folder / "model.tzf", folder / "vad.onnx"
            model.touch()
            vad.touch()
            worker = self._write_worker(
                folder,
                "import json\nprint(json.dumps({'words': []}))\n",
            )

            with self.assertRaisesRegex(ValueError, "non-finite"):
                transcribe_with_tinyasr(
                    audio,
                    language="en",
                    asr_model=model,
                    vad_model=vad,
                    worker=worker,
                )

    def test_audio_reader_resamples_and_yields_bounded_mono_chunks(self):
        with self._temporary_directory() as temporary:
            folder = Path(temporary)
            times = np.arange(48_000, dtype=np.float32) / 48_000
            mono = (0.3 * np.sin(2 * np.pi * 440 * times)).astype(np.float32)
            stereo = np.column_stack((mono, mono))
            audio = self._write_audio(folder, "stereo.wav", stereo, sample_rate=48_000)

            chunks = list(_iter_audio_chunks(audio, chunk_frames=4096))

        import soxr

        np.testing.assert_allclose(
            np.concatenate(chunks),
            soxr.resample(mono, 48_000, 16_000, quality="HQ"),
            rtol=1e-5,
            atol=1e-6,
        )
        self.assertEqual(sum(chunk.size for chunk in chunks), 16_000)
        self.assertGreater(len(chunks), 1)
        self.assertLess(max(chunk.size for chunk in chunks), 16_000)
        self.assertTrue(
            all(chunk.ndim == 1 and chunk.dtype == np.dtype("<f4") for chunk in chunks)
        )

    def test_audio_reader_rejects_invalid_source_samples_before_resampling(self):
        with self._temporary_directory() as temporary:
            folder = Path(temporary)
            for sample_rate in (16_000, 48_000):
                for value, message in (
                    (float("nan"), "non-finite"),
                    (1.2, "range -1 to 1"),
                ):
                    audio = self._write_audio(
                        folder,
                        f"invalid-{sample_rate}-{message}.wav",
                        np.array([value], dtype=np.float32),
                        sample_rate=sample_rate,
                    )
                    with (
                        self.subTest(sample_rate=sample_rate, value=value),
                        self.assertRaisesRegex(ValueError, message),
                    ):
                        list(_iter_audio_chunks(audio))


if __name__ == "__main__":
    unittest.main()
