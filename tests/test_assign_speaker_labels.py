import importlib.util
import subprocess
import sys
import tempfile
import unittest
from contextlib import nullcontext
from pathlib import Path
from types import ModuleType
from unittest.mock import Mock, patch

import numpy as np


def load_assign_speaker_labels():
    """Load the helper while stubbing unrelated, optional pipeline dependencies."""
    def module(name, **attributes):
        result = ModuleType(name)
        result.__dict__.update(attributes)
        return result

    def cosine_similarity(left, right):
        left_norm = np.linalg.norm(left, axis=1, keepdims=True)
        right_norm = np.linalg.norm(right, axis=1, keepdims=True)
        return (left / left_norm) @ (right / right_norm).T

    pyannote = module("pyannote")
    pyannote.__path__ = []
    speechbrain = module("speechbrain")
    speechbrain.__path__ = []
    speechbrain_inference = module("speechbrain.inference")
    speechbrain_inference.__path__ = []
    sklearn = module("sklearn")
    sklearn.__path__ = []
    sklearn_cluster = module("sklearn.cluster", KMeans=object)
    sklearn_metrics = module("sklearn.metrics")
    sklearn_metrics.__path__ = []
    fake_modules = {
        "librosa": module("librosa"),
        "pandas": module("pandas", DataFrame=object),
        "soundfile": module("soundfile"),
        "torch": module("torch"),
        "faster_whisper": module("faster_whisper", WhisperModel=object),
        "pyannote": pyannote,
        "pyannote.audio": module("pyannote.audio", Audio=object),
        "pyannote.core": module("pyannote.core", Segment=object),
        "speechbrain": speechbrain,
        "speechbrain.inference": speechbrain_inference,
        "speechbrain.inference.classifiers": module(
            "speechbrain.inference.classifiers", EncoderClassifier=object
        ),
        "speechbrain.pretrained": module("speechbrain.pretrained", EncoderClassifier=object),
        "sklearn": sklearn,
        "sklearn.cluster": sklearn_cluster,
        "sklearn.metrics": sklearn_metrics,
        "sklearn.metrics.pairwise": module(
            "sklearn.metrics.pairwise", cosine_similarity=cosine_similarity
        ),
    }
    spec = importlib.util.spec_from_file_location(
        "speaker_identification_under_test", "speaker_identification.py"
    )
    loaded_module = importlib.util.module_from_spec(spec)
    with patch.dict(sys.modules, fake_modules):
        spec.loader.exec_module(loaded_module)
        loaded_module.load_pipeline_dependencies()
    return loaded_module


class AssignSpeakerLabelsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.pipeline = load_assign_speaker_labels()
        cls.assign_speaker_labels = staticmethod(cls.pipeline.assign_speaker_labels)

    def test_rejects_empty_known_speaker_references(self):
        with self.assertRaisesRegex(ValueError, "at least one known-speaker embedding"):
            self.assign_speaker_labels({0: np.array([1.0, 0.0])}, {})

    def test_cli_help_runs_without_model_stack_installed(self):
        script = Path(__file__).parents[1] / "speaker_identification.py"
        result = subprocess.run(
            [sys.executable, str(script), "--help"],
            check=False,
            capture_output=True,
            text=True,
        )

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("--audio", result.stdout)
        self.assertIn("--speaker-ref", result.stdout)

    def test_cli_rejects_nonpositive_or_nonfinite_tinyasr_timeout_during_parsing(self):
        for timeout in ("0", "-1", "nan", "inf"):
            with self.subTest(timeout=timeout), patch.object(
                sys,
                "argv",
                [
                    "speaker_identification.py",
                    "--audio",
                    "meeting.wav",
                    "--backend",
                    "tinyasr",
                    "--tinyasr-model",
                    "model.tzf",
                    "--tinyasr-vad",
                    "vad.onnx",
                    "--tinyasr-timeout-seconds",
                    timeout,
                ],
            ), self.assertRaises(SystemExit) as raised:
                self.pipeline.main()
            self.assertEqual(raised.exception.code, 2)

    def test_cli_runs_one_local_tinyasr_recording_and_writes_csv(self):
        with tempfile.TemporaryDirectory() as directory:
            audio = Path(directory) / "meeting.wav"
            output = Path(directory) / "meeting.csv"
            context = Path(directory) / "context.json"
            context.write_text('["Ada Lovelace", "OpenTelemetry"]', encoding="utf-8")
            audio.touch()
            frame = Mock()
            model_loader = Mock()
            with (
                patch.object(self.pipeline, "load_pipeline_dependencies"),
                patch.object(self.pipeline, "EncoderClassifier", model_loader),
                patch.object(self.pipeline, "load_known_speaker_embeddings", return_value={}),
                patch.object(self.pipeline, "run_pipeline", return_value=(frame, 4, None, {})) as run,
                patch.object(
                    sys,
                    "argv",
                    [
                        "speaker_identification.py",
                        "--audio", str(audio),
                        "--backend", "tinyasr",
                        "--tinyasr-model", "model.tzf",
                        "--tinyasr-vad", "vad.onnx",
                        "--tinyasr-timeout-seconds", "5400",
                        "--tinyasr-context-file", str(context),
                        "--output", str(output),
                    ],
                ),
            ):
                self.pipeline.main()

        model_loader.from_hparams.assert_called_once()
        run.assert_called_once()
        self.assertEqual(run.call_args.args[0], str(audio))
        self.assertEqual(run.call_args.kwargs["transcription_backend"], "tinyasr")
        self.assertEqual(run.call_args.kwargs["tinyasr_model_path"], "model.tzf")
        self.assertEqual(run.call_args.kwargs["tinyasr_vad_path"], "vad.onnx")
        self.assertEqual(run.call_args.kwargs["tinyasr_timeout_seconds"], 5400)
        self.assertEqual(
            run.call_args.kwargs["tinyasr_context_phrases"],
            ["Ada Lovelace", "OpenTelemetry"],
        )
        frame.to_csv.assert_called_once_with(str(output), index=False)

    def test_segment_embedding_uses_the_existing_resampled_waveform_crop(self):
        class FakeTensor:
            def __init__(self, values):
                self.values = np.asarray(values)

            @property
            def shape(self):
                return self.values.shape

            def unsqueeze(self, axis):
                return FakeTensor(np.expand_dims(self.values, axis))

            def squeeze(self):
                return FakeTensor(np.squeeze(self.values))

            def cpu(self):
                return self

            def numpy(self):
                return self.values

        torch_stub = ModuleType("torch_stub")
        torch_stub.is_tensor = lambda value: isinstance(value, FakeTensor)
        torch_stub.tensor = FakeTensor
        torch_stub.no_grad = nullcontext
        seen = []

        class FakeEmbeddingModel:
            def encode_batch(self, values):
                seen.append(values.values.copy())
                return FakeTensor([0.25, 0.75])

        with patch.object(self.pipeline, "torch", torch_stub):
            embedding = self.pipeline.extract_segment_embedding(
                "unused.wav",
                {"start": 0.2, "end": 0.5},
                1.0,
                FakeEmbeddingModel(),
                audio_waveform=np.arange(10, dtype=float),
                sample_rate=10,
            )

        np.testing.assert_array_equal(seen[0], np.array([[2.0, 3.0, 4.0]]))
        np.testing.assert_array_equal(embedding, np.array([0.25, 0.75]))

    def test_result_timestamps_preserve_subsecond_alignment(self):
        rows = self.pipeline.build_segment_results(
            [{"start": 0.24, "end": 1.76, "text": "precisely timed"}], {}, {}
        )

        self.assertEqual(rows[0]["Start"], "0:00:00.240000")
        self.assertEqual(rows[0]["End"], "0:00:01.760000")
        self.assertEqual(rows[0]["Start_Seconds"], 0.24)
        self.assertEqual(rows[0]["End_Seconds"], 1.76)

    def test_rejects_reference_with_wrong_dimension(self):
        with self.assertRaisesRegex(ValueError, "must have dimension 2"):
            self.assign_speaker_labels(
                {0: np.array([1.0, 0.0])},
                {"speaker_A": np.array([1.0, 0.0, 0.0])},
            )

    def test_accepts_list_valued_known_speaker_embeddings(self):
        assignments, scores = self.assign_speaker_labels(
            {0: np.array([1.0, 0.0])},
            {"speaker_A": [1.0, 0.0], "speaker_B": [0.0, 1.0]},
        )

        self.assertEqual(assignments, {0: "speaker_A"})
        self.assertEqual(scores, {0: 1.0})

    def test_transcribe_audio_passes_tinyasr_settings_to_the_local_backend(self):
        calls = []
        backend = ModuleType("tinyasr_backend")

        def transcribe_with_tinyasr(audio_file, **options):
            calls.append((audio_file, options))
            return [{"start": 0.0, "end": 1.0, "text": "local result"}]

        backend.transcribe_with_tinyasr = transcribe_with_tinyasr
        with patch.dict(sys.modules, {"tinyasr_backend": backend}):
            result = self.pipeline.transcribe_audio(
                "meeting.wav",
                language="en",
                beam_size=4,
                backend="tinyasr",
                tinyasr_model_path="model.tzf",
                tinyasr_vad_path="vad.onnx",
                tinyasr_language_id_path="lid.bin",
                tinyasr_worker="worker",
                tinyasr_threads=4,
                tinyasr_timeout_seconds=7200,
            )

        self.assertEqual(result[0]["text"], "local result")
        self.assertEqual(
            calls,
            [
                (
                    "meeting.wav",
                    {
                        "language": "en",
                        "asr_model": "model.tzf",
                        "vad_model": "vad.onnx",
                        "language_id_model": "lid.bin",
                        "worker": "worker",
                        "beam_size": 4,
                        "threads": 4,
                        "context_phrases": (),
                        "timeout_seconds": 7200,
                    },
                )
            ],
        )

    def test_tinyasr_context_phrases_are_rejected_for_whisper(self):
        with self.assertRaisesRegex(ValueError, "require backend='tinyasr'"):
            self.pipeline.transcribe_audio(
                "meeting.wav",
                backend="whisper",
                tinyasr_context_phrases=["OpenTelemetry"],
            )

    def test_known_speaker_loader_rejects_duplicate_labels_before_audio_loading(self):
        with self.assertRaisesRegex(ValueError, "duplicate labels: 'alice'"):
            self.pipeline.load_known_speaker_embeddings(
                ("/clean/alice.wav", "/noisy/alice.mp3"), embedding_model=None
            )

    def test_result_assembly_preserves_segments_without_embeddings(self):
        segments = [
            {"start": 0.0, "end": 1.0, "text": "embedded"},
            {"start": 1.0, "end": 2.0, "text": "crop failed"},
            {"start": 2.0, "end": 3.0, "text": "embedded again"},
        ]

        rows = self.pipeline.build_segment_results(
            segments,
            {0: 4, 2: 7},
            {4: "speaker_A", 7: "speaker_B"},
        )

        self.assertEqual([row["Text"] for row in rows], [
            "embedded", "crop failed", "embedded again"
        ])
        self.assertEqual([row["Cluster"] for row in rows], [4, None, 7])
        self.assertEqual([row["Speaker_ID"] for row in rows], [
            "speaker_A", "Unknown", "speaker_B"
        ])

    def test_run_pipeline_keeps_transcript_when_too_few_embeddings_cluster(self):
        segments = [
            {"start": 0.0, "end": 1.0, "text": "one usable"},
            {"start": 1.0, "end": 2.0, "text": "one failed"},
        ]

        class FakeDataFrame:
            def __init__(self, rows):
                self.rows = rows

            def __getitem__(self, columns):
                return [{column: row[column] for column in columns} for row in self.rows]

        self.pipeline.pd.DataFrame = FakeDataFrame
        with (
            patch.object(self.pipeline, "transcribe_audio", return_value=segments),
            patch.object(
                self.pipeline,
                "compute_segment_embeddings",
                return_value=(np.array([[1.0, 0.0]]), 2.0, [0]),
            ),
        ):
            frame, transcript_count, centroids, scores = self.pipeline.run_pipeline(
                "offline.wav",
                embedding_model=object(),
                known_speaker_embeddings={"speaker_A": [1.0, 0.0]},
                n_clusters=2,
            )

        self.assertEqual(transcript_count, 2)
        self.assertEqual([row["Text"] for row in frame.rows], ["one usable", "one failed"])
        self.assertEqual([row["Speaker_ID"] for row in frame.rows], ["Unknown", "Unknown"])
        self.assertEqual([row["Cluster"] for row in frame.rows], [None, None])
        self.assertIsNone(centroids)
        self.assertEqual(scores, {})

    def test_run_pipeline_supports_anonymous_clusters_without_reference_recordings(self):
        segments = [
            {"start": 0.0, "end": 1.0, "text": "first speaker"},
            {"start": 1.0, "end": 2.0, "text": "second speaker"},
        ]

        class FakeDataFrame:
            def __init__(self, rows):
                self.rows = rows

            def __getitem__(self, columns):
                return [{column: row[column] for column in columns} for row in self.rows]

        with (
            patch.object(self.pipeline, "transcribe_audio", return_value=segments),
            patch.object(
                self.pipeline,
                "compute_segment_embeddings",
                return_value=(np.array([[1.0, 0.0], [0.0, 1.0]]), 2.0, [0, 1]),
            ),
            patch.object(self.pipeline, "cluster_embeddings", return_value=(np.array([0, 1]), np.eye(2))),
        ):
            self.pipeline.pd.DataFrame = FakeDataFrame
            frame, count, _centroids, scores = self.pipeline.run_pipeline(
                "offline.wav", embedding_model=object(), known_speaker_embeddings={}, n_clusters=2
            )

        self.assertEqual(count, 2)
        self.assertEqual([row["Cluster"] for row in frame.rows], [0, 1])
        self.assertEqual([row["Speaker_ID"] for row in frame.rows], ["Unknown", "Unknown"])
        self.assertEqual(scores, {})


if __name__ == "__main__":
    unittest.main()
