import importlib.util
import sys
import unittest
from types import ModuleType
from unittest.mock import patch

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
    return loaded_module


class AssignSpeakerLabelsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.pipeline = load_assign_speaker_labels()
        cls.assign_speaker_labels = staticmethod(cls.pipeline.assign_speaker_labels)

    def test_rejects_empty_known_speaker_references(self):
        with self.assertRaisesRegex(ValueError, "at least one known-speaker embedding"):
            self.assign_speaker_labels({0: np.array([1.0, 0.0])}, {})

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

    def test_known_speaker_loader_rejects_duplicate_labels_before_audio_loading(self):
        with self.assertRaisesRegex(ValueError, "duplicate labels: 'alice'"):
            self.pipeline.load_known_speaker_embeddings(
                ("/clean/alice.wav", "/noisy/alice.mp3"), embedding_model=None
            )


if __name__ == "__main__":
    unittest.main()
