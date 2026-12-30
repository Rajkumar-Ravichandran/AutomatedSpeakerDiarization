import gzip
import hashlib
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts import download_tinyasr_models as model_setup


class TinyAsrModelDownloadTests(unittest.TestCase):
    def test_installs_verified_models_as_one_versioned_directory(self):
        raw = b"test model bytes"
        compressed = gzip.compress(raw)
        config = {
            "test.tzf.gz": {
                "sha256": hashlib.sha256(compressed).hexdigest(),
                "output": "test.tzf",
                "output_sha256": hashlib.sha256(raw).hexdigest(),
                "max_compressed_bytes": 1000,
                "max_output_bytes": 1000,
            }
        }

        def write_fixture(_name, _config, destination):
            destination.write_bytes(compressed)

        with tempfile.TemporaryDirectory() as temporary:
            with (
                patch.object(model_setup, "UPSTREAM_COMMIT", "abc123def456"),
                patch.object(model_setup, "ASSETS", config),
                patch.object(model_setup, "BASE_ASSETS", tuple(config)),
                patch.object(model_setup, "download_asset", side_effect=write_fixture),
            ):
                installed = model_setup.install_models(Path(temporary) / "models")

            self.assertEqual(installed.name, "tinyasr-abc123def456")
            self.assertEqual((installed / "test.tzf").read_bytes(), raw)
            self.assertFalse((installed / "test.tzf.gz").exists())

    def test_optional_language_model_can_extend_an_existing_install(self):
        asr = b"asr"; vad = b"vad"; lid = b"language-id"
        base_config = {
            "asr.gz": {"sha256": "unused", "output": "asr.bin", "output_sha256": hashlib.sha256(asr).hexdigest(), "max_compressed_bytes": 1000, "max_output_bytes": 1000},
            "vad.gz": {"sha256": "unused", "output": "vad.bin", "output_sha256": hashlib.sha256(vad).hexdigest(), "max_compressed_bytes": 1000, "max_output_bytes": 1000},
        }
        lid_config = {"lid.gz": {"sha256": "unused", "output": "lid.bin", "output_sha256": hashlib.sha256(lid).hexdigest(), "max_compressed_bytes": 1000, "max_output_bytes": 1000}}

        def write_fixture(name, _config, destination):
            destination.write_bytes(gzip.compress({"asr.gz": asr, "vad.gz": vad, "lid.gz": lid}[name]))

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            with (
                patch.object(model_setup, "UPSTREAM_COMMIT", "abc123def456"),
                patch.object(model_setup, "ASSETS", {**base_config, **lid_config}),
                patch.object(model_setup, "BASE_ASSETS", tuple(base_config)),
                patch.object(model_setup, "LANGUAGE_ID_ASSET", "lid.gz"),
                patch.object(model_setup, "download_asset", side_effect=write_fixture),
            ):
                installed = model_setup.install_models(root)
                model_setup.install_models(root, with_language_id=True)
            self.assertEqual((installed / "lid.bin").read_bytes(), lid)
            self.assertEqual((installed / "asr.bin").read_bytes(), asr)

    def test_refuses_existing_model_files_with_wrong_hash(self):
        raw = b"expected"
        config = {
            "test.tzf.gz": {
                "sha256": "unused",
                "output": "test.tzf",
                "output_sha256": hashlib.sha256(raw).hexdigest(),
                "max_compressed_bytes": 1000,
                "max_output_bytes": 1000,
            }
        }
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            destination = root / "tinyasr-abc123def456"
            destination.mkdir()
            (destination / "test.tzf").write_bytes(b"corrupted")

            with (
                patch.object(model_setup, "UPSTREAM_COMMIT", "abc123def456"),
                patch.object(model_setup, "ASSETS", config),
                patch.object(model_setup, "BASE_ASSETS", tuple(config)),
                self.assertRaises(FileExistsError),
            ):
                model_setup.install_models(root)


if __name__ == "__main__":
    unittest.main()
