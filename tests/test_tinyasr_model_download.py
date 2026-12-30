import gzip
import hashlib
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts import download_tinyasr_models as model_setup


class TinyAsrModelDownloadTests(unittest.TestCase):
    def test_every_pack_has_pinned_hashes_and_supported_languages(self):
        self.assertEqual(len(model_setup.ASR_PACKS), 38)
        self.assertEqual(set(model_setup.ASR_PACKS), set(model_setup.ASR_LANGUAGES))
        for pack, asset_name in model_setup.ASR_PACKS.items():
            with self.subTest(pack=pack):
                config = model_setup.ASSETS[asset_name]
                self.assertEqual(config["output"], f"{pack}.tzf")
                self.assertRegex(config["sha256"], r"^[0-9a-f]{64}$")
                self.assertRegex(config["output_sha256"], r"^[0-9a-f]{64}$")
                self.assertTrue(model_setup.ASR_LANGUAGES[pack])

    def test_bengali_pack_is_pinned_to_the_official_model_revision(self):
        asset_name = model_setup.ASR_PACKS["bn"]
        config = model_setup.ASSETS[asset_name]
        self.assertEqual(asset_name, "bn.tzf.gz")
        self.assertIn(
            "/TelegramMessenger/TinyASR/resolve/0b8ad96c026b90e3d47e20fa2b3d7b0c87a68239/",
            config["url"],
        )
        self.assertEqual(
            config["sha256"],
            "acf676cdf33b97072f83224a5af7af105f1a4d86d7e448b6a4afc5d387cba791",
        )
        self.assertEqual(
            config["output_sha256"],
            "4ffebaba81f6b29ea4a17e36c7027469b582ef53bd813c640176db3418bb8d04",
        )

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
                patch.object(model_setup, "ASR_PACKS", {"en-es-it-pt": "test.tzf.gz"}),
                patch.object(model_setup, "VAD_ASSET", "test.tzf.gz"),
                patch.object(model_setup, "download_asset", side_effect=write_fixture),
            ):
                installed = model_setup.install_models(Path(temporary) / "models")

            self.assertEqual(installed.name, "tinyasr-abc123def456")
            self.assertEqual((installed / "test.tzf").read_bytes(), raw)
            self.assertFalse((installed / "test.tzf.gz").exists())

    def test_optional_language_model_can_extend_an_existing_install(self):
        asr = b"asr"
        vad = b"vad"
        lid = b"language-id"
        base_config = {
            "asr.gz": {
                "sha256": "unused",
                "output": "asr.bin",
                "output_sha256": hashlib.sha256(asr).hexdigest(),
                "max_compressed_bytes": 1000,
                "max_output_bytes": 1000,
            },
            "vad.gz": {
                "sha256": "unused",
                "output": "vad.bin",
                "output_sha256": hashlib.sha256(vad).hexdigest(),
                "max_compressed_bytes": 1000,
                "max_output_bytes": 1000,
            },
        }
        lid_config = {
            "lid.gz": {
                "sha256": "unused",
                "output": "lid.bin",
                "output_sha256": hashlib.sha256(lid).hexdigest(),
                "max_compressed_bytes": 1000,
                "max_output_bytes": 1000,
            }
        }

        def write_fixture(name, _config, destination):
            destination.write_bytes(
                gzip.compress({"asr.gz": asr, "vad.gz": vad, "lid.gz": lid}[name])
            )

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            with (
                patch.object(model_setup, "UPSTREAM_COMMIT", "abc123def456"),
                patch.object(model_setup, "ASSETS", {**base_config, **lid_config}),
                patch.object(model_setup, "ASR_PACKS", {"en-es-it-pt": "asr.gz"}),
                patch.object(model_setup, "VAD_ASSET", "vad.gz"),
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
                patch.object(model_setup, "ASR_PACKS", {"en-es-it-pt": "test.tzf.gz"}),
                patch.object(model_setup, "VAD_ASSET", "test.tzf.gz"),
                self.assertRaises(FileExistsError),
            ):
                model_setup.install_models(root)

    def test_language_pack_selects_and_adds_asr_pack_to_existing_install(self):
        asr_en = b"english"
        asr_hi = b"hindi-marathi-urdu"
        vad = b"vad"
        config = {
            "en.gz": {
                "sha256": "unused",
                "output": "en.tzf",
                "output_sha256": hashlib.sha256(asr_en).hexdigest(),
                "max_compressed_bytes": 1000,
                "max_output_bytes": 1000,
            },
            "hi.gz": {
                "sha256": "unused",
                "output": "hi.tzf",
                "output_sha256": hashlib.sha256(asr_hi).hexdigest(),
                "max_compressed_bytes": 1000,
                "max_output_bytes": 1000,
            },
            "vad.gz": {
                "sha256": "unused",
                "output": "vad.onnx",
                "output_sha256": hashlib.sha256(vad).hexdigest(),
                "max_compressed_bytes": 1000,
                "max_output_bytes": 1000,
            },
        }
        payloads = {"en.gz": asr_en, "hi.gz": asr_hi, "vad.gz": vad}

        def write_fixture(name, _config, destination):
            destination.write_bytes(gzip.compress(payloads[name]))

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            with (
                patch.object(model_setup, "UPSTREAM_COMMIT", "abc123def456"),
                patch.object(model_setup, "ASSETS", config),
                patch.object(
                    model_setup, "ASR_PACKS", {"en-es-it-pt": "en.gz", "hi": "hi.gz"}
                ),
                patch.object(model_setup, "VAD_ASSET", "vad.gz"),
                patch.object(model_setup, "download_asset", side_effect=write_fixture),
            ):
                installed = model_setup.install_models(root)
                model_setup.install_models(root, language_pack="hi")
            self.assertEqual((installed / "en.tzf").read_bytes(), asr_en)
            self.assertEqual((installed / "hi.tzf").read_bytes(), asr_hi)
            self.assertEqual((installed / "vad.onnx").read_bytes(), vad)


if __name__ == "__main__":
    unittest.main()
