"""Download and verify a pinned TinyASR language pack."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import os
import tempfile
import urllib.parse
import urllib.request
from pathlib import Path

UPSTREAM_COMMIT = "c2e03f26442ab2e4b9e14c3919a85eede2f86d84"
ASSETS = {
    "en-es-it-pt.tzf.gz": {
        "sha256": "7f2dcfcf16abd076769291aff538afa48ae08697c1ec69b90c7b9896f28b2e20",
        "output": "en-es-it-pt.tzf",
        "output_sha256": "93d31b5893148bc52012611ad0075fd84d1b51eee5b32bac8fca39fa1c8afdf3",
        "max_compressed_bytes": 45 * 1024 * 1024,
        "max_output_bytes": 80 * 1024 * 1024,
    },
    "silero_vad.onnx.gz": {
        "sha256": "4f4fd094f7d05a852d037c5c190c91fd2c0b87047f4f788da63ad7322e7fbc13",
        "output": "silero_vad.onnx",
        "output_sha256": "f6f4407b41e05e277e7f5cfd9b9ae957b1dfe763c6076a934734c0b448e09b31",
        "max_compressed_bytes": 3 * 1024 * 1024,
        "max_output_bytes": 5 * 1024 * 1024,
    },
    "tinylid.bin.gz": {
        "sha256": "3c5a84e8ef21c8245f07a9fe1f3ea2c0bf1366b2a2db7ecc26668d491ecf8e79",
        "output": "tinylid.bin",
        "output_sha256": "fd4535843d26625a3267b5ca269e145007c62188da718672930bb409653e64bc",
        "max_compressed_bytes": 5 * 1024 * 1024,
        "max_output_bytes": 6 * 1024 * 1024,
    },
    "hi-mr-ur.tzf.gz": {
        "sha256": "5f537351717b1770462a9d5b5c073e02a8f861b7610afcf517f7b7127cff3840",
        "output": "hi-mr-ur.tzf",
        "output_sha256": "8b936c34c4aa1857425c016e5e304db87419129d3509835fd539ade5ddd4a133",
        "max_compressed_bytes": 45 * 1024 * 1024,
        "max_output_bytes": 80 * 1024 * 1024,
    },
    "bn.tzf.gz": {
        "url": "https://huggingface.co/TelegramMessenger/TinyASR/resolve/0b8ad96c026b90e3d47e20fa2b3d7b0c87a68239/models/bn.tzf.gz",
        "sha256": "acf676cdf33b97072f83224a5af7af105f1a4d86d7e448b6a4afc5d387cba791",
        "output": "bn.tzf",
        "output_sha256": "4ffebaba81f6b29ea4a17e36c7027469b582ef53bd813c640176db3418bb8d04",
        "max_compressed_bytes": 40 * 1024 * 1024,
        "max_output_bytes": 80 * 1024 * 1024,
    },
}
VAD_ASSET = "silero_vad.onnx.gz"
LANGUAGE_ID_ASSET = "tinylid.bin.gz"
ASR_PACKS = {
    "en-es-it-pt": "en-es-it-pt.tzf.gz",
    "hi-mr-ur": "hi-mr-ur.tzf.gz",
    "bn": "bn.tzf.gz",
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download_asset(name: str, config: dict[str, str | int], destination: Path) -> None:
    url = str(
        config.get(
            "url",
            "https://raw.githubusercontent.com/dkaraush/tinyasr/"
            f"{UPSTREAM_COMMIT}/models/{name}",
        )
    )
    request = urllib.request.Request(
        url, headers={"User-Agent": "speaker-diarization-model-setup/1"}
    )
    digest = hashlib.sha256()
    total = 0
    with (
        urllib.request.urlopen(request, timeout=60) as response,
        destination.open("wb") as target,
    ):
        host = urllib.parse.urlparse(response.geturl()).hostname
        allowed_hosts = {"raw.githubusercontent.com", "huggingface.co"}
        if host not in allowed_hosts and not (
            host is not None and host.endswith(".cdn.hf.co")
        ):
            raise RuntimeError(f"unexpected model download host: {host}")
        while True:
            chunk = response.read(1024 * 1024)
            if not chunk:
                break
            total += len(chunk)
            if total > int(config["max_compressed_bytes"]):
                raise ValueError(f"{name} exceeds its compressed size limit")
            digest.update(chunk)
            target.write(chunk)
    if digest.hexdigest() != config["sha256"]:
        raise ValueError(f"SHA-256 check failed for {name}")


def extract_asset(
    source: Path, destination: Path, config: dict[str, str | int]
) -> None:
    digest = hashlib.sha256()
    total = 0
    with gzip.open(source, "rb") as compressed, destination.open("wb") as target:
        while True:
            chunk = compressed.read(1024 * 1024)
            if not chunk:
                break
            total += len(chunk)
            if total > int(config["max_output_bytes"]):
                raise ValueError(f"{source.name} exceeds its uncompressed size limit")
            digest.update(chunk)
            target.write(chunk)
    if digest.hexdigest() != config["output_sha256"]:
        raise ValueError(f"uncompressed SHA-256 check failed for {source.name}")


def install_models(
    output_root: Path,
    *,
    language_pack: str = "en-es-it-pt",
    with_language_id: bool = False,
) -> Path:
    if language_pack not in ASR_PACKS:
        raise ValueError(f"unsupported TinyASR language pack: {language_pack}")
    output_root.mkdir(parents=True, exist_ok=True)
    destination = output_root / f"tinyasr-{UPSTREAM_COMMIT[:12]}"
    asr_asset = ASR_PACKS[language_pack]
    selected = [asr_asset, VAD_ASSET]
    if with_language_id:
        selected.append(LANGUAGE_ID_ASSET)
    if destination.exists():
        config = ASSETS[VAD_ASSET]
        installed = destination / str(config["output"])
        if not installed.is_file() or sha256_file(installed) != config["output_sha256"]:
            raise FileExistsError(
                f"model directory exists with unexpected contents: {destination}"
            )
        lid_name = LANGUAGE_ID_ASSET
        if (
            with_language_id
            and not (destination / str(ASSETS[lid_name]["output"])).exists()
        ):
            with tempfile.TemporaryDirectory(
                prefix=".tinyasr-lid-", dir=output_root
            ) as temporary:
                staging = Path(temporary)
                archive = staging / lid_name
                model = staging / str(ASSETS[lid_name]["output"])
                download_asset(lid_name, ASSETS[lid_name], archive)
                extract_asset(archive, model, ASSETS[lid_name])
                os.replace(model, destination / model.name)
        if with_language_id:
            config = ASSETS[lid_name]
            installed = destination / str(config["output"])
            if (
                not installed.is_file()
                or sha256_file(installed) != config["output_sha256"]
            ):
                raise FileExistsError(
                    f"language ID model has unexpected contents: {installed}"
                )
        for other_asset in set(ASR_PACKS.values()) - {asr_asset}:
            other_model = destination / str(ASSETS[other_asset]["output"])
            if (
                other_model.exists()
                and sha256_file(other_model) != ASSETS[other_asset]["output_sha256"]
            ):
                raise FileExistsError(
                    f"language model has unexpected contents: {other_model}"
                )
        missing_pack = destination / str(ASSETS[asr_asset]["output"])
        if (
            missing_pack.exists()
            and sha256_file(missing_pack) != ASSETS[asr_asset]["output_sha256"]
        ):
            raise FileExistsError(
                f"language model has unexpected contents: {missing_pack}"
            )
        if not missing_pack.is_file():
            with tempfile.TemporaryDirectory(
                prefix=".tinyasr-pack-", dir=output_root
            ) as temporary:
                staging = Path(temporary)
                archive = staging / asr_asset
                model = staging / str(ASSETS[asr_asset]["output"])
                download_asset(asr_asset, ASSETS[asr_asset], archive)
                extract_asset(archive, model, ASSETS[asr_asset])
                os.replace(model, missing_pack)
        return destination

    with tempfile.TemporaryDirectory(
        prefix=".tinyasr-download-", dir=output_root
    ) as temporary:
        staging = Path(temporary)
        for name in selected:
            config = ASSETS[name]
            archive = staging / name
            model = staging / str(config["output"])
            download_asset(name, config, archive)
            extract_asset(archive, model, config)
            archive.unlink()
        os.rename(staging, destination)
        return destination


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("tinyasr-models"))
    parser.add_argument(
        "--language-pack", choices=tuple(ASR_PACKS), default="en-es-it-pt"
    )
    parser.add_argument(
        "--with-language-id",
        action="store_true",
        help="Also install the optional offline TinyLID model.",
    )
    args = parser.parse_args()
    installed = install_models(
        args.output.expanduser().resolve(),
        language_pack=args.language_pack,
        with_language_id=args.with_language_id,
    )
    print(f"Verified TinyASR models: {installed}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
