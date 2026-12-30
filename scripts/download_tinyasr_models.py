"""Download and verify the pinned English-capable TinyASR model pack."""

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
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download_asset(name: str, config: dict[str, str | int], destination: Path) -> None:
    url = (
        "https://raw.githubusercontent.com/dkaraush/tinyasr/"
        f"{UPSTREAM_COMMIT}/models/{name}"
    )
    request = urllib.request.Request(url, headers={"User-Agent": "speaker-diarization-model-setup/1"})
    digest = hashlib.sha256()
    total = 0
    with urllib.request.urlopen(request, timeout=60) as response, destination.open("wb") as target:
        host = urllib.parse.urlparse(response.geturl()).hostname
        if host != "raw.githubusercontent.com":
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


def extract_asset(source: Path, destination: Path, config: dict[str, str | int]) -> None:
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


def install_models(output_root: Path) -> Path:
    output_root.mkdir(parents=True, exist_ok=True)
    destination = output_root / f"tinyasr-{UPSTREAM_COMMIT[:12]}"
    if destination.exists():
        for config in ASSETS.values():
            installed = destination / str(config["output"])
            if not installed.is_file() or sha256_file(installed) != config["output_sha256"]:
                raise FileExistsError(
                    f"model directory exists with unexpected contents: {destination}"
                )
        return destination

    with tempfile.TemporaryDirectory(prefix=".tinyasr-download-", dir=output_root) as temporary:
        staging = Path(temporary)
        for name, config in ASSETS.items():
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
    args = parser.parse_args()
    installed = install_models(args.output.expanduser().resolve())
    print(f"Verified TinyASR models: {installed}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
