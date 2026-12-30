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

# Additional packs from the same immutable source commit as the Rust worker.
# Each entry pins both the downloaded archive and the extracted model bytes.
_PACK_HASHES = {
    "am": (
        "51a75b6df8bdc1b1d220015c5a9849499dfe63b8e1c59b7e9d4fa5777f6bb827",
        "a055c0c0e7b50a5ee20f1a7185f8da096138e3f6f863abac93cb2eae8f4b59e6",
    ),
    "ar": (
        "5fe1ead077de58c3ad899b9ca8f25bf64797872ca8f8a380d41a8ed927e8cbb4",
        "9d7104277ee5cb5e6e2b66ad135ea1eea841ea43b1eb4108227e1ad47bcfaf41",
    ),
    "be": (
        "550c75a2e67f7d9a8f9a294a30d174ea3d4e6823035ce7905581f034c406f744",
        "9a7deed4e0a6d5e9a6c700b4f50a450fccd0866c13aebea8cd6600aca3491e40",
    ),
    "bg-sr-hr-bs-sl-mk": (
        "633afa5ce0d5f8395bf340c40d74135e8c688e9039d7a29b2f3793ceb1fe55a9",
        "e368b3d48c6cf6d33f7b601eda3eed32c29240ac84ee03950daedcc41e4f9eb3",
    ),
    "el": (
        "d3f8672c1908d2bcc34c92ee33b32ea89deea0c0e94559b923d5b4a7f3cc2361",
        "1812d4438bf59356ffc03658f2a6889b59a7dec00269f3735a0c7465e55c5c6a",
    ),
    "en-fa": (
        "026ec5da9f9eede7619f2c18e1fe2766a389dd6368f998572d2edc7cb9e36411",
        "35464d05b0f542c898a1194fb7d5abcb99f2743760abcf4dc48934e08a0583c8",
    ),
    "en-km": (
        "3c967ecf85208ef859f8610084df306b844f01a82f072aeda1413f960774d590",
        "5ab914b9d8e694ebfbb97483e732b0988ba2921baf4d36ce65f75182ca8d92d1",
    ),
    "en-ru-uk": (
        "5215d4e6c90b9c119f1267862d83833ba5b6ea9c28c5df4ebefe4265e26f2f53",
        "78ab8bfdf294829dcc804ec9403283bb9ce4e69483ea59812c49ea5934b7ee69",
    ),
    "fa": (
        "aaec798b1752cac92070a21f76ade1eb5773d118990345006f92891978a81514",
        "a80a02ad9ebf8d07b44ab748f7117a76406dab060b4db24d919095e4aab18d8e",
    ),
    "fr-de": (
        "bad824503ae2250abab9004e36e863746e540209e01200a2294314e185a6b226",
        "18d414e8063fc51930fde88790432d1072043f8a23962c494371471d3cdbb4dc",
    ),
    "gu-bn-pa-si-or-as": (
        "5199fb8981ed019731d7baa1b078043607814b9c10ee76f0ef741a4583d9c83d",
        "51e11a0bd0b8f4d5ca1f5fd30211fb9f5f06e9de6a19a7a14af079e7c96bbab1",
    ),
    "he": (
        "dcda824d137c690816796803af6dfccaab82beb3a1d9387e446803b12aa2d365",
        "5e31c234cc34fa53237b0064ddf077f2d82379948b7897390817b63c9e6e02bf",
    ),
    "hu-fi-et": (
        "1a9748a89206e1dd0d34111d36e9c26e6ce81118da9258287601adcaaebca353",
        "0195c174615b8ebf537631b4d7e701afccb4267fbca371d0db6b58ab89790566",
    ),
    "id-ms": (
        "6182c427226c7ac59e92690fb86cde8414eba8ecb41af1d048bfb19d0e552756",
        "6cf71c6dff66da4e56b82cba4aa1b2042674cd3da3ba599e84e9fdf9b3533b3b",
    ),
    "ja": (
        "a45ae9ceefd835f445129186d305162ee40a2c7603b2c8bd762e4a51cbb303d7",
        "a26b9d0a81371d26fd8bb53feff6488051496d9843da86a74f5838dc560b6da8",
    ),
    "ka-hy": (
        "28977ea8f4dae34968e1bc8f717dc8c34773fdbad97e5991c4fa369e22e5d73b",
        "597b4283e5d0656afa6442e6e01d080370b4706e089fc518c429cc75a971d2df",
    ),
    "kk-ky": (
        "8cebf29c2f128fbbeed46a93681f47303dc80d0418a723671ba56fe2c2da1f06",
        "10a4794ec58ad81a25be9e41e15c06f7a0e8fb567091730cdf69309a50a094fd",
    ),
    "ko": (
        "90628502ceb88b0d06f7d47a0d01f2a2c5be7ff5df940050c8a58837396a24f0",
        "e35c44fd5da9f41daed7a7a2f18ef5cf3c00946a828de698258a28dce367dc4b",
    ),
    "ku": (
        "9036cad19914bbdef6e57e75632c397bfea8a38fa2c247ac07098deb73e4b04a",
        "0c0a05fb7876b20ebe3abbe58ccddf56f2294561bd75ee175e4a8939f26d20ca",
    ),
    "lt-lv": (
        "908d833e27a77289c20ff114b9567e45836d33eb7b79af037df649906b7d6991",
        "6b9cd898258b9e7eef85879e0b41a2af56e91ca6975aa5a570ef3e5f3b388148",
    ),
    "mn": (
        "4ad0c074a4996f2e7de27a96504b5967fb53dc218b1c701c7c7b34d87f50f295",
        "499b413f1e53cedb90c535c62ed024622130e67bfe0762fcf4b8a075b583d32d",
    ),
    "my": (
        "d0deec7b8c745e5f66424c3b98e745d300b0c5f881372a040216dfcbdffda7ce",
        "98a6517d220300f8fe9ff2a40b54097a0157149f2efbdf3bc453377b4c65ea09",
    ),
    "nl-sv-no-da-is-af": (
        "f3953e13b986071c11fc333ae6d9ca973fc0a67e9364fb5203e4ac7082e8d234",
        "e1e95c3cee91f2c3f812ef772588260b91312858924b791976af831baa1604be",
    ),
    "pl-cs-sk": (
        "571550b959e5214de3d8426db75cf108eda63bb532795200c32f0838fbb91849",
        "85fe86f3c4dd21c290d8e564def1b3c0b45c92590a39f17baf3205d16189ca84",
    ),
    "ro-sq": (
        "3ded1e7a2330cf38ebabbf1521d90f91ab6f3c32fbf01be009910fc190546d91",
        "4e87e1938a0ec5c6e709c9e8188cb206e70c85abaa02097ce4ea2d7e6da335bf",
    ),
    "ta-te-kn-ml": (
        "650a602c38c3472f0edc7aed79419fa059dc1b8887dc2e49e2333503add04853",
        "f00f25e36f8c93b2fa5dc013551082da6084efc23154eab9f60aaf35500659e4",
    ),
    "tg": (
        "33eaf337b15c98673606e8865be06aa5847c329aed16fd623ac80cdf46592785",
        "1b08f1e609a6d5f92e7f1e38ef9177318736edba49846278df07078a0ae0fd21",
    ),
    "th-lo": (
        "eb8454822468b5d6b84846cd51ad92b1714278d435cefb818f8b43de68916e5c",
        "2d80ed75a6ac3e7e7bf7a584f8ec3c879e82f100e5d0a5559147623e1764a42e",
    ),
    "tk": (
        "17c8a03f92f6a80f3d20536fea81b685b8fe801f7b2226c767cf0f27fb27c967",
        "949368e54cf9627e7efb169359b4efbc371a05f72db30a0065d5cb939d579fac",
    ),
    "tr-az": (
        "84120b4649fa4d0d44888ef149d03cac9e4cdfd895d3dd17739f07cc63c85f67",
        "7026d94521e77c9a85daa14a24a5b255cb27fce9455de2bb4d1c92a3ff2cd3e6",
    ),
    "tt-ba": (
        "ef115fb5378a2dfed47504c39383fb64a57561fdc417044e1732a2959b7feb7c",
        "ec7282b816c9a8f2086b3ca97ee88a585f14b576c27fed3679b79039700b326c",
    ),
    "uz": (
        "525696fb30a35ca5adb5615faec55553f451b9c2aa5401b33fa15bec2ae833b6",
        "1d792a998e99f902e9fb5222efcbf9c0672bcd933f7b547f796dc5e29586058a",
    ),
    "vi": (
        "3181dd5e2382c447fb09e204b90dd43f5cf93d44dab32ee20bb2b162cee139bb",
        "6c4f2ad58ad6444bae8c636c98d0ed6ef8305f266bac5769d948dcb366ade31f",
    ),
    "yue": (
        "8e7cce5aed5c546930259bb7f0eb5073b72194c2a403775b5b30e00c32fec29e",
        "a1976fee77ded43003a17bfd6c77645b264c79b3d09543e2bb07d26fa648132c",
    ),
    "zh": (
        "5c381dab6ed388ac485c957835e3fe0d67edaebf00c98163b0666dabab478eea",
        "77e634e6b16298862169df056b9f279dc9d4fd13f982eccc4f690c86a35e1bdd",
    ),
}
for _pack, (_archive_sha, _output_sha) in _PACK_HASHES.items():
    _filename = f"{_pack}.tzf.gz"
    ASSETS[_filename] = {
        "sha256": _archive_sha,
        "output": f"{_pack}.tzf",
        "output_sha256": _output_sha,
        "max_compressed_bytes": 45 * 1024 * 1024,
        "max_output_bytes": 80 * 1024 * 1024,
    }

VAD_ASSET = "silero_vad.onnx.gz"
LANGUAGE_ID_ASSET = "tinylid.bin.gz"
ASR_PACKS = {
    "en-es-it-pt": "en-es-it-pt.tzf.gz",
    "hi-mr-ur": "hi-mr-ur.tzf.gz",
    "bn": "bn.tzf.gz",
    **{pack: f"{pack}.tzf.gz" for pack in _PACK_HASHES},
}
ASR_LANGUAGES = {
    "am": ("am",),
    "ar": (
        "ar",
        "ar-EG",
        "ar-Levantine",
        "ar-Gulf",
        "ar-IQ",
        "ar-MA",
        "ar-DZ",
        "ar-TN",
        "ar-LY",
        "ar-SD",
        "ar-YE",
        "ar-MR",
    ),
    "be": ("be",),
    "bg-sr-hr-bs-sl-mk": ("bg", "sr", "sr_latn", "hr", "bs", "sl", "mk"),
    "bn": ("bn",),
    "el": ("el",),
    "en-es-it-pt": ("en", "es", "it", "pt"),
    "en-fa": ("en", "fa"),
    "en-km": ("en", "km"),
    "en-ru-uk": ("en", "ru", "uk"),
    "fa": ("fa",),
    "fr-de": ("fr", "de"),
    "gu-bn-pa-si-or-as": ("gu", "bn", "pa", "si", "or", "as"),
    "he": ("he",),
    "hi-mr-ur": ("hi", "hi-Deva", "mr", "mr-Deva", "ur"),
    "hu-fi-et": ("hu", "fi", "et"),
    "id-ms": ("id", "ms"),
    "ja": ("ja", "ja-Hira", "ja-Kana"),
    "ka-hy": ("ka", "hy"),
    "kk-ky": ("kk", "ky"),
    "ko": ("ko",),
    "ku": ("ku-Kurmanji", "ku-Sorani"),
    "lt-lv": ("lt", "lv"),
    "mn": ("mn",),
    "my": ("my",),
    "nl-sv-no-da-is-af": ("nl", "sv", "no-Bokmål", "no-Nynorsk", "da", "is", "af"),
    "pl-cs-sk": ("pl", "cs", "sk"),
    "ro-sq": ("ro", "sq"),
    "ta-te-kn-ml": ("ta", "te", "kn", "ml"),
    "tg": ("tg",),
    "th-lo": ("th", "lo"),
    "tk": ("tk",),
    "tr-az": ("tr", "az"),
    "tt-ba": ("tt", "ba"),
    "uz": ("uz",),
    "vi": ("vi",),
    "yue": ("yue",),
    "zh": ("zh-Hans", "zh-Hant"),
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
