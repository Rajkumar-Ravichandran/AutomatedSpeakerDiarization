"""Evaluate TinyASR on a deterministic sample of a supported FLEURS test split."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import os
import platform
import re
import statistics
import tempfile
import time
import tomllib
import unicodedata
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from tinyasr_backend import transcribe_many_with_tinyasr, transcribe_with_tinyasr

DATASET_REVISION = "70bb2e84b976b7e960aa89f1c648e09c59f894dd"
DATASET_ID = "google/fleurs"
CONFIG = "en_us"
TEST_ROWS_BY_CONFIG = {
    "en_us": 647,
    "es_419": 908,
    "it_it": 865,
    "pt_br": 919,
    "hi_in": 418,
    "bn_in": 920,
}
VALIDATION_ROWS_BY_CONFIG = {
    "en_us": 394,
    "es_419": 408,
    "it_it": 391,
    "pt_br": 386,
    "hi_in": 239,
    "bn_in": 402,
}
LANGUAGE_BY_CONFIG = {
    "en_us": "en",
    "es_419": "es",
    "it_it": "it",
    "pt_br": "pt",
    "hi_in": "hi",
    "bn_in": "bn",
}
ASR_MODEL_BY_CONFIG = {
    "en_us": "en-es-it-pt.tzf",
    "es_419": "en-es-it-pt.tzf",
    "it_it": "en-es-it-pt.tzf",
    "pt_br": "en-es-it-pt.tzf",
    "hi_in": "hi-mr-ur.tzf",
    "bn_in": "bn.tzf",
}
WHISPER_MODEL_ID = "Systran/faster-whisper-base"
WHISPER_REVISION = "ebe41f70d5b6dfa9166e2c581c45c9c0cfc57b66"
NORMALIZATION_VERSION = "unicode-nfkc-casefold-internal-apostrophe-v2"


def normalize(text: str) -> str:
    """Normalize Unicode tokens and keep internal apostrophes within one word."""
    normalized = unicodedata.normalize("NFKC", text).casefold()
    words: list[str] = []
    current: list[str] = []
    apostrophes = {"'", "‘", "’", "ʼ"}
    for index, character in enumerate(normalized):
        category = unicodedata.category(character)
        if category[0] in {"L", "N", "M"}:
            current.append(character)
        elif (
            character in apostrophes
            and current
            and index + 1 < len(normalized)
            and unicodedata.category(normalized[index + 1])[0] in {"L", "N", "M"}
        ):
            continue
        elif current:
            words.append("".join(current))
            current.clear()
    if current:
        words.append("".join(current))
    return " ".join(words)


def validate_noise_conditions(values: Sequence[float]) -> list[float]:
    """Validate unique input SNR conditions for the optional noise stress test."""
    conditions: list[float] = []
    for value in values:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise TypeError("noise SNR values must be numbers")
        snr_db = float(value)
        if not math.isfinite(snr_db) or not -20 <= snr_db <= 60:
            raise ValueError(
                "noise SNR values must be finite numbers from -20 to 60 dB"
            )
        if snr_db in conditions:
            raise ValueError("noise SNR values must not contain duplicates")
        conditions.append(snr_db)
    return conditions


def write_noisy_audio(
    audio_bytes: bytes, output_path: Path, *, snr_db: float, seed: int
) -> float:
    """Write mono float WAV with deterministic Gaussian noise at the requested SNR.

    The signal and noise receive the same attenuation when needed to avoid
    clipping. The returned SNR is measured from the generated arrays.
    """
    import numpy as np
    import soundfile as sf

    conditions = validate_noise_conditions([snr_db])
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError("noise seed must be a non-negative integer")
    if not isinstance(audio_bytes, bytes) or not audio_bytes:
        raise ValueError("audio_bytes must contain encoded audio")
    try:
        samples, sample_rate = sf.read(
            io.BytesIO(audio_bytes), dtype="float64", always_2d=True
        )
    except (RuntimeError, ValueError) as error:
        raise ValueError(
            "audio bytes must contain audio supported by SoundFile"
        ) from error
    if samples.size == 0 or not np.isfinite(samples).all():
        raise ValueError("audio must contain finite samples")

    signal = samples.mean(axis=1, dtype=np.float64)
    signal_power = float(np.mean(np.square(signal)))
    if not math.isfinite(signal_power) or signal_power <= 0:
        raise ValueError("audio must have non-zero signal power")

    rng = np.random.default_rng(seed)
    noise = rng.normal(size=signal.size)
    noise -= noise.mean()
    noise_power = float(np.mean(np.square(noise)))
    if not math.isfinite(noise_power) or noise_power <= 0:
        raise ValueError("generated noise must have non-zero power")
    target_noise_power = signal_power / (10 ** (conditions[0] / 10))
    noise *= math.sqrt(target_noise_power / noise_power)
    mixture = signal + noise
    peak = float(np.max(np.abs(mixture), initial=0.0))
    scale = min(1.0, 0.999 / peak) if peak else 1.0
    signal *= scale
    noise *= scale
    mixture *= scale
    measured_snr = 10 * math.log10(
        float(np.mean(np.square(signal))) / float(np.mean(np.square(noise)))
    )
    sf.write(output_path, mixture.astype(np.float32), sample_rate, subtype="FLOAT")
    return measured_snr


def _condition_seed(seed: int, config: str, ordinal: int, snr_db: float) -> int:
    payload = f"{seed}:{config}:{ordinal}:{snr_db:.12g}".encode("ascii")
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "big")


def edit_distance(reference: Sequence[Any], hypothesis: Sequence[Any]) -> int:
    """Return Levenshtein distance using O(min(n, m)) memory."""
    if len(reference) < len(hypothesis):
        reference, hypothesis = hypothesis, reference
    previous = list(range(len(hypothesis) + 1))
    for row, ref_char in enumerate(reference, start=1):
        current = [row]
        for column, hyp_char in enumerate(hypothesis, start=1):
            current.append(
                min(
                    current[-1] + 1,
                    previous[column] + 1,
                    previous[column - 1] + (ref_char != hyp_char),
                )
            )
        previous = current
    return previous[-1]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def get_tinyasr_source_revision(
    override: str | None = None, *, custom_worker: bool = False
) -> str:
    """Return the pinned TinyASR source commit, or validate a custom worker pin."""
    revision = override
    if custom_worker and revision is None:
        raise ValueError("a custom worker requires --tinyasr-source-revision")
    if revision is None:
        manifest_path = (
            Path(__file__).resolve().parent.parent
            / "native"
            / "tinyasr-worker"
            / "Cargo.toml"
        )
        manifest = tomllib.loads(manifest_path.read_text(encoding="utf-8"))
        dependency = manifest.get("dependencies", {}).get("tinyasr", {})
        if not isinstance(dependency, dict):
            raise ValueError("TinyASR dependency must pin a Git revision in Cargo.toml")
        revision = dependency.get("rev")
    if not isinstance(revision, str) or not re.fullmatch(r"[0-9a-f]{40}", revision):
        raise ValueError(
            "TinyASR source revision must be a full 40-character commit ID"
        )
    return revision


def score_text(reference: str, hypothesis: str) -> dict[str, int]:
    reference_words = reference.split()
    hypothesis_words = hypothesis.split()
    reference_characters = "".join(reference_words)
    hypothesis_characters = "".join(hypothesis_words)
    return {
        "word_errors": edit_distance(reference_words, hypothesis_words),
        "reference_words": len(reference_words),
        "character_errors": edit_distance(reference_characters, hypothesis_characters),
        "reference_characters": len(reference_characters),
    }


def add_scores(total: dict[str, int], current: dict[str, int]) -> None:
    for field in total:
        total[field] += current[field]


def format_metrics(total: dict[str, int]) -> dict[str, int | float | None]:
    return {
        **total,
        "wer": total["word_errors"] / total["reference_words"]
        if total["reference_words"]
        else None,
        "cer": total["character_errors"] / total["reference_characters"]
        if total["reference_characters"]
        else None,
    }


def summarize_latency(values: Sequence[float]) -> dict[str, float | None]:
    """Summarize per-recording inference latency with a nearest-rank p95."""
    checked: list[float] = []
    for value in values:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise TypeError("latency values must be numbers")
        number = float(value)
        if not math.isfinite(number) or number < 0:
            raise ValueError("latency values must be finite and non-negative")
        checked.append(number)
    if not checked:
        return {"median_seconds": None, "p95_nearest_rank_seconds": None}
    ordered = sorted(checked)
    p95_index = max(0, math.ceil(0.95 * len(ordered)) - 1)
    return {
        "median_seconds": round(statistics.median(ordered), 6),
        "p95_nearest_rank_seconds": round(ordered[p95_index], 6),
    }


def summarize_latency_ratio(
    examples: Sequence[dict[str, Any]], condition_name: str
) -> float | None:
    """Return the median paired noisy-to-clean latency ratio when available."""
    ratios = [
        condition["latency_ratio_vs_clean"]
        for example in examples
        if isinstance((conditions := example.get("noise_conditions")), dict)
        and isinstance((condition := conditions.get(condition_name)), dict)
        and isinstance(condition.get("latency_ratio_vs_clean"), (int, float))
        and not isinstance(condition["latency_ratio_vs_clean"], bool)
        and math.isfinite(condition["latency_ratio_vs_clean"])
    ]
    return round(statistics.median(ratios), 6) if ratios else None


def get_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--limit",
        type=int,
        default=50,
        help="number of evenly spaced examples from the selected test split (default: 50)",
    )
    parser.add_argument(
        "--config",
        choices=tuple(TEST_ROWS_BY_CONFIG),
        default=CONFIG,
        help="FLEURS locale supported by the pinned TinyASR model pack (default: en_us)",
    )
    parser.add_argument(
        "--split",
        choices=("validation", "test"),
        default="test",
        help="pinned FLEURS split to evaluate (default: test)",
    )
    parser.add_argument(
        "--language",
        help="TinyASR and Faster Whisper language code (defaults from --config)",
    )
    parser.add_argument("--beam-size", type=int, default=5)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument(
        "--worker-mode",
        choices=("per-recording", "persistent"),
        default="per-recording",
        help="reuse one loaded TinyASR model across the split with persistent mode",
    )
    parser.add_argument(
        "--asr-model",
        type=Path,
        default=None,
    )
    parser.add_argument(
        "--vad-model",
        type=Path,
        default=Path("tinyasr-models/tinyasr-c2e03f26442a/silero_vad.onnx"),
    )
    parser.add_argument("--worker", type=Path)
    parser.add_argument(
        "--tinyasr-source-revision",
        help="full source commit for a custom worker; defaults to the pinned Cargo.toml revision",
    )
    parser.add_argument(
        "--compare-whisper",
        action="store_true",
        help="also score the pinned Faster Whisper base model on the same recordings",
    )
    parser.add_argument("--whisper-beam-size", type=int, default=5)
    parser.add_argument("--whisper-best-of", type=int, default=5)
    parser.add_argument(
        "--noise-snr-db",
        type=float,
        nargs="+",
        default=[],
        metavar="DB",
        help="also evaluate deterministic Gaussian-noise copies at these input SNRs",
    )
    parser.add_argument(
        "--noise-seed",
        type=int,
        default=20261231,
        help="base seed for paired noise conditions (default: 20261231)",
    )
    parser.add_argument(
        "--output", type=Path, help="write the result JSON to this path"
    )
    return parser


def _sample_indices(
    limit: int, split_rows: int = TEST_ROWS_BY_CONFIG[CONFIG]
) -> list[int]:
    if not 1 <= limit <= split_rows:
        raise ValueError(f"--limit must be between 1 and {split_rows}")
    if limit == 1:
        return [0]
    return [round(index * (split_rows - 1) / (limit - 1)) for index in range(limit)]


def evaluate(args: argparse.Namespace) -> dict[str, Any]:
    tinyasr_source_revision = get_tinyasr_source_revision(
        args.tinyasr_source_revision,
        custom_worker=args.worker is not None
        or os.environ.get("TINYASR_WORKER") is not None,
    )
    try:
        import datasets
        from datasets import Audio, load_dataset
    except ImportError as error:
        raise RuntimeError(
            "FLEURS evaluation needs the optional package; install requirements-evaluation.txt"
        ) from error
    whisper_model = None
    whisper_model_load_seconds = 0.0
    faster_whisper_version = None
    ctranslate2_version = None
    if args.compare_whisper:
        try:
            from importlib.metadata import version

            from faster_whisper import WhisperModel
        except ImportError as error:
            raise RuntimeError(
                "Whisper comparison needs faster-whisper; install requirements-evaluation.txt"
            ) from error
        model_started = time.perf_counter()
        whisper_model = WhisperModel(
            "base",
            device="cpu",
            compute_type="int8",
            cpu_threads=args.threads,
            revision=WHISPER_REVISION,
        )
        whisper_model_load_seconds = time.perf_counter() - model_started
        faster_whisper_version = version("faster-whisper")
        ctranslate2_version = version("ctranslate2")
    config = args.config
    noise_conditions = validate_noise_conditions(args.noise_snr_db)
    if (
        isinstance(args.noise_seed, bool)
        or not isinstance(args.noise_seed, int)
        or args.noise_seed < 0
    ):
        raise ValueError("noise seed must be a non-negative integer")
    numpy_version = None
    if noise_conditions:
        import numpy as np

        numpy_version = np.__version__
    language = args.language or LANGUAGE_BY_CONFIG[config]
    if args.asr_model is None:
        args.asr_model = Path(
            f"tinyasr-models/tinyasr-c2e03f26442a/{ASR_MODEL_BY_CONFIG[config]}"
        )
    split_rows = (
        VALIDATION_ROWS_BY_CONFIG[config]
        if args.split == "validation"
        else TEST_ROWS_BY_CONFIG[config]
    )
    selected = set(_sample_indices(args.limit, split_rows))
    rows = load_dataset(
        DATASET_ID,
        config,
        split=args.split,
        revision=DATASET_REVISION,
        streaming=True,
    ).cast_column("audio", Audio(decode=False))

    tinyasr_totals = {
        "word_errors": 0,
        "reference_words": 0,
        "character_errors": 0,
        "reference_characters": 0,
    }
    whisper_totals = {
        "word_errors": 0,
        "reference_words": 0,
        "character_errors": 0,
        "reference_characters": 0,
    }
    tinyasr_inference_seconds = 0.0
    per_recording_inference_seconds: list[float] = []
    whisper_inference_seconds = 0.0
    audio_seconds = 0.0
    whisper_better_rows = 0
    whisper_equal_rows = 0
    whisper_worse_rows = 0
    noisy_totals = {
        snr_db: {
            "word_errors": 0,
            "reference_words": 0,
            "character_errors": 0,
            "reference_characters": 0,
        }
        for snr_db in noise_conditions
    }
    noisy_inference_seconds = dict.fromkeys(noise_conditions, 0.0)
    examples: list[dict[str, Any]] = []
    worker_model_load_seconds = None
    worker_process_seconds = None
    started = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix="tinyasr-fleurs-") as directory:
        temp_dir = Path(directory)
        observed = 0
        prepared = []
        batch_audio_paths = []
        for ordinal, row in enumerate(rows):
            observed = ordinal + 1
            if ordinal not in selected:
                continue
            audio = row.get("audio")
            if not isinstance(audio, dict) or not isinstance(audio.get("bytes"), bytes):
                raise TypeError(f"FLEURS row {ordinal} has no embedded audio bytes")
            audio_path = temp_dir / f"fleurs-{ordinal:04d}.wav"
            audio_path.write_bytes(audio["bytes"])
            reference = normalize(
                str(row.get("transcription") or row.get("raw_transcription") or "")
            )
            if not reference:
                raise RuntimeError(f"FLEURS row {ordinal} has an empty reference")
            item = {
                "ordinal": ordinal,
                "id": row.get("id"),
                "reference": reference,
                "audio_path": audio_path,
                "audio_seconds": float(row.get("num_samples", 0)) / 16_000,
                "noise_inputs": [],
            }
            prepared.append(item)
            batch_audio_paths.append(audio_path)
            for snr_db in noise_conditions:
                condition_seed = _condition_seed(
                    args.noise_seed, config, ordinal, snr_db
                )
                noisy_path = temp_dir / f"fleurs-{ordinal:04d}-{snr_db:g}db.wav"
                measured_snr_db = write_noisy_audio(
                    audio["bytes"], noisy_path, snr_db=snr_db, seed=condition_seed
                )
                item["noise_inputs"].append(
                    {
                        "snr_db": snr_db,
                        "seed": condition_seed,
                        "path": noisy_path,
                        "measured_snr_db": measured_snr_db,
                    }
                )
                batch_audio_paths.append(noisy_path)
        if observed != split_rows:
            raise RuntimeError(
                f"Expected {split_rows} rows in the pinned FLEURS {config} split; found {observed}"
            )
        batch_result = None
        if args.worker_mode == "persistent":
            if args.worker is not None or os.environ.get("TINYASR_WORKER"):
                raise ValueError(
                    "persistent mode needs this repository's batch-capable worker; unset TINYASR_WORKER and omit --worker"
                )
            batch_result = transcribe_many_with_tinyasr(
                batch_audio_paths,
                language=language,
                asr_model=args.asr_model,
                vad_model=args.vad_model,
                beam_size=args.beam_size,
                threads=args.threads,
            )
            worker_model_load_seconds = batch_result.model_load_seconds
            worker_process_seconds = batch_result.process_seconds
            expected_results = len(prepared) + sum(
                len(item["noise_inputs"]) for item in prepared
            )
            if len(batch_result.segments) != expected_results:
                raise RuntimeError(
                    "persistent TinyASR worker returned an unexpected result count"
                )

        batch_index = 0
        for item in prepared:
            ordinal = item["ordinal"]
            if batch_result is None:
                tinyasr_started = time.perf_counter()
                segments = transcribe_with_tinyasr(
                    item["audio_path"],
                    language=language,
                    asr_model=args.asr_model,
                    vad_model=args.vad_model,
                    worker=args.worker,
                    beam_size=args.beam_size,
                    threads=args.threads,
                )
                inference_seconds = time.perf_counter() - tinyasr_started
            else:
                segments = batch_result.segments[batch_index]
                inference_seconds = batch_result.inference_seconds[batch_index]
            batch_index += 1
            tinyasr_inference_seconds += inference_seconds
            per_recording_inference_seconds.append(inference_seconds)
            hypothesis = normalize(
                " ".join(str(segment["text"]) for segment in segments)
            )
            reference = item["reference"]
            tinyasr_score = score_text(reference, hypothesis)
            add_scores(tinyasr_totals, tinyasr_score)
            recording_audio_seconds = item["audio_seconds"]
            example = {
                "ordinal": ordinal,
                "id": item["id"],
                "tinyasr": tinyasr_score,
                "tinyasr_inference_seconds": round(inference_seconds, 6),
                "audio_seconds": round(recording_audio_seconds, 6),
                "real_time_factor": round(
                    inference_seconds / recording_audio_seconds, 6
                )
                if recording_audio_seconds > 0
                else None,
            }
            if noise_conditions:
                example["noise_conditions"] = {}
                for condition in item["noise_inputs"]:
                    snr_db = condition["snr_db"]
                    if batch_result is None:
                        noisy_started = time.perf_counter()
                        noisy_segments = transcribe_with_tinyasr(
                            condition["path"],
                            language=language,
                            asr_model=args.asr_model,
                            vad_model=args.vad_model,
                            worker=args.worker,
                            beam_size=args.beam_size,
                            threads=args.threads,
                        )
                        noisy_elapsed_seconds = time.perf_counter() - noisy_started
                    else:
                        noisy_segments = batch_result.segments[batch_index]
                        noisy_elapsed_seconds = batch_result.inference_seconds[
                            batch_index
                        ]
                    batch_index += 1
                    noisy_inference_seconds[snr_db] += noisy_elapsed_seconds
                    noisy_hypothesis = normalize(
                        " ".join(str(segment["text"]) for segment in noisy_segments)
                    )
                    noisy_score = score_text(reference, noisy_hypothesis)
                    add_scores(noisy_totals[snr_db], noisy_score)
                    example["noise_conditions"][f"{snr_db:g}db"] = {
                        "seed": condition["seed"],
                        "measured_snr_db": condition["measured_snr_db"],
                        "tinyasr": noisy_score,
                        "tinyasr_inference_seconds": round(noisy_elapsed_seconds, 6),
                        "latency_ratio_vs_clean": round(
                            noisy_elapsed_seconds / inference_seconds, 6
                        )
                        if inference_seconds > 0
                        else None,
                    }
            if whisper_model is not None:
                whisper_started = time.perf_counter()
                whisper_segments, _ = whisper_model.transcribe(
                    str(item["audio_path"]),
                    language=language,
                    beam_size=args.whisper_beam_size,
                    best_of=args.whisper_best_of,
                    vad_filter=False,
                )
                whisper_hypothesis = normalize(
                    " ".join(segment.text for segment in whisper_segments)
                )
                whisper_inference_seconds += time.perf_counter() - whisper_started
                whisper_score = score_text(reference, whisper_hypothesis)
                add_scores(whisper_totals, whisper_score)
                if whisper_score["word_errors"] < tinyasr_score["word_errors"]:
                    whisper_better_rows += 1
                elif whisper_score["word_errors"] == tinyasr_score["word_errors"]:
                    whisper_equal_rows += 1
                else:
                    whisper_worse_rows += 1
                example["faster_whisper_base"] = whisper_score
            audio_seconds += recording_audio_seconds
            examples.append(example)
            print(
                f"[{len(examples):03d}/{args.limit:03d}] id={item['id']} "
                f"TinyASR={tinyasr_score['word_errors']}/{tinyasr_score['reference_words']}"
                + (
                    f" Whisper={example['faster_whisper_base']['word_errors']}/"
                    f"{example['faster_whisper_base']['reference_words']}"
                    if whisper_model is not None
                    else ""
                ),
                flush=True,
            )
        if observed != split_rows:
            raise RuntimeError(
                f"Expected {split_rows} rows in the pinned FLEURS {config} split; found {observed}"
            )
    elapsed = time.perf_counter() - started
    latency_summary = summarize_latency(per_recording_inference_seconds)
    result: dict[str, Any] = {
        "dataset": DATASET_ID,
        "dataset_revision": DATASET_REVISION,
        "datasets_version": datasets.__version__,
        "config": config,
        "split": args.split,
        "split_rows": split_rows,
        "sample_method": "evenly spaced ordinals from the pinned split, including both endpoints",
        "sample_count": len(examples),
        "normalization_version": NORMALIZATION_VERSION,
        "tinyasr_source_revision": tinyasr_source_revision,
        "tinyasr_worker_mode": args.worker_mode,
        "tinyasr_worker_model_load_seconds": (
            round(worker_model_load_seconds, 6)
            if worker_model_load_seconds is not None
            else None
        ),
        "tinyasr_worker_process_seconds": (
            round(worker_process_seconds, 6)
            if worker_process_seconds is not None
            else None
        ),
        "examples": examples,
        **format_metrics(tinyasr_totals),
        "elapsed_seconds": round(elapsed, 3),
        "tinyasr_inference_seconds": round(tinyasr_inference_seconds, 3),
        "audio_seconds": round(audio_seconds, 3),
        "tinyasr_median_call_seconds": latency_summary["median_seconds"],
        "tinyasr_p95_call_seconds": latency_summary["p95_nearest_rank_seconds"],
        "tinyasr_latency_percentile_method": "nearest-rank p95",
        "tinyasr_real_time_factor": round(tinyasr_inference_seconds / audio_seconds, 6)
        if audio_seconds > 0
        else None,
        "tinyasr_language": language,
        "beam_size": args.beam_size,
        "threads": args.threads,
        "python_version": platform.python_version(),
        "platform": f"{platform.system()} {platform.machine()}",
        "asr_model_sha256": sha256_file(args.asr_model),
        "vad_model_sha256": sha256_file(args.vad_model),
    }
    if whisper_model is not None:
        result["faster_whisper_base"] = {
            "model_id": WHISPER_MODEL_ID,
            "model_revision": WHISPER_REVISION,
            "faster_whisper_version": faster_whisper_version,
            "ctranslate2_version": ctranslate2_version,
            "compute_type": "int8",
            "beam_size": args.whisper_beam_size,
            "best_of": args.whisper_best_of,
            "cpu_threads": args.threads,
            "model_load_seconds": round(whisper_model_load_seconds, 3),
            "inference_seconds": round(whisper_inference_seconds, 3),
            **format_metrics(whisper_totals),
        }
        result["paired_wer_rows"] = {
            "faster_whisper_better": whisper_better_rows,
            "equal": whisper_equal_rows,
            "faster_whisper_worse": whisper_worse_rows,
        }
    if noise_conditions:
        result["noise_robustness"] = {
            "noise_type": "zero-mean additive Gaussian white noise",
            "snr_definition": "full-clip RMS signal-to-noise ratio before TinyASR resampling, including silence",
            "noise_generator": "numpy.default_rng with PCG64",
            "numpy_version": numpy_version,
            "peak_handling": "common signal and noise attenuation only when needed to prevent clipping",
            "base_seed": args.noise_seed,
            "seed_method": "first 64 bits of SHA-256(base seed, locale, row ordinal, SNR)",
            "sample_count": len(examples),
            "conditions": {
                f"{snr_db:g}db": {
                    "requested_snr_db": snr_db,
                    "inference_seconds": round(noisy_inference_seconds[snr_db], 3),
                    "median_latency_ratio_vs_clean": summarize_latency_ratio(
                        examples, f"{snr_db:g}db"
                    ),
                    **format_metrics(noisy_totals[snr_db]),
                }
                for snr_db in noise_conditions
            },
            "limits": [
                "Synthetic white noise is not a substitute for room noise, competing speech, reverberation, or real-device recordings.",
                "The sample uses the selected FLEURS split and evenly spaced row ordinals; results do not generalize to other speech domains.",
                "Confidence intervals are not computed by this command.",
            ],
        }
    return result


def main() -> int:
    parser = get_parser()
    args = parser.parse_args()
    try:
        result = evaluate(args)
    except (OSError, RuntimeError, ValueError) as error:
        parser.error(str(error))
    rendered = json.dumps(result, indent=2, ensure_ascii=False) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered, encoding="utf-8")
    print(rendered)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
