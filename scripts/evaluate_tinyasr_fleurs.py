"""Evaluate TinyASR on a deterministic sample of a supported FLEURS test split."""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import tempfile
import time
import unicodedata
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from tinyasr_backend import transcribe_with_tinyasr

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


def normalize(text: str) -> str:
    """Return normalized Unicode word tokens and retain combining marks."""
    normalized = unicodedata.normalize("NFKC", text).casefold()
    words: list[str] = []
    current: list[str] = []
    for character in normalized:
        category = unicodedata.category(character)
        if category[0] in {"L", "N", "M"}:
            current.append(character)
        elif current:
            words.append("".join(current))
            current.clear()
    if current:
        words.append("".join(current))
    return " ".join(words)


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
        "--compare-whisper",
        action="store_true",
        help="also score the pinned Faster Whisper base model on the same recordings",
    )
    parser.add_argument("--whisper-beam-size", type=int, default=5)
    parser.add_argument("--whisper-best-of", type=int, default=5)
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
    whisper_inference_seconds = 0.0
    audio_seconds = 0.0
    whisper_better_rows = 0
    whisper_equal_rows = 0
    whisper_worse_rows = 0
    examples: list[dict[str, Any]] = []
    started = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix="tinyasr-fleurs-") as directory:
        temp_dir = Path(directory)
        observed = 0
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
            tinyasr_started = time.perf_counter()
            segments = transcribe_with_tinyasr(
                audio_path,
                language=language,
                asr_model=args.asr_model,
                vad_model=args.vad_model,
                worker=args.worker,
                beam_size=args.beam_size,
                threads=args.threads,
            )
            tinyasr_inference_seconds += time.perf_counter() - tinyasr_started
            hypothesis = normalize(
                " ".join(str(segment["text"]) for segment in segments)
            )
            tinyasr_score = score_text(reference, hypothesis)
            add_scores(tinyasr_totals, tinyasr_score)
            example = {
                "ordinal": ordinal,
                "id": row.get("id"),
                "tinyasr": tinyasr_score,
            }
            if whisper_model is not None:
                whisper_started = time.perf_counter()
                whisper_segments, _ = whisper_model.transcribe(
                    str(audio_path),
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
            audio_seconds += float(row.get("num_samples", 0)) / 16_000
            examples.append(example)
            print(
                f"[{len(examples):03d}/{args.limit:03d}] id={row.get('id')} "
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
    result: dict[str, Any] = {
        "dataset": DATASET_ID,
        "dataset_revision": DATASET_REVISION,
        "datasets_version": datasets.__version__,
        "config": config,
        "split": args.split,
        "split_rows": split_rows,
        "sample_method": "evenly spaced ordinals from the pinned split, including both endpoints",
        "sample_count": len(examples),
        "examples": examples,
        **format_metrics(tinyasr_totals),
        "elapsed_seconds": round(elapsed, 3),
        "tinyasr_inference_seconds": round(tinyasr_inference_seconds, 3),
        "audio_seconds": round(audio_seconds, 3),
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
