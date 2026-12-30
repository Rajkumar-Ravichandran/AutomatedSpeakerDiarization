"""Evaluate TinyASR on a deterministic sample of the FLEURS English test split."""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import re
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
SPLIT = "test"
SPLIT_ROWS = 647


def normalize(text: str) -> str:
    """Return lowercase Unicode word tokens with punctuation removed."""
    normalized = unicodedata.normalize("NFKC", text).casefold()
    return " ".join(re.findall(r"[^\W_]+", normalized, flags=re.UNICODE))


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


def get_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--limit",
        type=int,
        default=50,
        help="number of evenly spaced examples from the 647-row test split (default: 50)",
    )
    parser.add_argument("--language", default="en", help="TinyASR language code (default: en)")
    parser.add_argument("--beam-size", type=int, default=4)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument(
        "--asr-model",
        type=Path,
        default=Path("tinyasr-models/tinyasr-c2e03f26442a/en-es-it-pt.tzf"),
    )
    parser.add_argument(
        "--vad-model",
        type=Path,
        default=Path("tinyasr-models/tinyasr-c2e03f26442a/silero_vad.onnx"),
    )
    parser.add_argument("--worker", type=Path)
    parser.add_argument("--output", type=Path, help="write the result JSON to this path")
    return parser


def _sample_indices(limit: int) -> list[int]:
    if not 1 <= limit <= SPLIT_ROWS:
        raise ValueError(f"--limit must be between 1 and {SPLIT_ROWS}")
    if limit == 1:
        return [0]
    return [round(index * (SPLIT_ROWS - 1) / (limit - 1)) for index in range(limit)]


def evaluate(args: argparse.Namespace) -> dict[str, Any]:
    try:
        import datasets
        from datasets import Audio, load_dataset
    except ImportError as error:
        raise RuntimeError(
            "FLEURS evaluation needs the optional package; install requirements-evaluation.txt"
        ) from error
    selected = set(_sample_indices(args.limit))
    rows = load_dataset(
        DATASET_ID,
        CONFIG,
        split=SPLIT,
        revision=DATASET_REVISION,
        streaming=True,
    ).cast_column("audio", Audio(decode=False))

    word_errors = 0
    reference_words = 0
    character_errors = 0
    reference_characters = 0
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
            reference = normalize(str(row.get("transcription") or row.get("raw_transcription") or ""))
            if not reference:
                raise RuntimeError(f"FLEURS row {ordinal} has an empty reference")
            segments = transcribe_with_tinyasr(
                audio_path,
                language=args.language,
                asr_model=args.asr_model,
                vad_model=args.vad_model,
                worker=args.worker,
                beam_size=args.beam_size,
                threads=args.threads,
            )
            hypothesis = normalize(" ".join(str(segment["text"]) for segment in segments))
            ref_words = reference.split()
            hyp_words = hypothesis.split()
            current_word_errors = edit_distance(ref_words, hyp_words)
            ref_characters = "".join(ref_words)
            hyp_characters = "".join(hyp_words)
            current_character_errors = edit_distance(ref_characters, hyp_characters)
            word_errors += current_word_errors
            reference_words += len(ref_words)
            character_errors += current_character_errors
            reference_characters += len(ref_characters)
            examples.append(
                {
                    "ordinal": ordinal,
                    "id": row.get("id"),
                    "reference_words": len(ref_words),
                    "word_errors": current_word_errors,
                    "reference_characters": len(ref_characters),
                    "character_errors": current_character_errors,
                }
            )
            print(
                f"[{len(examples):03d}/{args.limit:03d}] id={row.get('id')} "
                f"WER={current_word_errors}/{len(ref_words)}",
                flush=True,
            )
        if observed != SPLIT_ROWS:
            raise RuntimeError(
                f"Expected {SPLIT_ROWS} rows in the pinned FLEURS split; found {observed}"
            )
    elapsed = time.perf_counter() - started
    return {
        "dataset": DATASET_ID,
        "dataset_revision": DATASET_REVISION,
        "datasets_version": datasets.__version__,
        "config": CONFIG,
        "split": SPLIT,
        "split_rows": SPLIT_ROWS,
        "sample_method": "evenly spaced ordinals from the pinned split, including both endpoints",
        "sample_count": len(examples),
        "examples": examples,
        "word_errors": word_errors,
        "reference_words": reference_words,
        "wer": word_errors / reference_words if reference_words else None,
        "character_errors": character_errors,
        "reference_characters": reference_characters,
        "cer": character_errors / reference_characters if reference_characters else None,
        "elapsed_seconds": round(elapsed, 3),
        "tinyasr_language": args.language,
        "beam_size": args.beam_size,
        "threads": args.threads,
        "python_version": platform.python_version(),
        "platform": f"{platform.system()} {platform.machine()}",
        "asr_model_sha256": sha256_file(args.asr_model),
        "vad_model_sha256": sha256_file(args.vad_model),
    }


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
