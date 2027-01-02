"""Compare paired recorded speech variants with local TinyASR."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import random
import re
import tempfile
import time
from pathlib import Path
from typing import Any

from scripts.evaluate_tinyasr_fleurs import (
    format_metrics,
    get_tinyasr_source_revision,
    normalize,
    score_text,
    summarize_latency,
)
from tinyasr_backend import _resolve_worker, transcribe_many_with_tinyasr

MAX_MANIFEST_BYTES = 8 * 1024 * 1024
MAX_ROWS = 5_000
MAX_AUDIO_BYTES = 512 * 1024 * 1024
MAX_REFERENCE_CHARACTERS = 20_000
IDENTIFIER = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}\Z")
ROW_FIELDS = {"turn_id", "variant", "audio", "reference"}


def _safe_audio_path(audio_root: Path, relative: Any, turn_id: str) -> Path:
    if (
        not isinstance(relative, str)
        or not relative
        or "\\" in relative
        or Path(relative).is_absolute()
        or ".." in Path(relative).parts
    ):
        raise ValueError(f"audio path is unsafe for turn {turn_id}")
    candidate = audio_root / relative
    cursor = audio_root
    for part in Path(relative).parts:
        cursor /= part
        if cursor.is_symlink():
            raise ValueError(f"audio path contains a symbolic link for turn {turn_id}")
    try:
        candidate.resolve(strict=True).relative_to(audio_root.resolve(strict=True))
    except (OSError, ValueError) as error:
        raise ValueError(f"audio path is missing or outside the audio root for turn {turn_id}") from error
    if not candidate.is_file():
        raise ValueError(f"audio path is not a regular file for turn {turn_id}")
    if candidate.stat().st_size > MAX_AUDIO_BYTES:
        raise ValueError(f"audio file exceeds the size limit for turn {turn_id}")
    return candidate


def load_manifest(
    manifest_path: Path,
    audio_root: Path,
    baseline: str,
    candidate: str,
) -> tuple[list[dict[str, Any]], Path, Path]:
    """Validate a bounded JSONL manifest and require complete paired turns."""
    if not IDENTIFIER.fullmatch(baseline) or not IDENTIFIER.fullmatch(candidate):
        raise ValueError("variant names must be short ASCII identifiers")
    if baseline == candidate:
        raise ValueError("baseline and candidate names must be different")
    manifest_path = manifest_path.expanduser()
    audio_root = audio_root.expanduser()
    if manifest_path.is_symlink() or audio_root.is_symlink():
        raise ValueError("manifest and audio root must not be symbolic links")
    manifest_path = manifest_path.resolve(strict=True)
    audio_root = audio_root.resolve(strict=True)
    if not manifest_path.is_file() or not audio_root.is_dir():
        raise ValueError("manifest must be a file and audio root must be a directory")
    if manifest_path.stat().st_size > MAX_MANIFEST_BYTES:
        raise ValueError("manifest exceeds the size limit")
    try:
        lines = manifest_path.read_text(encoding="utf-8").splitlines()
    except (OSError, UnicodeDecodeError) as error:
        raise ValueError("manifest must be readable UTF-8 JSON Lines") from error
    if not lines or len(lines) > MAX_ROWS:
        raise ValueError(f"manifest must contain from 1 to {MAX_ROWS} rows")

    rows: list[dict[str, Any]] = []
    seen: set[tuple[str, str]] = set()
    references: dict[str, str] = {}
    for line_number, line in enumerate(lines, 1):
        try:
            record = json.loads(line)
        except json.JSONDecodeError as error:
            raise ValueError(f"manifest has invalid JSON at line {line_number}") from error
        if not isinstance(record, dict) or set(record) != ROW_FIELDS:
            raise ValueError(f"manifest row {line_number} has invalid fields")
        turn_id, variant, reference = (
            record.get("turn_id"), record.get("variant"), record.get("reference")
        )
        if not isinstance(turn_id, str) or not IDENTIFIER.fullmatch(turn_id):
            raise ValueError(f"manifest row {line_number} has an invalid turn_id")
        if not isinstance(variant, str) or variant not in {baseline, candidate}:
            raise ValueError(f"manifest row {line_number} has an unexpected variant")
        if not isinstance(reference, str) or len(reference) > MAX_REFERENCE_CHARACTERS:
            raise ValueError(f"manifest row {line_number} has an invalid reference")
        normalized_reference = normalize(reference)
        if not normalized_reference:
            raise ValueError(f"manifest row {line_number} has an empty normalized reference")
        key = (turn_id, variant)
        if key in seen:
            raise ValueError(f"manifest has a duplicate turn and variant at line {line_number}")
        seen.add(key)
        previous_reference = references.setdefault(turn_id, normalized_reference)
        if previous_reference != normalized_reference:
            raise ValueError(f"paired references do not match for turn {turn_id}")
        audio_path = _safe_audio_path(audio_root, record.get("audio"), turn_id)
        try:
            import soundfile as sf

            info = sf.info(audio_path)
        except (OSError, RuntimeError, ValueError) as error:
            raise ValueError(f"audio cannot be read for turn {turn_id}") from error
        if info.frames <= 0 or info.samplerate <= 0 or info.channels <= 0:
            raise ValueError(f"audio has invalid duration or format for turn {turn_id}")
        rows.append({
            "turn_id": turn_id,
            "variant": variant,
            "audio_path": audio_path,
            "audio_seconds": info.frames / info.samplerate,
            "reference": normalized_reference,
        })

    turn_ids = sorted(references)
    if not turn_ids:
        raise ValueError("manifest has no paired turns")
    expected = {(turn_id, variant) for turn_id in turn_ids for variant in (baseline, candidate)}
    if seen != expected:
        raise ValueError("every turn must have one baseline and one candidate recording")
    rows.sort(key=lambda row: (row["turn_id"], row["variant"] != baseline))
    return rows, manifest_path, audio_root


def _sum_scores(rows: list[dict[str, Any]]) -> dict[str, int | float | None]:
    total = {
        "word_errors": 0,
        "reference_words": 0,
        "character_errors": 0,
        "reference_characters": 0,
    }
    for row in rows:
        for field in total:
            total[field] += row[field]
    return format_metrics(total)


def _linear_quantile(values: list[float], probability: float) -> float:
    ordered = sorted(values)
    location = (len(ordered) - 1) * probability
    lower = math.floor(location)
    upper = math.ceil(location)
    fraction = location - lower
    return ordered[lower] + (ordered[upper] - ordered[lower]) * fraction


def paired_bootstrap_interval(
    rows: list[dict[str, Any]], baseline: str, candidate: str,
    *, replicates: int = 10_000, seed: int = 42,
) -> list[float] | None:
    """Return a paired turn-cluster percentile interval for candidate minus baseline WER."""
    if isinstance(replicates, bool) or not isinstance(replicates, int) or replicates < 100:
        raise ValueError("bootstrap replicates must be an integer of at least 100")
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError("bootstrap seed must be a non-negative integer")
    grouped: dict[str, dict[str, dict[str, int]]] = {}
    for row in rows:
        grouped.setdefault(row["turn_id"], {})[row["variant"]] = row
    turn_ids = sorted(grouped)
    if len(turn_ids) < 2:
        return None
    rng = random.Random(seed)
    differences = []
    for _ in range(replicates):
        sampled = [rng.choice(turn_ids) for _ in turn_ids]
        rates = {}
        for variant in (baseline, candidate):
            errors = sum(grouped[turn_id][variant]["word_errors"] for turn_id in sampled)
            words = sum(grouped[turn_id][variant]["reference_words"] for turn_id in sampled)
            rates[variant] = errors / words
        differences.append((rates[candidate] - rates[baseline]) * 100)
    return [round(_linear_quantile(differences, 0.025), 6), round(_linear_quantile(differences, 0.975), 6)]


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _write_json_atomically(path: Path, report: dict[str, Any]) -> None:
    if path.is_symlink():
        raise ValueError("output path must not be a symbolic link")
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8", newline="\n") as target:
            json.dump(report, target, ensure_ascii=False, indent=2, allow_nan=False)
            target.write("\n")
            target.flush()
            os.fsync(target.fileno())
        os.replace(temporary_name, path)
    except BaseException:
        try:
            os.unlink(temporary_name)
        except FileNotFoundError:
            pass
        raise


def evaluate(args: argparse.Namespace) -> dict[str, Any]:
    rows, manifest_path, _audio_root = load_manifest(
        args.manifest, args.audio_root, args.baseline, args.candidate
    )
    output = args.output.expanduser().resolve(strict=False)
    protected_paths = [manifest_path, *(row["audio_path"] for row in rows)]
    if output.is_symlink() or any(
        output == path or (output.exists() and path.exists() and output.samefile(path))
        for path in protected_paths
    ):
        raise ValueError("output must not replace the manifest or an audio input")
    model = args.asr_model.expanduser().resolve(strict=True)
    vad = args.vad_model.expanduser().resolve(strict=True)
    worker = args.worker.expanduser().resolve(strict=True) if args.worker else _resolve_worker(None)
    source_revision = get_tinyasr_source_revision(
        args.tinyasr_source_revision,
        custom_worker=args.worker is not None or os.environ.get("TINYASR_WORKER") is not None,
    )
    started = time.perf_counter()
    scored: list[dict[str, Any]] = []
    worker_load_seconds: dict[str, float] = {}
    worker_process_seconds: dict[str, float] = {}
    for variant in (args.baseline, args.candidate):
        variant_rows = [row for row in rows if row["variant"] == variant]
        result = transcribe_many_with_tinyasr(
            [row["audio_path"] for row in variant_rows],
            language=args.language,
            asr_model=model,
            vad_model=vad,
            worker=worker,
            beam_size=args.beam_size,
            threads=args.threads,
            timeout_seconds=args.timeout_seconds,
        )
        if len(result.segments) != len(variant_rows) or len(result.inference_seconds) != len(variant_rows):
            raise RuntimeError(f"TinyASR returned an unexpected result count for {variant}")
        worker_load_seconds[variant] = result.model_load_seconds
        worker_process_seconds[variant] = result.process_seconds
        for row, segments, inference_seconds in zip(
            variant_rows, result.segments, result.inference_seconds, strict=True
        ):
            hypothesis = normalize(" ".join(segment["text"] for segment in segments))
            score = score_text(row["reference"], hypothesis)
            scored.append({
                "turn_id": row["turn_id"],
                "variant": variant,
                "audio_seconds": round(row["audio_seconds"], 6),
                "word_errors": score["word_errors"],
                "reference_words": score["reference_words"],
                "character_errors": score["character_errors"],
                "reference_characters": score["reference_characters"],
                "inference_seconds": float(inference_seconds),
            })
    scored.sort(key=lambda row: (row["turn_id"], row["variant"] != args.baseline))
    variant_summaries = {
        variant: {
            **_sum_scores([row for row in scored if row["variant"] == variant]),
            "latency": summarize_latency([
                row["inference_seconds"] for row in scored if row["variant"] == variant
            ]),
            "total_audio_seconds": round(sum(
                row["audio_seconds"] for row in scored if row["variant"] == variant
            ), 6),
            "worker_model_load_seconds": round(worker_load_seconds[variant], 6),
            "worker_process_seconds": round(worker_process_seconds[variant], 6),
        }
        for variant in (args.baseline, args.candidate)
    }
    baseline_wer = variant_summaries[args.baseline]["wer"]
    candidate_wer = variant_summaries[args.candidate]["wer"]
    interval = paired_bootstrap_interval(
        scored, args.baseline, args.candidate,
        replicates=args.bootstrap_replicates, seed=args.seed,
    )
    return {
        "schema_version": 1,
        "evaluation": "recorded speech output audit",
        "language": args.language,
        "normalization": "Unicode NFKC, casefold, letter-number tokenization, internal apostrophe removal",
        "interpretation": "WER and CER measure agreement between local ASR output and supplied text. They are not human listening scores or proof of speech quality.",
        "pairing": {
            "turns": len({row["turn_id"] for row in scored}),
            "baseline": args.baseline,
            "candidate": args.candidate,
            "candidate_minus_baseline_wer_percentage_points": round((candidate_wer - baseline_wer) * 100, 6),
            "paired_turn_cluster_bootstrap_95_percent_interval_percentage_points": interval,
            "bootstrap_replicates": args.bootstrap_replicates,
            "seed": args.seed,
        },
        "runtime": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "tinyasr_source_revision": source_revision,
            "asr_model_sha256": _sha256_file(model),
            "vad_model_sha256": _sha256_file(vad),
            "worker_sha256": _sha256_file(worker),
            "evaluation_seconds": round(time.perf_counter() - started, 6),
        },
        "variants": variant_summaries,
        "examples": scored,
        "privacy": "The report omits audio paths, reference text, and recognized text. Turn IDs are copied from the manifest; use pseudonymous IDs.",
    }


def get_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--audio-root", type=Path, required=True)
    parser.add_argument("--baseline", default="baseline")
    parser.add_argument("--candidate", default="candidate")
    parser.add_argument("--language", required=True)
    parser.add_argument("--asr-model", type=Path, required=True)
    parser.add_argument("--vad-model", type=Path, required=True)
    parser.add_argument("--worker", type=Path)
    parser.add_argument("--tinyasr-source-revision")
    parser.add_argument("--beam-size", type=int, default=5)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--timeout-seconds", type=float, default=1800)
    parser.add_argument("--bootstrap-replicates", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, required=True)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = get_parser()
    args = parser.parse_args(argv)
    try:
        report = evaluate(args)
        _write_json_atomically(args.output.expanduser(), report)
    except (OSError, RuntimeError, TypeError, ValueError) as error:
        parser.error(str(error))
    print(json.dumps({
        "status": "scored",
        "turns": report["pairing"]["turns"],
        "baseline_wer": report["variants"][args.baseline]["wer"],
        "candidate_wer": report["variants"][args.candidate]["wer"],
        "output": str(args.output),
    }, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
