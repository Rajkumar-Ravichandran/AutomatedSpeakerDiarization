"""Compare two matched TinyASR FLEURS reports with a paired cluster bootstrap."""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

MATCH_KEYS = (
    "dataset",
    "dataset_revision",
    "datasets_version",
    "config",
    "split",
    "split_rows",
    "sample_count",
    "sample_method",
    "normalization_version",
    "tinyasr_language",
    "beam_size",
    "threads",
    "python_version",
    "platform",
    "asr_model_sha256",
    "vad_model_sha256",
)


def _output_paths(output: Path, markdown_output: Path) -> tuple[Path, Path]:
    paths = (output.expanduser(), markdown_output.expanduser())
    if any(path.is_symlink() for path in paths):
        raise ValueError("output paths must not be symlinks")
    resolved = tuple(path.resolve(strict=False) for path in paths)
    if resolved[0] == resolved[1]:
        raise ValueError("JSON and Markdown output paths must be different files")
    return resolved


def _write_text_atomically(path: Path, contents: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
    )
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(contents)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_name, path)
    except BaseException:
        try:
            os.unlink(temporary_name)
        except FileNotFoundError:
            pass
        raise


def _interval(values: np.ndarray) -> list[float]:
    lower, upper = np.quantile(values, [0.025, 0.975], method="linear")
    return [float(lower), float(upper)]


def _count(value: Any, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{label} must be an integer")
    if value < 0:
        raise ValueError(f"{label} must be non-negative")
    return value


def compare_reports(
    baseline: dict[str, Any],
    candidate: dict[str, Any],
    *,
    bootstrap_replicates: int = 10_000,
    seed: int = 20270101,
) -> dict[str, Any]:
    """Compare matched row errors and estimate paired WER/CER changes by sentence ID."""
    if (
        isinstance(bootstrap_replicates, bool)
        or not isinstance(bootstrap_replicates, int)
        or bootstrap_replicates < 1
    ):
        raise ValueError("bootstrap_replicates must be a positive integer")
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError("seed must be a non-negative integer")
    for key in MATCH_KEYS:
        if key not in baseline or key not in candidate:
            raise ValueError(f"both reports must record {key}")
        if baseline.get(key) != candidate.get(key):
            raise ValueError(f"reports do not match on {key}")

    baseline_examples = baseline.get("examples")
    candidate_examples = candidate.get("examples")
    if (
        not isinstance(baseline_examples, list)
        or not isinstance(candidate_examples, list)
        or not baseline_examples
        or len(baseline_examples) != len(candidate_examples)
    ):
        raise ValueError("reports must have the same non-empty example list")
    if baseline["sample_count"] != len(baseline_examples):
        raise ValueError("sample_count must match the example list length")

    # Keep each repeated FLEURS sentence ID together when sampling rows.
    grouped: dict[int | str, np.ndarray] = {}
    word_improved = word_regressed = word_tied = 0
    char_improved = char_regressed = char_tied = 0
    for old, new in zip(baseline_examples, candidate_examples, strict=True):
        if (old.get("ordinal"), old.get("id")) != (new.get("ordinal"), new.get("id")):
            raise ValueError("reports do not contain the same rows in the same order")
        sentence_id = old.get("id")
        if isinstance(sentence_id, bool) or not isinstance(sentence_id, (int, str)):
            raise TypeError("example sentence IDs must be strings or integers")
        try:
            old_score = old["tinyasr"]
            new_score = new["tinyasr"]
            reference_words = _count(old_score["reference_words"], "reference_words")
            reference_characters = _count(
                old_score["reference_characters"], "reference_characters"
            )
            if reference_words < 1 or reference_characters < 1:
                raise ValueError("reference totals must be positive")
            if (
                _count(new_score["reference_words"], "reference_words")
                != reference_words
            ):
                raise ValueError("matched rows must use the same reference word totals")
            if (
                _count(new_score["reference_characters"], "reference_characters")
                != reference_characters
            ):
                raise ValueError(
                    "matched rows must use the same reference character totals"
                )
            old_word_errors = _count(old_score["word_errors"], "word_errors")
            new_word_errors = _count(new_score["word_errors"], "word_errors")
            old_char_errors = _count(old_score["character_errors"], "character_errors")
            new_char_errors = _count(new_score["character_errors"], "character_errors")
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError(f"invalid matched FLEURS row: {error}") from error

        grouped.setdefault(sentence_id, np.zeros(6, dtype=np.int64))
        grouped[sentence_id] += np.asarray(
            [
                old_word_errors,
                new_word_errors,
                reference_words,
                old_char_errors,
                new_char_errors,
                reference_characters,
            ],
            dtype=np.int64,
        )
        word_improved += new_word_errors < old_word_errors
        word_regressed += new_word_errors > old_word_errors
        word_tied += new_word_errors == old_word_errors
        char_improved += new_char_errors < old_char_errors
        char_regressed += new_char_errors > old_char_errors
        char_tied += new_char_errors == old_char_errors

    group_values = np.stack(list(grouped.values()))
    if len(group_values) < 2:
        raise ValueError("at least two sentence-ID clusters are required")
    totals = group_values.sum(axis=0)
    point_deltas = np.asarray(
        [
            totals[1] / totals[2] - totals[0] / totals[2],
            totals[4] / totals[5] - totals[3] / totals[5],
        ]
    )

    rng = np.random.default_rng(seed)
    wer_deltas = np.empty(bootstrap_replicates, dtype=float)
    cer_deltas = np.empty(bootstrap_replicates, dtype=float)
    group_count = len(group_values)
    for start in range(0, bootstrap_replicates, 512):
        stop = min(start + 512, bootstrap_replicates)
        batch_size = stop - start
        draws = rng.integers(0, group_count, size=(batch_size, group_count))
        counts = np.zeros((batch_size, group_count), dtype=np.int32)
        np.add.at(
            counts,
            (np.repeat(np.arange(batch_size), group_count), draws.ravel()),
            1,
        )
        sampled = counts @ group_values
        wer_deltas[start:stop] = (
            sampled[:, 1] / sampled[:, 2] - sampled[:, 0] / sampled[:, 2]
        )
        cer_deltas[start:stop] = (
            sampled[:, 4] / sampled[:, 5] - sampled[:, 3] / sampled[:, 5]
        )

    baseline_revision = baseline.get("tinyasr_source_revision")
    candidate_revision = candidate.get("tinyasr_source_revision")
    for revision in (baseline_revision, candidate_revision):
        if not isinstance(revision, str):
            raise TypeError("both reports must record a TinyASR source revision")
        if not re.fullmatch(r"[0-9a-f]{40}", revision):
            raise ValueError("TinyASR source revisions must be full commit IDs")
    timings: list[float] = []
    worker_modes: list[str] = []
    total_worker_times: list[float] = []
    for timing in (
        baseline.get("tinyasr_inference_seconds"),
        candidate.get("tinyasr_inference_seconds"),
    ):
        if (
            isinstance(timing, bool)
            or not isinstance(timing, (int, float))
            or not math.isfinite(timing)
            or timing < 0
        ):
            raise ValueError("reports must contain finite non-negative inference times")
        timings.append(float(timing))
    for report in (baseline, candidate):
        mode = report.get("tinyasr_worker_mode", "per-recording")
        if mode not in ("per-recording", "persistent"):
            raise ValueError("worker mode must be per-recording or persistent")
        worker_modes.append(mode)
        total = (
            report.get("tinyasr_worker_process_seconds")
            if mode == "persistent"
            else report.get("tinyasr_inference_seconds")
        )
        if (
            isinstance(total, bool)
            or not isinstance(total, (int, float))
            or not math.isfinite(total)
            or total < 0
        ):
            raise ValueError(
                f"{mode} reports need a finite non-negative total worker time"
            )
        total_worker_times.append(float(total))
    worker_time_delta = total_worker_times[1] - total_worker_times[0]
    return {
        "dataset": baseline["dataset"],
        "dataset_revision": baseline["dataset_revision"],
        "datasets_version": baseline["datasets_version"],
        "config": baseline["config"],
        "split": baseline["split"],
        "recordings": len(baseline_examples),
        "sentence_clusters": group_count,
        "normalization_version": baseline["normalization_version"],
        "tinyasr_language": baseline["tinyasr_language"],
        "beam_size": baseline["beam_size"],
        "threads": baseline["threads"],
        "python_version": baseline["python_version"],
        "platform": baseline["platform"],
        "asr_model_sha256": baseline["asr_model_sha256"],
        "vad_model_sha256": baseline["vad_model_sha256"],
        "baseline_source_revision": baseline_revision,
        "candidate_source_revision": candidate_revision,
        "baseline_wer": float(totals[0] / totals[2]),
        "candidate_wer": float(totals[1] / totals[2]),
        "candidate_minus_baseline_wer_percentage_points": float(point_deltas[0] * 100),
        "wer_difference_ci_95_percentage_points": [
            value * 100 for value in _interval(wer_deltas)
        ],
        "baseline_cer": float(totals[3] / totals[5]),
        "candidate_cer": float(totals[4] / totals[5]),
        "candidate_minus_baseline_cer_percentage_points": float(point_deltas[1] * 100),
        "cer_difference_ci_95_percentage_points": [
            value * 100 for value in _interval(cer_deltas)
        ],
        "recordings_word_errors_lower": word_improved,
        "recordings_word_errors_higher": word_regressed,
        "recordings_word_errors_equal": word_tied,
        "recordings_character_errors_lower": char_improved,
        "recordings_character_errors_higher": char_regressed,
        "recordings_character_errors_equal": char_tied,
        "baseline_inference_seconds": timings[0],
        "candidate_inference_seconds": timings[1],
        "baseline_worker_mode": worker_modes[0],
        "candidate_worker_mode": worker_modes[1],
        "baseline_total_worker_seconds": total_worker_times[0],
        "candidate_total_worker_seconds": total_worker_times[1],
        "candidate_minus_baseline_worker_seconds": worker_time_delta,
        "candidate_worker_time_change_percent": (
            worker_time_delta / total_worker_times[0] * 100
            if total_worker_times[0] > 0
            else None
        ),
        "bootstrap_replicates": bootstrap_replicates,
        "seed": seed,
        "interval_method": (
            "paired percentile bootstrap; resample FLEURS sentence IDs and keep all "
            "matched recordings for each sampled ID together"
        ),
        "limits": [
            "The sample contains read speech from one locale and one test split.",
            "Sentence IDs are the resampling clusters. The source reports do not retain speaker IDs, so intervals do not adjust for a speaker appearing under different sentence IDs.",
            "Timing fields describe one run per report. Total worker time uses the sum of per-recording calls for the per-recording mode and the full persistent worker process time for persistent mode; it does not establish a general speed difference.",
            "The result does not establish performance on spontaneous speech, noise, overlap, or other devices.",
        ],
    }


def render_markdown(report: dict[str, Any]) -> str:
    wer_low, wer_high = report["wer_difference_ci_95_percentage_points"]
    cer_low, cer_high = report["cer_difference_ci_95_percentage_points"]
    worker_percent = report["candidate_worker_time_change_percent"]
    worker_percent_text = (
        "not available" if worker_percent is None else f"{worker_percent:+.1f}%"
    )
    lines = [
        "# TinyASR runtime revision comparison",
        "",
        "Negative candidate-minus-baseline differences favor the candidate runtime.",
        "",
        "| Measure | Baseline | Candidate | Candidate minus baseline | 95% interval |",
        "|---|---:|---:|---:|---:|",
        f"| WER | {report['baseline_wer']:.2%} | {report['candidate_wer']:.2%} | {report['candidate_minus_baseline_wer_percentage_points']:+.2f} pp | [{wer_low:+.2f}, {wer_high:+.2f}] pp |",
        f"| CER | {report['baseline_cer']:.2%} | {report['candidate_cer']:.2%} | {report['candidate_minus_baseline_cer_percentage_points']:+.2f} pp | [{cer_low:+.2f}, {cer_high:+.2f}] pp |",
        "",
        f"Both runs use {report['recordings']} matched recordings across {report['sentence_clusters']} sentence-ID clusters. The bootstrap uses {report['bootstrap_replicates']:,} resamples and seed `{report['seed']}`.",
        "",
        f"- Baseline TinyASR source: `{report['baseline_source_revision']}`.",
        f"- Candidate TinyASR source: `{report['candidate_source_revision']}`.",
        f"- Normalization: `{report['normalization_version']}`.",
        f"- ASR model SHA-256: `{report['asr_model_sha256']}`; VAD model SHA-256: `{report['vad_model_sha256']}`.",
        f"- Language: `{report['tinyasr_language']}`; beam: {report['beam_size']}; threads: {report['threads']}; Python: {report['python_version']}; platform: {report['platform']}.",
        f"- WER row changes: {report['recordings_word_errors_lower']} lower, {report['recordings_word_errors_higher']} higher, {report['recordings_word_errors_equal']} equal.",
        f"- CER row changes: {report['recordings_character_errors_lower']} lower, {report['recordings_character_errors_higher']} higher, {report['recordings_character_errors_equal']} equal.",
        f"- Mode-specific inference totals: {report['baseline_inference_seconds']:.3f}s baseline, {report['candidate_inference_seconds']:.3f}s candidate. These fields have different scopes across worker modes and are not a direct comparison.",
        f"- Worker modes: `{report['baseline_worker_mode']}` baseline, `{report['candidate_worker_mode']}` candidate.",
        f"- Total worker time: {report['baseline_total_worker_seconds']:.3f}s baseline, {report['candidate_total_worker_seconds']:.3f}s candidate; change {report['candidate_minus_baseline_worker_seconds']:+.3f}s ({worker_percent_text}). This is one matched run, not a general speed claim.",
        "",
        "## Method and limits",
        "",
        f"- Dataset: `{report['dataset']}`, revision `{report['dataset_revision']}`, locale `{report['config']}`, split `{report['split']}`.",
        f"- Resampling method: {report['interval_method']}.",
        "- The interval is the 2.5th to 97.5th percentile of candidate-minus-baseline WER or CER differences.",
        *[f"- {limit}" for limit in report["limits"]],
        "- The report stores error counts and aggregate metrics. It does not store audio or transcript text.",
        "",
        "## Reproduce",
        "",
        "Run the comparison from the repository root with the two report paths:",
        "",
        "```bash",
        ".venv/bin/python -m scripts.compare_tinyasr_runtime_reports \\",
        "  BASELINE_REPORT.json CANDIDATE_REPORT.json \\",
        "  --output COMPARISON.json \\",
        "  --markdown-output COMPARISON.md",
        "```",
        "",
    ]
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--replicates", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=20270101)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--markdown-output", type=Path, required=True)
    args = parser.parse_args()
    try:
        output_path, markdown_path = _output_paths(args.output, args.markdown_output)
    except ValueError as error:
        parser.error(str(error))
    report = compare_reports(
        json.loads(args.baseline.read_text(encoding="utf-8")),
        json.loads(args.candidate.read_text(encoding="utf-8")),
        bootstrap_replicates=args.replicates,
        seed=args.seed,
    )
    _write_text_atomically(output_path, json.dumps(report, indent=2) + "\n")
    _write_text_atomically(markdown_path, render_markdown(report))
    print(f"Wrote {output_path} and {markdown_path}")


if __name__ == "__main__":
    main()
