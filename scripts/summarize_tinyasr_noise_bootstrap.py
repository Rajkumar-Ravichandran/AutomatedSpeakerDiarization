"""Summarize paired TinyASR noise results with sentence-cluster bootstrap intervals."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

DEFAULT_REPLICATES = 10_000
DEFAULT_SEED = 20261231


def summarize_noise_condition(
    examples: list[dict[str, Any]],
    condition: str,
    *,
    bootstrap_replicates: int = DEFAULT_REPLICATES,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """Estimate noisy-minus-clean WER/CER changes by resampling sentence IDs."""
    if isinstance(bootstrap_replicates, bool) or not isinstance(
        bootstrap_replicates, (int, np.integer)
    ) or bootstrap_replicates < 1:
        raise ValueError("bootstrap_replicates must be a positive integer")
    if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)) or seed < 0:
        raise ValueError("seed must be a non-negative integer")
    if not isinstance(condition, str) or not condition:
        raise ValueError("condition must be a non-empty string")
    if not isinstance(examples, list) or not examples:
        raise ValueError("examples must be a non-empty list")

    grouped: dict[int | str, np.ndarray] = {}
    group_sizes: dict[int | str, int] = {}
    for example in examples:
        try:
            sentence_id = example["id"]
            clean = example["tinyasr"]
            noisy = example["noise_conditions"][condition]["tinyasr"]
            clean_words = int(clean["reference_words"])
            clean_chars = int(clean["reference_characters"])
            if clean_words < 1 or clean_chars < 1:
                raise ValueError("reference totals must be positive")
            if int(noisy["reference_words"]) != clean_words:
                raise ValueError("clean and noisy reference word totals must match")
            if int(noisy["reference_characters"]) != clean_chars:
                raise ValueError("clean and noisy reference character totals must match")
            values = np.asarray(
                [
                    int(clean["word_errors"]),
                    clean_words,
                    int(clean["character_errors"]),
                    clean_chars,
                    int(noisy["word_errors"]),
                    int(noisy["character_errors"]),
                ],
                dtype=np.int64,
            )
            if np.any(values[[0, 2, 4, 5]] < 0):
                raise ValueError("error counts must be non-negative")
            if isinstance(sentence_id, bool) or not isinstance(sentence_id, (int, str)):
                raise TypeError("sentence IDs must be strings or integers")
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError(f"invalid paired noise result row: {error}") from error
        grouped.setdefault(sentence_id, np.zeros(6, dtype=np.int64))
        grouped[sentence_id] += values
        group_sizes[sentence_id] = group_sizes.get(sentence_id, 0) + 1

    group_values = np.stack(list(grouped.values()))
    group_count = len(group_values)
    if group_count < 2:
        raise ValueError("at least two sentence IDs are required for cluster bootstrap")
    totals = group_values.sum(axis=0)
    clean_wer = totals[0] / totals[1]
    noisy_wer = totals[4] / totals[1]
    clean_cer = totals[2] / totals[3]
    noisy_cer = totals[5] / totals[3]

    rng = np.random.default_rng(seed)
    deltas = np.empty((bootstrap_replicates, 2), dtype=float)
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
        deltas[start:stop, 0] = 100 * (
            sampled[:, 4] / sampled[:, 1] - sampled[:, 0] / sampled[:, 1]
        )
        deltas[start:stop, 1] = 100 * (
            sampled[:, 5] / sampled[:, 3] - sampled[:, 2] / sampled[:, 3]
        )

    intervals = np.quantile(deltas, [0.025, 0.975], axis=0, method="linear")
    return {
        "condition": condition,
        "recordings": len(examples),
        "sentence_clusters": group_count,
        "sentence_cluster_size_min": min(group_sizes.values()),
        "sentence_cluster_size_max": max(group_sizes.values()),
        "clean_wer": float(clean_wer),
        "noisy_wer": float(noisy_wer),
        "wer_delta_percentage_points": float(100 * (noisy_wer - clean_wer)),
        "wer_delta_ci_95_percentage_points": intervals[:, 0].tolist(),
        "clean_cer": float(clean_cer),
        "noisy_cer": float(noisy_cer),
        "cer_delta_percentage_points": float(100 * (noisy_cer - clean_cer)),
        "cer_delta_ci_95_percentage_points": intervals[:, 1].tolist(),
        "bootstrap_replicates": int(bootstrap_replicates),
        "seed": int(seed),
    }


def summarize_run(
    result: dict[str, Any], *, bootstrap_replicates: int, seed: int
) -> dict[str, Any]:
    if not isinstance(result, dict):
        raise TypeError("input JSON must contain an object")
    noise = result.get("noise_robustness")
    if not isinstance(noise, dict):
        raise TypeError("input must contain a noise_robustness object")
    if "conditions" not in noise:
        raise ValueError("input must contain noise_robustness.conditions")
    if not isinstance(noise["conditions"], dict):
        raise TypeError("noise_robustness.conditions must be an object")
    examples = result.get("examples")
    if not isinstance(examples, list) or not examples:
        raise ValueError("input must contain a non-empty examples list")
    conditions = list(noise["conditions"])
    if not conditions:
        raise ValueError("input must contain at least one noise condition")
    return {
        "dataset": result.get("dataset"),
        "dataset_revision": result.get("dataset_revision"),
        "config": result.get("config"),
        "split": result.get("split"),
        "noise_type": noise.get("noise_type"),
        "snr_definition": noise.get("snr_definition"),
        "noise_generator": noise.get("noise_generator"),
        "numpy_version": noise.get("numpy_version"),
        "peak_handling": noise.get("peak_handling"),
        "base_seed": noise.get("base_seed"),
        "interval_method": "paired percentile bootstrap; resample sentence IDs and keep repeated rows together",
        "wer_and_cer_delta_units": "percentage points",
        "results": [
            summarize_noise_condition(
                examples,
                condition,
                bootstrap_replicates=bootstrap_replicates,
                seed=seed + index,
            )
            for index, condition in enumerate(conditions)
        ],
        "limits": [
            "Intervals describe the selected FLEURS split and synthetic noise conditions only.",
            "White noise does not represent room acoustics, competing speech, reverberation, or device noise.",
            "Repeated sentence IDs are kept together; the saved rows do not retain speaker IDs, so the intervals do not adjust for speakers.",
            "The intervals for multiple SNR conditions are not adjusted for multiple comparisons.",
            "The intervals describe benchmark sampling variation, not model, device, or real-world uncertainty.",
        ],
    }


def markdown_report(summary: dict[str, Any]) -> str:
    """Render a compact, self-contained human-readable summary."""
    lines = [
        "# TinyASR FLEURS noise stress summary",
        "",
        f"- Dataset: `{summary.get('dataset')}` at `{summary.get('dataset_revision')}`.",
        f"- Locale and split: `{summary.get('config')}` / `{summary.get('split')}`.",
        f"- Method: {summary.get('interval_method')}.",
        f"- Noise: {summary.get('noise_type')}.",
        f"- SNR: {summary.get('snr_definition')}.",
        f"- Generator: {summary.get('noise_generator')} (NumPy {summary.get('numpy_version')}); {summary.get('peak_handling')}.",
        "- Error-rate changes and intervals use percentage points.",
        "",
        "| SNR | Rows | Sentence groups | Clean WER | Noisy WER | WER change (95% CI) | Clean CER | Noisy CER | CER change (95% CI) |",
        "| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in summary["results"]:
        wer_low, wer_high = row["wer_delta_ci_95_percentage_points"]
        cer_low, cer_high = row["cer_delta_ci_95_percentage_points"]
        lines.append(
            f"| {row['condition']} | {row['recordings']} | {row['sentence_clusters']} "
            f"| {row['clean_wer']:.1%} | {row['noisy_wer']:.1%} "
            f"| {row['wer_delta_percentage_points']:+.2f} ({wer_low:+.2f}, {wer_high:+.2f}) "
            f"| {row['clean_cer']:.1%} | {row['noisy_cer']:.1%} "
            f"| {row['cer_delta_percentage_points']:+.2f} ({cer_low:+.2f}, {cer_high:+.2f}) |"
        )
    lines.extend(["", "## Limits", ""])
    lines.extend(f"- {limit}" for limit in summary["limits"])
    lines.extend(
        [
            "",
            (
                "The paired differences use the clean and noisy results for the same FLEURS rows. "
                "The bootstrap keeps repeated sentence IDs together."
            ),
            "",
        ]
    )
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("--replicates", type=int, default=DEFAULT_REPLICATES)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--markdown-output", type=Path)
    args = parser.parse_args()
    try:
        result = json.loads(args.input.read_text(encoding="utf-8"))
        summary = summarize_run(
            result, bootstrap_replicates=args.replicates, seed=args.seed
        )
    except (OSError, json.JSONDecodeError, TypeError, ValueError) as error:
        parser.error(str(error))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    if args.markdown_output:
        args.markdown_output.parent.mkdir(parents=True, exist_ok=True)
        args.markdown_output.write_text(markdown_report(summary), encoding="utf-8")
    print(f"Wrote paired noise summary to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
