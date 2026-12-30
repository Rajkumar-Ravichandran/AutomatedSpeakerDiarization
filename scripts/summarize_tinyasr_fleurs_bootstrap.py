"""Add paired sentence-cluster bootstrap intervals to existing FLEURS comparisons."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

DEFAULT_INPUTS = {
    "en_us": Path("docs/verification/tinyasr-vs-faster-whisper-fleurs-en-us-test.json"),
    "es_419": Path("docs/verification/tinyasr-fleurs-es-419-test.json"),
    "it_it": Path("docs/verification/tinyasr-fleurs-it-it-test.json"),
    "pt_br": Path("docs/verification/tinyasr-fleurs-pt-br-test.json"),
}
DEFAULT_SEED = 20261230
DEFAULT_REPLICATES = 10_000


def _interval(values: np.ndarray) -> list[float]:
    lower, upper = np.quantile(values, [0.025, 0.975], method="linear")
    return [float(lower), float(upper)]


def summarize_comparison(
    result: dict[str, Any], *, bootstrap_replicates: int, seed: int
) -> dict[str, Any]:
    """Estimate paired WER and CER differences by resampling whole sentence IDs."""
    if (
        isinstance(bootstrap_replicates, bool)
        or not isinstance(bootstrap_replicates, (int, np.integer))
        or bootstrap_replicates < 1
    ):
        raise ValueError("bootstrap_replicates must be a positive integer")
    if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)) or seed < 0:
        raise ValueError("seed must be a non-negative integer")
    examples = result.get("examples")
    if not isinstance(examples, list) or not examples:
        raise ValueError("comparison result must contain a non-empty examples list")

    # Each row stores matched scores. Group them before resampling because FLEURS
    # repeats sentence prompts for different speakers within a locale.
    grouped: dict[int | str, np.ndarray] = {}
    group_sizes: dict[int | str, int] = {}
    for example in examples:
        try:
            sentence_id = example["id"]
            tiny = example["tinyasr"]
            whisper = example["faster_whisper_base"]
            reference_words = int(tiny["reference_words"])
            reference_characters = int(tiny["reference_characters"])
            values = np.asarray(
                [
                    int(tiny["word_errors"]),
                    reference_words,
                    int(tiny["character_errors"]),
                    reference_characters,
                    int(whisper["word_errors"]),
                    int(whisper["character_errors"]),
                ],
                dtype=np.int64,
            )
            if reference_words < 1 or reference_characters < 1:
                raise ValueError("reference totals must be positive")
            if int(whisper["reference_words"]) != reference_words:
                raise ValueError("both models must use the same reference word totals")
            if int(whisper["reference_characters"]) != reference_characters:
                raise ValueError("both models must use the same reference character totals")
            if np.any(values[[0, 2, 4, 5]] < 0):
                raise ValueError("error counts must be non-negative")
            if isinstance(sentence_id, bool) or not isinstance(sentence_id, (int, str)):
                raise TypeError("sentence IDs must be strings or integers")
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError(f"invalid paired FLEURS result row: {error}") from error
        grouped.setdefault(sentence_id, np.zeros(6, dtype=np.int64))
        grouped[sentence_id] += values
        group_sizes[sentence_id] = group_sizes.get(sentence_id, 0) + 1

    group_values = np.stack(list(grouped.values()))
    group_count = len(group_values)
    if group_count < 2:
        raise ValueError("at least two sentence IDs are required for cluster bootstrap")

    totals = group_values.sum(axis=0)
    point_deltas = np.asarray(
        [
            totals[0] / totals[1] - totals[4] / totals[1],
            totals[2] / totals[3] - totals[5] / totals[3],
        ]
    )

    rng = np.random.default_rng(seed)
    wer_deltas = np.empty(bootstrap_replicates, dtype=float)
    cer_deltas = np.empty(bootstrap_replicates, dtype=float)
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
        wer_deltas[start:stop] = sampled[:, 0] / sampled[:, 1] - sampled[:, 4] / sampled[:, 1]
        cer_deltas[start:stop] = sampled[:, 2] / sampled[:, 3] - sampled[:, 5] / sampled[:, 3]

    return {
        "config": result.get("config"),
        "split": result.get("split"),
        "recordings": len(examples),
        "sentence_clusters": group_count,
        "sentence_cluster_size_min": min(group_sizes.values()),
        "sentence_cluster_size_max": max(group_sizes.values()),
        "tinyasr_minus_faster_whisper_wer_percentage_points": float(point_deltas[0] * 100),
        "wer_difference_ci_95_percentage_points": [value * 100 for value in _interval(wer_deltas)],
        "tinyasr_minus_faster_whisper_cer_percentage_points": float(point_deltas[1] * 100),
        "cer_difference_ci_95_percentage_points": [value * 100 for value in _interval(cer_deltas)],
        "bootstrap_replicates": bootstrap_replicates,
        "seed": seed,
    }


def build_report(
    inputs: dict[str, Path], *, bootstrap_replicates: int, seed: int
) -> dict[str, Any]:
    results = []
    for index, (config, path) in enumerate(inputs.items()):
        data = json.loads(path.read_text(encoding="utf-8"))
        summary = summarize_comparison(
            data,
            bootstrap_replicates=bootstrap_replicates,
            seed=seed + index,
        )
        if summary["config"] != config:
            raise ValueError(f"{path} contains config {summary['config']!r}, expected {config!r}")
        results.append(summary)
    return {
        "dataset": "google/fleurs",
        "dataset_revision": "70bb2e84b976b7e960aa89f1c648e09c59f894dd",
        "split": "test",
        "comparison": "TinyASR minus Faster Whisper base",
        "interval_method": (
            "paired percentile bootstrap; resample FLEURS sentence IDs and keep all matched "
            "recordings for each sampled ID together"
        ),
        "wer_and_cer_units": "percentage points",
        "bootstrap_replicates": bootstrap_replicates,
        "base_seed": seed,
        "results": results,
        "limits": [
            "Intervals describe this FLEURS read-speech benchmark and these pinned model configurations.",
            "Sentence-ID resampling preserves repeated prompts. The saved comparison rows do not retain speaker IDs, so the bootstrap cannot adjust for a speaker appearing under different sentence IDs.",
            "These intervals describe prompt-cluster variation; they do not establish speaker-level performance or performance on spontaneous speech, noise, overlap, or other devices.",
            "The intervals quantify benchmark sampling uncertainty and do not include model-training or runtime uncertainty.",
            "The four locale intervals are descriptive and are not adjusted for multiple comparisons.",
        ],
    }


def render_markdown(report: dict[str, Any]) -> str:
    lines = [
        "# Paired TinyASR and Faster Whisper uncertainty",
        "",
        "This report adds uncertainty intervals to the existing full FLEURS comparisons. It does not rerun either model.",
        "",
        "The bootstrap resamples sentence IDs. When a sentence prompt appears for multiple speakers, all rows for that prompt stay together. Both systems remain paired within every sampled row. Negative differences favor TinyASR.",
        "The saved comparison rows do not retain speaker IDs. These intervals cannot adjust for a speaker appearing under different sentence IDs, so read them as prompt-cluster uncertainty rather than speaker-level generalization.",
        "",
        "| Locale | Recordings | Sentence IDs | TinyASR − Whisper WER (pp) | 95% interval | TinyASR − Whisper CER (pp) | 95% interval |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for result in report["results"]:
        wer_low, wer_high = result["wer_difference_ci_95_percentage_points"]
        cer_low, cer_high = result["cer_difference_ci_95_percentage_points"]
        lines.append(
            f"| `{result['config']}` | {result['recordings']} | {result['sentence_clusters']} | "
            f"{result['tinyasr_minus_faster_whisper_wer_percentage_points']:+.2f} | "
            f"[{wer_low:+.2f}, {wer_high:+.2f}] | "
            f"{result['tinyasr_minus_faster_whisper_cer_percentage_points']:+.2f} | "
            f"[{cer_low:+.2f}, {cer_high:+.2f}] |"
        )
    lines.extend(["", "## Method", ""])
    lines.extend(f"- {limit}" for limit in report["limits"])
    lines.extend(
        [
            f"- Resamples per locale: {report['bootstrap_replicates']:,}; base seed: {report['base_seed']}. Each locale uses the base seed plus its position in the fixed locale list.",
            "- The interval is the 2.5th to 97.5th percentile of paired cluster-bootstrap WER or CER differences.",
            "- This report uses the already saved per-recording edit counts. It stores no audio or transcript text.",
            "",
            "## Reproduce",
            "",
            "Run from the repository root:",
            "",
            "```bash",
            "python -m scripts.summarize_tinyasr_fleurs_bootstrap \\",
            "  --output docs/verification/tinyasr-fleurs-paired-bootstrap.json \\",
            "  --markdown-output docs/verification/tinyasr-fleurs-paired-bootstrap.md",
            "```",
            "",
        ]
    )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replicates", type=int, default=DEFAULT_REPLICATES)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("docs/verification/tinyasr-fleurs-paired-bootstrap.json"),
    )
    parser.add_argument(
        "--markdown-output",
        type=Path,
        default=Path("docs/verification/tinyasr-fleurs-paired-bootstrap.md"),
    )
    args = parser.parse_args()
    report = build_report(DEFAULT_INPUTS, bootstrap_replicates=args.replicates, seed=args.seed)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.markdown_output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    args.markdown_output.write_text(render_markdown(report), encoding="utf-8")
    print(f"Wrote {args.output} and {args.markdown_output}")


if __name__ == "__main__":
    main()
