"""Report TinyASR error rates by the pinned FLEURS gender label."""

from __future__ import annotations

import argparse
import json
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

DATASET_ID = "google/fleurs"
DATASET_REVISION = "70bb2e84b976b7e960aa89f1c648e09c59f894dd"
DEFAULT_INPUTS = {
    "en_us": Path("docs/verification/tinyasr-vs-faster-whisper-fleurs-en-us-test.json"),
    "es_419": Path("docs/verification/tinyasr-fleurs-es-419-test.json"),
    "it_it": Path("docs/verification/tinyasr-fleurs-it-it-test.json"),
    "pt_br": Path("docs/verification/tinyasr-fleurs-pt-br-test.json"),
    "hi_in": Path("docs/verification/tinyasr-fleurs-hi-in-test.json"),
    "bn_in": Path("docs/verification/tinyasr-fleurs-bn-in-test.json"),
}
DEFAULT_SEED = 20261230
DEFAULT_REPLICATES = 10_000
GENDER_LABELS = ("male", "female", "other")
METRIC_FIELDS = (
    "word_errors",
    "reference_words",
    "character_errors",
    "reference_characters",
)


def _validate_result(result: Mapping[str, Any], config: str) -> list[dict[str, Any]]:
    if result.get("dataset") != DATASET_ID:
        raise ValueError("input result does not use the expected FLEURS dataset")
    if result.get("dataset_revision") != DATASET_REVISION:
        raise ValueError("input result does not use the pinned FLEURS revision")
    if result.get("config") != config:
        raise ValueError(
            f"input result has config {result.get('config')!r}, expected {config!r}"
        )
    if result.get("split") not in {"test", "validation"}:
        raise ValueError("input result has an unsupported FLEURS split")
    examples = result.get("examples")
    if not isinstance(examples, list) or not examples:
        raise ValueError("input result must contain at least one example")
    split_rows = result.get("split_rows")
    if (
        isinstance(split_rows, bool)
        or not isinstance(split_rows, int)
        or split_rows < 1
    ):
        raise ValueError("input result must declare a positive split row count")
    ordinals: set[int] = set()
    for example in examples:
        if not isinstance(example, dict):
            raise TypeError("each result example must be an object")
        ordinal = example.get("ordinal")
        sample_id = example.get("id")
        if isinstance(ordinal, bool) or not isinstance(ordinal, int) or ordinal < 0:
            raise ValueError("each result example needs a non-negative integer ordinal")
        if ordinal >= split_rows:
            raise ValueError(f"result ordinal {ordinal} is outside the declared split")
        if ordinal in ordinals:
            raise ValueError(f"duplicate result ordinal: {ordinal}")
        ordinals.add(ordinal)
        if isinstance(sample_id, bool) or not isinstance(sample_id, int):
            raise TypeError(
                f"result example at ordinal {ordinal} has an invalid FLEURS id"
            )
    return examples


def join_gender_labels(
    result: Mapping[str, Any],
    metadata_rows: Iterable[Mapping[str, Any]],
    gender_names: Sequence[str],
    *,
    config: str,
) -> list[dict[str, Any]]:
    """Join result rows to labels by dataset ordinal and verify the sample ID."""
    examples = _validate_result(result, config)
    expected = {example["ordinal"]: example["id"] for example in examples}
    joined: dict[int, str] = {}
    for ordinal, row in enumerate(metadata_rows):
        if ordinal not in expected:
            if ordinal >= max(expected):
                break
            continue
        if row.get("id") != expected[ordinal]:
            raise ValueError(
                f"FLEURS id mismatch at ordinal {ordinal}: "
                f"expected {expected[ordinal]!r}, got {row.get('id')!r}"
            )
        label_id = row.get("gender")
        if isinstance(label_id, bool) or not isinstance(label_id, (int, np.integer)):
            raise TypeError(f"FLEURS row {ordinal} has an invalid gender label")
        if not 0 <= label_id < len(gender_names):
            raise ValueError(f"FLEURS row {ordinal} has an unknown gender label id")
        joined[ordinal] = gender_names[label_id]
    missing = sorted(set(expected) - set(joined))
    if missing:
        raise ValueError(f"FLEURS metadata is missing result ordinals: {missing[:5]}")
    return [
        {**example, "gender_label": joined[example["ordinal"]]} for example in examples
    ]


def _row_values(example: Mapping[str, Any], model: str) -> list[int]:
    scores = example.get(model)
    if not isinstance(scores, dict):
        raise TypeError(f"result example is missing the {model} score")
    values: list[int] = []
    for field in METRIC_FIELDS:
        value = scores.get(field)
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise ValueError(f"{model}.{field} must be a non-negative integer")
        values.append(value)
    if values[1] < 1 or values[3] < 1:
        raise ValueError("reference word and character counts must be positive")
    return values


def _rate(error_count: float, reference_count: float) -> float:
    if reference_count <= 0:
        raise ValueError("reference count must be positive")
    return float(error_count / reference_count)


def _bootstrap_group(
    examples: list[dict[str, Any]],
    models: list[str],
    *,
    replicates: int,
    seed: int,
) -> dict[str, Any]:
    clusters: dict[int, np.ndarray] = {}
    for example in examples:
        sentence_id = example["id"]
        if isinstance(sentence_id, bool) or not isinstance(sentence_id, int):
            raise TypeError("FLEURS sentence IDs must be integers")
        values = np.asarray(
            [value for model in models for value in _row_values(example, model)],
            dtype=np.int64,
        )
        if sentence_id in clusters:
            clusters[sentence_id] += values
        else:
            clusters[sentence_id] = values
    group_values = np.stack(list(clusters.values()))
    totals = group_values.sum(axis=0)
    metrics: dict[str, Any] = {}
    if len(clusters) < 2:
        for index, model in enumerate(models):
            offset = index * 4
            metrics[model] = {
                "wer": _rate(totals[offset], totals[offset + 1]),
                "wer_ci_95": None,
                "cer": _rate(totals[offset + 2], totals[offset + 3]),
                "cer_ci_95": None,
            }
        if len(models) == 2:
            metrics["tinyasr_minus_faster_whisper_base"] = {
                "wer_percentage_points": (
                    metrics[models[0]]["wer"] - metrics[models[1]]["wer"]
                )
                * 100,
                "wer_ci_95_percentage_points": None,
                "cer_percentage_points": (
                    metrics[models[0]]["cer"] - metrics[models[1]]["cer"]
                )
                * 100,
                "cer_ci_95_percentage_points": None,
            }
        return {
            "recordings": len(examples),
            "sentence_ids": len(clusters),
            "metrics": metrics,
        }

    rng = np.random.default_rng(seed)
    word_rates = {model: np.empty(replicates, dtype=float) for model in models}
    character_rates = {model: np.empty(replicates, dtype=float) for model in models}
    delta_word = np.empty(replicates, dtype=float) if len(models) == 2 else None
    delta_character = np.empty(replicates, dtype=float) if len(models) == 2 else None
    for start in range(0, replicates, 512):
        stop = min(start + 512, replicates)
        batch_size = stop - start
        draws = rng.integers(0, len(group_values), size=(batch_size, len(group_values)))
        counts = np.zeros((batch_size, len(group_values)), dtype=np.int32)
        np.add.at(
            counts,
            (np.repeat(np.arange(batch_size), len(group_values)), draws.ravel()),
            1,
        )
        sampled = counts @ group_values
        for index, model in enumerate(models):
            offset = index * 4
            word_rates[model][start:stop] = sampled[:, offset] / sampled[:, offset + 1]
            character_rates[model][start:stop] = (
                sampled[:, offset + 2] / sampled[:, offset + 3]
            )
        if len(models) == 2:
            assert delta_word is not None and delta_character is not None
            delta_word[start:stop] = (
                word_rates[models[0]][start:stop] - word_rates[models[1]][start:stop]
            )
            delta_character[start:stop] = (
                character_rates[models[0]][start:stop]
                - character_rates[models[1]][start:stop]
            )

    for index, model in enumerate(models):
        offset = index * 4
        word_samples = word_rates[model]
        character_samples = character_rates[model]
        metrics[model] = {
            "wer": _rate(totals[offset], totals[offset + 1]),
            "wer_ci_95": [
                float(value)
                for value in np.quantile(word_samples, [0.025, 0.975], method="linear")
            ],
            "cer": _rate(totals[offset + 2], totals[offset + 3]),
            "cer_ci_95": [
                float(value)
                for value in np.quantile(
                    character_samples, [0.025, 0.975], method="linear"
                )
            ],
        }
    if len(models) == 2:
        tiny = metrics[models[0]]
        baseline = metrics[models[1]]
        assert delta_word is not None and delta_character is not None
        metrics["tinyasr_minus_faster_whisper_base"] = {
            "wer_percentage_points": (tiny["wer"] - baseline["wer"]) * 100,
            "wer_ci_95_percentage_points": [
                float(value * 100)
                for value in np.quantile(delta_word, [0.025, 0.975], method="linear")
            ],
            "cer_percentage_points": (tiny["cer"] - baseline["cer"]) * 100,
            "cer_ci_95_percentage_points": [
                float(value * 100)
                for value in np.quantile(
                    delta_character, [0.025, 0.975], method="linear"
                )
            ],
        }
    return {
        "recordings": len(examples),
        "sentence_ids": len(clusters),
        "metrics": metrics,
    }


def summarize_gender_groups(
    examples: list[dict[str, Any]], *, replicates: int, seed: int
) -> list[dict[str, Any]]:
    if not examples:
        raise ValueError("at least one FLEURS example is required")
    if (
        isinstance(replicates, bool)
        or not isinstance(replicates, int)
        or replicates < 1
    ):
        raise ValueError("replicates must be a positive integer")
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError("seed must be a non-negative integer")
    grouped: dict[str, list[dict[str, Any]]] = {}
    models = ["tinyasr"]
    if any("faster_whisper_base" in example for example in examples):
        if not all("faster_whisper_base" in example for example in examples):
            raise ValueError(
                "baseline scores must be present for every example or none"
            )
        models.append("faster_whisper_base")
    for example in examples:
        label = example.get("gender_label")
        if not isinstance(label, str) or not label.strip():
            raise ValueError("each example must have a non-empty gender label")
        _row_values(example, "tinyasr")
        if len(models) == 2:
            tiny = _row_values(example, "tinyasr")
            baseline = _row_values(example, "faster_whisper_base")
            if tiny[1] != baseline[1] or tiny[3] != baseline[3]:
                raise ValueError("paired models must use the same reference counts")
        grouped.setdefault(label, []).append(example)
    return [
        {
            "gender_label": label,
            "bootstrap_seed": seed + index,
            **_bootstrap_group(
                values,
                models,
                replicates=replicates,
                seed=seed + index,
            ),
        }
        for index, (label, values) in enumerate(sorted(grouped.items()))
    ]


def load_gender_metadata(
    result: Mapping[str, Any], config: str
) -> list[dict[str, Any]]:
    try:
        from datasets import load_dataset
    except ImportError as error:
        raise RuntimeError(
            "FLEURS metadata analysis needs datasets; install requirements-evaluation.txt"
        ) from error
    _validate_result(result, config)
    dataset = load_dataset(
        DATASET_ID,
        config,
        split=result["split"],
        revision=DATASET_REVISION,
        streaming=True,
    )
    if "speaker_id" in dataset.features:
        raise ValueError(
            "pinned FLEURS schema changed; review speaker-cluster handling"
        )
    feature = dataset.features.get("gender")
    names = getattr(feature, "names", None)
    if not isinstance(names, list) or not names or not hasattr(feature, "int2str"):
        raise ValueError("pinned FLEURS metadata has no supported gender class labels")
    if tuple(names) != GENDER_LABELS:
        raise ValueError(f"unexpected pinned FLEURS gender labels: {names!r}")
    selected = dataset.select_columns(["id", "gender"])
    return join_gender_labels(result, selected, names, config=config)


def build_report(
    inputs: Mapping[str, Path], *, replicates: int, seed: int
) -> dict[str, Any]:
    if not inputs:
        raise ValueError("at least one FLEURS result input is required")
    if (
        isinstance(replicates, bool)
        or not isinstance(replicates, int)
        or replicates < 1
    ):
        raise ValueError("replicates must be a positive integer")
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError("seed must be a non-negative integer")
    results = []
    for index, (config, path) in enumerate(inputs.items()):
        source = json.loads(path.read_text(encoding="utf-8"))
        examples = load_gender_metadata(source, config)
        groups = summarize_gender_groups(
            examples,
            replicates=replicates,
            seed=seed + index * replicates,
        )
        results.append(
            {
                "config": config,
                "split": source["split"],
                "sample_count": len(examples),
                "split_rows": source.get("split_rows"),
                "sample_method": source.get("sample_method"),
                "absent_labels": sorted(
                    set(GENDER_LABELS) - {group["gender_label"] for group in groups}
                ),
                "model_settings": {
                    "tinyasr": {
                        "asr_model_sha256": source.get("asr_model_sha256"),
                        "language": source.get("tinyasr_language"),
                        "beam_size": source.get("beam_size"),
                        "threads": source.get("threads"),
                    },
                    "faster_whisper_base": {
                        key: source.get("faster_whisper_base", {}).get(key)
                        for key in (
                            "model_id",
                            "model_revision",
                            "faster_whisper_version",
                            "ctranslate2_version",
                            "compute_type",
                            "beam_size",
                            "best_of",
                            "cpu_threads",
                        )
                    }
                    if isinstance(source.get("faster_whisper_base"), dict)
                    else None,
                },
                "groups": groups,
            }
        )
    return {
        "dataset": DATASET_ID,
        "dataset_revision": DATASET_REVISION,
        "label": "gender class supplied by the pinned FLEURS dataset",
        "gender_label_values": list(GENDER_LABELS),
        "sources": [
            f"https://huggingface.co/datasets/google/fleurs/blob/{DATASET_REVISION}/README.md",
            "https://huggingface.co/datasets/google/fleurs/discussions/7",
        ],
        "bootstrap": {
            "method": "percentile cluster bootstrap by FLEURS sentence ID; paired resampling when a baseline exists",
            "replicates_per_group": replicates,
            "seed": seed,
            "interval": "2.5th to 97.5th percentile",
            "quantile_method": "linear",
            "numpy_version": np.__version__,
        },
        "results": results,
        "limits": [
            "The labels are dataset-provided classes. They are not verified personal identity attributes.",
            "The pinned FLEURS split schema has no speaker ID column. The bootstrap clusters repeated sentence IDs, not speakers.",
            "These descriptive results cover only the saved split, sample, and model configurations. They do not establish fairness or speaker-level performance.",
            "Small groups and unequal recording counts can make intervals wide or unstable. The report does not test equivalence between groups.",
            "The report makes multiple descriptive comparisons and does not adjust intervals for multiple comparisons.",
            "The intervals describe benchmark sampling variation. They do not include model-training or device variation.",
        ],
    }


def _format_interval(estimate: float, interval: list[float] | None) -> str:
    if interval is None:
        return f"{estimate * 100:.2f}% (CI not estimable)"
    return f"{estimate * 100:.2f}% [{interval[0] * 100:.2f}%, {interval[1] * 100:.2f}%]"


def render_markdown(report: Mapping[str, Any]) -> str:
    lines = [
        "# TinyASR FLEURS error rates by dataset-provided gender label",
        "",
        "This report reuses saved per-recording edit counts. It reads only the pinned FLEURS `id` and `gender` metadata. It does not run either speech model or save audio, transcripts, row IDs, or individual labels.",
        "",
        "WER and CER are error totals divided by reference totals. Each interval resamples FLEURS sentence IDs and keeps all matched recordings for a sampled sentence together. When Faster Whisper results exist, the difference is TinyASR minus Faster Whisper; negative values favor TinyASR.",
        "",
        "| Locale | Dataset label | Recordings | Sentence IDs | TinyASR WER, 95% CI | TinyASR CER, 95% CI | WER difference, pp, 95% CI | CER difference, pp, 95% CI |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for result in report["results"]:
        for group in result["groups"]:
            tiny = group["metrics"]["tinyasr"]
            delta = group["metrics"].get("tinyasr_minus_faster_whisper_base")
            delta_wer = "—"
            delta_cer = "—"
            if delta is not None:
                delta_wer = f"{delta['wer_percentage_points']:+.2f} " + (
                    "(CI not estimable)"
                    if delta["wer_ci_95_percentage_points"] is None
                    else f"[{delta['wer_ci_95_percentage_points'][0]:+.2f}, "
                    f"{delta['wer_ci_95_percentage_points'][1]:+.2f}]"
                )
                delta_cer = f"{delta['cer_percentage_points']:+.2f} " + (
                    "(CI not estimable)"
                    if delta["cer_ci_95_percentage_points"] is None
                    else f"[{delta['cer_ci_95_percentage_points'][0]:+.2f}, "
                    f"{delta['cer_ci_95_percentage_points'][1]:+.2f}]"
                )
            lines.append(
                f"| `{result['config']}` | {group['gender_label']} | {group['recordings']} | "
                f"{group['sentence_ids']} | "
                f"{_format_interval(tiny['wer'], tiny['wer_ci_95'])} | "
                f"{_format_interval(tiny['cer'], tiny['cer_ci_95'])} | "
                f"{delta_wer} | {delta_cer} |"
            )
    lines.extend(["", "## Label coverage", ""])
    for result in report["results"]:
        if result["absent_labels"]:
            absent = ", ".join(f"`{label}`" for label in result["absent_labels"])
            lines.append(
                f"- `{result['config']}`: no evaluated rows carry the {absent} label. "
                "The model error rate for these labels is not measurable in this evaluation sample."
            )
        else:
            lines.append(f"- `{result['config']}`: all pinned gender labels have rows.")
    lines.extend(["", "## Method and limits", ""])
    lines.extend(f"- {limit}" for limit in report["limits"])
    lines.extend(
        [
            f"- Dataset revision: `{report['dataset_revision']}`. Bootstrap replicates per group: {report['bootstrap']['replicates_per_group']:,}; seed: {report['bootstrap']['seed']}.",
            "- Group intervals use a percentile bootstrap over sentence IDs within each dataset label. They do not support a causal comparison between labels.",
            f"- Metadata schema: [pinned FLEURS dataset card](https://huggingface.co/datasets/google/fleurs/blob/{report['dataset_revision']}/README.md). The FLEURS maintainers also document the speaker-ID limit in [dataset discussion 7](https://huggingface.co/datasets/google/fleurs/discussions/7).",
            "",
            "## Reproduce",
            "",
            "Run from the repository root after installing `requirements-evaluation.txt`:",
            "",
            "```bash",
            "python -m scripts.analyze_tinyasr_fleurs_gender \\",
            "  --output docs/verification/tinyasr-fleurs-gender-stratified-2026-12-30.json \\",
            "  --markdown-output docs/verification/tinyasr-fleurs-gender-stratified-2026-12-30.md",
            "```",
            "",
        ]
    )
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replicates", type=int, default=DEFAULT_REPLICATES)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(
            "docs/verification/tinyasr-fleurs-gender-stratified-2026-12-30.json"
        ),
    )
    parser.add_argument(
        "--markdown-output",
        type=Path,
        default=Path(
            "docs/verification/tinyasr-fleurs-gender-stratified-2026-12-30.md"
        ),
    )
    args = parser.parse_args()
    output_paths = {args.output.resolve(), args.markdown_output.resolve()}
    if len(output_paths) != 2:
        parser.error("--output and --markdown-output must use different paths")
    input_paths = {path.resolve() for path in DEFAULT_INPUTS.values()}
    if output_paths & input_paths:
        parser.error("report outputs must not replace an input evaluation result")
    try:
        report = build_report(
            DEFAULT_INPUTS, replicates=args.replicates, seed=args.seed
        )
    except (OSError, RuntimeError, TypeError, ValueError) as error:
        parser.error(str(error))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.markdown_output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    args.markdown_output.write_text(render_markdown(report), encoding="utf-8")
    print(f"Wrote {args.output} and {args.markdown_output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
