# TinyASR FLEURS error rates by dataset-provided gender label

This report reuses saved per-recording edit counts. It reads only the pinned FLEURS `id` and `gender` metadata. It does not run either speech model or save audio, transcripts, row IDs, or individual labels.

The saved counts use legacy normalization v1, which splits internal apostrophes into separate word tokens. The report JSON records this version. Its English subgroup rates are not directly comparable with the updated English v2 result.

WER and CER are error totals divided by reference totals. Each interval resamples FLEURS sentence IDs and keeps all matched recordings for a sampled sentence together. When Faster Whisper results exist, the difference is TinyASR minus Faster Whisper; negative values favor TinyASR.

| Locale | Dataset label | Recordings | Sentence IDs | TinyASR WER, 95% CI | TinyASR CER, 95% CI | WER difference, pp, 95% CI | CER difference, pp, 95% CI |
|---|---|---:|---:|---:|---:|---:|---:|
| `en_us` | female | 412 | 290 | 11.93% [10.53%, 13.40%] | 6.86% [5.59%, 8.22%] | +2.19 [+0.89, +3.59] | +2.39 [+1.19, +3.70] |
| `en_us` | male | 235 | 191 | 11.31% [9.25%, 13.80%] | 6.53% [4.63%, 9.10%] | +1.46 [-0.45, +3.87] | +1.83 [+0.00, +4.38] |
| `es_419` | female | 304 | 224 | 6.07% [5.14%, 7.01%] | 2.34% [1.86%, 2.84%] | -4.70 [-5.63, -3.80] | -1.22 [-1.70, -0.77] |
| `es_419` | male | 604 | 324 | 5.37% [4.73%, 6.06%] | 1.80% [1.53%, 2.10%] | -5.03 [-5.81, -4.28] | -1.55 [-1.97, -1.21] |
| `it_it` | female | 827 | 346 | 4.79% [4.24%, 5.39%] | 1.36% [1.16%, 1.58%] | -10.86 [-11.72, -10.01] | -2.41 [-2.66, -2.15] |
| `it_it` | male | 38 | 38 | 8.07% [5.76%, 10.60%] | 2.10% [1.40%, 2.91%] | -15.29 [-19.65, -11.46] | -3.87 [-5.26, -2.64] |
| `pt_br` | male | 919 | 349 | 6.98% [6.27%, 7.73%] | 2.66% [2.26%, 3.11%] | -5.60 [-6.22, -5.00] | -1.83 [-2.11, -1.57] |
| `hi_in` | female | 209 | 169 | 14.39% [12.15%, 16.92%] | 10.36% [7.95%, 13.16%] | — | — |
| `hi_in` | male | 209 | 164 | 12.18% [10.54%, 14.00%] | 8.12% [6.44%, 10.15%] | — | — |
| `bn_in` | male | 920 | 349 | 14.83% [13.63%, 16.08%] | 5.19% [4.37%, 6.12%] | — | — |

## Label coverage

- `en_us`: no evaluated rows carry the `other` label. The model error rate for these labels is not measurable in this evaluation sample.
- `es_419`: no evaluated rows carry the `other` label. The model error rate for these labels is not measurable in this evaluation sample.
- `it_it`: no evaluated rows carry the `other` label. The model error rate for these labels is not measurable in this evaluation sample.
- `pt_br`: no evaluated rows carry the `female`, `other` label. The model error rate for these labels is not measurable in this evaluation sample.
- `hi_in`: no evaluated rows carry the `other` label. The model error rate for these labels is not measurable in this evaluation sample.
- `bn_in`: no evaluated rows carry the `female`, `other` label. The model error rate for these labels is not measurable in this evaluation sample.

## Method and limits

- The labels are dataset-provided classes. They are not verified personal identity attributes.
- The pinned FLEURS split schema has no speaker ID column. The bootstrap clusters repeated sentence IDs, not speakers.
- These descriptive results cover only the saved split, sample, and model configurations. They do not establish fairness or speaker-level performance.
- Small groups and unequal recording counts can make intervals wide or unstable. The report does not test equivalence between groups.
- The report makes multiple descriptive comparisons and does not adjust intervals for multiple comparisons.
- The intervals describe benchmark sampling variation. They do not include model-training or device variation.
- Dataset revision: `70bb2e84b976b7e960aa89f1c648e09c59f894dd`. Bootstrap replicates per group: 10,000; seed: 20261230.
- Group intervals use a percentile bootstrap over sentence IDs within each dataset label. They do not support a causal comparison between labels.
- Metadata schema: [pinned FLEURS dataset card](https://huggingface.co/datasets/google/fleurs/blob/70bb2e84b976b7e960aa89f1c648e09c59f894dd/README.md). The FLEURS maintainers also document the speaker-ID limit in [dataset discussion 7](https://huggingface.co/datasets/google/fleurs/discussions/7).

## Reproduce

Run from the repository root after installing `requirements-evaluation.txt`:

```bash
python -m scripts.analyze_tinyasr_fleurs_gender \
  --output docs/verification/tinyasr-fleurs-gender-stratified-2026-12-30.json \
  --markdown-output docs/verification/tinyasr-fleurs-gender-stratified-2026-12-30.md
```
