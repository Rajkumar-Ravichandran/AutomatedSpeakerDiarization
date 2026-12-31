# Paired TinyASR and Faster Whisper uncertainty

This report adds uncertainty intervals to the existing full FLEURS comparisons. It does not rerun either model.

The saved comparisons use legacy normalization v1, which splits internal apostrophes into separate word tokens. The JSON records this version. Its English intervals are not directly comparable with the updated English v2 result.

The bootstrap resamples sentence IDs. When a sentence prompt appears for multiple speakers, all rows for that prompt stay together. Both systems remain paired within every sampled row. Negative differences favor TinyASR.
The saved comparison rows do not retain speaker IDs. These intervals cannot adjust for a speaker appearing under different sentence IDs, so read them as prompt-cluster uncertainty rather than speaker-level generalization.

| Locale | Recordings | Sentence IDs | TinyASR − Whisper WER (pp) | 95% interval | TinyASR − Whisper CER (pp) | 95% interval |
|---|---:|---:|---:|---:|---:|---:|
| `en_us` | 647 | 350 | +1.93 | [+0.79, +3.15] | +2.19 | [+1.14, +3.41] |
| `es_419` | 908 | 348 | -4.92 | [-5.56, -4.26] | -1.44 | [-1.77, -1.12] |
| `it_it` | 865 | 346 | -11.05 | [-11.91, -10.22] | -2.47 | [-2.73, -2.22] |
| `pt_br` | 919 | 349 | -5.60 | [-6.24, -4.99] | -1.83 | [-2.10, -1.57] |

## Method

- Intervals describe this FLEURS read-speech benchmark and these pinned model configurations.
- Sentence-ID resampling preserves repeated prompts. The saved comparison rows do not retain speaker IDs, so the bootstrap cannot adjust for a speaker appearing under different sentence IDs.
- These intervals describe prompt-cluster variation; they do not establish speaker-level performance or performance on spontaneous speech, noise, overlap, or other devices.
- The intervals quantify benchmark sampling uncertainty and do not include model-training or runtime uncertainty.
- The four locale intervals are descriptive and are not adjusted for multiple comparisons.
- Resamples per locale: 10,000; base seed: 20261230. Each locale uses the base seed plus its position in the fixed locale list.
- The interval is the 2.5th to 97.5th percentile of paired cluster-bootstrap WER or CER differences.
- This report uses the already saved per-recording edit counts. It stores no audio or transcript text.

## Reproduce

Run from the repository root:

```bash
python -m scripts.summarize_tinyasr_fleurs_bootstrap \
  --output docs/verification/tinyasr-fleurs-paired-bootstrap.json \
  --markdown-output docs/verification/tinyasr-fleurs-paired-bootstrap.md
```
