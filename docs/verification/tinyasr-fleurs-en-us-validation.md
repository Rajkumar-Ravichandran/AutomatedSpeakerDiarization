# TinyASR full FLEURS English validation test

## Result

TinyASR completed all 394 recordings in the pinned FLEURS `en_us` validation split.

| Measure | Result |
| --- | ---: |
| Recordings | 394 |
| Reference words | 8,241 |
| Word errors | 856 |
| Word error rate (WER) | 10.39% |
| Reference characters | 40,464 |
| Character errors | 2,156 |
| Character error rate (CER) | 5.33% |
| Exact-match recordings | 121 / 394 (30.71%) |
| Run time | 95.38 seconds |

The per-recording error counts and runtime metadata are in [`tinyasr-fleurs-en-us-validation.json`](tinyasr-fleurs-en-us-validation.json). The result covers English read speech on one Apple Silicon Mac. It does not establish performance on spontaneous speech, noise, overlapping speakers, other languages, or other hardware.

## Compare with the published benchmark

The [TinyASR published benchmark](https://dkaraush.github.io/tinyasr/benchmark.html) reports 7.77% WER for English FLEURS. It says that benchmarks use up to 400 clips. The public page does not provide the exact row IDs or enough scoring details to reproduce that score. This repo measured 10.39% WER on all 394 rows in the pinned `validation` split. These values are separate measurements. Do not treat their difference as a model regression or a direct comparison.

This repo also measured 10.05% WER and 5.10% CER on all 647 rows in the pinned `test` split. Both reports use normalization version `unicode-nfkc-casefold-internal-apostrophe-v2` and the same model hashes, but different FLEURS rows.

## Reproduce

From the repository root, install the evaluation dependencies, build the worker, and download the checked model files as described in the README. Then run:

```bash
python -m scripts.evaluate_tinyasr_fleurs --split validation --limit 394 \
  --beam-size 4 --threads 4 \
  --output docs/verification/tinyasr-fleurs-en-us-validation.json
```

The evaluator pins Google FLEURS revision `70bb2e84b976b7e960aa89f1c648e09c59f894dd`, config `en_us`, and the `validation` split. It checks that the split contains 394 rows. The run evaluates every row once, stores per-row error counts, and does not store audio or transcripts.

## Evaluation method

- FLEURS license: CC BY 4.0. Cite [Conneau et al., FLEURS](https://arxiv.org/abs/2205.12446) when using these results.
- Recognition language: `en`; beam size: 4; worker threads: 4.
- WER and CER use Unicode NFKC normalization, case folding, and punctuation removal. Internal apostrophes are removed without splitting the word. CER removes spaces before character scoring. The evaluator uses corpus-level edit-distance totals.
- Each recording runs in a separate TinyASR worker process. Run time includes this worker and model startup cost.
- The JSON report stores row IDs, error counts, aggregate metrics, model hashes, runtime, and platform details. It does not store FLEURS audio or transcripts.

## Runtime record

- Date: 2026-12-31.
- Platform: macOS on Apple Silicon.
- Python: 3.13.18.
- `datasets`: 4.8.5.
- TinyASR source revision: `c2e03f26442ab2e4b9e14c3919a85eede2f86d84`.
- ASR model SHA-256: `93d31b5893148bc52012611ad0075fd84d1b51eee5b32bac8fca39fa1c8afdf3`.
- VAD model SHA-256: `f6f4407b41e05e277e7f5cfd9b9ae957b1dfe763c6076a934734c0b448e09b31`.
- Total evaluation time: 94.85 seconds; TinyASR inference time: 87.10 seconds; audio duration: 3,765.18 seconds.
