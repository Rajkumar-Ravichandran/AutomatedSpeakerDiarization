# TinyASR full FLEURS English test

## Result

TinyASR completed all 647 recordings in the pinned FLEURS `en_us` test split.

| Measure | Result |
| --- | ---: |
| Recordings | 647 |
| Distinct sentence IDs | 350 |
| Reference words | 14,573 |
| Word errors | 1,723 |
| Word error rate (WER) | 11.82% |
| Reference characters | 69,950 |
| Character errors | 4,716 |
| Character error rate (CER) | 6.74% |
| Exact-match recordings | 149 / 647 (23.03%) |
| Run time | 157.13 seconds |

This is a result for one model configuration on read English speech. It is not a claim about other languages, noisy or spontaneous speech, overlapping speakers, or all devices. Some individual recordings have large errors. The per-recording counts are in [`tinyasr-fleurs-en-us-test.json`](tinyasr-fleurs-en-us-test.json).

I ran the full split twice with the same settings. One run measured 1,721 word errors and 4,711 character errors. The saved run measured 1,723 word errors and 4,716 character errors. This small variation shows that TinyASR output is not fully repeatable at the word level, even when the dataset and settings stay fixed. The table and JSON show the saved run.

## Reproduce

From the repository root, install the evaluation dependency, build the worker, and download the checked model files as described in the README. Then run:

```bash
python -m scripts.evaluate_tinyasr_fleurs --limit 647 --beam-size 4 --threads 4 \
  --output docs/verification/tinyasr-fleurs-en-us-test.json
```

The evaluator uses the complete test split. It checks that the pinned revision contains 647 rows. It records each row ordinal because the dataset has multiple recordings for some sentence IDs.

## Evaluation method

- Dataset: [Google FLEURS](https://huggingface.co/datasets/google/fleurs), `en_us`, `test`.
- Dataset revision: `70bb2e84b976b7e960aa89f1c648e09c59f894dd`.
- FLEURS license: CC BY 4.0. Cite [Conneau et al., FLEURS](https://arxiv.org/abs/2205.12446) when using these results.
- TinyASR source revision: `c2e03f26442ab2e4b9e14c3919a85eede2f86d84`.
- Recognition language: `en`; beam size: 4; worker threads: 4.
- WER and CER use Unicode NFKC normalization, case folding, and removal of punctuation. CER removes spaces before character scoring. The evaluator uses edit distance and corpus totals.
- Each recording is evaluated in its own TinyASR worker process. No FLEURS audio or transcript is stored in the repository. The JSON report stores only row IDs, error counts, and aggregate metrics.

## Runtime record

- Date: 2026-12-30.
- Platform: macOS on Apple Silicon.
- Python: 3.13.18.
- `datasets`: 4.8.5.
- ASR model: 35 MiB. SHA-256: `93d31b5893148bc52012611ad0075fd84d1b51eee5b32bac8fca39fa1c8afdf3`.
- VAD model: 2.1 MiB. SHA-256: `f6f4407b41e05e277e7f5cfd9b9ae957b1dfe763c6076a934734c0b448e09b31`.
- The run time includes worker and model startup for each recording. It is specific to this machine and local dataset cache state.
