# TinyASR Bengali FLEURS test

## Full test result

TinyASR completed all 920 recordings in the pinned Google FLEURS `bn_in` test split. The split contains repeated sentence prompts from different speakers.

| Measure | Result |
| --- | ---: |
| Recordings | 920 |
| Distinct sentence IDs | 349 |
| Reference words | 17,767 |
| Word errors | 2,635 |
| Word error rate (WER) | 14.83% |
| Reference characters | 98,106 |
| Character errors | 5,092 |
| Character error rate (CER) | 5.19% |
| Exact-match recordings | 139 / 920 (15.11%) |
| Run time | 408.79 seconds |

This measures one model configuration on read Bengali speech from one dataset split. It does not measure spontaneous speech, noise, overlapping speakers, all Bengali dialects, or the speaker-embedding and clustering stages of this project. The per-recording error counts are in [`tinyasr-fleurs-bn-in-test.json`](tinyasr-fleurs-bn-in-test.json). The JSON has no audio or transcript text.

This saved result uses legacy normalization v1, which splits internal apostrophes into separate word tokens. The JSON records this version.

## Reproduce

Install the evaluation dependency, build the TinyASR worker, and install the verified Bengali pack as described in the README. Then run:

```bash
python scripts/download_tinyasr_models.py --language-pack bn
python -m scripts.evaluate_tinyasr_fleurs --config bn_in --limit 920 --threads 4 \
  --output docs/verification/tinyasr-fleurs-bn-in-test.json
```

The evaluator checks that the pinned split contains all 920 rows. It evaluates every row. The score uses Unicode NFKC normalization, case folding, and punctuation removal. The tokenizer retains Unicode combining marks. CER excludes spaces.

## Runtime record

- Date: 2026-12-30.
- Platform: macOS, Apple Silicon; Python 3.13.18.
- `datasets`: 4.8.5.
- TinyASR source revision: `c2e03f26442ab2e4b9e14c3919a85eede2f86d84`.
- Bengali model revision: `0b8ad96c026b90e3d47e20fa2b3d7b0c87a68239`.
- Recognition language: `bn`; beam size: 5; worker threads: 4.
- Bengali ASR model SHA-256: `4ffebaba81f6b29ea4a17e36c7027469b582ef53bd813c640176db3418bb8d04`.
- TinyASR VAD model SHA-256: `f6f4407b41e05e277e7f5cfd9b9ae957b1dfe763c6076a934734c0b448e09b31`.
- The full test contains 3.43 hours of audio. TinyASR inference took 375.43 seconds. The complete evaluator took 408.79 seconds. These timings describe this run and device.
- FLEURS is licensed CC BY 4.0. Cite the [FLEURS paper](https://arxiv.org/abs/2205.12446) when using these results.
