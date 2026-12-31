# TinyASR Hindi FLEURS test

## Full test result

TinyASR completed all 418 recordings in the pinned Google FLEURS `hi_in` test split.

| Measure | Result |
| --- | ---: |
| Recordings | 418 |
| Distinct sentence IDs | 265 |
| Reference words | 10,327 |
| Word errors | 1,374 |
| Word error rate (WER) | 13.30% |
| Reference characters | 41,486 |
| Character errors | 3,840 |
| Character error rate (CER) | 9.26% |
| Exact-match recordings | 47 / 418 (11.24%) |
| Run time | 134.36 seconds |

This is a result for one model configuration on read Hindi speech. Some recordings have large errors. It does not measure spontaneous speech, noise, overlapping speakers, all accents, or the speaker-embedding and clustering stages of this project. The per-recording error counts are in [`tinyasr-fleurs-hi-in-test.json`](tinyasr-fleurs-hi-in-test.json). The JSON has no audio or transcript text.

This saved result uses legacy normalization v1, which splits internal apostrophes into separate word tokens. The JSON records this version.

## Reproduce

Install the evaluation dependency, build the TinyASR worker, and install the verified `hi-mr-ur` pack as described in the README. Then run:

```bash
python -m scripts.evaluate_tinyasr_fleurs --config hi_in --limit 418 --threads 4 \
  --output docs/verification/tinyasr-fleurs-hi-in-test.json
```

The evaluator checks that the pinned split contains all 418 rows. It selects evenly spaced ordinals, including both endpoints. The score uses Unicode NFKC normalization, case folding, and punctuation removal. The tokenizer retains Unicode combining marks. CER excludes spaces.

Faster Whisper base is not included as a Hindi baseline. Sample checks showed that it often returned Latin or Urdu script for Devanagari Hindi. An exact-script word error rate would mix script mismatch with recognition errors.

## Runtime record

- Date: 2026-12-30.
- Platform: macOS, Apple Silicon; Python 3.13.18.
- `datasets`: 4.8.5.
- TinyASR source revision: `c2e03f26442ab2e4b9e14c3919a85eede2f86d84`.
- Recognition language: `hi`; beam size: 5; worker threads: 4.
- TinyASR ASR pack SHA-256: `8b936c34c4aa1857425c016e5e304db87419129d3509835fd539ade5ddd4a133`.
- TinyASR VAD model SHA-256: `f6f4407b41e05e277e7f5cfd9b9ae957b1dfe763c6076a934734c0b448e09b31`.
- The full test contains 1.34 hours of audio. TinyASR inference took 123.48 seconds. The complete evaluator took 134.36 seconds. These timings describe this run and device.
- FLEURS is licensed CC BY 4.0. Cite the [FLEURS paper](https://arxiv.org/abs/2205.12446) when using these results.
