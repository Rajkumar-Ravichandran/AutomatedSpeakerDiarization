# TinyASR runtime report

Date: 2026-12-31

## Result

The run processed 50 evenly spaced recordings from the pinned FLEURS `en_us` test split.
Each latency measurement covers one `transcribe_with_tinyasr` call, including local worker
startup and model loading.

| Measure | Result |
| --- | ---: |
| Recordings | 50 |
| WER | 9.12% |
| CER | 4.95% |
| Median call latency | 0.248 s |
| Nearest-rank p95 call latency | 0.309 s |
| TinyASR inference time | 12.122 s |
| Audio duration | 496.18 s |
| Aggregate real-time factor | 0.02443 |
| Full run time | 24.023 s |

The aggregate real-time factor is total TinyASR call time divided by total audio duration. A
value below 1 means the measured calls used less time than the audio duration. This result is
specific to this sample and machine. It does not measure sustained streaming, memory use, or
performance on other hardware.

## Method

- Dataset: [Google FLEURS](https://huggingface.co/datasets/google/fleurs), `en_us`, `test`.
- Dataset revision: `70bb2e84b976b7e960aa89f1c648e09c59f894dd`.
- TinyASR source revision: `c2e03f26442ab2e4b9e14c3919a85eede2f86d84`.
- Sampling: 50 evenly spaced row ordinals, including both endpoints.
- Beam size: 5. Worker threads: 4.
- Platform: macOS, Apple Silicon; Python 3.13.18.
- Scoring: Unicode NFKC, case-folding, and internal-apostrophe normalization v2.
- Saved output: [`tinyasr-runtime-fleurs-en-us-50.json`](tinyasr-runtime-fleurs-en-us-50.json).

The report stores row IDs and error counts. It does not store audio or reference transcripts.
