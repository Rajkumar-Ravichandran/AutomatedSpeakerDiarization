# TinyASR and Faster Whisper comparison

## Full test result

Both models ran on every recording in the pinned FLEURS `en_us` test split. They used the same normalized references and five-beam decoding.

This saved comparison uses legacy normalization v1, which splits internal apostrophes into separate word tokens. Its JSON records the version. Do not compare its WER values directly with the updated English v2 result.

| Measure | TinyASR | Faster Whisper base |
| --- | ---: | ---: |
| Recordings | 647 | 647 |
| Reference words | 14,573 | 14,573 |
| Word errors | 1,706 | 1,425 |
| WER | 11.71% | 9.78% |
| Reference characters | 69,950 | 69,950 |
| Character errors | 4,713 | 3,182 |
| CER | 6.74% | 4.55% |
| Exact-match recordings | 153 / 647 (23.65%) | 173 / 647 (26.74%) |

Faster Whisper had fewer word errors in 219 recordings. Both models had the same word error count in 252. TinyASR had fewer in 176. The per-recording counts are in [`tinyasr-vs-faster-whisper-fleurs-en-us-test.json`](tinyasr-vs-faster-whisper-fleurs-en-us-test.json).

On this set, Faster Whisper had 1.93 percentage points lower WER and 2.19 points lower CER. TinyASR used a smaller ASR model pack: 36,923,569 bytes, plus a 2,204,103-byte VAD model. The cached Faster Whisper base snapshot used about 141 MiB, including a 145,217,532-byte `model.bin`. Disk size does not measure runtime memory use.

## Runtime result and limits

The test contained 6,387.9 seconds of audio. TinyASR inference took 147.30 seconds. Faster Whisper inference took 336.37 seconds, plus 0.19 seconds to load the model. These are not equal model-lifecycle timings: TinyASR starts a fresh worker and loads its model for each recording. Faster Whisper loads one model and reuses it for all recordings. The timings describe this evaluation loop. They do not prove that TinyASR is faster in every application.

Both rates are above real time on this device. The observed rates were 43.37x for TinyASR and 18.99x for Faster Whisper, using audio duration divided by each model's measured inference time. These rates inherit the model-lifecycle difference above.

This test covers English read speech on one Apple Silicon Mac. It does not measure spontaneous speech, noise, overlapping speakers, other languages, or other hardware. It does not run the speaker-embedding and clustering stages of the full diarization pipeline.

## Reproduce

Install the evaluation dependencies, build the TinyASR worker, and download its verified models as described in the README. Then run:

```bash
python -m scripts.evaluate_tinyasr_fleurs --limit 647 --beam-size 5 \
  --threads 4 --compare-whisper \
  --output docs/verification/tinyasr-vs-faster-whisper-fleurs-en-us-test.json
```

The evaluator pins Google FLEURS revision `70bb2e84b976b7e960aa89f1c648e09c59f894dd` and Faster Whisper model revision `ebe41f70d5b6dfa9166e2c581c45c9c0cfc57b66`. It checks the full split row count and stores per-row error counts. It does not store audio or transcripts.

The scoring normalizes with Unicode NFKC, case folding, and punctuation removal. CER excludes spaces. Both models use CPU int8 and four threads. TinyASR uses beam size 5. Faster Whisper uses beam size 5 and `best_of=5`.

## Runtime record

- Date: 2026-12-30.
- Platform: macOS, Apple Silicon; Python 3.13.18.
- `datasets`: 4.8.5.
- `faster-whisper`: 1.2.1; `ctranslate2`: 4.9.5; `av`: 18.1.1.
- TinyASR source revision: `c2e03f26442ab2e4b9e14c3919a85eede2f86d84`.
- TinyASR ASR pack SHA-256: `93d31b5893148bc52012611ad0075fd84d1b51eee5b32bac8fca39fa1c8afdf3`.
- TinyASR VAD model SHA-256: `f6f4407b41e05e277e7f5cfd9b9ae957b1dfe763c6076a934734c0b448e09b31`.
- Full evaluator time after Faster Whisper model load: 498.96 seconds. Dataset data was already cached locally.
