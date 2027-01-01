# TinyASR runtime revision comparison

Negative candidate-minus-baseline differences favor the candidate runtime.

| Measure | Baseline | Candidate | Candidate minus baseline | 95% interval |
|---|---:|---:|---:|---:|
| WER | 9.12% | 7.46% | -1.66 pp | [-4.21, -0.18] pp |
| CER | 4.95% | 3.49% | -1.46 pp | [-4.30, +0.09] pp |

Both runs use 50 matched recordings across 48 sentence-ID clusters. The bootstrap uses 10,000 resamples and seed `20270101`.

- Baseline TinyASR source: `c2e03f26442ab2e4b9e14c3919a85eede2f86d84`.
- Candidate TinyASR source: `82df8aaa266baacd80f54f80459028dd24e55b31`.
- Normalization: `unicode-nfkc-casefold-internal-apostrophe-v2`.
- ASR model SHA-256: `93d31b5893148bc52012611ad0075fd84d1b51eee5b32bac8fca39fa1c8afdf3`; VAD model SHA-256: `f6f4407b41e05e277e7f5cfd9b9ae957b1dfe763c6076a934734c0b448e09b31`.
- Language: `en`; beam: 5; threads: 4; Python: 3.13.18; platform: Darwin arm64.
- WER row changes: 7 lower, 1 higher, 42 equal.
- CER row changes: 8 lower, 3 higher, 39 equal.
- One-run inference times: 11.560s baseline, 11.859s candidate. These times do not establish a speed difference.

## Method and limits

- Dataset: `google/fleurs`, revision `70bb2e84b976b7e960aa89f1c648e09c59f894dd`, locale `en_us`, split `test`.
- Resampling method: paired percentile bootstrap; resample FLEURS sentence IDs and keep all matched recordings for each sampled ID together.
- The interval is the 2.5th to 97.5th percentile of candidate-minus-baseline WER or CER differences.
- The sample contains read speech from one locale and one test split.
- Sentence IDs are the resampling clusters. The source reports do not retain speaker IDs, so intervals do not adjust for a speaker appearing under different sentence IDs.
- Timing fields describe one run per report and do not establish a speed difference.
- The result does not establish performance on spontaneous speech, noise, overlap, or other devices.
- The report stores error counts and aggregate metrics. It does not store audio or transcript text.

## Reproduce

The paired inputs are [`baseline report`](tinyasr-streaming-fleurs-en-us-50-runtime-c2e03f-2027-01-01.json) and [`candidate report`](tinyasr-streaming-fleurs-en-us-50-runtime-82df8a-2027-01-01.json). Run from the repository root:

```bash
.venv/bin/python -m scripts.compare_tinyasr_runtime_reports \
  docs/verification/tinyasr-streaming-fleurs-en-us-50-runtime-c2e03f-2027-01-01.json \
  docs/verification/tinyasr-streaming-fleurs-en-us-50-runtime-82df8a-2027-01-01.json \
  --output docs/verification/tinyasr-runtime-revision-comparison-2027-01-01.json \
  --markdown-output docs/verification/tinyasr-runtime-revision-comparison-2027-01-01.md
```
