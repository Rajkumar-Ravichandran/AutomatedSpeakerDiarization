# TinyASR runtime revision comparison

Negative candidate-minus-baseline differences favor the candidate runtime.

| Measure | Baseline | Candidate | Candidate minus baseline | 95% interval |
|---|---:|---:|---:|---:|
| WER | 7.46% | 7.46% | +0.00 pp | [+0.00, +0.00] pp |
| CER | 3.49% | 3.49% | +0.00 pp | [+0.00, +0.00] pp |

Both runs use 50 matched recordings across 48 sentence-ID clusters. The bootstrap uses 10,000 resamples and seed `20270101`.

- Baseline TinyASR source: `82df8aaa266baacd80f54f80459028dd24e55b31`.
- Candidate TinyASR source: `82df8aaa266baacd80f54f80459028dd24e55b31`.
- Normalization: `unicode-nfkc-casefold-internal-apostrophe-v2`.
- ASR model SHA-256: `93d31b5893148bc52012611ad0075fd84d1b51eee5b32bac8fca39fa1c8afdf3`; VAD model SHA-256: `f6f4407b41e05e277e7f5cfd9b9ae957b1dfe763c6076a934734c0b448e09b31`.
- Language: `en`; beam: 5; threads: 4; Python: 3.13.18; platform: Darwin arm64.
- WER row changes: 0 lower, 0 higher, 50 equal.
- CER row changes: 0 lower, 0 higher, 50 equal.
- Mode-specific inference totals: 11.859s baseline, 3.656s candidate. These fields have different scopes across worker modes and are not a direct comparison.
- Worker modes: `per-recording` baseline, `persistent` candidate.
- Total worker time: 11.859s baseline, 4.157s candidate; change -7.702s (-64.9%). This is one matched run, not a general speed claim.

## Method and limits

- Dataset: `google/fleurs`, revision `70bb2e84b976b7e960aa89f1c648e09c59f894dd`, locale `en_us`, split `test`.
- Resampling method: paired percentile bootstrap; resample FLEURS sentence IDs and keep all matched recordings for each sampled ID together.
- The interval is the 2.5th to 97.5th percentile of candidate-minus-baseline WER or CER differences.
- The sample contains read speech from one locale and one test split.
- Sentence IDs are the resampling clusters. The source reports do not retain speaker IDs, so intervals do not adjust for a speaker appearing under different sentence IDs.
- Timing fields describe one run per report. Total worker time uses the sum of per-recording calls for the per-recording mode and the full persistent worker process time for persistent mode; it does not establish a general speed difference.
- The result does not establish performance on spontaneous speech, noise, overlap, or other devices.
- The report stores error counts and aggregate metrics. It does not store audio or transcript text.

## Reproduce

Run the comparison from the repository root with the two report paths:

```bash
.venv/bin/python -m scripts.compare_tinyasr_runtime_reports \
  BASELINE_REPORT.json CANDIDATE_REPORT.json \
  --output COMPARISON.json \
  --markdown-output COMPARISON.md
```
