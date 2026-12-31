# TinyASR FLEURS noise stress summary

This saved summary uses legacy normalization v1. Its JSON records this version. Recompute the clean and noisy evaluations before comparing with the updated English v2 result.

- Dataset: `google/fleurs` at `70bb2e84b976b7e960aa89f1c648e09c59f894dd`.
- Locale and split: `en_us` / `validation`.
- Method: paired percentile bootstrap; resample sentence IDs and keep repeated rows together.
- Noise: zero-mean additive Gaussian white noise.
- SNR: full-clip RMS signal-to-noise ratio before TinyASR resampling, including silence.
- Generator: numpy.default_rng with PCG64 (NumPy 2.5.5); common signal and noise attenuation only when needed to prevent clipping.
- Error-rate changes and intervals use percentage points.

| SNR | Rows | Sentence groups | Clean WER | Noisy WER | WER change (95% CI) | Clean CER | Noisy CER | CER change (95% CI) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 20db | 394 | 150 | 10.6% | 12.5% | +1.95 (+0.96, +3.11) | 5.3% | 6.7% | +1.39 (+0.33, +2.67) |
| 10db | 394 | 150 | 10.6% | 22.1% | +11.51 (+9.42, +13.77) | 5.3% | 14.8% | +9.45 (+7.27, +11.82) |
| 0db | 394 | 150 | 10.6% | 61.7% | +51.12 (+47.85, +54.42) | 5.3% | 53.8% | +48.46 (+44.67, +52.32) |

## Limits

- Intervals describe the selected FLEURS split and synthetic noise conditions only.
- White noise does not represent room acoustics, competing speech, reverberation, or device noise.
- Repeated sentence IDs are kept together; the saved rows do not retain speaker IDs, so the intervals do not adjust for speakers.
- The intervals for multiple SNR conditions are not adjusted for multiple comparisons.
- The intervals describe benchmark sampling variation, not model, device, or real-world uncertainty.

The paired differences use the clean and noisy results for the same FLEURS rows. The bootstrap keeps repeated sentence IDs together.
