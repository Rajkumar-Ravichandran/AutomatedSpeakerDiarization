# Changelog

This file records notable project changes by implementation date.

## 2027-01-02

- Add an offline recorded-speech comparison for paired baseline and candidate audio. Report local TinyASR WER, CER, timing, and paired turn-cluster bootstrap intervals without storing source paths or transcript text. State that ASR agreement is not a human listening score.
- Add a persistent TinyASR worker protocol and an opt-in FLEURS evaluation mode that loads the model once per split. Report one-time model load and batch process time separately from per-recording inference, and retain the prior per-recording mode for historical timing comparisons. A paired 50-recording report preserves WER and CER; its one-run worker timings are documented without a general speed claim.
- Reject zero, negative, and non-finite TinyASR CLI timeouts during argument parsing, before the pipeline loads its speaker model.
- Make the TinyASR worker timeout configurable in the diarization API and CLI, so long recordings can use a suitable limit. Keep the existing 30-minute default.
- Added per-recording and median noisy-to-clean TinyASR latency ratios to the controlled-noise evaluation. The ratios use paired clean and noisy calls and remain descriptive because each call includes worker startup and model loading.

## 2027-01-01

- Reject colliding and symlinked TinyASR comparison output paths, then replace each report atomically so a failed write does not leave partial JSON or Markdown.
- Upgrade the TinyASR worker to the current pinned upstream runtime for fixes to chunk boundaries, sentence cuts, and beam-search text loss. Keep model assets on their separately pinned revision. Add source-revision provenance and a paired sentence-cluster bootstrap for runtime reports. On the matched 50-recording sample, WER fell by 1.66 percentage points (95% interval: -4.21 to -0.18); CER fell by 1.46 points, with an interval that includes zero.

## 2026-12-31

- Added time-localized missed-speech, false-alarm, and speaker-confusion intervals to each diarization score. Reports include active reference speakers and mapped hypothesis speakers so users can locate and review errors.
- Added per-recording TinyASR latency and real-time factor to new FLEURS reports, including median and nearest-rank p95 call time. A 50-recording run and machine-readable result are saved. The latency measure includes worker startup and model load.
- WER and CER normalization now removes internal apostrophes without splitting the word. Re-ran the full English test and validation splits with the updated scoring rule. Other saved reports retain the earlier rule and now carry a version label.
- Added deterministic additive-noise stress evaluation for pinned FLEURS splits, with per-row seeds, achieved SNR, aggregate WER/CER, and paired sentence-cluster bootstrap intervals.
- Added optional TinyASR hotword phrases through a bounded local JSON file. The vocabulary stays out of reports and is ignored by Git. A one-utterance synthetic check reduced WER from 12/26 to 9/26; the report states its limits.
- Added an offline RTTM-to-pipeline CSV diarization scorer with global speaker mapping, overlap-aware DER components, configurable collars, and deterministic tests.
- Used anonymous cluster IDs from pipeline output when named speaker IDs are unavailable.
- Added a synthetic overlap example and saved report that run without audio or model downloads.
- Added optional UEM region filtering so DER excludes recording time without reference coverage.
- Prevented unassigned speaker rows from earning identity matches, preserved their overlapping activity, and added explicit multi-channel selection for RTTM and UEM inputs.

## 2026-12-30

- Added a reproducible FLEURS error report by dataset-provided gender class, with sentence-ID cluster intervals and explicit limits.
- Added bounded TinyASR chunk streaming and a maximum segment duration.
- Added verified language packs, including Hindi and Bengali support.
- Added reproducible FLEURS evaluations, paired comparisons, and uncertainty reporting.
- Added a single-recording diarization command and documented speaker-attribution limits.

## 2026-12-29

- Added multilingual TinyASR FLEURS evaluation and offline TinyLID language detection.
- Added paired TinyASR and Whisper evaluation with recorded results.
- Added four-locale evaluation support and corrected model package size documentation.
