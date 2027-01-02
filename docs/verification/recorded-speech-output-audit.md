# Recorded speech output audit

## Purpose

This local evaluator compares two sets of recorded speech against the same expected text for each
turn. It can check whether a change to a speech agent or synthesis backend also changes what local
TinyASR recognizes. The evaluator does not claim to measure naturalness, prosody, emotion, or human
intelligibility.

The [Speech-to-Speech v1.1.0 release](https://github.com/huggingface/speech-to-speech/releases/tag/v1.1.0)
adds per-turn component latency and checks that generated audio is non-empty. Its [evaluation guide](https://github.com/huggingface/speech-to-speech/blob/main/docs/vibe-checks.md)
states that the answer metric does not measure synthesized-speech intelligibility. This tool accepts
audio files from a local run and adds a recognizer-based transcript comparison. It does not import a
Speech-to-Speech report because that report does not contain the generated audio files.

## Manifest contract

The manifest is UTF-8 JSON Lines. Each record contains exactly these fields:

```json
{"turn_id":"turn-001","variant":"baseline","audio":"baseline/turn-001.wav","reference":"The expected spoken words."}
```

`turn_id` identifies a paired turn. `variant` must equal the selected baseline or candidate name.
Each turn must appear exactly once for each variant, with the same normalized reference. `audio` is
a relative path inside the audio root. The evaluator rejects absolute paths, traversal, symbolic
links, duplicate rows, missing files, oversized inputs, and invalid audio metadata. The manifest is
bounded to 5,000 rows and 8 MiB. Audio files are bounded to 512 MiB each.

## Metrics

TinyASR transcribes each variant with one persistent worker process. The evaluator reports aggregate
WER and CER, error counts, reference token counts, audio duration, per-recording inference time,
worker model-load time, and worker process time. It compares aggregate candidate WER with baseline
WER in percentage points.

The 95% interval resamples paired turn IDs with replacement. It keeps both variants of a sampled
turn together. It is a percentile bootstrap interval for this supplied set. It is not a guarantee
about other voices, languages, prompts, models, devices, or listening conditions. The evaluator
returns no interval for fewer than two turns.

WER and CER depend on the selected ASR model. A recognizer can mishear clear speech or transcribe
unclear speech correctly. Use these results as an automated regression signal and inspect the audio
when the distinction matters. Human listening or a suitable perception study is needed to assess
speech quality.

## Privacy and reproducibility

Audio and reference text remain on the local machine. The report omits audio paths, reference text,
and recognized text. It includes turn IDs, so use pseudonymous values. It records hashes for the
model, VAD model, and worker, plus the TinyASR source revision, runtime platform, settings, row-level
error counts, and deterministic bootstrap seed.

No model API, network connection, hosted service, or GitHub Actions is required. The manifest and
recordings are user-supplied; this repository does not include private or synthetic speech samples.

## Local checks

The unit tests cover paired input validation, path traversal, symbolic links, duplicate rows,
reference mismatch, deterministic paired bootstrap, transcript and path omission, and atomic output
protection. They use a fake worker result and do not download models or contact a speech service.

Run the suite with:

```bash
python3 -m unittest discover -s tests -v
ruff check speaker_identification.py diarization_utils.py tinyasr_backend.py scripts tests
```
