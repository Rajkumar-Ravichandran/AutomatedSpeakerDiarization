# TinyASR local smoke test

Date: 2026-12-30

## Setup

- Platform: macOS, Apple Silicon
- Python: 3.13.18
- Rust: 1.101.0
- TinyASR source: `c2e03f26442ab2e4b9e14c3919a85eede2f86d84`
- ASR archive SHA-256: `7f2dcfcf16abd076769291aff538afa48ae08697c1ec69b90c7b9896f28b2e20`
- VAD archive SHA-256: `4f4fd094f7d05a852d037c5c190c91fd2c0b87047f4f788da63ad7322e7fbc13`

## Result

I made a short synthetic English recording with macOS text-to-speech. TinyASR returned:

```text
The project review starts on Thursday at 10 in the morning.
```

The output covered 2.88 seconds. The local call took 2.53 seconds with four worker threads. This time includes model load and process startup.

The Python suite passed 34 tests. Ruff passed for the source and tests. The Rust worker built and its Cargo test command passed; the worker has no Rust unit tests yet.

## Limits

This is a wiring check with one synthetic English clip. It is not an accuracy benchmark. It does not measure accents, noise, overlapping speakers, long files, or other languages. The full diarization model was not run in this smoke test.
