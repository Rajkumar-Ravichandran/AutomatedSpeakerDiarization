# TinyASR local language identification smoke test

Date: 2026-12-30

## Setup

- Platform: macOS, Apple Silicon
- Python: 3.13.18
- Rust: 1.101.0
- TinyASR source: `c2e03f26442ab2e4b9e14c3919a85eede2f86d84`
- ASR model: `en-es-it-pt.tzf`, SHA-256 `93d31b5893148bc52012611ad0075fd84d1b51eee5b32bac8fca39fa1c8afdf3`
- VAD model SHA-256: `f6f4407b41e05e277e7f5cfd9b9ae957b1dfe763c6076a934734c0b448e09b31`
- TinyLID model SHA-256: `fd4535843d26625a3267b5ca269e145007c62188da718672930bb409653e64bc`

## Result

I generated one short speech sample for each supported language with a built-in macOS voice.
TinyLID selected the expected language in all four samples. TinyASR returned one transcript segment
for each sample.

| Language | Voice | Detected language | Probability among installed candidates |
| --- | --- | --- | ---: |
| English | Samantha | `en` | 0.72 |
| Spanish | Mónica | `es` | 0.86 |
| Italian | Alice | `it` | 0.98 |
| Portuguese | Luciana | `pt` | 0.96 |

A one-second silent clip returned no detected language and zero transcript segments. The full Python
suite passed 45 tests. Ruff checks passed. The Rust release worker built with the pinned toolchain.
I also tested a 35-second clip with speech at the start and 33 seconds of trailing silence. The
worker detected English in its 30-second prefix and transcribed the speech after it replayed that
prefix into the ASR stream.

## Limits

These are synthetic system-voice checks. They verify local model wiring and the four language paths.
They do not measure language-ID accuracy on people, accents, noise, code-switching, or long recordings.
TinyLID chooses the most likely language from the installed pack. It can choose a supported language
when speech is in a language outside that pack. Check its reported language and probability.
