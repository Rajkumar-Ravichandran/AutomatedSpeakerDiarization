# TinyASR context phrase smoke check

Date: 2026-12-31

## Method

- Used the pinned TinyASR source revision `c2e03f26442ab2e4b9e14c3919a85eede2f86d84`, the checked English model pack, and the checked Silero VAD model.
- Created one English utterance with macOS `say`, then converted it to 16 kHz mono float audio.
- Ran the same recording once without context phrases and once with `DuckDB`, `OpenTelemetry`, `Langfuse`, `Qdrant`, `Kubernetes`, `Pydantic`, `TinyASR`, and `Zipformer`.
- Normalized reference and output text with the repository FLEURS scorer before calculating WER.

## Result

| Run | Word errors | Reference words | WER |
| --- | ---: | ---: | ---: |
| No context | 12 | 26 | 46.15% |
| Context phrases | 9 | 26 | 34.62% |

The context run corrected `Pydantic` and `Zipformer`. It did not correct `Langfuse` or `Qdrant`. Both runs had the same errors on other terms.

## Limits

This is one machine-generated utterance. It does not measure performance on human speech, accents, noise, or a representative sample. The result does not support a general accuracy claim. Context phrases can also cause false insertions. Use a domain-specific, held-out speech set before relying on them.

The generated audio was temporary and is not part of the repository.
