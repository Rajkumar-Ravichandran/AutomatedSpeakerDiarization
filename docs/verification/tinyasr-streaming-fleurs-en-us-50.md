# TinyASR streamed audio check

## Result

The streamed Python adapter completed 50 evenly spaced recordings from the pinned FLEURS `en_us` test split.

| Measure | Result |
| --- | ---: |
| Recordings | 50 |
| Reference words | 1,220 |
| Word errors | 112 |
| Word error rate (WER) | 9.18% |
| Reference characters | 5,611 |
| Character errors | 278 |
| Character error rate (CER) | 4.95% |
| Run time | 22.83 seconds |
| Audio duration | 496.18 seconds |
| TinyASR inference time | 11.41 seconds |

The run covers read English speech from one test split. It does not establish performance on other languages, noisy or spontaneous speech, overlapping speakers, or all devices. Per-recording error counts are in [`tinyasr-streaming-fleurs-en-us-50.json`](tinyasr-streaming-fleurs-en-us-50.json).

This saved result uses legacy normalization v1, which splits internal apostrophes into separate word tokens. The JSON records this version.

The same 50 recordings produced identical per-recording error counts with 65,536-frame and 8,192-frame input chunks. This checks the resampler across chunk boundaries. It does not compare against a different ASR model.

## Reproduce

Build the worker and install the verified English model as described in the README. Then run:

```bash
python -m scripts.evaluate_tinyasr_fleurs --limit 50 --threads 4 \
  --output docs/verification/tinyasr-streaming-fleurs-en-us-50.json
```

The evaluator pins the FLEURS revision and stores row IDs, error counts, and aggregate metrics. It does not store audio or reference transcripts.

## Method

- Dataset: [Google FLEURS](https://huggingface.co/datasets/google/fleurs), `en_us`, `test`.
- Dataset revision: `70bb2e84b976b7e960aa89f1c648e09c59f894dd`.
- FLEURS license: CC BY 4.0. Cite [Conneau et al., FLEURS](https://arxiv.org/abs/2205.12446) when you use these results.
- TinyASR source revision: `c2e03f26442ab2e4b9e14c3919a85eede2f86d84`.
- Adapter source SHA-256: `cb723cdf2e5fd9c9e92ceffeadf3fa3c10ad700a209921d93421665c0ed8c879`.
- Beam size: 5. Worker threads: 4.
- The adapter reads, downmixes, and resamples audio in 8,192-frame chunks before it sends samples to the worker.
- WER and CER use the evaluator's documented Unicode normalization and corpus-level edit counts.
- The run used Python 3.13.18 on Apple Silicon macOS. Run time depends on the machine and local dataset cache.
