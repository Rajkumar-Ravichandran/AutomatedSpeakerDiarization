# TinyASR multilingual FLEURS comparison

## Result

This evaluation compares the pinned TinyASR model pack with Faster Whisper base on the complete test splits for four locales in Google FLEURS. Both models use the same audio and normalized reference for each row. Lower WER and CER are better.

These saved results use legacy normalization v1, which splits internal apostrophes into separate word tokens. The JSON files record this version. Do not compare their WER values directly with the updated English v2 results.

| FLEURS locale | Rows | Reference words | TinyASR WER | Faster Whisper WER | TinyASR CER | Faster Whisper CER | Exact word match, TinyASR / Whisper | Whisper better / tie / worse |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| English (`en_us`) | 647 | 14,573 | 11.71% | 9.78% | 6.74% | 4.55% | 153 / 173 | 219 / 252 / 176 |
| Spanish, Latin America (`es_419`) | 908 | 23,323 | 5.60% | 10.52% | 1.98% | 3.42% | 350 / 153 | 105 / 270 / 533 |
| Italian (`it_it`) | 865 | 21,249 | 4.94% | 15.99% | 1.39% | 3.86% | 396 / 96 | 31 / 142 / 692 |
| Portuguese, Brazil (`pt_br`) | 919 | 21,475 | 6.98% | 12.58% | 2.66% | 4.49% | 342 / 166 | 78 / 287 / 554 |

TinyASR had lower aggregate WER and CER in the Spanish, Italian, and Brazilian Portuguese splits. Faster Whisper had lower aggregate WER and CER in English. These results support a multilingual option in this project, but they do not establish that TinyASR is better for all speakers, devices, or recording conditions.

The JSON files keep per-recording error counts. They do not include audio or transcript text:

- [English paired results](tinyasr-vs-faster-whisper-fleurs-en-us-test.json)
- [Spanish paired results](tinyasr-fleurs-es-419-test.json)
- [Italian paired results](tinyasr-fleurs-it-it-test.json)
- [Brazilian Portuguese paired results](tinyasr-fleurs-pt-br-test.json)

## Method

- Dataset: [Google FLEURS](https://huggingface.co/datasets/google/fleurs), test split, pinned revision `70bb2e84b976b7e960aa89f1c648e09c59f894dd`.
- Full split sizes were checked for each locale: 647, 908, 865, and 919 rows. The evaluator checked each expected count and processed every row.
- Model: TinyASR source revision `c2e03f26442ab2e4b9e14c3919a85eede2f86d84`, with the verified `en-es-it-pt` ASR pack and VAD model.
- Baseline: Faster Whisper base, revision `ebe41f70d5b6dfa9166e2c581c45c9c0cfc57b66`.
- Both used beam size 5, CPU int8, and four threads. Faster Whisper also used `best_of=5`.
- Scoring used Unicode NFKC normalization, case folding, and punctuation removal. Internal apostrophes split word tokens in this v1 result. CER excludes spaces.
- The evaluator stores aggregate and per-row error counts. It does not store audio or transcript text.

## Runtime record

The tests ran on one Apple Silicon Mac with Python 3.13.18, `datasets` 4.8.5, `faster-whisper` 1.2.1, CTranslate2 4.9.5, and PyAV 18.1.1. The model SHA-256 values were:

- TinyASR ASR pack: `93d31b5893148bc52012611ad0075fd84d1b51eee5b32bac8fca39fa1c8afdf3`
- TinyASR VAD: `f6f4407b41e05e277e7f5cfd9b9ae957b1dfe763c6076a934734c0b448e09b31`

| Locale | Audio hours | TinyASR inference seconds | Faster Whisper inference seconds | Total evaluator seconds |
| --- | ---: | ---: | ---: | ---: |
| English | 1.77 | 147.30 | 336.37 | 498.96 |
| Spanish | 3.09 | 220.52 | 560.50 | 806.20 |
| Italian | 3.52 | 245.27 | 582.72 | 854.98 |
| Brazilian Portuguese | 3.24 | 238.90 | 540.00 | 802.68 |

Timing is specific to this evaluation loop. TinyASR starts a fresh worker for each recording. Faster Whisper loads one model and reuses it for the split. The lifecycle difference affects timing, so these figures do not prove that one model is faster in every application. The four splits contain read speech. They do not test spontaneous speech, noise, overlapping speakers, or the diarization stages of this project. One machine and one baseline do not establish broad model performance.

## Reproduce

Follow the TinyASR setup steps in the main README. Run each complete split:

```bash
python -m pip install -r requirements-dev.txt -r requirements-evaluation.txt

python -m scripts.evaluate_tinyasr_fleurs --config en_us --limit 647 \
  --threads 4 --compare-whisper \
  --output docs/verification/tinyasr-vs-faster-whisper-fleurs-en-us-test.json
python -m scripts.evaluate_tinyasr_fleurs --config es_419 --limit 908 \
  --threads 4 --compare-whisper \
  --output docs/verification/tinyasr-fleurs-es-419-test.json
python -m scripts.evaluate_tinyasr_fleurs --config it_it --limit 865 \
  --threads 4 --compare-whisper \
  --output docs/verification/tinyasr-fleurs-it-it-test.json
python -m scripts.evaluate_tinyasr_fleurs --config pt_br --limit 919 \
  --threads 4 --compare-whisper \
  --output docs/verification/tinyasr-fleurs-pt-br-test.json
```

FLEURS is licensed CC BY 4.0. Cite the [FLEURS paper](https://arxiv.org/abs/2205.12446) when you use these results.
